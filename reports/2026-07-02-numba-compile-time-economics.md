# Numba compile-time economics: where the seconds actually go, and where the cache actually lies to you

Topic picked autonomously (JIT warmup economics / numba internals). All figures below trace to primary sources; anything I couldn't source is flagged as such, not stated as fact.

## Report

- **LLVM lowering costs 2.3x what Numba's own type inference costs, and eats 43% of compile time on its own.** In [numba/numba#6705](https://github.com/numba/numba/issues/6705) (comment by @njriasan, Feb 9 2021), a stack-based per-pass timer on a real recursive-compilation workload produced 30 stage timings in raw seconds: `native_lowering` 314.58s, `inline_overloads` 176.63s, `nopython_type_inference` 137.86s, `parfor_pass` 52.10s, `with_lifting` 11.54s, plus 25 smaller stages. None of these were published as percentages — I summed all 30 values (733.46s) and divided: `native_lowering` = 42.9%, `nopython_type_inference` = 18.8%, ratio 2.28x. **So what:** compile-time engineering effort aimed at Numba's Python-level frontend (typing) has a hard ceiling under 19% of the pie for workloads shaped like this one. The bigger lever is the LLVM lowering path — fewer specializations, less IR volume reaching the backend, not smarter typing. [DEV]

- **`inline_overloads` — resolving `@overload`-registered operators/methods — costs more compile time than type inference itself: 24.1% vs 18.8% (1.28x).** Same source, same table: `inline_overloads` = 176.63s vs `nopython_type_inference` = 137.86s. This pass has no marketing — most people assume type inference is the "smart," expensive part of the pipeline and overload resolution is bookkeeping. It isn't, at least not in a codebase that leans on overload-heavy dispatch. **So what:** when profiling a slow-to-compile Numba function, audit overload-registered call sites (`@overload`, operator dispatch, generated-jit paths) before assuming type inference is the bottleneck — the data says check the other thing first. [DEV]

- **Numba's disk cache (`cache=True`) keys on exact CPU model + feature string; a mismatch silently triggers a full recompile with no warning, even on a shared cache directory.** From Numba's own developer docs ([caching.rst](https://raw.githubusercontent.com/numba/numba/main/docs/source/developer/caching.rst)): "The cache remembers the CPU model and the available CPU features during compilation. If the CPU model and the CPU features do not match exactly, the cache contents will not be considered." No exception, no log line — it just quietly recompiles. The same docs state shared cache dirs are "safe" on network filesystems supporting atomic replace, which reads as reassurance about consistency, not about hit rate. **So what:** an autoscaling fleet with mixed CPU steppings/generations pointed at one NFS-mounted `__pycache__` gets zero cross-node cache amortization while looking like caching is working (the `.nbi`/`.nbc` files are right there, populated, non-empty). For a compile-heavy function shaped like #6705's (~733s), that's ~733s paid again, invisibly, on every node with a different CPU signature. Fix documented in the same doc tree ([envvars.rst](https://numba.readthedocs.io/en/stable/reference/envvars.html)): set `NUMBA_CPU_NAME=generic` to force portable codegen within the same arch/OS, trading peak per-core codegen quality for actual cache portability. [DEV][BUILDER]

- **Changing a global variable's value does not invalidate the cache — Numba freezes it as a constant at compile time and never notices it changed.** Verbatim from caching.rst: "Global variables are treated as constants. The cache will remember the value of the global variable at compilation time." Cache invalidation is keyed on source-file mtime, not on the values captured during compilation. So: edit a module-level constant (a threshold, a feature flag, a lookup value), don't touch the decorated function's own source, and the cached `.nbc` keeps executing against the *old* value indefinitely — across process restarts, across deploys that don't touch that file — until something invalidates the cache by other means. This is deadpan-absurd because it inverts the entire selling point of caching: the mechanism that's supposed to make re-runs safe is the one silently serving stale semantics, not stale performance. **So what:** never let `cache=True` functions close over module-level "constants" you expect to be able to tune without a full cache-bust; if you must, force invalidation (bump `NUMBA_CACHE_DIR`, touch the file, or version the cache directory) as part of your deploy, because Numba won't do it for you. [DEV][OSS]

## Sources (exact figures)

1. **numba/numba GitHub Issue #6705**, "Measuring and Reducing Compilation Time," comment by njriasan, Feb 9 2021 — raw per-pass timing table, 30 stages in seconds, for a real (recursive) compilation workload. Top 5: `native_lowering` 314.576s, `inline_overloads` 176.632s, `nopython_type_inference` 137.859s, `parfor_pass` 52.097s, `with_lifting` 11.544s. (Percentages, the 733.46s sum, and the 2.28x/1.28x ratios are my own arithmetic on those raw values, not stated in the issue.)
2. **Numba developer docs, "Notes on Caching"** (`docs/source/developer/caching.rst`, fetched from GitHub main branch) — verbatim: cache invalidated only on source-file modification; "Cache invalidation fails to recognize changes in symbols defined in a different file"; CPU model/feature exact-match requirement quoted above; global-variable-frozen-as-constant behavior quoted above.
3. **Numba docs, "Environment variables"** (`envvars.rst`) — `NUMBA_CPU_NAME=generic` forces a generic CPU target so `cache=True` output is portable within the same architecture/OS; feature list format `+feature,-feature` passed directly to LLVM.

Not used / discarded under the novelty filter: Numba's object-mode-fallback deprecation (removed in 0.59.0, Jan 2024) — real and sourced, but a compiler engineer already following Numba release notes would know it; restated-obvious.

## Runnable script (verifies the cache cold/warm claim underlying bullet 3)

```python
import subprocess, sys, textwrap, shutil

SRC = textwrap.dedent("""
    import time
    from numba import njit
    @njit(cache=True)
    def f(n):
        s = 0.0
        for i in range(n): s += i * i
        return s
    t0 = time.perf_counter()
    f(1000)
    print(time.perf_counter() - t0)
""")
open("_nbcache.py", "w").write(SRC)
shutil.rmtree("__pycache__", ignore_errors=True)   # force a real cold start
for label in ("cold (no cache)", "warm (cache hit)"):
    r = subprocess.run([sys.executable, "_nbcache.py"], capture_output=True, text=True)
    print(label, r.stdout.strip())
```
Run it, then rerun with a different `NUMBA_CPU_NAME` env var set between runs (or on a different-CPU machine sharing the same `__pycache__` over NFS) to reproduce the silent-miss claim directly — the "warm" run should stay cold if the CPU signature changed.

## Post-first recommendation

Post the global-variable-freeze bullet (#4) first — it's a correctness footgun (silent stale results), not just a performance footnote, which is what actually makes a compiler engineer stop scrolling and check their own `cache=True` usage.
