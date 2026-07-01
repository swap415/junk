# Numba JIT warmup economics — draft report (2026-07-01)

Topic: JIT warmup economics (numba `@njit` / on-disk caching)

## Bullets (post-red-team)

- **[DEV]** Numba's own canonical example shows the compile step costs as much wall-clock as ~49,000 warm calls — not "one call." In numba's 5-minute guide, `go_fast()`'s first call (compile + run) takes 0.330300s; a warm call takes 6.67572e-6s. Compile cost ≈ 0.3302933s (0.330300 − 0.00000668). Break-even calls N = C/S = 0.3302933 / 0.00000668 ≈ **49,476 calls** just to make compilation "free" in the sense of being one extra call's worth of time — and to get compile overhead under 1% of total wall-clock you need ~99× that, or **~4.9 million in-process calls**. So what: "it warms up after the first call" quietly means "it pays for itself after the first call" in most people's heads — it doesn't. If a jitted function is only called a few hundred or thousand times per process lifetime (e.g., inside a request handler that gets recycled, or a batch job with modest N), compilation is still a measurable fraction of total time, not noise.
  Source: numba 5-minute guide, `docs/source/user/5minguide.rst` (numba/numba GitHub, `go_fast()` example) — https://numba.pydata.org/numba-doc/dev/user/5minguide.html

- **[DEV] [OSS]** Compiling can cost more wall-clock than never compiling at all, even for a single run. GitHub issue numba/numba#5696 ("Too slow jit compilation of a function") reports ~100 seconds of JIT compilation time for a 96-branch conditional function (parallel `@njit`, `nogil=True`), versus under 60 seconds to just run the equivalent code without JIT. So what: for single-invocation workloads — a notebook cell run once, a one-shot ETL/analysis script, a CLI tool invoked per-process — "nopython mode is 10-100x faster at steady state" is irrelevant, because there is no steady state; you pay the ~100s compile tax and never call the function again to recoup it. The amortization argument only applies within a single warm process making repeat calls, not across separate script invocations without caching.
  Source: https://github.com/numba/numba/issues/5696

- **[DEV] [BUILDER]** `cache=True` silently stops being a cache — with no error, log, or warning — the moment the CPU model or CPU feature set at load time doesn't exactly match the CPU that compiled it. Numba's developer docs state the cache "remembers the CPU model and the available CPU features during compilation. If the CPU model and the CPU features do not match exactly, the cache contents will not be considered" — it just silently falls through to a full recompile. This is stricter than ISA-level compatibility (e.g. "has AVX2"): it's tied to the specific reported CPU model string. So what: in a heterogeneous fleet — mixed EC2 instance generations in an autoscaling group, CI runners on different hardware, a Docker image baked on one node type and deployed to another — nodes that land on a "wrong" CPU model eat the full compile cost (which bullet 2 shows can be 40-100+ seconds) on every cold start, and the only visible symptom is a latency spike, not a cache-miss log line. Pin instance/CPU types for cache-dependent deployments, or build per-architecture caches explicitly; don't assume a warmed cache directory is fleet-portable.
  Source: numba developer docs, "Notes on Caching" — `docs/source/developer/caching.rst` (numba/numba GitHub) — https://numba.readthedocs.io/en/stable/developer/caching.html

- **[OSS] [BUILDER]** Numba's on-disk JIT cache is pickle-serialized, both the `.nbi` index files and the `.nbc` compiled-object files. Per the same developer docs: the index "lists all the overloaded signatures compiled for the function" and is pickle-serialized; the object files (containing the ELF object of the compiled code) are "also pickle-serialized." So what: loading a numba cache directory means calling `pickle.load()` on its contents. If you bake or ship a pre-warmed `__pycache__`/`~/.cache/numba` cache as a build artifact — across teams, in a shared multi-tenant filesystem, or as a downloadable "warm cache" for faster cold starts — you've created a code-execution supply-chain vector identical in kind to shipping an untrusted pickle file. Treat numba cache directories with the same trust boundary you'd apply to any pickle: don't load one you didn't produce yourself, and don't leave cache directories world-writable on shared machines.
  Source: numba developer docs, "Notes on Caching" — https://numba.readthedocs.io/en/stable/developer/caching.html

## Runnable verification script (generic break-even measurement, <15 lines)

```python
import time
from numba import njit

@njit(cache=False)
def f(x):
    return x + 1.0

t0 = time.perf_counter(); f(1.0); t1 = time.perf_counter()   # compile + first call
f(1.0); t2 = time.perf_counter()                              # warm call

compile_cost = (t1 - t0) - (t2 - t1)
per_call = t2 - t1
break_even_calls = compile_cost / per_call
print(f"compile cost ~{compile_cost:.4f}s, per-call ~{per_call*1e6:.2f}us, "
      f"break-even calls ~{break_even_calls:.0f}, "
      f"calls for <1% overhead ~{break_even_calls*99:.0f}")
```

## Notes / caveats (from red-team pass)

- Two additional numbers turned up in search (a "~3-4s compile" report tied to the STUMPY package, and a "~7.5 minutes to compile" report for a 500-variable macro-generated function on the numba discourse forum) were **not** independently verified — the discourse pages returned HTTP 403 on direct fetch, so those figures only came through a search engine's synthesized summary, not a page I read myself. They were dropped from the bullets rather than cited as fact. If useful for a future draft, worth fetching directly (e.g. via an authenticated browser) before using.
- All four bullets above are sourced from pages fetched directly: numba's own `5minguide.rst`, the `caching.rst` developer docs, and GitHub issue #5696.

## Post-first recommendation

Post bullet 1 first: it's the most self-contained and verifiable claim (single primary source, arithmetic shown, no secondhand reports), and the ~4.9M-calls-for-<1%-overhead figure is the kind of number a compiler engineer would want to screenshot and redo themselves.
