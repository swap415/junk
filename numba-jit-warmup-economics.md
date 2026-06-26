# Numba JIT Warmup Economics

**Topic:** JIT warmup economics — numba internals  
**Audience:** Performance/compiler/systems engineers and the numba OSS community  
**Research method:** 100-agent deep-research harness; 18 sources fetched; 25 claims adversarially verified (3-vote kill threshold); 13 confirmed, 12 killed.

---

## 5-Bullet Report (post red-team, adversarially verified)

**• LLVM codegen is the compilation bottleneck, not type inference — 2.3:1 ratio confirmed in profiling data** — In a profiled numba compilation ([issue #6705](https://github.com/numba/numba/issues/6705)), `native_lowering` consumed 314.6s (37.4% of 840s total) vs. `nopython_type_inference` 137.9s (16.4%), and `inline_overloads` 176.6s (21%). Top-3 passes = 75%. For a simple nested-loop function, the docs show total LLVM time of **37.6ms**, with function pre-optimization passes at 4.8% (1.8ms), dominated by SROA at 81.6% of that sub-total ([llvm_timings.rst](https://numba.readthedocs.io/en/stable/developer/llvm_timings.html)). `[DEV]`
> **So what:** "Type inference is the bottleneck" is the wrong mental model. Profile with `NUMBA_LLVM_PASS_TIMINGS=1` and look at `native_lowering` first. For simple functions, LLVM codegen takes ~38ms; the Python IR pipeline adds on top of that.

**• numba uses speed_level=2, not maximum LLVM optimization** — llvmlite's `PipelineTuningOptions` default is `speed_level=2` on a 0–3 scale, meaning numba deliberately does not apply max LLVM optimization. The two-pass strategy (cheap O1-ish pre-pass for refcount exposure, then expensive O3 post-pass) was introduced in 0.55 specifically because prior to 0.55, numba ran -O3 **twice** — and "running -O3 twice had little benefit, it can end up making negligible difference to performance but at a much increased compilation cost" ([issue #8430](https://github.com/numba/numba/issues/8430)). `[DEV/OSS]`
> **So what:** There is headroom above the current `speed_level=2` default. Exposing per-function optimization level is an open feature request (issue #8430, unresolved as of mid-2026). Anyone who wants to trade compile time for runtime quality — or the reverse — currently has to patch llvmlite internals. The "cheap pass is O0" framing in docs is hedged; PR #6335 confirms it runs at O1.

**• cache=True invalidation is file-scoped, not function-scoped — and cross-file changes are silently ignored** — `_SourceFileBackedLocatorMixin.get_source_stamp()` returns `(st_mtime, st_size)` — a file-level stamp. Editing **any** function in a source file invalidates every `@njit(cache=True)` function in that file ([issue #9316](https://github.com/numba/numba/issues/9316), open since Nov 2023). Cross-file changes are never detected: if a callee defined in another module changes, the caller's cached compilation stays stale indefinitely. PR #8396 ("Extend cache invalidation to include changes in other files") has been open since Aug 2022, unmerged. `[DEV]`
> **So what:** In a multi-file project with large cached functions, a one-line edit to any function in a file triggers a recompile of all cached functions in that file. If your workflow is "edit → run," cache=True can cost more than it saves. Pass mutable config as function arguments rather than module globals, and be aware that callee changes in other files will never trigger cache invalidation.

**• Break-even N = C ÷ (T_python × (1 − 1/S)): T_python dominates, not speedup ratio** — No canonical simple-function first-call benchmark survived adversarial verification (all user-reported figures were killed for lack of rigorous sourcing). The LLVM-only lower bound for a simple function is 37.6ms (doc example); total first-call time is higher. For the calculation: at S=100×, T_python=10ms → saving=9.9ms → N≈(C/9.9ms). At S=100×, T_python=1ms → saving=0.99ms → N≈10× larger. `[DEV/BUILDER]`
> **So what:** Doubling the speedup ratio barely changes N. Doubling T_python halves it. The actionable lever is raw Python time per call. Run the script below to calibrate C for your function, then compute your break-even before assuming `@jit` pays off in short-lived scripts.

**• @jit silently fell back to object mode — often slower than CPython — for years, removed in 0.59.0** — `@jit` historically attempted nopython compilation and silently fell back to object mode on failure. Object mode compilation "often produces code with performance no better than, or even worse than, simply interpreting the original source in the CPython interpreter" ([issue #3907](https://github.com/numba/numba/issues/3907)). This behavior was tracked for deprecation and removed by PR #9352, merged Dec 13 2023, shipping in numba 0.59.0 (Jan 2024). The `@njit` alias always enforced nopython=True and was the correct form throughout the deprecation period. `[DEV]` *(humor-adjacent: a JIT compiler that defaults to a mode slower than the interpreter)*
> **So what:** Code using bare `@jit` on functions that failed nopython compilation was silently running at CPython speed (or worse) with no warning, possibly for years. If you have old `@jit`-decorated code you haven't profiled recently, verify it compiles in nopython mode. Upgrade to ≥0.59.0 to get a hard error instead of a silent performance cliff.

---

## Runnable Script (15 lines)

Measures first-call compilation cost and per-call overhead. Compute N yourself from T_python.

```python
import time, numba, numpy as np

@numba.njit
def dot_sum(a, b):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s

a, b = np.random.rand(1000), np.random.rand(1000)
t0 = time.perf_counter(); dot_sum(a, b); t1 = time.perf_counter()
dot_sum(a, b); t2 = time.perf_counter()
C = t1 - t0; per_call = t2 - t1
print(f"First call (JIT compile + run): {C*1e3:.1f} ms")
print(f"Second call (dispatch + run):   {per_call*1e6:.1f} µs")
# N = C / (T_python - per_call)   — measure T_python of the un-jitted version separately
```

---

## Sources (verified, with exact figures)

| Claim | Source | Figures | Confidence |
|---|---|---|---|
| Pipeline breakdown (native_lowering 37%, type inference 16%) | [numba/numba #6705](https://github.com/numba/numba/issues/6705) | 314.6s / 137.9s of 840s total | medium (2-1) |
| Simple function LLVM compilation: 37.6ms | [llvm_timings.rst](https://numba.readthedocs.io/en/stable/developer/llvm_timings.html) | Total: 0.0376s; SROA: 0.0015s (81.6% of func pre-passes) | high (3-0) |
| speed_level=2 default (not max O3) | [llvmlite optimization-passes.rst](https://github.com/numba/llvmlite/blob/main/docs/source/user-guide/binding/optimization-passes.rst) | Integer 0–3 scale, default=2 | high (2-1) |
| Dispatcher <1µs target; Python fallback multi-µs | [numba dispatching.html](https://numba.readthedocs.io/en/stable/developer/dispatching.html) | "under a microsecond" / "multiple-microsecond overhead" | high (3-0) |
| Pre-0.55 ran O3 twice | [numba/numba #8430](https://github.com/numba/numba/issues/8430) | Qualitative; "negligible difference to performance but much increased compilation cost" | medium (2-1) |
| Cache invalidation file-scoped (st_mtime, st_size stamp) | [numba/numba #9316](https://github.com/numba/numba/issues/9316) | Mechanically confirmed via source code | high (3-0) |
| Cross-file cache invalidation broken; PR #8396 open since Aug 2022 | [numba/numba #8926](https://github.com/numba/numba/issues/8926) | Open issue, unmerged PR | high (3-0) |
| @jit object mode fallback removed in 0.59.0 | [numba/numba #3907](https://github.com/numba/numba/issues/3907), PR #9352 | Merged Dec 13 2023 | high (3-0) |

**Killed claims (adversarial verification):**
- "First call takes ~1 second" — killed 0-3; user report from #3629 lacked rigorous sourcing
- "JIT→JIT calls have zero dispatch overhead" — killed 0-3; oversimplification, not confirmed in source

**Open questions (unresolved by research):**
- Does the New Pass Manager (llvmlite ≥0.45 / LLVM 20, Legacy PM removed) change the LLVM cost profile vs the two-pass strategy described in #8430?
- What is per-call dispatch overhead in nanoseconds on current hardware? Docs give the design target (<1µs) but no benchmarked absolute figure survived verification.

---

## Post-First Recommendation

**Post bullet 5 first** (`@jit` silent object-mode fallback, removed 0.59.0). It's deadpan-absurd and true: a JIT compiler that defaulted to a mode the docs describe as potentially *slower than the interpreter*, silently, for years. Engineers who missed the 0.59 release notes will stop scrolling. Follow with bullet 1 (LLVM vs type inference breakdown) as the technical anchor.
