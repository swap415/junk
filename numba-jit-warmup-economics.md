# Numba JIT Warmup Economics

**Topic:** JIT warmup economics — numba internals  
**Audience:** Performance/compiler/systems engineers and the numba OSS community

---

## 4-Bullet Report (post red-team)

**• LLVM codegen dominates compilation, not type inference** — In a profiled 840-second numba compilation (GitHub issue #6705), `native_lowering` consumed 315s (37.4%) vs. `nopython_type_inference`'s 138s (16.4%) — LLVM machine-code generation outweighs type inference 2.3:1. `inline_overloads` added another 177s (21%). Top three stages = 75% of total. [DEV]
> **So what:** If you're hunting slow first-call latency, profile with `NUMBA_LLVM_PASS_TIMINGS=1` and look at llvmlite/LLVM codegen first, not the Python-side type system. The mental model of "type inference is the bottleneck" is wrong for all but the most type-complex functions.

**• The dispatcher's two-speed problem: <1 µs target vs. multi-µs reality** — Numba's C dispatcher uses integer typecodes + direct table lookup targeting sub-microsecond overhead per call from Python. But the Python-side type inference fallback — invoked any time a new signature is seen or the fast path misses — costs "multiple microseconds" by explicit design-doc acknowledgement (numba dispatching docs). JIT→JIT calls cost zero: polymorphism is resolved at compile time. [DEV]
> **So what:** Calling a `@jit` function from Python in a tight loop with varying array dtypes pays multi-µs per call for the dispatch itself, not just the computation. Use `@njit` (nopython=True) and keep hot paths JIT→JIT to eliminate dispatch overhead entirely. A function computing 1 µs of work has ≥100% dispatcher overhead on each new-signature call.

**• Break-even call count: T_python matters more than speedup ratio** — First-call compilation ≈ 1 second for typical functions (user-reported, Issue #3629; range ≈ 0.1–2s depending on IR size). Break-even N = C ÷ (T\_python × (1 − 1/S)). For S=100×, T\_python=10 ms: N ≈ 101 calls. For S=100×, T\_python=1 ms: N ≈ 1,010 calls. For S=10×, T\_python=1 ms: N ≈ 1,111 calls. [DEV/BUILDER]
> **So what:** Doubling your speedup ratio barely moves the break-even; doubling T_python halves it. The lever is the raw Python runtime per call, not how fast numba makes it. Short-lived scripts calling a @jit function <1000 times on fast (sub-1ms) Python code often don't break even. Script to measure this is below.

**• Pre-0.55 numba ran O3 twice per function — on purpose** — Before numba 0.55 (Jan 2022), the "cheap" pre-optimization pass was running at O3, not O0. Numba ran the full LLVM O3 pass twice per function: once to expose reference-count operations for pruning, then again post-pruning. Issue #8430 quotes the post-mortem: "running -O3 twice had little benefit, it can end up making negligible difference to performance but at a much increased compilation cost." A new LLVM-IR-level refcount pruner was written to allow the first pass to run at O0+{loop-rotation, LICM, CFG-simplification} instead. [OSS/DEV]
> **So what:** Any compilation benchmark against numba <0.55 carries a hidden double-O3 tax. The current two-pass strategy (cheap O0-ish + expensive O3) is the result of a deliberate engineering trade. The user-exposed `@njit` API for this still doesn't exist (Issue #8430 is open as of mid-2025), so there is no way to opt into O1 without patching llvmlite/numba internals.

**• cache=True silently freezes globals, and cross-file changes don't invalidate it** — `cache=True` compiles and saves the function body to a .nbc ELF object. Global variables read by the function are inlined as constants at compile time. On cache load, the function does not rebind — it silently uses the stale value from the original compilation, indefinitely. Worse: cache invalidation tracks only the source file of the decorated function; globals imported from another module (e.g., a config file or lookup table) trigger no invalidation even when changed. PR #8359 added documentation warnings; no runtime warning is emitted. [DEV]
> **So what:** Any function using `cache=True` that reads a global is actually a single-version snapshot. The fix is to pass globals as arguments. The absurd variant: a caching decorator whose whole job is to speed things up will silently run the wrong version of your logic forever if you changed a hyperparameter in another file.

---

## Runnable Script (≤15 lines)

Measures first-call compilation cost, per-call overhead, and computes your actual break-even N:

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
print(f"First call (JIT compile): {C*1e3:.1f} ms")
print(f"Subsequent call:          {per_call*1e6:.1f} µs")
# break-even vs pure Python: measure T_python separately, then:
# N = C / (T_python - per_call)
```

---

## Sources (exact figures cited)

| Claim | Source | Figure |
|---|---|---|
| Pipeline stage breakdown (native_lowering 37%, type inference 16%) | [GitHub numba/numba #6705](https://github.com/numba/numba/issues/6705) | 315s / 138s of 840s total |
| First call ≈ 1s, subsequent <10ms | [GitHub numba/numba #3629](https://github.com/numba/numba/issues/3629) | "about 1 second" / "<0.01 seconds" |
| Dispatcher target <1 µs; Python fallback >1 µs | [numba dispatching docs](https://numba.readthedocs.io/en/stable/developer/dispatching.html) | "overhead should stay under a microsecond" / "multiple-microsecond overhead" |
| Pre-0.55 ran O3 twice | [GitHub numba/numba #8430](https://github.com/numba/numba/issues/8430) | "running -O3 twice had little benefit, it can end up making negligible difference to performance but at a much increased compilation cost" |
| cache=True global variable freeze + cross-file invalidation failure | [GitHub numba/numba PR #8359](https://github.com/numba/numba/pull/8359) + [numba caching docs](https://numba.readthedocs.io/en/stable/developer/caching.html) | Documented behavior, no quantitative figure |
| Two-pass optimization: cheap (O0+) then expensive (O3+vectorization) | [numba/numba #8430](https://github.com/numba/numba/issues/8430) | Qualitative description, no timing delta |

**Flagged inferences:**
- Break-even formula is derived arithmetic — the inputs (C≈1s, per-call savings) come from user reports, not controlled benchmarks. Run the script above to calibrate for your specific function.
- "Multiple microseconds" for the Python type-inference fallback is from docs description, not a published measurement.

---

## Post-First Recommendation

**Post bullet 3 first** (break-even formula). It's the only one with arithmetic a reader can check against their own function right now, it's not in any doc, and it inverts a common assumption (speedup ratio matters less than T_python). Bullets 1 and 4 are better as follow-ups once the audience is engaged.
