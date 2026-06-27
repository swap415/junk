# Numba JIT Warmup Economics — Research Report
<!-- topic: JIT warmup economics / numba internals -->
<!-- audience: performance engineers, compiler engineers, OSS community -->

---

## Final Bullets (post red-team)

**[DEV]** `numba.typed.List` construction from 1M Python elements takes **1.37s**; running the JIT
computation on that list takes **2.8ms** — a **489× setup-to-work ratio**. The break-even is ≥490
compute invocations per construction. Most one-shot or low-iteration pipelines never reach it.
Prefer NumPy arrays when the algorithm allows; typed.List is a net loss for single-pass use.
— Source: numba#7727

---

**[DEV/OSS]** Before Numba 0.55, every `@jit` compilation ran LLVM O3 **twice**. The second pass
was eliminated because it added "much increased compilation cost" for "negligible difference to
performance." The replacement is a cheap (loop-rotate + LICM + CFG-simplify + refcount-prune) pass
followed by a single expensive (full O3) pass. If you benchmarked Numba compile times pre-0.55 and
concluded JIT is too slow, you were measuring a self-inflicted redundant pipeline.
— Source: numba#8430; `numba/core/codegen.py` `_module_pass_manager(cost="cheap"|"expensive")`

---

**[DEV]** In Numba ≤0.58, the `InlineInlineable` frontend pass alone took **~1 second** — as long
as the entire current compilation. Root cause: `Var.__deepcopy__` deep-copied `Loc` objects on
every IR traversal during inlining. PR #9245 (shipped 0.59.0, Jan 2024) fixed the deepcopy path
and dropped the pass to <300ms. The dominant Numba compile-time bottleneck was a Python object copy
bug, not LLVM. In a real-world compilation breakdown (numba#6705, 840s total):
`native_lowering` 315s, `inline_overloads` 177s, `nopython_type_inference` 138s — LLVM itself is
the tail, not the head.
— Source: numba#9245, 0.59.0 release notes, numba#6705

---

**[DEV]** Numba's FAQ says "don't JIT functions that take <10µs." Here is the arithmetic that
produces that rule. Let T = Python execution time, S = JIT speedup factor, d = dispatch overhead
per call (~1µs for warm cache, documented target), C = compile time (~1s for a simple function):

```
break-even calls N = C / (T × (1 − 1/S) − d)
```

For T=10µs, S=4×: N ≈ **154,000 calls** before JIT pays off.
For T=1µs, S=4× (e.g., a scalar hypot): denominator = 1×0.75 − 1 = **−0.25µs** — break-even
does not exist at any call count. The 10µs rule is the FAQ's approximation of "denominator turns
positive." The formula gives you your actual threshold given your speedup and call count.
⚠ *Inferred: 4× speedup from GTC2018 scalar benchmarks; 1s compile from numba#3629; <1µs dispatch
from official dispatch docs. Combination is my derivation, not a published figure.*
— Sources: Numba FAQ, numba#3629, GTC2018 Numba Basics notebook, dispatch dev docs

---

**[DEV]** (factual absurdity, no punchline added) Numba defaults to `NUMBA_OPT=3` — LLVM's most
aggressive optimization level. SLP (superword-level parallelism) vectorization is **disabled by
default**. The documented reason: *"occasional LLVM miscompilations."* Opt in with
`NUMBA_SLP_VECTORIZE=1`.
— Source: Numba environment variables documentation

---

## Runnable Break-Even Script

```python
import time, numba, numpy as np

@numba.njit
def work(x):
    s = 0.0
    for i in range(len(x)): s += x[i]
    return s

x = np.ones(1000, dtype=np.float64)

t0 = time.perf_counter()
work(x)  # cold compile + first call
compile_ns = (time.perf_counter() - t0) * 1e9

N = 100_000
t0 = time.perf_counter()
for _ in range(N): work(x)
warm_ns = (time.perf_counter() - t0) * 1e9 / N

def work_py(x): return sum(x)
t0 = time.perf_counter()
for _ in range(N): work_py(x)
py_ns = (time.perf_counter() - t0) * 1e9 / N

saving_ns = py_ns - warm_ns
breakeven = compile_ns / saving_ns if saving_ns > 0 else float("inf")
print(f"compile: {compile_ns/1e6:.0f}ms | warm: {warm_ns:.0f}ns | py: {py_ns:.0f}ns | break-even: {breakeven:,.0f} calls")
```

---

## Post-First Pick

**Lead with the break-even formula bullet [DEV].** The FAQ rule is cited constantly; the underlying
arithmetic that shows "for sub-µs functions the break-even is undefined at any call count" is not.
A perf engineer who has hit this wall will recognize it immediately. One with the formula in hand
can compute their own threshold — that's the difference between a memorable insight and a reminder.

---

## Sources (with exact figures)

| Claim | Figure | Source |
|---|---|---|
| typed.List construction, 1M elements | 1.37s ± 49ms | numba#7727 |
| JIT computation on 1M typed.List | 2.8ms ± 61.9µs | numba#7727 |
| Simple function cold compile | ~1s | numba#3629 |
| InlineInlineable before fix | ~1s | numba PR#9245 |
| InlineInlineable after fix (0.59.0) | <300ms | numba PR#9245, 0.59.0 release notes |
| Compilation breakdown: native_lowering | 314.58s of 840s | numba#6705 |
| Compilation breakdown: inline_overloads | 176.63s of 840s | numba#6705 |
| Compilation breakdown: type_inference | 137.86s of 840s | numba#6705 |
| Double-O3 → cheap+expensive change | "negligible difference … much increased cost" | numba#8430 |
| Dispatch overhead target (warm cache) | <1µs | Numba dispatch dev docs |
| Scalar speedup (hypot, 4x) | 657ns Python → 154ns Numba | GTC2018 Numba Basics notebook |
| SLP disabled by default | "occasional LLVM miscompilations" | Numba env vars docs |
| Numba default opt level | `OPT = 3` | `numba/core/config.py` |
| llvmlite default opt level | `opt=2` | `llvmlite/binding/targets.py` |

---

## Red-Team Notes

- **17% vectorization wall-time figure** (from agent 1): sourced from "web search results on LLVM
  compilation time analysis" without a primary citation. Dropped from final bullets.
- **Break-even formula**: derived, not published. Flagged inline with ⚠.
- **typed.List 489×**: direct arithmetic from two figures in the same GitHub issue. Solid.
- **SLP miscompilations**: documented in official env vars page. Solid.
- **Double-O3**: quoted directly from numba#8430 discussion. Solid.
- **InlineInlineable timing**: PR#9245 states "time spend in InlineInlineable went from 1 second
  to <300ms." Solid.
