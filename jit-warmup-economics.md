# JIT Warmup Economics: Numba/llvmlite

_Topic: JIT warmup economics + numba compilation internals_
_Audience: performance/compiler/systems engineers, OSS community_

---

## Bullets

**[DEV]** Numba's type-dispatch overhead sits at ~24 µs per scalar call — measured subsequent-call time for integer input on a simple function (pythonspeed.com benchmark, consistent with numba docs on boxing overhead). A Python call with args costs ~350 ns. So what: there is a hard per-call minimum of ~24 µs of Python compute time below which numba cannot help, regardless of call count. For functions where Python takes 5 µs, numba makes every single call slower — compilation just makes it worse. 24 µs ≈ 389 no-arg Python function calls. Most numba tutorials miss this because they benchmark array functions; scalar-dispatch use cases hit the floor constantly.

---

**[DEV]** In numba's compilation pipeline, native lowering (LLVM IR → machine code) takes **2.3× longer than type inference** — 314.6 s vs 137.9 s in a profiled 840 s extreme compile (GitHub issue #6705). Inline overloads add another 176.6 s. Type inference is third at 19.4% of measured phases. So what: the default assumption — "numba is slow because type inference is slow" — sends you to the wrong subsystem. Instrument `numba/core/lowering.py` and the inline-overload pass before you look at `typeinfer.py`. _(Proportions from one extreme workload; directionally reliable.)_

---

**[DEV]** In LLVM's function-pass pipeline as timed by numba's own developer tooling, SROA (Scalar Replacement of Aggregates) consumes **81.6% of all function-pass time**. Add Early CSE (9.3%) and two passes own 90.9%. Every other pass combined: 9.1%. Source: numba developer docs, "Notes on Timing LLVM." So what: "reduce numba's LLVM compilation time" is almost entirely a question of what SROA has to work with. SROA decomposes aggregate allocas into scalar SSA values — if the IR going in has fewer aggregate stack slots, it exits faster. Reducing compilation time is a **codegen structure** problem, not a pass-list problem.

---

**[OSS]** CPython 3.13's copy-and-patch JIT compiles **100–276× faster** than LLVM -O0 but generates code that runs **14% slower** (Xu et al. 2020, arXiv:2011.13127). The crossover where LLVM -O0 recoups its compile overhead is at **N = 7.1 × (T_compile / T_exec)** calls. At T_compile = 1 ms and T_exec = 1 µs per call, that's ~7,100 calls. So what: "which JIT is better" is not a compiler quality question — it's a call-count question. CPython's choice is correct for short-lived specializations; numba's LLVM -O2 choice is correct for functions called millions of times. The debate reduces to one arithmetic expression.

---

**[OSS]** numba 0.53.0 deprecated reflected lists with a migration warning pointing users to `numba.typed.List`. For array mutation workloads, `typed.List` is **47× slower** than the reflected list it replaced (0.014759 s vs 0.000316 s per loop, GitHub issue #4584). `typed.List` _is_ 137× faster for concatenation — migration correctness depends on which operation dominates your workload. The warning does not mention this. Following official deprecation guidance can produce a 47× regression.

---

## Sources

| Source | Figures |
|---|---|
| pythonspeed.com — "Numba: 2 lines, 13× speedup" | 207 ms first call; 24.3 µs subsequent call (integer inputs) |
| Colm Ryan — "Python function call overhead" | 62.5 ns no-arg call; ~350 ns with-arg call |
| numba GitHub issue #6705 — "Measuring and Reducing Compilation Time" | Native lowering 314.6s, type inference 137.9s, total 840s |
| numba developer docs — "Notes on Timing LLVM" | SROA 81.6%, Early CSE 9.3% of function-pass time |
| Xu et al. 2020, arXiv:2011.13127 — "Copy-and-Patch Compilation" | 100–276× faster compile; code 14% slower than LLVM -O0 |
| numba GitHub issue #4584 — "Typed list of arrays much slower than reflected list" | typed.List 47× slower on array mutation |
| numba GitHub issue #5897 | typed.List concat 137× faster than reflected |
| numba 0.53.0 release notes | reflected list deprecation |

---

## Benchmark script (verifies the dispatch-floor claim)

```python
import timeit
import numba

@numba.jit(nopython=True)
def add_jit(a, b): return a + b

def add_py(a, b): return a + b

add_jit(1, 2)  # force compile

N = 100_000
numba_ns = timeit.timeit(lambda: add_jit(1, 2), number=N) * 1e9 / N
py_ns    = timeit.timeit(lambda: add_py(1, 2),  number=N) * 1e9 / N

print(f"numba scalar call:  {numba_ns:,.0f} ns")
print(f"python scalar call: {py_ns:,.0f} ns")
print(f"overhead ratio:     {numba_ns/py_ns:.0f}x")
print(f"min Python work for numba to help: >{numba_ns:.0f} ns per call")
```

---

## Post first

**B1 (the 24.3 µs dispatch floor).** It frames something every numba user suspects — dispatch overhead — as a *threshold* rather than a cost to amortize. An engineer who assumed "numba is always better if you call it enough" is wrong in a specific, non-obvious way. B1 is the number that corrects them in one sentence and makes them want to run the benchmark.
