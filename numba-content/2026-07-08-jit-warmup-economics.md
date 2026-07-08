# Numba JIT warmup economics — research brief

Topic: JIT warmup economics (autonomous pick). Audience: perf/compiler engineers.

## Report (post-red-team)

- **Numba's own lowering/inlining machinery, not LLVM's optimizer, dominates
  compile time on large functions.** In a real 840s compile traced by a
  numba maintainer, `native_lowering` (Numba's IR→LLVM-IR translation) took
  314.6s (37.5%) and `inline_overloads` (Numba inlining Python-level
  overloads during typing) took 176.6s (21.0%) — together 58.5% of total
  compile time, versus 137.9s (16.4%) for type inference and 52.1s (6.2%)
  for the parfor pass (numba/numba#6705). *So what:* "compilation is slow
  because LLVM -O3 is slow" is the wrong place to start profiling — LLVM's
  own pass pipeline isn't even a named line item here. If you're chasing a
  compile-time blowup, look at Numba's own lowering path and how much
  cross-function inlining your call graph triggers before touching opt
  level. **[DEV]**

- **Numba's two independently-set overhead constants imply an unstated
  ~10% tolerance ratio.** The dispatcher design goal is to keep call
  overhead from pure Python into a jitted function under 1 microsecond
  (numba dev docs, `developer/dispatching.html`: "the overhead of
  dispatching should stay under a microsecond"). Separately, the FAQ's
  rule of thumb is: "if a function takes less than 10 µs to execute:
  leave it [un-jitted]" (numba `user/faq.html`). Divide one constant by
  the other — 1µs / 10µs = 10% — and you get a ratio that appears nowhere
  as a stated number in the docs: Numba's own guidance implicitly assumes
  dispatch overhead has to stay under roughly a tenth of a function's
  runtime before compiling it is worth considering at all. *So what:* when
  deciding whether to `@njit` a small hot function, "is my per-call
  overhead under ~10% of the function's own runtime" is a sharper
  heuristic than "is the function slow," and it's derivable straight from
  Numba's own published constants, not from vibes. **[DEV]**

- **Break-even, from Numba's own numbers, is ~100 warm calls — before the
  underlying computation has saved you anything.** A maintainer-reported
  measurement: first (compiling) call ≈ 1s, subsequent cached calls in the
  same process < 0.01s (numba/numba#3629). 1s / 0.01s = 100. That's not a
  speedup estimate, it's the number of warm calls required just to recoup
  the wall-clock time the compiler itself burned — a lower bound that
  holds even before you've banked a single second of algorithmic speedup.
  *So what:* for notebooks re-running the same cell, short CLI invocations,
  or per-request cold starts, check actual call count against this ~100x
  floor before reaching for `@jit` — the break-even math is worse than
  "does numba make my function faster," it's "do I call it enough times
  in this process to pay off the compiler." **[DEV] [BUILDER]**

- **`fastmath=True` can make `np.isnan()` always return `False`, and that's
  by design, not a bug in the usual sense.** Confirmed in numba/numba#9383:
  under `fastmath=True` nopython JIT, `np.isnan(x)` returns `False` even
  when `x` is NaN. This traces to LLVM's `nnan` fast-math flag, which
  `fastmath=True` sets — `nnan` tells the optimizer it may assume no
  operand or result is ever NaN, so a NaN check is fair game to constant-fold
  away. *So what (and the deadpan absurd part):* the exact guard clause you
  would write to defend your numeric code against fastmath-induced garbage
  — `if np.isnan(x): ...` — is the first thing fastmath is licensed to
  delete. Turning on fastmath doesn't just make wrong-on-NaN math faster;
  it can remove your ability to detect that it went wrong. **[DEV] [OSS]**

## Minimal runnable script (measures break-even for any function, in-process)

```python
import time
from numba import njit

def compile_time(fn, *args):
    t0 = time.perf_counter()
    fn(*args)  # first call triggers compilation
    return time.perf_counter() - t0

def warm_call_time(fn, *args, n=1000):
    t0 = time.perf_counter()
    for _ in range(n):
        fn(*args)
    return (time.perf_counter() - t0) / n

f = njit(lambda x: x * x + 1)
c = compile_time(f, 3.0)
w = warm_call_time(f, 3.0)
print(f"compile={c:.4f}s warm={w:.8f}s break_even_calls={c / w:.0f}")
```

## Sources (exact figures)

- numba/numba GitHub issue #6705, "Measuring and Reducing Compilation
  Time" — per-pass breakdown of an 840s compile: native_lowering 314.6s,
  inline_overloads 176.6s, nopython_type_inference 137.9s, parfor_pass
  52.1s, with_lifting 11.5s, translate_bytecode 10.8s.
- numba/numba GitHub issue #3629, "Time for first njit compilation" —
  first call ≈ 1s, subsequent cached calls < 0.01s, same process.
- Numba developer docs, `developer/dispatching.html` ("Polymorphic
  dispatching") — dispatch-overhead design goal: "should stay under a
  microsecond"; pure-Python type-inference fallback path: "multiple-
  microsecond overhead."
- Numba user docs, `user/faq.html` — "As a rule of thumb, if a function
  takes less than 10 µs to execute: leave it."
- numba/numba GitHub issue #9383, "np.isnan false in nopython jit with
  fastmath" — confirms the isnan/fastmath interaction; mechanism is
  LLVM's `nnan` fast-math flag semantics (assume-no-NaN → license to
  constant-fold NaN checks).

## Post to first

Bullet 3 (break-even ≈100 warm calls). It's the one with a load-bearing
number a reader can immediately check against their own workload — cold
start count, notebook re-runs, per-request invocations — and decide
in seconds whether `@jit` is even in play, versus the other bullets which
inform intuition but don't change a decision on their own.

## Discarded during novelty filter

- "Numba compiles slowly the first time you call a function" — every
  numba user already knows this; only kept once turned into the 100-call
  break-even number.
- "Numba caching avoids recompilation across runs" — true but restates
  the documented purpose of `cache=True` verbatim; no non-obvious
  consequence was found worth computing (would need real cross-process
  disk-cache load-time figures, which were not found in primary sources
  during this pass — flagging as a gap rather than inventing a number).
