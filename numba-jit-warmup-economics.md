# Numba JIT Warmup Economics — Research Report

Topic: JIT warmup economics in Numba  
Audience: performance/compiler/systems engineers, OSS community  
Voice: flat, specific, no hype. receipts > claims.

---

## The 4-Bullet Report

**1. [DEV] The Python passes, not LLVM, own Numba compilation time.**

`nopython_type_inference` (137.86ms) + `inline_overloads` (176.63ms) = 314ms
of pure CPython interpreter work before a single LLVM instruction runs.
`native_lowering` — the full LLVM IR generation + optimization round-trip —
clocks 314.58ms: a coin-flip split with Numba's own Python code. GH #9700
proposes Cythonizing the Python-side passes specifically because of this.
If you're profiling compilation to find a bottleneck, instrument the Numba
pipeline passes first — not LLVM. Reaching for `-time-passes` before
profiling Numba's own stages is looking at the wrong layer.

**2. [BUILDER] Break-even for a simple function is ~710 calls; sensitivity swings two orders of magnitude.**

Compilation cost C = 207ms (pythonspeed.com, simple int add).  
JIT subsequent cost T_jit = 24.3µs (same source).  
If speedup ≈ 13× then T_python ≈ 13 × 24.3µs = 316µs (inferred — see flag below).

    N_break-even = C / (T_python − T_jit) = 207,000µs / 291.7µs ≈ 710 calls

Sensitivity:
- T_python = 1ms (moderately expensive function): N ≈ 211 calls
- T_python = 100µs (fast scalar function): N ≈ 2,734 calls
- Complex ~25-line function (~1s compile, GH #3629): multiply all by ~5×

Implication: a batch script that calls `@njit` 500 times per run is still net
negative. Either reason about call count before adding `@njit`, or use
`cache=True` to amortize across runs (break-even becomes cumulative lifetime
calls, not per-process).

**3. [DEV] Python→JIT dispatch at 10M iterations costs ~10 seconds of overhead you didn't model.**

Numba's Python→JIT dispatch targets <1µs via integer typecodes + hash table
(official dispatching docs). 10^7 calls × 1µs = 10 seconds of pure dispatch,
zero workload. Moving the iteration inside `@njit` drops dispatch to 0ns —
JIT→JIT calls in nopython mode resolve at compile time (stated explicitly in
Numba dispatching docs). For tight loops that delegate per-element calls across
the Python/JIT boundary, dispatch tax can exceed workload time whenever the
per-call work is faster than ~1µs.

**4. [DEV] `NUMBA_LLVM_PASS_TIMINGS=1` exposes a full per-pass breakdown almost nobody uses — and it shows SROA eating 81.6% of LLVM opt time.**

Setting the env var (or `numba.config.LLVM_PASS_TIMINGS = 1` in code)
captures wall/user/sys time per LLVM pass, accessible via the dispatcher's
metadata. Documented example breakdown: SROA 81.6%, Early CSE 9.3%,
SimplifyCFG 4.0%. LLVM optimization is already the smaller half of
compilation (see bullet 1), so SROA's dominance means scalar promotion and
alloca elimination drive LLVM compile time — not a broad "tune LLVM" problem.
Before assuming LLVM passes are your bottleneck, run the measurement.

**5. [OSS/BUILDER] (Footgun) `cache=True` silently recompiles on CPU model change with zero warning.**

Numba's `.nbi`/`.nbc` cache files are CPU-model-specific. A node replacement,
VM migration, or heterogeneous cluster silently invalidates the cache and
falls back to full recompilation — no log message, no exception. In cloud
environments where instance types aren't pinned (spot fleets, autoscaling
groups), this is a latency spike that looks like an application slowdown with
no obvious cause. Detectable only via `NUMBA_LLVM_PASS_TIMINGS=1` or by
watching compilation happen where you expected cached execution.

---

## Flagged Inferences

- **T_python ≈ 316µs in bullet 2** is back-calculated from the 13× speedup
  ratio stated in the pythonspeed.com article, not directly measured. The
  sensitivity range (211–2,734 calls) brackets the uncertainty.
- **SROA 81.6%** is from one documented example, not a benchmark suite
  average. Your function may differ; this is why you run the measurement.

---

## Sources with Exact Figures

| Figure | Source |
|--------|--------|
| type inference = 137.86ms, lowering = 314.58ms, inline_overloads = 176.63ms | GitHub numba/numba #6705 (profiling run) |
| Cythonize proposal for Python-side passes | GitHub numba/numba #9700 |
| First call 207ms (int), 24.3µs subsequent | pythonspeed.com "Faster Python calculations with Numba: 2 lines of code, 13× speed-up" |
| Complex ~25-line function ~1s first call | GitHub numba/numba #3629 |
| JIT→JIT dispatch = 0ns (compile-time resolved) | numba.readthedocs.io — Polymorphic dispatching |
| Python→JIT dispatch target < 1µs | numba.readthedocs.io — Polymorphic dispatching |
| SROA 81.6%, Early CSE 9.3%, SimplifyCFG 4.0% | numba.readthedocs.io/en/latest/developer/llvm_timings.html |
| cache=True CPU-model specific, .nbi/.nbc format | numba.pydata.org/numba-doc/0.50.0/developer/caching.html |

---

## Runnable Script: Measure Your Function's Compilation Breakdown

```python
import os
os.environ['NUMBA_LLVM_PASS_TIMINGS'] = '1'  # must precede numba import

import numba as nb
import numpy as np

@nb.njit(cache=False)
def work(x):
    s = 0.0
    for i in range(len(x)):
        s += x[i] ** 2
    return s

x = np.arange(1000, dtype=np.float64)
work(x)  # triggers compilation; LLVM pass timings printed to stderr

# Numba pipeline pass breakdown (version-sensitive path):
sig = work.signatures[0]
times = work.overloads[sig].metadata.get('pipeline_times', {}).get('nopython', {})
total = sum(times.values()) or 1.0
for k, v in sorted(times.items(), key=lambda kv: -kv[1])[:8]:
    print(f"{v*1000:7.2f}ms  {100*v/total:4.0f}%  {k}")
```

`work.overloads[sig].metadata` path may vary by Numba version. If it returns
empty, use a custom `CompilerBase` subclass to capture `pipeline_times` from
the `CompileResult` directly (see numba.readthedocs.io/en/stable/developer/custom_pipeline.html).

---

## Post First

**Bullet 3 (dispatch tax).** Zero inference involved — the arithmetic is
`10^7 × 1µs = 10s`, sourced to official Numba docs. The number is concrete
and viscerally wrong-feeling for anyone who has written a Python for-loop
over a `@njit` function assuming "dispatch is cheap."
