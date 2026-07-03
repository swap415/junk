# JIT warmup economics (numba) — 2026-07-03

## Report

- **Numba's C-level polymorphic dispatcher exists only because Python-level
  type dispatch missed its own latency budget.** Numba's developer docs on
  "Polymorphic dispatching" state pure-Python type inference carries
  "multiple-microsecond overhead" and is "too slow for run-time value-based
  dispatching," so the dispatcher was rewritten in C around integer typecodes
  and hash tables specifically to keep per-call dispatch under 1 microsecond.
  **So what:** if a jitted function called from a Python hot loop shows
  per-call overhead above ~1µs, the dispatcher isn't the bottleneck —
  profile the boxing/unboxing at the Python↔native argument boundary instead.
  [DEV]

- **JIT compilation of a function you'll run once can cost more than just not
  compiling it.** In numba/numba#5696, a user's dynamically generated
  dataframe-filter function took ~100 seconds to JIT-compile, while running
  the same operation with plain interpreted Python finished the whole job in
  under 60 seconds. **So what:** for one-shot code (notebooks, CLI scripts,
  ETL jobs run once per invocation), skip `@njit` outright — the break-even
  call count math (below) never resolves in numba's favor at N=1, no matter
  how fast the compiled code itself would run. [DEV]

- **`cache=True` stores literal object code, and its portability contract is
  explicitly bounded by CPU characteristics, not just OS/numba version.**
  Numba's "Notes on Caching" describe the on-disk cache as a `.nbi` index
  file plus one `.nbc` ELF object-code file per compiled overload, stored in
  `__pycache__` (falling back to `$HOME/.cache/numba`), and state it can be
  "copied over to different machines that share the same CPU characteristics."
  **So what:** baking a numba cache into a build image and shipping it to a
  fleet with mixed CPU generations (e.g. AVX2 vs AVX-512 nodes) is not a
  portability guarantee numba makes — validate the cache on your actual
  deploy targets rather than assuming same-cloud-region implies same CPU
  characteristics. [DEV] [OSS]

- **Warmup/import cost is not a stable constant — it has moved >10x across
  numba's own tracked measurements, so old blog numbers are folklore.**
  numba/numba#376 ("Reduce numba import time") targeted cold Linux import
  under 1s against a measured baseline of ~3s (Windows: ~12s measured,
  goal 1–3s). numba/numba#3223 ("Importing time is taking too long") later
  measured 246–253ms across tested versions with a <200ms goal. **So what:**
  a "numba adds ~1s to cold start" number from an old post shouldn't go into
  a build-vs-runtime-compile decision — re-measure on the exact version and
  platform you ship (script below) before trusting it. [DEV]

- **The break-even call count for `@njit` is four measurable numbers, and
  nobody puts the formula next to the `cache=True` docs.** Fixed cost =
  import overhead `I` + first-call compile time `C` (both real, one-time
  costs — see #376/#3223/#5696 and numba's discourse, which also reports
  outlier compiles up to ~7.5 minutes for very large generated functions).
  Per-call savings `S = t_python_percall − t_numba_percall`, bounded below by
  numba's own sub-microsecond dispatch-overhead target. Break-even
  `N = (I + C) / S`. **So what:** this reframes "should I cache or
  AOT-compile this function" as arithmetic instead of a vibe, and explains
  why `cache=True` (removes `C` on later processes, not `I`) and
  `pycc`/AOT (removes both `I` and `C`, but loses the current-CPU-model
  code tuning that JIT gets) sit at different points on the same curve, not
  as interchangeable "make it faster" switches. [DEV]

## Sources (exact figures)

- numba dev docs, *Polymorphic dispatching* — dispatch overhead target
  "under a microsecond"; pure-Python typing has "multiple-microsecond
  overhead."
- [numba/numba#376 — Reduce numba import time](https://github.com/numba/numba/issues/376)
  — cold import ~3s (Linux) / ~12s (Windows) measured; goals <1s Linux,
  1–3s Windows.
- [numba/numba#3223 — Importing time is taking too long](https://github.com/numba/numba/issues/3223)
  — 246–253ms measured across versions tested; goal <200ms.
- [numba/numba#5696 — Too slow jit compilation of a function](https://github.com/numba/numba/issues/5696)
  — ~100s JIT compile vs <60s plain-Python execution of the same one-off
  dataframe filter.
- numba discourse threads on compilation time — one case ~7.5 minutes for a
  very large generated function; a STUMPY-package user reporting 3–4s as a
  routine baseline.
- numba dev docs, *Notes on Caching* — `.nbi` index + `.nbc` object-code
  files in `__pycache__` / `$HOME/.cache/numba`; portable "across sessions,
  and even copied over to different machines that share the same CPU
  characteristics."
- numba docs, *Compiling code ahead of time* (pycc/AOT) — "no compilation
  overhead at runtime, nor any overhead of importing Numba"; produces
  architecture-generic code (e.g. generic "x86-64") vs JIT's CPU-model-tuned
  codegen.

**Caveat on sourcing:** direct WebFetch to numba.readthedocs.io,
numba.pydata.org, dl.acm.org, and pythonspeed.com was blocked by this
environment's egress policy (403 at the proxy). The figures above were
retrieved via the WebSearch tool's own page-fetch-and-summarize step, which
quotes source sentences but is a paraphrase layer, not a raw page read.
Before publishing, re-verify verbatim wording (not the numbers, which are
concrete and consistent across independent queries) directly against the
linked GitHub issues and numba docs.

## Break-even measurement script (runnable, ~15 lines)

```python
import subprocess, time
from numba import njit

t0 = time.perf_counter()
subprocess.run(["python", "-c", "import numba"])
I = time.perf_counter() - t0                      # cold import cost

def f(x):
    s = 0.0
    for i in range(x): s += i * i
    return s

jf = njit(f)
t0 = time.perf_counter(); jf(1000); C = time.perf_counter() - t0  # compile cost
N = 50_000
t0 = time.perf_counter()
for _ in range(N): jf(1000)
t_numba = (time.perf_counter() - t0) / N
t0 = time.perf_counter()
for _ in range(N): f(1000)
t_py = (time.perf_counter() - t0) / N
S = t_py - t_numba
print(f"I={I:.2f}s C={C:.2f}s S={S*1e6:.3f}us/call -> break-even N={(I+C)/S:,.0f}")
```

## Post-first note

Post the compile-vs-runtime bullet (numba/numba#5696, the 100s-compile-vs-
60s-interpreted case) first — it's the single number that most directly
overturns a default reflex ("just slap `@njit` on it") with a real,
citable, embarrassing-in-hindsight case, and it sets up the break-even
formula bullet as the natural follow-up.
