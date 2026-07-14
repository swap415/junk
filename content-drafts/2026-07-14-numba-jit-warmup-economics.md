# Topic: Numba JIT warmup economics

## Report (post-red-team, final)

- **[DEV]** A reported `@njit(parallel=True)` compile that took ~100s, for a
  function whose *entire* non-jitted run over the dataset finished in under
  60s, was filed as a straightforward regression — but the numbers in the
  same report give a break-even of `100s / 60s ≈ 1.7`, i.e. ≈2 invocations.
  Call that filter twice in one warm process (or once, ever, with
  `cache=True`) and the "regression" is already a net win. Before concluding
  "JIT made this slower" from a single cold measurement, divide compile cost
  by per-call cost — most "numba is slower" reports are single-invocation,
  single-process measurements that never got the chance to amortize.
  (Source: [numba/numba#5696](https://github.com/numba/numba/issues/5696))

- **[DEV]** Two implementations of the same result inside one `njit`
  function — a NumPy-vectorized version (`np.where` over full arrays) vs. an
  explicit per-element loop — generated 108,649 vs. 45,435 characters of
  LLVM IR: 2.4x for logically identical output. The standard "write
  vectorized NumPy code, let Numba optimize it" advice is a *runtime*
  recommendation, not a compile-time one. If you're compile-time-bound
  (notebook cold starts, CLI invocations, many distinct type
  specializations), check `.inspect_llvm()` output size before assuming the
  "clean" vectorized version is cheaper to build — it can cost multiples in
  compile time for an identical result.
  (Source: [numba/numba#3629](https://github.com/numba/numba/issues/3629))

- **[DEV]** Numba's own dispatching docs say a jitted function called from
  *another* jitted function resolves polymorphism at compile time with
  "zero runtime performance overhead"; a call arriving from plain Python
  instead goes through the C dispatch layer's type-code matching, which the
  docs target at "under a microsecond." Separately, the FAQ gives a concrete
  floor: functions under 10µs of body execution shouldn't be jitted at all,
  because "most of the time is probably spent in CPython's function call
  mechanism, rather than the function itself." Net effect: the payoff
  threshold for jitting a small helper isn't zero — it's ~10µs when called
  from Python, but effectively no floor when called from another jitted
  function, since dispatch there is compiled away entirely. If a jitted
  helper sits inside a hot *Python-level* loop, jit the loop, not just the
  helper — further shaving the helper's body does nothing about the
  from-Python dispatch tax paid on every call.
  (Sources: [Numba dispatching docs](https://numba.readthedocs.io/en/stable/developer/dispatching.html),
  [Numba FAQ](https://numba.pydata.org/numba-doc/dev/user/faq.html))

- **[BUILDER]** Measured directly (script below): a function with three
  nested `np.where` calls over 100-element arrays took **2.50s** to
  compile-and-run in a cold process, and **0.14s** in every subsequent fresh
  process once `cache=True` let Numba reuse the on-disk compiled object —
  an ~18x cut in cold-start cost, with the post-compile execution itself
  sitting at ~14-19µs regardless. Break-even on `cache=True` is exactly one
  process lifetime: pay 2.5s once, save ~2.36s on every process start after,
  until the source changes. That's the real "warmup economics" number for
  serverless invocations, CI test runs, and CLI tools that start a fresh
  interpreter every time — `cache=True` is close to mandatory outside
  long-running services, not a nice-to-have flag.

- **[OSS] (humor)** Numba's on-disk cache invalidates per source *file*, not
  per function. Decorate one function with `@njit(cache=True)`, then edit an
  *unrelated* function three lines below it in the same file, and the cached
  one silently recompiles too — because, per the maintainers, "function
  definitions are not self-contained in their bodies, they can leverage
  constants and other functions which are in a function's `__global__` scope
  and `__closure__`," and the cache keys on the whole file's timestamp, not
  the function's. The flag is spelled `cache=True` and attached to one
  function; the unit it actually invalidates is "did this file change at
  all."
  (Source: [numba/numba#9316](https://github.com/numba/numba/issues/9316))

## Sources (exact figures)

1. **numba/numba#5696** — "the problem is, that compilation takes too much
   time (about 100 seconds)" vs. non-jitted run "less than 60 seconds," for
   a `@nb.njit(parallel=True, nogil=True)` dynamic dataframe filter with 96
   conditional assignments.
2. **numba/numba#3629** — first call ~1s, subsequent calls <0.01s; generated
   LLVM IR 108,649 chars (np.where version) vs. 45,435 chars (explicit-loop
   version); ASM 34,589 vs. 15,150 chars.
3. **Numba developer docs, "Polymorphic dispatching"** — jit-to-jit calls
   resolve overloads at compile time with zero runtime overhead; the C
   dispatch layer targets sub-microsecond overhead; the pure-Python-side
   type-inference dispatch path has "multiple-microsecond" overhead.
   (Retrieved via search extraction — direct fetch of numba.readthedocs.io
   and numba.pydata.org returned HTTP 403 in this environment; wording
   cross-checked across two independent queries.)
4. **Numba FAQ** — "As a rule of thumb, if a function takes less than 10 µs
   to execute: leave it," with the exception "you should JIT-compile that
   function if it is called from another jitted function"; also recommends
   `cache=True` to "keep the compiled version on disk for later use." (Same
   403/search-extraction caveat as above.)
5. **numba/numba#9316** — cache invalidation is scoped per source file, not
   per function; direct quote above. Fetched directly (github.com not
   blocked in this environment, unlike the numba docs domains).

## Runnable verification script (measured — this is what produced the 2.50s / 0.14s numbers)

```python
import time, numpy as np, numba

@numba.njit(cache=True)
def f(a, b):
    out = np.where(a > 0, np.sin(a) + np.cos(b), np.where(b > 0, a * b, a - b))
    return out + np.where(a == b, 1.0, 0.0)

a = np.random.rand(100)
b = np.random.rand(100)
t0 = time.perf_counter()
f(a, b)
compile_and_run = time.perf_counter() - t0
t0 = time.perf_counter()
f(a, b)
run_only = time.perf_counter() - t0
print(compile_and_run, run_only)
```
Run once with `rm -rf __pycache__` first (cold), then run again as a fresh
process (warm, cache hit). Actual output from this environment:
`2.499257454999963 1.880500002471308e-05` (cold) then
`0.14139980599998125 1.4240000041354506e-05` and
`0.13706160899999986 1.034899997875982e-05` (warm, two subsequent processes).

## Which bullet to post first

The `#5696` break-even reframe (bullet 1) — it's a debunk backed by
arithmetic the original bug report never did, using only numbers the
reporter already posted. That's the highest "huh, screenshot this" density
of the set. The self-measured `cache=True` bullet is the strongest
second post since it's independently reproducible from the script.

## Red-team notes

- Bullets 1, 2, 5 are sourced from directly-fetched GitHub issues — high
  confidence, verbatim quotes retained.
- Bullet 3 (dispatching docs + FAQ) could not be directly fetched
  (numba.readthedocs.io / numba.pydata.org returned 403 to WebFetch in this
  sandbox); wording is reconstructed from a search tool's extraction,
  cross-checked across two independently-phrased queries that returned
  consistent quotes. Flagged in the sources section; treat this bullet with
  slightly lower confidence than the others if independent verification
  matters before publishing.
- Bullet 4's numbers are self-measured in this environment (numba 0.66.0 via
  pip install), not pulled from a third-party benchmark — reproducible via
  the script above.
- No invented numbers; anywhere a figure couldn't be sourced, it was left
  out rather than estimated.
