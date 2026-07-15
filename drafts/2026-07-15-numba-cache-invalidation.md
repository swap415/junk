# Numba/llvmlite: cache invalidation, dispatch overhead, and a frozen-global footgun

Topic: numba internals — JIT dispatch overhead and on-disk caching semantics.
All figures below are verbatim from primary sources (numba's own docs, fetched
from `numba/numba` on GitHub, `main` branch). Two numbers I found via search
summaries (a claimed 45s/212x compile-time-amortization figure from an arXiv
MC/DC paper, and a "2x-10x" figure attributed to the RefPrune LLVM pass) could
not be independently verified — arxiv.org and dl.acm.org both returned 403 to
direct fetch — so they are excluded rather than asserted.

## Report

- **[DEV] Numba's own call-dispatch machinery has a documented performance
  budget, and blowing it is invisible to normal profiling.** The dev docs
  state fast-path dispatch overhead must "stay under a microsecond," while
  the pure-Python type-inference fallback "exhibits multiple-microsecond
  overhead" (`docs/source/developer/dispatching.rst`). So what: back-of-
  envelope, if 1% of 10M calls in a hot loop fall off the fast-path
  fingerprint cache and hit that fallback, that's ~100k calls × a few extra
  µs ≈ 0.3-0.5s of pure dispatch tax — time a profiler will attribute to
  "numba," not to a specific call site, because it's the typing machinery
  burning cycles, not your function body. Audit hot call sites for
  argument-type heterogeneity, not just whether the function is `@njit`.

- **[DEV][OSS] `cache=True`'s invalidation logic cannot see a compiler
  upgrade.** Verbatim: "The cache is invalidated when the corresponding
  source file is modified... changes in the compiler will not be recognized
  because the source files are not modified" (`docs/source/developer/caching.rst`).
  So what: in any pipeline where application source and toolchain
  (numba/llvmlite/LLVM) are bumped independently — a base Docker image
  update, a lockfile bump with unchanged app code — `cache=True` will keep
  serving object code compiled by the *old* toolchain indefinitely, silently,
  because nothing touched your `.py` file's mtime. Bust
  `__pycache__`/`NUMBA_CACHE_DIR` explicitly on every dependency bump; don't
  trust the cache to notice.

- **[BUILDER] The CUDA on-disk kernel cache is siloed per compute
  capability, with no cross-sharing.** Verbatim: "Separate cache files are
  maintained for each compute capability" (`docs/source/cuda/caching.rst`).
  So what: warming the kernel cache in CI on one GPU model buys zero hit
  rate on a fleet running a different compute capability — every distinct
  SKU pays full first-launch recompilation. A cache-warm CI step that only
  runs on one GPU type is not representative of production hit rates on a
  mixed fleet (e.g., A10 build box, A100/H100 prod).

- **[DEV] (humor, and real) A global variable's value gets frozen into the
  actual on-disk machine code, not just constant-folded for the process's
  lifetime.** The FAQ: "Numba considers global variables as compile-time
  constants," and updating requires the explicitly-documented-as-slow
  `Dispatcher.recompile()` (`docs/source/user/faq.rst`). Combine that with
  the caching bullet above: with `cache=True`, changing a global doesn't
  just get ignored for the rest of this process — it gets ignored across
  every future run that hits the warm disk cache, on any machine sharing
  those `.nbi`/`.nbc` files, until something touches the source file's
  mtime. A config value read as a "global" can outlive several deploys as a
  fossil baked into a binary blob.

## Runnable script (for bullet 1 — fast-path vs. fallback dispatch delta)

```python
import time, numba

@numba.njit
def add(a, b):
    return a + b

add(1, 2)          # warm the int64 fast-path signature
N = 2_000_000
t0 = time.perf_counter()
for _ in range(N):
    add(1, 2)
fast_ns = (time.perf_counter() - t0) / N * 1e9

add(1.0, 2)         # a second, mixed-type signature
t0 = time.perf_counter()
for _ in range(N):
    add(1.0, 2)
mixed_ns = (time.perf_counter() - t0) / N * 1e9

print(f"same-type calls:  {fast_ns:.0f} ns/call")
print(f"mixed-type calls: {mixed_ns:.0f} ns/call")
```

## Sources (exact figures)

- `numba/numba` `docs/source/developer/dispatching.rst` (main): "the
  overhead of dispatching should stay under a microsecond"; fallback typing
  "exhibits multiple-microsecond overhead."
- `numba/numba` `docs/source/developer/caching.rst` (main): "The cache is
  invalidated when the corresponding source file is modified... changes in
  the compiler will not be recognized because the source files are not
  modified"; cache also keys on exact CPU model/feature match.
- `numba/numba` `docs/source/cuda/caching.rst` (main): "Separate cache
  files are maintained for each compute capability."
- `numba/numba` `docs/source/user/faq.rst` (main): "As a rule of thumb, if
  a function takes less than 10 µs to execute: leave it"; "Numba considers
  global variables as compile-time constants"; `recompile()` described as
  "a relatively slow operation."

## Post-first recommendation

Post the `cache=True` compiler-upgrade blind spot bullet first. It's the
most universally applicable (anyone shipping numba in a container or CI
image), directly actionable, is a verbatim primary-source quote that
contradicts a default assumption ("of course the cache would notice a
toolchain change"), and sets up the frozen-global bullet as a follow-on
reply if it lands.
