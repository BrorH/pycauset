# PyCauset: notes for agents and contributors

PyCauset is "NumPy for causal sets": a C++20 engine (pybind11, OpenBLAS/LAPACK from scipy-openblas64, its own thread pool) with
specialised matrix types (bit-packed causal matrices, triangular, symmetric, diagonal, …) for
every dtype, behind a NumPy-like Python API. NumPy is the oracle for values and dtypes, never a
backend. Pre-alpha: no backwards compatibility; removed things are removed with their docs.

## Read before changing code
- `documentation/internals/Architecture.md`: the architecture map (keep it true).
- `review/R1.md`: **what R1 is, its definition of done and the work queue** (it governs).
- `review/NEXT.md`: the current handoff (state, gates, working rules); `review/README.md`
  for the rest of the review workspace.
- `documentation/project/protocols/Adding Operations.md`: **the procedure for adding or
  changing an operation** (entry function + structure rules + normaliser + kernels with
  contracts; atlas and timing gates). Follow it.
- `documentation/project/protocols/Adding Types.md`: the procedure for adding a structure or
  dtype.
- `documentation/internals/Order Layer.md` and `documentation/project/protocols/Adding to the
  Order Layer.md`: **how causal sets hold and answer their order** (representations produce
  tiles, one family kernel per question consumes them, exact sums so every route agrees), and
  the procedure for adding a spacetime, a question, a representation or a faster route. Any
  causal-set code follows them; the design record is `review/features/ORDER_LAYER.md`.
- `documentation/project/protocols/Pre-alpha Policy.md`.

## Rules that are easy to break
- One definition of view semantics: `include/pycauset/math/ViewValue.hpp`. Never re-derive it.
- No silent fallbacks, no NumPy behind a PyCauset call, no result caching outside the
  derived-value cache (`include/pycauset/math/DerivedCache.hpp`; spec `review/features/DERIVED_CACHE.md`). Structure is the
  class (there is no assertion/flag store). Guesses (sampling, heuristics, cost estimates) may
  warn, never decide a value. The order layer's planner may choose a route by cost only because
  every route gives the same answer there (exact families: Order Layer.md).
- One code path per operation; one templated kernel per family, not per dtype. An operator or
  mode that would multiply a whole kernel is a template argument of the innermost loop's
  function only, picked once per call (CompareKernels.hpp's row functions; Build System.md).
- Order layer: a relation has one scalar definition per representation (a space's pair test, a
  bit, an edge); every faster form equals it bit for bit. Families compute exactly (count, bits
  or fixed-point domains; never float accumulation) and never see a dtype: inputs are lifted and
  results lowered once at the edge. No kernel per representation x question: add a producer, a
  family or a capability.
- A header compiled into several units with different settings (CompareKernels.hpp: one
  kind of right-hand side per unit) keeps every function in it static or in an anonymous namespace: an
  external template instantiation is shared by all the units, with one unit's settings.

## Build and test
```
pip install scipy-openblas64==0.3.34.481.3              # the engine's BLAS (pinned in pyproject.toml)
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release   # once; wheels are Release (-O3)
tools/build.sh                                        # all cores; copies the .so files into python/pycauset
tools/build.sh all                                    # every target (ctest's binaries too, once
                                                      # configured with -DBUILD_TESTS=ON: off by default)
# Editing sources during a build is fine: build.sh rebuilds anything changed after it started.
# No translation unit should need more than ~2.5 GB to compile (split heavy template files, as
# ScalarKernels*.cpp / CompareKernels.hpp; documentation/internals/Build System.md).
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYTHONPATH=python python tools/pytest_shards.py 4 -q -p no:cacheprovider   # the same, as four processes
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q        # every op x dtype x structure x view
PYTHONPATH=python python -m tests.atlas.report [op ...]  # regenerate review/atlas/ATLAS.md
PYTHONPATH=python python -m tests.atlas.timing [op ...]  # speed vs NumPy, review/atlas/TIMING.md
PYTHONPATH=python python -m tests.atlas.cell op structures dtypes views  # chosen cells + their kernels
PYTHONPATH=python python tools/gen_stub.py               # after a binding change: the stub's classes
PYTHONPATH=python python tools/gen_api_docs.py           # after a docstring change: the function pages
```
Windows (MSVC 2022 x64; run `vcvars64.bat` first, or use an "x64 Native Tools" prompt):
```
cmake -S . -B build/win_msvc -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/win_msvc
copy build\win_msvc\_pycauset.pyd into python\pycauset\   (one module: the core is linked into it)
```
Windows rules (review/WINDOWS_RUN.md): `pycauset::int128` (core/Int128.hpp), never `__int128`;
no identifiers `small`, `near`, `far` (Windows SDK macros); no process-wide state in inline
header functions (define it in a .cpp); `target("avx2")` loops are compiled out under MSVC (a loop it
leaves scalar and that matters is written over SSE2 / AVX lanes, chosen at run time, without
fused multiply-add: `minmax_lanes` in Reductions.cpp, `fused_lanes` in CpuSolverMatvec.cpp). A lambda
nested in generic lambdas must not use their type aliases (`T`, `using U = ...`) for its parameters
or arithmetic: MSVC resolves them from another instantiation (a compile error, or wrong values:
session 11; an internal compiler error, C1001, in the VS 18 compilers). Take `auto` parameters, or
move the work into a function template.
CI's Windows runner compiles with VS 18 (MSVC 14.5x), newer than the VS 2022 build above: after a
change to a kernel header, compile with it too where it is installed (its `vcvars64.bat`, then the
same two cmake commands into `build/win_msvc18`; nothing is copied from there).
MSVC has no `flatten` / `always_inline`: a per-element helper a loop relies on being inlined must
say so (`PYCAUSET_SCALAR_INLINE`, `PYCAUSET_VIEW_INLINE`) or the loop must call the span form
(`view_values`); float `min` / `max` reductions and `omp simd` float reductions stay scalar there.
OpenBLAS threads tiny calls (`?trsm` from order 8, `?getrf` from n = 100) and its thread count
is never changed around a call. The Windows heap gives back the pages of a freed block of
128 KiB or more (allocate, write, free: 33-200 us): a kernel's per-tile scratch buffer is a
`core::PoolScratch<T>` (BufferPool.hpp), not `new[]` or a `std::vector`. Profiling on Windows:
`tools/win_sampler.py`.
