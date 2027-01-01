# PyCauset: notes for agents and contributors

PyCauset is "NumPy for causal sets": a C++20 engine (pybind11, OpenBLAS/LAPACK from scipy-openblas64, its own thread pool) with
specialised matrix types (bit-packed causal matrices, triangular, symmetric, diagonal, …) for
every dtype, behind a NumPy-like Python API. NumPy is the oracle for values and dtypes, never a
backend. Pre-alpha: no backwards compatibility; removed things are removed with their docs.

## Read before changing code
- **`documentation/internals/Architecture.md`, the engine map: read it first.** Every component
  as a box, the shared layers (dtype, operator, plan, reads, writes, evaluation), which routine goes
  through which layer and which only partly (the adoption table), every source file, and the
  deeper page for each box. Keep it true in the same PR: `tools/check_engine_map.py` (CI) fails
  when a source file is added or removed without the map naming it, or when a file starts or stops
  using a shared layer (rerun it with `--update`, then fix the boxes and the adoption table).
- **The plan of record is the cleanup, now in Part B (build):**
  `/mnt/project-files/analysis/shared-layers-verdict/CLEANUP_PLAN.md` (rules, accepted scope, log).
  `documentation/dev/FINISH_R2_WEEK.md` and issue #216 are parked until it is done.
- `documentation/dev/R2.md`: **the R2 plan: its scope in order (§0) and decisions** (it governs).
- `documentation/dev/README.md`: the developer records (the bug catalog `BUG_CATALOG.md`, the R1 record
  and its decisions, the design records in `design/`, the operation atlas) and where the history is.
- `documentation/project/protocols/Adding Operations.md`: **the procedure for adding or
  changing an operation** (check it does not exist; a functor in a family; §1b, the systems every
  entry touches: grids, memory plan, stored-order reads, disk routes, `out=`, lazy operands, writes,
  derived values; the gates, and which of them CI does not run). Follow it.
- `documentation/project/protocols/Adding Types.md`: the procedure for adding a structure or
  dtype.
- `documentation/project/protocols/Adding Shared Layers.md`: **the procedure for adding or
  extending a shared layer** (the fit test; its key, planted violations, registry column and
  run-time probe; every fitting routine moved in the same PR). The design and the scorecard of
  every layer's lock: `documentation/dev/design/LAYER_ENFORCEMENT.md`.
- `documentation/internals/Order Layer.md`: **how causal sets hold and answer their order**
  (representations produce tiles, one family kernel per question consumes them, exact sums so
  every route agrees) and, in "Extending it", the procedure for adding a spacetime, a question,
  a representation or a faster route. Any causal-set code follows it; the work is GitHub issues
  labelled `order layer`.
- `documentation/project/protocols/Pre-alpha Policy.md`.
- The R2 board: one issue per group of R2.md §0 (#74-#83). A PR's description names its group
  with `Part of #N` (e.g. `Part of #74` for the layers); that moves the card to In progress
  (`.github/workflows/board-status.yml`), and closing the issue moves it to Done.

## Rules that are easy to break
- **The speed rule**, stated as what a user waits for: under 10 ms the speed against NumPy does not
  matter; above it we match NumPy; from about 500 ms a longer wait than NumPy's is a defect. Calls
  people make in loops (one element read or written, iteration, tiny-matrix arithmetic, attributes)
  are judged per call instead: at NumPy's level or better, however small the cost.
- **An operation has two halves** (Architecture.md, "The two halves of an operation"). Its mathematics
  lives in its own place and may be as clever as it likes. Its access half (read, write, dtype,
  placement, plan) belongs to the shared pieces, reached only by stating what the step needs.
- **The path rule**: a path inside a shared piece may depend on how the data is stored or selected,
  never on which operation asks. A new path needs a measurement that shows the gain, and moves every
  caller that fits in the same PR (Adding Shared Layers.md §4).
- **Moving a routine onto a shared piece** keeps values and dtypes identical, adds nothing per element
  or row, adds no copy, and changes nothing when memory is tight; it is timed old against new at three
  sizes (Adding Shared Layers.md §5).
- A memory, disk or Windows fix is done only when confirmed at real size on Bror's PC, not on a
  cloud reproduction.
- No new text-search guard: a new check is a compiler lock or a test that runs the code. The
  existing counts stay until each is replaced.
- One definition of view semantics: `include/pycauset/math/ViewValue.hpp`. Never re-derive it.
- No silent fallbacks, no NumPy behind a PyCauset call, no result caching outside the
  derived-value cache (`include/pycauset/math/DerivedCache.hpp`; spec `documentation/dev/design/DERIVED_CACHE.md`). Structure is the
  class (there is no assertion/flag store). Guesses (sampling, heuristics, cost estimates) may
  warn, never decide a value. The order layer's planner may choose a route by cost only because
  every route gives the same answer there (exact families: Order Layer.md).
- One code path per operation; one templated kernel per family, not per dtype. An operator or
  mode that would multiply a whole kernel is a template argument of the innermost loop's
  function only, picked once per call (the zip family's functors; Build System.md).
- Order layer: a relation has one scalar definition per representation (a space's pair test, a
  bit, an edge); every faster form equals it bit for bit. Families compute exactly (count, bits
  or fixed-point domains; never float accumulation) and never see a dtype: inputs are lifted and
  results lowered once at the edge. No kernel per representation x question: add a producer, a
  family or a capability.
- Every benchmark run is kept: the benchmark scripts (benchmarks/*.py, `tests.atlas.timing`,
  `tools/speed_gate.py`) record to `benchmarks/db/` by default, and the runs are committed with
  the PR they measure. A number quoted in BENCHMARKS.md, TIMING*.md, a PR or a handoff comes from a
  committed run; `--no-record` only for a run whose numbers go nowhere. The database is
  append-only. Test-suite runs are not benchmarks and are not kept. `tools/check_pr_rules.py`
  enforces it (BENCHMARKS.md, "The database").
- No second copies, and documentation travels with the code. Growth is fine; repetition and
  one-case solutions are not. Before writing, find the shared piece that already does it and
  extend it in its most general form, moving the old sites onto it in the same PR. A PR that grows
  src/ + include/ by more than 150 net lines says in its description which shared piece it
  extends (or why none fits) and carries the `net-positive-ok` label. A public operation names in
  `core/Operators.inc` the shared routes that work its values, and `tests/engine/test_operation_routes.py`
  runs it to check: a loop of its own fails. Every place that reads or writes stored values, loops, plans or
  asks the budget outside the layer that owns it is on the compiler's list (`tools/doors.json`,
  `tools/check_doors.py`): route new ones through the family, the plan, the stored-rows source or the sink.
  A PR that adds an engine file or grows the engine past 60 lines changes its page under
  documentation/ (Architecture.md, its design note) or carries `docs-unchanged`.
  `tools/check_pr_rules.py` checks both. Restore points and the week's changes:
  documentation/dev/WHAT_CHANGED.md.
- The shared layers are locked (LAYER_ENFORCEMENT.md): a writable pointer into storage takes a key
  (`data(PYCAUSET_RAW)`, core/Keys.hpp) that compiles only in the layer's files and in the files of
  the legacy list. When your code does not compile for want of a key, write through the layer
  (`io::Stored`, `io::write_rows`, the family's sink). Never add a file to a `Legacy*Grants.inc`,
  raise a count of `tools/doors.json` or `tools/*_ratchet.json` / `dispatch_*.json` with `--update`, add a layer to
  `tools/layers.json` as `open`, or change a guard file (`GUARDS` in tools/check_layers.py) to get
  past one. A route around a layer that is truly needed is a **declared exception** (one of those
  changes, said in the PR): its PR is never red and never green, the required status "Bror's
  sign-off" stays yellow until **Bror himself** signs it off in a review (documentation/dev/design/SIGNOFF.md).
  No agent, thread or coordinator gives that approval, and every report of such a PR tells Bror
  plainly that it needs him personally. The label `layer-guards` (a guard file changed) is Bror's
  too: ask in your thread with the reason, never add one yourself.
- Which places touch stored values, and which go around the other layers, was listed by the compiler,
  not by a text search. The lists, their scripts and how to run them again are in
  `/mnt/project-files/analysis/shared-layers-verdict/proof/` (`HANDOFF.md` first; `sites.tsv` and
  `layer_sites.tsv` name what waits for Part B). What they prove and do not: Adding Shared Layers.md §7.
- A header compiled into several units with different settings keeps every function in it
  static or in an anonymous namespace: an external template instantiation is shared by all the
  units, with one unit's settings.

## Build and test
Before a push, run the tests your change can affect, not the whole suite: CI runs the same
selection on every push and the whole suite on both systems once per batch (every 5 merged PRs).
`git diff --name-only origin/r2... | python tools/select_tests.py` prints the selection.
```
pip install scipy-openblas64==0.3.34.481.3              # the engine's BLAS (pinned in pyproject.toml)
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release   # once; wheels are Release (-O3). Behind a proxy that
                                                      # refuses GitHub archives: Build System.md, "In-tree development build"
tools/build.sh                                        # all cores; copies the .so files into python/pycauset
tools/build.sh all                                    # every target (ctest's binaries too, once
                                                      # configured with -DBUILD_TESTS=ON: off by default)
# Editing sources during a build is fine: build.sh rebuilds anything changed after it started.
# No translation unit should need more than ~2.5 GB to compile (split heavy template files;
# documentation/internals/Build System.md).
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYTHONPATH=python python tools/pytest_shards.py 4 -q -p no:cacheprovider   # the same, as four processes
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q        # every op x dtype x structure x view
PYTHONPATH=python python -m tests.atlas.report [op ...]  # regenerate documentation/dev/atlas/ATLAS.md
PYTHONPATH=python python -m tests.atlas.timing [op ...]  # speed vs NumPy, documentation/dev/atlas/TIMING.md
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
Windows rules (the first Windows run: `git show cdc4319:review/WINDOWS_RUN.md`): `pycauset::int128` (core/Int128.hpp), never `__int128`;
no identifiers `small`, `near`, `far` (Windows SDK macros); no process-wide state in inline
header functions (define it in a .cpp); `target("avx2")` loops are compiled out under MSVC (a loop it
leaves scalar and that matters is written over SSE2 / AVX lanes, chosen at run time, without
fused multiply-add: `minmax_lanes` in ReduceAccumulators.hpp, `fused_lanes` in CpuMatvecPacked.cpp). A lambda
nested in generic lambdas must not use their type aliases (`T`, `using U = ...`) for its parameters
or arithmetic: MSVC resolves them from another instantiation (a compile error, or wrong values:
session 11; an internal compiler error, C1001, in the VS 18 compilers). Take `auto` parameters, or
move the work into a function template.
The element type of a visited class is `element_t<decltype(typed)>` (MatrixTraits.hpp), never
`decltype(typed.get(0, 0))`: VS 2022 fails on the element key's default argument there.
CI's Windows runner compiles with VS 18 (MSVC 14.5x), newer than the VS 2022 build above: after a
change to a kernel header, compile with it too where it is installed (its `vcvars64.bat`, then the
same two cmake commands into `build/win_msvc18`; nothing is copied from there).
The batch run and a PR labelled `full-ci` compile the engine with VS 2022 (ci.yml, the job `vs2022`); a PR's other runs do not.
MSVC has no `flatten` / `always_inline`: a per-element helper a loop relies on being inlined must
say so (`PYCAUSET_SCALAR_INLINE`, `PYCAUSET_VIEW_INLINE`) or the loop must call the span form
(`view_values`); float `min` / `max` reductions and `omp simd` float reductions stay scalar there.
OpenBLAS threads tiny calls (`?trsm` from order 8, `?getrf` from n = 100) and its thread count
is never changed around a call. The Windows heap gives back the pages of a freed block of
128 KiB or more (allocate, write, free: 33-200 us): a kernel's per-tile scratch buffer is a
`core::PoolScratch<T>` (BufferPool.hpp), not `new[]` or a `std::vector`. Profiling on Windows:
`tools/win_sampler.py`.
