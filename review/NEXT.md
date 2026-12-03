# NEXT: start here (handoff, kept current through session 12)

You are continuing the PyCauset review and overhaul. This file is the complete handoff: read
it fully before doing anything, then the files it names. Nothing important lives only in a
previous conversation.

## 0. Session 13: on the maintainer's Windows machine (local)
(The short version: `review/TAKEOVER_WINDOWS.md`.)
Sessions 10-12 ran on a 4-core Linux cloud VM (noisy timings, costly page faults); CI covers
Windows and macOS for correctness only. Do these on the Windows machine, in this order, each
measured before and after on that machine:
1. **SIMD on MSVC.** Every runtime-dispatched fast copy is GCC / Clang only
   (`__attribute__((target("avx2" | "avx2,f16c" | "avx2,fma,f16c" | "popcnt")))`, 16 places:
   `grep -rn 'target("' src include`), and under MSVC `cpu_has_avx2_f16c()` / `cpu_has_popcnt()`
   return false (CpuKernelsCommon.hpp). So Windows runs the baseline copies of: half-precision
   span conversions (F16C), the complex32 / float16 matvec kernels (`half_row_dot_f16c`,
   `half_row_dot_c_f16c`, `half_columns_f16c`), the packed matvec's AVX2 fused loop, POPCNT bit
   counts (norm(C), sums of bits, bit x bit products), the AVX2 min / max spans. MSVC has no
   per-function target: compile the AVX2 copies in their own .cpp units with `/arch:AVX2`
   (set_source_files_properties), dispatch at run time (`__cpuid`), one templated definition
   per kernel shared by both copies. Late session 12 added two more POPCNT copies
   (`and_count_hw`, the bool-vector bit matvec in CpuSolver.cpp) and the memory pool
   (core/BufferPool.cpp: measure `A + B` at n = 2048 / 4000 with and without it, Windows'
   allocator returns memory differently). Also new late in session 12, to check on MSVC: the SSE2
   register transposes in RawRows.hpp's `gather_columns` (`_M_X64` path), ParallelFor's caller
   share (core/ParallelUtils.hpp: the caller takes chunks and waits only for chunks in flight;
   measure A + B, dot, matmul at n = 1024 against the previous build), and the bit kernels'
   popcount copies. The last session-12 kernels are portable C++ (no target attribute), but
   measure them on MSVC too: the closure pair into a dense result with mask picks
   (`pick4` / `pick4_bits`: X + Y, X / Y of two closures), the direct bit transpose of a causal
   matrix (Conversions.cpp, `convert.bit_transpose`), `complex_times_real_span` (A * 1.5j),
   `closure_dense` (a closure cast to float64). A header compiled into units with different settings keeps
   its functions static / in an anonymous namespace (CLAUDE.md). First measure the gap (the
   complex32 and causal panels in LOG.md session 12 / PLAN 6.7 have Linux numbers).
2. **Timing on real hardware:** a full `python -m tests.atlas.timing` (about 50 min; it rewrites
   review/atlas/TIMING.md, which records the Linux run: keep the Windows results in a separate
   file, e.g. by an output-path argument) and `benchmarks/parity.py`; the causal panel at n =
   4000 / 8000. Compare with Linux; per-call overhead (Python layer, IO trace) included.
3. **PLAN 6.4** (out-of-core benchmark on a real disk: the README's headline claim) and **5.4**
   (README / BENCHMARKS claims re-measured: done on Linux only).
4. **ONE_OPENBLAS.md "To do on Windows and macOS"** (the scipy-openblas64 wheel layout, delvewheel
   for wheels), if still open.
5. **MSVC build time and memory** per unit since the session-11 split (Build System.md has the
   Linux numbers and the <= 2.5 GB per unit rule).
Gates on Windows: the pytest commands in CLAUDE.md (engine, blockmatrix, lazy off, atlas), ruff,
`gen_stub.py --check`; push to `main` and CI runs Linux / macOS / Windows and the sanitizers.
Windows build: CLAUDE.md (vcvars64, `build\win_msvc`, copy the .pyd and .dll). Disk: the
maintainer's checkout had ~8 GB of stale build folders (build_msvc, build_vs, build_mingw,
build_cuda, build_asan, build_fresh) and third_party/ (unused: the engine links the pip
scipy-openblas64): all git-ignored, safe to delete; only build\win_msvc is used.

## 1. The branch
- **`main` has all the work** (session 11: the maintainer asked to consolidate; `main` was
  fast-forwarded to the review branch, which had every other branch's commits). Work on `main`
  unless the session is told to use another branch; push only where the session is told to.
  No pull requests unless the maintainer asks.
- Branches: consolidated (maintainer ran the cleanup, session 11). GitHub has `main` and
  `gh-pages` only, and the tags `archive/copilot-vscode-2026-02` (an early OpRegistry design)
  and `archive/repo-assessment-2026-11` (the PyPI release guards below).
- For the release / packaging review, from `archive/repo-assessment-2026-11` (PyPI's 10 GB
  project quota was once filled by dev builds): publish.yml uploads on a published release
  but also on a manual "Run workflow"; that branch made manual runs and pre-releases
  build-only, added a preflight (tag is vX.Y.Z, PyPI has room) and a verify-dist step
  (`tools/check_pypi_release.py`), and trimmed the sdist (docs, images, demos, benchmarks out:
  3.8 -> 0.47 MB). Port these when releases resume. Its other commit (the physics layer's dense
  NumPy round trips) predates the native CausalSet work; check it against today's code.

## 2. Read, in this order
1. `CLAUDE.md` (repository root): build, test, the rules that are easy to break.
2. `review/README.md`: how the review workspace is organised and its rules.
3. `review/PLAN.md`: phases and what is open (`[ ]` and `[~]`).
4. The end of `review/LOG.md` (session 9).
5. `review/RESTRUCTURE.md` §3.1: decisions already made (item 12: session 9, item 13: session 10). Do not
   re-open them.
6. For any item you pick up: its `review/areas/<area>.md` section and its FINDINGS entry.
7. Before changing an operation or a type: `documentation/project/protocols/Adding
   Operations.md` / `Adding Types.md`, and `documentation/internals/Architecture.md`.

## 3. Setting up a fresh container
```
pip install -e '.[test,dev]' --no-build-isolation   # or: pip install pytest psutil plotly ruff mypy
pip install -r requirements-docs.txt                 # mkdocs for the docs gate
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DPYCAUSET_WERROR=ON  # CI Linux builds with -Werror
tools/build.sh                                       # all cores, ~10 min from scratch; copies the .so files
```
If `pip install -e` tries to build the extension itself, skip it and install the test
dependencies directly; the tests run from `PYTHONPATH=python` against the copied `.so`.

BLAS / LAPACK come from the pinned `scipy-openblas64` package (PLAN 6.0, session 10), not
from the system or a source build, so no OpenBLAS download is needed. In a container without
GitHub downloads (pybind11's and googletest's FetchContent fail with 403):
```
pip install pybind11==2.12.0 scipy-openblas64==0.3.34.481.3 pytest psutil plotly ruff mypy pybind11-stubgen==3.0.0
apt-get update && apt-get install -y --no-install-recommends libspectra-dev libgtest-dev
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON \
  -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir) \
  -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/usr/src/googletest
tools/build.sh all                 # all targets: ctest needs the gtest binaries
```

## 4. The gates (all must pass before every commit)
```
PYTHONPATH=python python3 -m pytest -q -p no:cacheprovider                       # ~7,120 passed
PYCAUSET_LAZY=0 PYTHONPATH=python python3 -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider   # ~7,070
PYTHONPATH=python python3 -m pytest tests/atlas -q -p no:cacheprovider          # 48
(cd build/cpp && ctest)                                                          # 4/4
ruff check python tests benchmarks tools                   # E, F, I (pycauset before NumPy), UP
NO_MKDOCS_2_WARNING=1 mkdocs build --strict   # never -q: it hides the warnings, so strict passes
```
Counts at the last commit: 7,106 / 7,052 / 48 / 5 (no xfails left; ctest has the int128 test). A drop in a count is a failure to explain.

## 5. Working rules learned the hard way
- Build with `tools/build.sh` (all cores; it rebuilds sources edited during the build, so editing
  while it runs is fine). Never run two builds at once. Do not time anything while a build or
  test run is going. Keep every translation unit under ~2.5 GB of compiler memory: split heavy
  template files (Build System.md, "Compile time and memory").
- GCC is lenient where clang and MSVC are not: a type the enclosing template fixes (`R::value_type`
  with R = int8) inside a generic lambda is checked even in a discarded `if constexpr` branch
  (68a58f9 broke the macOS / Windows wheels so). Put such code in a function template, and check
  a unit with clang before pushing: its compile_commands.json line with `clang++-18
  -fsyntax-only -Wno-error` (clang 18 here crashes on the CpuElementwise* units, an old clang
  bug: those are left to CI).
- Changing a widely included header (e.g. `ParallelUtils.hpp`, `TriangularBitMatrix.hpp`)
  rebuilds nearly everything (~10 min): batch such edits.
- Every fix gets a regression test (`tests/engine/test_regressions.py`, named after the
  review item, e.g. `test_3_8_C4_...`) and a "Fixed (session N)" note in its area file and
  FINDINGS entry. Update `review/LOG.md` at the end of the session; keep PLAN checkboxes true.
- Docs describe the code: change them in the same commit (`documentation/`, BENCHMARKS.md).
- No silent fallbacks, no NumPy behind a PyCauset call, one code path per operation, one
  templated kernel per family (CLAUDE.md). Kernel choice is visible with
  `pc._debug_last_kernel_trace()`; use it in tests.
- Timing: import pycauset BEFORE NumPy (otherwise NumPy's own timings are 10-100x off);
  `pc._native._set_derived_cache(False)` to time computations, not cached answers.
  `perf` does not work in this container. `ParallelFor` runs ranges under 32 items inline;
  a pool dispatch costs ~25 us here.
- Commit with a message saying what changed and why (review item / F-id), then push. Use the
  commit trailer your session's instructions give you.

## 6. State at handoff (sessions 10-11)
- **Session 12 (Linux, late): what changed and what is open.** The maintainer's six decisions
  are done (§8). Speed work after the full timing run (TIMING.md, LOG.md for every number): the
  bool-vector bit kernels (popcounts, Harley-Seal), L4 derived algebra, cast-view norms / sums
  by counts, the SSE2 lower-triangle gather (1- / 2-byte elements), packed narrow-integer
  kernels, widened packed scalar ops, ParallelFor's caller share, closure x vector over the bits,
  closure vs scalar by bit words, cast-view pairs by a four-value table, transposed bit triangles
  compared in stored orientation. Open leads, measured: (1) closure @ closure of float closures
  (n = 384 1.6 ms, NumPy 0.49): k_x k_y (P P' +- P Q' +- Q P' + Q Q') with P = C, Q = C^T as four
  bit products, about 2x; (2) ~~closure / closure into a dense result~~ (done late in session
  12: X / Y 1.3x NumPy; int8 X + Y 0.27x, the rest is the fresh result's page faults); (3) packed int16 / int8
  results carry ~0.1 ms of fixed cost at n = 1024 (zeroing a pooled block, the pool dispatch):
  creating packed results uninitialized needs every kernel to write every stored element and
  the row padding zeroed; (4) `diagonal` (median 0.43x) is a copy against NumPy's O(1) view.
  (5) complex_float16 (complex32) structured operands under + - * that the packed complex32
  kernel declines (antisymmetric x antisymmetric into a symmetric result, transposed or
  conjugated antisymmetric / skew-Hermitian views): the general dense path, 6-7 ms at n = 1024
  against NumPy's complex64 1.0 (the largest absolute losses in TIMING.md; complex32 is niche).
  (6) eig of a triangular matrix through ?trevc (eigenvalues on the diagonal) instead of ?geev:
  0.8x now, but causal matrices are nilpotent, so of little use. (7) Closure @ closure of float
  closures is dgemm-bound (n = 1024 17.9 ms, NumPy 11.5; four bit products would cost more).
  Done after the first list above: symmetric / symmetric division is symmetric (5.6 -> 0.44 ms),
  closure materialization by table, copy() of packed classes by storage, the dense fast path of
  small element-wise ops (1.2 -> 1.0 us); then closures written out dense from the bits
  (matmul operands, casts), a real matrix times a complex scalar without a complex product
  (float32 -> complex64 in the contiguous kernel: 0.27x -> 2.4x), decision 1 for computed scalar
  products (T * (inf + 1j) has 0 in its empty part), the closure pair into a dense result, and
  the direct bit transpose of a causal matrix (LOG.md). Final full timing (b1d102a): 3,169 of
  14,321 cells below 0.9x, median 1.79x; causal panel 57 of 198 below, median 1.18x. The worst
  families left (TIMING.md "Per operation"): `diagonal` (lead 4), bool symmetric matvec / vecmat
  (0.04x: NumPy's bool @ bool is an OR with early exit, not comparable), integer and / or / xor
  of transposed dense int8 / int16 (0.3-0.6x: the transposed read), complex32 structured
  element-wise (lead 5).
  (9) **Mixed-dtype dense element-wise** (found at the very end of session 12, LOG.md): int8 +
  int16, and int8 + int8 widened to int16 by the value bounds, run 5-10x NumPy's time (2.7 /
  1.3 ms at n = 1024, NumPy 0.28 / 0.3), while a cast and a same-dtype add cost 0.4 ms. Either
  a converting span kernel for dense operands (watch the instantiation count: compile memory) or
  widening dense operands in the normaliser; session 11 chose the converting readers for memory,
  so measure both. The atlas does not time mixed dtypes: add a panel or a parity row.
  (8) Compile memory: every unit is at most 2.64 GB since the late session-12 splits
  (element-wise integer, compare, scalar kernels, CpuSolver's matrix-vector half); the rule is
  ~2.5 GB (Build System.md). Measure a unit with its compile_commands.json line under a
  ru_maxrss wrapper, one at a time (several at once ran this container out of memory).
  Tried and not kept: splitting `gather_columns`' checked rows from the rest (slower); SIMD
  transposes for 4 / 8-byte elements (no gain); BLAS ?spmv / ?hpmv for packed symmetric matvec
  (dspmv 0.30 ms vs NumPy's dense gemv 0.07 at n = 1024; zhpmv 0.19 vs 0.24).
- **Done (session 12, maintainer decision 1): structural zeros under an infinite view** are 0
  everywhere (export, `M[i, j]`, compare, row reader, diagonals, sums; `structural_zero` in
  ViewValue.hpp), a documented deviation from NumPy. The diagonal-pair compare rule now holds
  for every factor.
- **Done (session 12, end):** CI's ASan job failed `test_repeated_large_allocations_do_not_accumulate`
  (68a58f9, b1d102a): ASan's 256 MB quarantine kept a freed 200 MB matrix. asan.yml sets
  `quarantine_size_mb=128` (LOG.md). Check that the next ASan run passes. A quick ASan check
  without an instrumented build: `LD_PRELOAD="<libstdc++.so.6>:$(gcc -print-file-name=libasan.so)"`
  over the normal build catches allocator-level problems (not out-of-bounds in our code).
- **Watch (session 11):** one `PYCAUSET_LAZY=0 pytest tests/engine tests/blockmatrix` run hung
  (>10 min, killed before a stack dump) right after a rebuild; six later runs, five with
  `-o faulthandler_timeout=120`, passed in ~48 s. No lazy product exists with laziness off, so
  the deferred storage is not the first suspect. If it recurs, rerun with the faulthandler
  timeout to get the stacks.
- Phase 3 (area reviews): every R1 area is reviewed; the status of each is in the PLAN.md
  Phase 3 table. Session 10 closed 3.8 C-4 and C-9, 3.6 C-16, 3.4 C-16 / C-18 / C-5, and
  decided 3.2 C-10 (documented). The area files' "Open:" lines are the full list of leftovers.
- Phase 1: 1.8 done (bindings under `PYCAUSET_WERROR`, ruff E/F/I/UP gated in CI).
- Phase 6 (speed): 6.5, 6.6 and 6.0 (Linux) done. `benchmarks/parity.py` (session 10, on
  scipy-openblas64): 9 of 12 rows at parity; below: dot 0.40x, matmul 0.84-1.2x (noisy), save
  0.67-0.81x (the crash-safe write; varies with the disk).
- Tooling added in session 10: `tools/gen_stub.py` (the stub's classes from the bindings; run it
  after a binding change), `tests/engine/test_typing.py` (stubtest + mypy), the isort rule
  "pycauset before NumPy".
- Tried and reverted (do not retry as is): 2,048-element dot blocks; a spinning thread pool
  (PLAN 6.2 records why); MADV_HUGEPAGE for heap blocks below 32 MiB (slower `A + B`, PLAN 6.6).
- Lazy views over causal bits (session 10, PLAN L1 / L2; RESTRUCTURE §3.1 item 13): `k * C`,
  `C / k`, `C ± cI` (`BitScaledMatrix`), `C ± C.T`, their real multiples and `K - K.T`
  (`BitClosure<int32 | double>`), with the common `BitView` interface. Values are the eager
  ones bit for bit (each view stores the eager result's cell values). Lazy-only views carry
  `PersistentObject::view_origin`. Matvec / vecmat / `eigvals_arnoldi` and integer sums read the
  bits; `eigvals_skew` / `eig_skew` are dense solves (documented; a top-k solver is a lead in
  PLAN L2).
- Randomized and table tests (session 10): `test_lazy_sweep.py` (lazy == eager on 4,000 random
  expressions), `test_numpy_sweep.py` (matrix and vector compositions and their linear algebra
  against NumPy, in RAM and file-backed; the causal matrix against NumPy with C as int32; integer
  boundaries) and `test_round_trips.py` (save / load, pickle, copy of 27 kinds). They found real
  bugs (F-143, F-145, the lazy-contract class breaks, norms skipping nan, ...); extend them when
  adding an operation, a view or a structure. Exploratory sweeps run but not kept as tests
  (block matrices, special values, shapes, assignment, error classes) are clean apart from the
  documented rules and F-144 (open, low: inf inputs to inv / solve / complex det).
- Bitwise and comparison speed (session 10, after their structure rules): scalar forms read the
  matrix in its own dtype (`math/TileRead.hpp`), structured results are computed over the packed
  storage (`bitwise_packed`), and closures / cast views materialize row by row. Atlas timing of
  & | ^ medians 2.1-2.2x NumPy. A subset timing run (`python -m tests.atlas.timing and`) needs
  `review/atlas/timing.json` from a full run, otherwise it rewrites TIMING.md with the subset
  only (the json is not committed): regenerate TIMING.md from a full run only.
- **Value bounds (PLAN F1, session 10):** integer arithmetic no longer wraps (maintainer
  decision). Built: `extremes` (pc.max / pc.min / value_bounds, a derived value), the bounds
  dtype for + - * (arrays, scalars), -A, products, uint64 with signed (F-035b), C @ C in int8 /
  int16; the Python oracle `tests/value_bounds.py`; the sweep `test_value_bounds.py`; the page
  guides/Value Bounds.md. Left in PLAN F1. **Speed (session 11):** TIMING.md regenerated (a full run late in session
  11, then eq / lt / add / sub / mul / div, then max / min / add / sub / mul and the scalar adds, then matvec / vecmat, then the closure rules): 5,649 of 14,321 cells below 0.9x (6,466 at
  the start of the session's causal-set speed work, 6,616 before the dot / min-max work). Open, in order (max / min of structured classes: done late in session 11,
  median 1.45x): matvec / vecmat (median 0.45x;
  session 11: dense float / complex with any view is one ?gemv, complex at parity, conjugated
  views 7-15x faster than NumPy's copy; left: Hermitian / skew-Hermitian 0.03x, bool dense 0.02x,
  integer dense ~0.4x, symmetric / triangular 0.3-0.46x. The packed kernel (`packed` in
  CpuSolver::matrix_vector_multiply) reads float64 / complex128 storage only: float32 / complex64
  structured matvec writes the matrix out (complex64 Hermitian 0.92 ms vs NumPy 0.13); running
  them through the double kernel's row reader was slower (4.4 ms, session 11): template the
  packed kernel on the storage type);
  comparisons (session 11: two plain dense operands of one dtype compare in it, bool word by
  word, results packed eight per multiply: int8 a == b 3.9 -> 0.095 ms, NumPy 0.15; bool 4.7 ->
  0.013, NumPy 0.09; an integer scalar that fits compares in the dtype: int8 A >= 2 0.22 -> 0.086,
  NumPy 0.082);
  integer + - * cold (each call scans its operands' extremes: int8 0.45x, int32 0.6x with the cache
  off, as the harness runs; results could record measured extremes, PLAN F1.2). Not separate items:
  the float64 / complex64 `dot` gaps are mid-size only (n = 2^20: parity; n = 147,456: 48 vs 9
  us) and are the pool's wake-up latency (PLAN 6.2; session 11 retried letting `dot` hand its 18
  blocks to the pool: 48 -> 63 us, reverted).
- **Late session 11 (overnight run; LOG.md has each item with numbers):** build time cut (the
  four template-heavy units split: clean build 45 -> 11 min with `tools/build.sh`, every unit
  <= 2.35 GB, CI builds in parallel again; the core stripped, 136 -> 68 MB); vectors parallel and
  read in place; bounded integer widening without copies; real `conj()` sets no flag; bool
  symmetric / diagonal paths; cast views read from bits; structured and symmetric-family scalar
  comparisons in their structure; complex symmetric-family matvec fused, the packed matvec one
  fused pass for every layout with an AVX2 copy; packed Frobenius norms; principal windows in
  bulk; v @ C by rows; diagonal reads strided. Open from it: complex32 matvec (done late:
  rows converted and dotted in L1; the bulk F16C converter, `halves_to_floats` /
  `floats_to_halves` in CpuKernelsCommon, now serves the element-wise, scalar and view paths
  too; other half paths can adopt it), strided
  windows (done late: 6.3 ms), the Python IO-trace wrapper's ~3 us per
  traced call (F-100's contract: always on), dense bit kernels against AVX2 float gemv (v @ C
  0.78x at 10% density).
- **Causal-set hot paths (PLAN 6.7, session 11; maintainer: the most-used causal-set operations
  go well beyond NumPy, rare combinations stay correct).** Three panels against NumPy at n = 4000
  / 2000 (scripts in the LOG entries' spirit: time pc vs the NumPy float32 / int32 / float64
  route). Done: sprinkling (vectorised, parallel), comparisons / bit ops / sums of causal
  matrices and transposes, `C +- C.T` write-out, longest_chain / layers (native, any labelling),
  slicing and window copies, bool export / import, float triangle products (?trmm), triangular
  inverse (?trtri), `compute_k` (one ?trtri), K_R end to end 2x NumPy, `C * 2 + 1` 2.4x
  (late session 11). Below NumPy in the panels: none. Eigensolvers on Pauli-Jordan operators: at
  parity (the same zheevd); beyond it needs a real skew-symmetric reduction (PLAN 6.7). TIMING.md
  regenerated from a full run late in session 11: 4,316 of 14,321 cells below 0.9x (4,577,
  4,738 and 4,942 the runs before, 5,554 at the start of the overnight run). Fixed after that run: complex32 element-wise
  (plain, views, scalars: F16C spans, and tiles_and_spans ran 1024-row matrices on one thread),
  identity / diagonal fills, unit-vector reductions, integer matvec (exact in float64); after
  the 4,577 run: compare by tiled wide reads, half storage in the row reader by F16C spans,
  tiled half scalar ops for every operand, unit vectors under element-wise ops and dot (one-hot
  proxies); after it (session 12, LOG.md has each with numbers): trace / diagonal readers (bit
  words, diagonal storage, bulk half rounding; the IO trace's bookkeeping in one native call),
  complex32 matvec / vecmat kernels (interleaved F16C dot, column blocks), complex32 structured
  element-wise results keep their structure, symmetric rows with per-call signs and widened
  storage, grouped packed extremes, bool extremes by word scan, chunked complex / half vector
  sums, widened scalar ops on triangles, scaled symmetric compare pairs, half scalar ops on
  views, and scalar ops that vectorize (apply_span's loop bound was aliased by int8 stores).
  Sanitizers: three int128 overflows fixed; a local UBSan build runs the suite clean, and CI's
  ASan + UBSan passed on 12a14e5. Full timing at the end of session 12: 3,768 of 14,321 cells
  below 0.9x (73.7% at or above; median 1.57x). Left: trace / diagonal (~1-2 us of Python layers over
  NumPy's view: the wrappers and the always-on IO trace), integer dot
  with unit vectors (the result dtype depends on n, so no proxy), unit-vector comparisons (a bit
  result: the proxy fill would write words), widening integer ops on triangles and the packed
  element-wise kernel (symmetric rows widen since session 12), result allocation (a reused heap
  block can still fault when glibc trims it: the same call varies 2-5x on this host), bool matvec (NumPy's bool @ bool is an OR with early exit, not a count: not
  comparable), complex32 matmul / matvec (at the conversion floor: ~2x NumPy's complex64),
  closures with dense float results (X / Y of two C + C^T: 6 ms vs 1.5; a 64 x 64 bit-block
  table kernel would do it) and sums / norms of float-scaled closures (a count formula would,
  with its own rounding: decide first). Causal
  matvec: byte tables (late session 11), at NumPy's float32 gemv level at n = 4000 and ~1.8x
  past it at n = 8000; a SIMD table gather is the next step if it matters. Bit products: word-
  range overlaps and the symmetric M M^T (C.T @ C, C @ C.T 3-4x NumPy at n = 4000; the int32
  result's page faults are most of what is left); norm(C) from the popcount. Panel at n = 4000
  below NumPy: np.asarray(C) 0.89x (an export, about at parity).
- **Windows run (done; `windows-testing` merged into this branch in session 11):**
  MSVC builds and the suites pass on it (6,845 / 6,743, 0 failed); `review/WINDOWS_RUN.md` has
  everything. Rules for new code from it: use `pycauset::int128` / `uint128` and `add_overflow`
  / `mul_overflow` (core/Int128.hpp), never `__int128` or `__builtin_*_overflow`; no
  function-local statics in inline header functions for process-wide state (one copy per DLL on
  Windows: define them in a .cpp, as core/ProcessState.cpp); data shared across the DLL boundary
  needs `PYCAUSET_CORE_DATA`; a `target("avx2")` loop is compiled out under MSVC (measure, and
  write intrinsics if it matters, as add_bits_avx2); OpenBLAS runs on the physical cores
  (`blas_threads()`), the engine's pool on every logical CPU. Open from it: NumPy 2.5 raises for
  SVD of an infinity (follow it or not), and a Linux / macOS `pip install .` probably cannot
  find scipy-openblas64's library at run time (WINDOWS_RUN.md section 6: fixed for Windows).
- Persistence: object-valued derived results (inverse, eigenvectors, factorizations) are saved
  as container sections (PLAN D.4). The atlas test also fails on generic / NumPy paths (C.5).

## 7. Work queue, in this order
1. ~~3.8 C-4, the rest~~ (done, session 10).
2. ~~3.6 C-16, the rest~~ (done, session 10; one open note on float symmetric `materialize`
   in the area file).
3. ~~3.4 C-16 and the GIL / BLAS / factor-assert lines~~ (done, session 10). Left in 3.4: the
   duplicated include blocks of the Cpu*.cpp files (cosmetic) and C-15's AVX2 copies.
4. ~~3.2 C-10~~ (decided, session 10: documented; RESTRUCTURE §3.1 item 13).
5. ~~3.8 C-9~~ (done, session 10: `tools/gen_stub.py`, `tests/engine/test_typing.py`). After a
   binding change, regenerate the stub (CLAUDE.md).
6. ~~PLAN 1.8~~ (done, session 10: bindings under `PYCAUSET_WERROR`; ruff E/F/I/UP gated).
7. **Phase 6:** ~~6.6~~ (done, session 10), ~~6.0~~ (done on Linux, session 10: the engine links the
   pinned scipy-openblas64; the maintainer's decision and the **Windows / macOS / CI to-do list**
   are in `review/features/ONE_OPENBLAS.md`: do that list first when a Windows or Mac machine or
   the CI matrix is available), 6.2 (thread pool: the race fixed and OpenMP gone, session 10; what is left is optional, PLAN
   6.2), 6.4
   (out-of-core benchmark on a real disk).
8. Then the remaining PLAN phases: ~~4.1e~~ and ~~F-142~~ (done, session 10); Phase L: L1's
   integer views now cover diagonals and vectors (session 10), L2's float-factor closures are
   views (session 10: `0.5 * (C - C.T)` keeps only C's bits), L1's cast views of causal
   matrices too (`0.5 * C`, `BitScaledMatrix`; PLAN L1 lists what is left) and L2's diagonal
   shift of causal matrices (`I - C`). Done in session 10 besides: PLAN D.4 (derived results
   saved as container sections), C.5 / N.4 (the atlas test fails on generic and NumPy paths too).
9. **Phase F1 (value bounds), in progress (sessions 10-11):** taken before the L1 / L2 leftovers
   once the maintainer answered RESTRUCTURE §3.2 C (PLAN's feature order is L1 -> L2 -> F1 -> L3;
   the leftovers are optional). Done: F1.1, F1.4 (but `C + C.T` below int32), F1.6, most of F1.3
   and F1.5, F1.2 (session 11: + - * of two arrays measure their extremes while writing, so a chain
   scans its inputs once). Session 12: `C + C.T` and bool counts in int8 (F1.4b, int8 / int16 /
   int32 closures and cast views). **Next:** close F1: what is left is optional (an explicit
   `dtype=` for NumPy's wrapping, dropped for R1; products / imports recording their extremes).
   Then item 10.
10. Then, in PLAN order: the L1 / L2 leftovers (session 11: complex closures done, the Pauli-Jordan
   operator over C's bits; the shifts of other matrices and the cast views of dense integer matrices
   deferred, low payoff, PLAN Phase L); ~~Phase 4 cleanup~~ (4.1, 4.2, 4.4 done, session 11); ~~L3~~ (lazy products, session 11; L3.2 / L3.4
   measured and not adopted); ~~5.2~~ (API pages from docstrings, session 11). The open
   speed items (§6) belong to C.3 / 6.1 and are worked between them when a change touches them.
11. Not doable from this container: 6.4 (out-of-core benchmark on a real disk) and the macOS run
   (ONE_OPENBLAS.md's to-do; the Linux source-install fix mirrors to macOS untested).

## 8. For the maintainer, not the agent
- **Decided (maintainer, session 12; all six done, see LOG.md):**
  1. Structural zeros under an infinite / nan view are 0 everywhere (export, `M[i, j]`,
     comparisons too, as the structured results already are): 0 times anything is 0 for a
     structural zero. A documented deviation from NumPy (it keeps the classes and dtypes small).
  2. The IO trace (`pc.last_io_trace`, F-100) is off by default, switched on by a function
     (`pc.set_io_trace(True)`): it is only a record of the last named call, and it was ~45-55% of
     a small named call (pc.trace / pc.matmul of 4 x 4). Operators were never traced.
  3. PLAN L4 (derived-value algebra): allowed, also through several operations (eigvals(k A) from
     eigvals(A), det(k A) = k^n det(A), trace(A.T) = trace(A), ...) whenever deriving is cheaper
     than computing; the possible last-digits difference documented per quantity.
  4. A memory pool for result buffers, configurable in size (0 turns it off): freed blocks kept
     for the next result of the size, so repeated work does not pay fresh page faults.
  5. Sums / norms of float-scaled closures by the count formula (not bit-identical to NumPy's
     summation order).
  6. Port the PyPI release guards from `archive/repo-assessment-2026-11` (NEXT section 1).
  Also (PLAN F1.4b, agreed direction): bool counting results below int32 (bool + bool is int8).
- **Question (session 11; answered session 12, above: allowed), PLAN L4 (derived-value algebra):** the derived-value cache is keyed on
  the exact view, so a cached answer is bit-identical to recomputing it. L4 would answer
  `eigvals(k * A)` as `k * eigvals(A)`, `trace(A.T)` as `trace(A)`, `det(k * A)` as `k^n det(A)`
  from A's cached entry: one rounding away from recomputing (the original D design allowed that;
  it was tightened to exact keys in session 9). Exact-only rules (integer factors, powers of two)
  would not cover the main case, Pauli-Jordan studies under different scaling conventions. Allow
  the one-rounding answers (documented per quantity), or keep the cache bit-exact? L4 waits on it.
- **Decided (maintainer, session 11):** speed priorities: the operations causal-set work uses most
  go well beyond parity, rare combinations stay correct at lower priority (PLAN 6.7). Efficient
  sprinkling into the Minkowski diamond is R1 ("how can I work with causal sets if I can't create
  them"). The causal-matrix operations that miss the fast paths get them. The explicit `dtype=`
  for NumPy's integer wrapping is dropped for R1. N.1b (the shared normaliser) stays: the fastest
  design, even if it takes longer.
- **Decided (maintainer, session 11):** the Python `get_element_as_double` /
  `get_element_as_complex` accessors (duplicates of `A[i, j]`) are removed. `A.seed` / `A.scalar`
  stay documented.
- **Decided (maintainer, session 10):** follow NumPy for `diag` / `diagonal` (done: `pc.diag(v)`
  builds, `pc.diagonal(A, offset)` extracts); `CausalSet.links()` returns the PyCauset matrix
  (done).
- **User-visible changes of session 10's later work** (each toward NumPy or the structure rule;
  say if one should go): a principal window of a structured matrix keeps the structure
  (`C[2:5, 2:5]` of a causal matrix is a causal matrix); lazy views over causal bits (`0.5 * C`,
  `I - C`, `0.5 * (C - C.T)` keep only C's bits); `v.T` (shape (1, n)) is indexed as a (1, n)
  array (`v.T[0]` is the whole row); exceptions as NumPy's (the export guard's MemoryError, `-B`
  of a bool matrix TypeError, non-square input to square-only functions LinAlgError); 8 / 16-bit
  integer division (float32) warns as documented; `debug_mode` logs `pc.matmul`, not `@`;
  `pc.sum(x, axis=)` and the ndarray methods `sum`, `mean`, `any`, `all`, `astype`, `copy`,
  `dot`, `tolist` (NumPy's functions now call them: `np.mean(A)`); bitwise `& | ^` and
  comparisons keep the structure their zero pattern implies (`(C @ C) > 0` is a bool triangle).
- **Value bounds (PLAN F1), maintainer's direction (session 10):** no silent wrapping. Results are
  exact: the dtype is the smallest integer type the value bounds prove holds the result (bounds
  from the data at creation, carried through operations), so small dtypes stay small and widen
  only when the result could leave them. (Dropped for R1, session 11: an explicit `dtype=` on pc.add /
  subtract / multiply to ask for NumPy's wrapping.) Past int64:
  OverflowError (maintainer). RESTRUCTURE §3.2 C records it.
- Windows run: `pytest tests/engine tests/blockmatrix`, `python benchmarks/parity.py`. Check
  that MSVC compiles (`__int128` is used in the integer kernels and will likely need
  replacing), FILE_SHARE_DELETE, the GIL release, the generational block saves, and the AVX2
  loops (MSVC takes the plain-loop path).
- `scripts/fakecg.sh` (a faked RAM budget for streaming tests) needs `unshare -m`.
