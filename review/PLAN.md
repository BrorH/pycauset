# Codebase Review & Health Overhaul: Master Plan

> **Session 13 (2026-12-03): `review/R1.md` now governs what is left.** This file keeps the
> phases' detail as reference. Where it disagrees with R1.md (order, scope, the speed target
> "0.9x NumPy on every cell", the open feature items now listed under R1.md §7), R1.md wins.

**Goal:** every line of PyCauset reviewed, every claim in the docs true, the
repository cleanly organized, and the engine "smooth as butter": no silent wrong
answers, no hangs, NumPy-compatible where it claims to be, fast where it claims to
be. Expected duration: weeks. Many agents, and the maintainer, will work on it.

**Scope:** everything (C++ engine, bindings, Python layer, physics suite, tests,
benchmarks, tools, build and CI, docs). **Out of scope:** GPU/CUDA work (on hold;
moves to `experimental/`, RESTRUCTURE §3.1) and new features.

**Physics for R1 (maintainer, 2026-11-27):** causal sets are R1 (the tools to create and
test with): `CausalSet` / `pc.causet`, sprinkling into the d-dimensional Minkowski diamond,
the order methods (links, chains, layers, intervals, past/future), Myrheim-Meyer, synthetic
orders, save/load, and lightweight plots (`pc.vis`; a later release is about visualization).
Fields and the rest of the spacetime library are parked in `experimental/physics`. No backwards compatibility (no users yet).

**Priority for R1 (maintainer, 2026-11-24):** the *engine*, meaning linear
algebra and "NumPy for causal sets". The physics suite is **deprioritized**: smoke
tests only, and fix glaring bugs if found, but no deep review or new spacetimes
until after R1.

**Companion strategies:** `TESTS.md` (new compact test suite) and `DEADCODE.md`
(dead-code program). Both run *through* the phases below.

**Order from here (2026-11-27, maintainer prompt, tech-lead decision):** the safety net now
exists (atlas: 88k cells, 0 wrong; both suites green), so cleanup comes *before* further speed
work and before any feature:
1. Phase 4 cleanup: 4.1 dead code B–D, 4.2 split the giant files, 4.8 silent-exception sweep,
   4.3 the Python patch stack, 4.7 one StreamingManager.
2. Phase 1 test health and 4.5 (retire the old suite).
3. Phase 5 documentation truth pass.
4. Then Phase 6 speed (open gaps in FINDINGS F-096/F-099) and the features D, L, F1.
Speed and features built on code that is about to be split or deleted get done twice.
Maintainer confirmed this order (2026-11-27), including F1 (value bounds) after speed work:
F1 is also the long-term answer to F-103 (storage at the minimal dtype becomes safe once
each op predicts its result range).

**How to use this file:** phases run roughly in order, but within a phase the work
items are independent and can be claimed by different agents. Claim an item by
writing your session/agent name next to it; tick it when it's merged. Record every
session in `LOG.md`. Record every issue in `FINDINGS.md`.

---

## Phase 0: Orientation & baseline  ✅ (session 1, 2026-11-24)
- [x] Build from source (pip and standalone CMake), record environment gotchas → `BASELINE.md`
- [x] Run the Python suite (799 pass / 34 skip) and the C++ gtests (6/6) → `BASELINE.md`
- [x] Architecture map of every moving part → `ARCHITECTURE.md`
- [x] File-level inventory with review checklist → `INVENTORY.md`
- [x] First probes: NumPy parity grid, NumPy-fallback detector, out-of-core
      consistency, doc-snippet runner → `review/probes/`
- [x] Lint and warnings baselines; ASan+UBSan build
- [x] Findings F-001 … F-024 → `FINDINGS.md`
- [x] Restructure proposal with open decisions → `RESTRUCTURE.md`
- [x] Technical decisions recorded (RESTRUCTURE §3.1)
- [x] **Maintainer answers the product questions** (all decided 2026-11-24; RESTRUCTURE §3.2 A-C) (RESTRUCTURE §3.2: R1 dtype and
      structure scope, bool semantics). Blocks only the scope pruning in Phase 4.
- [x] Dead-code tooling evaluated plus a coverage-based pipeline → `DEADCODE.md`
- [x] Test-suite redesign strategy plus redundancy measurement → `TESTS.md`
- [x] Full ASan+UBSan pass: no memory errors; 3 UB sites (F-006, F-025)

## Phase 1: Safety net = the NEW test suite core (see TESTS.md)
Rationale: the suite passes while F-001 (int scalar multiply is a no-op) exists, so
"green" doesn't mean "correct". Refactoring without a better net is unsafe.

- [~] **1.1 Test harness:** single `tests/conftest.py`; remove the 15 `sys.path`
      hacks (done: no sys.path edits left); run against an editable install (`pip install -e . --no-build-isolation`);
      stop copying `.so` files into `python/pycauset/` in CI (F-023). Session 9: CI and ASan run `pytest -o pythonpath=`
      against the installed package; the copy steps are gone (simulated here with the package
      outside the tree: same results; first GitHub run to watch).
      Session 11, first runs on main (the review branch never ran CI): failures fixed: (1) docs:
      `mkdocs build --strict -q` passes with warnings (`-q` hides them, strict counts none): the
      gate never ran; 72 warnings (code `[[...]]` read as wiki links, a removed page in the nav);
      fixed, gate without -q, the page generator refuses a non-link `[[`. (2) C++ job: no
      scipy-openblas64 installed. (3) Linux / ASan builds killed ("shutdown signal") by memory:
      parallel compiles of ~8-9 GB units; CMAKE_BUILD_PARALLEL_LEVEL 2 / 1. (4) macOS: Clang's
      FP contraction (FMA) changed results (sum of a scaled view inf instead of nan, dot
      compositions): `-ffp-contract=off`; ru_maxrss is bytes on macOS (a test's unit); lazy
      `B @ B` computed inside an element read held the GIL (other threads froze): the bindings
      give MemoryMapper a runner that releases it. Watch the next runs.
- [x] **1.2 C++ tests in CI:** all 9 gtests wired; `cpp-tests` job in `ci.yml` (session 2;
      first GitHub run still to be observed).
- [x] **1.3 Sanitizers on PRs:** `asan.yml` now runs ASan+UBSan (fatal) on pushes and PRs,
      over both suites. *TSan job still to do.*
- [x] **1.4 Remove stale skips** (F-009); every remaining skip must carry a reason
      plus a FINDINGS id. (Session 9: the old suite and its skips are gone; the new suite's
      only skips are the lazy-off markers and unsigned negation, each with its reason; the
      "NumPy rejects it" skip became an assertion that PyCauset raises too.)
- [~] **1.5 New-suite core** (TESTS.md §3.2), in progress: regressions, scalar ops and the
      dtype-pair conformance grid are done (session 2). Original item: `tests/conftest.py`, `tests/spec.py`,
      `engine/test_conformance.py`, `engine/test_invariants.py`, `engine/test_regressions.py`.
      Details of the grid: promote `review/probes/dtype_matrix_probe.py`
      into a parametrized pytest grid (dtype × op × structure × storage
      {RAM, disk}), asserting values **and** dtypes against NumPy. Initially
      `xfail(strict=True)` for known-open findings, so fixes flip them green.
- [x] **1.6 View-metadata invariants test** (`tests/engine/test_invariants.py`; session 9 added
      windows, conj / H views, Hermitian, scaled and transposed antisymmetric): for every matrix class, element access ==
      NumPy export == `sum` == matmul-with-identity, after each of {scale,
      transpose, conj, slice} (catches the F-001 class of bugs).
- [x] **1.7 Doc-snippet test in CI**: `tests/engine/test_doc_snippets.py` runs every page's
      Python (README, guides, API pages) in a temporary directory (session 9; the probe script
      it replaced is deleted).
- [x] **1.8 Warnings as errors** for our own code (`-Wall -Wextra -Werror` on
      `src/`, not `_deps`), after fixing F-020. Ruff in CI with the current baseline
      frozen (no new findings). Session 9: ruff pyflakes (F) clean and gated; the core library
      clean under -Wall -Wextra (GCC 13), option `PYCAUSET_WERROR` on in the Linux CI job.
      Session 10: the bindings under the same option (18 GCC 13 dangling-reference false
      positives: `PYCAUSET_PY_ONCE` results are held as `py::handle`; `NumpyLayout` has pybind11's
      hidden visibility). Ruff gates E, F, I, UP (line length 120): the import order puts
      pycauset in its own section before NumPy (31 files imported NumPy first), E402 / E702 /
      E741 / E731 ignored only where intended (pyproject per-file-ignores).
- [x] **1.9 Coverage measurement:** Python (`pytest-cov`) and C++ (`gcovr`) once,
      to find untested files and functions (session 9: both runs, results and triage in
      DEADCODE.md; Python 84% lines).

## Phase 1b: Dead code, Tier A (cheap, early; shrinks context for everything after)
- [x] Remove DEADCODE.md §4 Tier A items, batch 1 (session 1: 43 files, −832 lines)
- [x] Add Skylos and ruff-F to CI so new dead code is flagged on PRs (ruff-F done, session 9;
      Skylos session 11: `tools/check_dead_code.py` in the lint job, pinned 5.8.0; its one finding
      was causet.py's silent import fallbacks, now the package's native handle and NumPy)

## Phase 2: Critical correctness fixes
Each fix: regression test first (from Phase 1), then fix, then FINDINGS status.
- [x] F-024 eig/eig_skew results share `./_vals` (second call corrupts the first)
- [x] F-001 lazy scalar ignored for integer matrices (ScalarOps)
- [x] F-004 nested ParallelFor deadlock; F-005 exception-path use-after-free
- [x] F-006 signed-overflow UB in integer kernels (all widths, all ops)
- [x] F-025 null memcpy for empty objects
- [x] F-028 sampled overflow preflight removed (determinism policy)
- [x] F-002 operator coverage (`__neg__`, int `__rmul__`, `A - int`, uint64)
- [x] Skew/Arnoldi eigensolvers: Arnoldi rewritten on Spectra (F-030); both tested against NumPy
- [x] F-003 `cond` NumPy default norm, plus other "silently differs from NumPy" defaults
      (do a pass over every function's defaults against NumPy's signature)
- [ ] Anything Phase 1 grids surface (log as new F-ids)

## Phase 3: Deep line-by-line review, area by area
The "literal look at every piece of code". Each area gets a notes file
`review/areas/<area>.md` (template below) and its INVENTORY rows ticked. Order is by
risk: storage and object model first, since everything rests on them.

| # | area | files (see INVENTORY) | approx lines |
|---|---|---|---|
| 3.1 | Storage core: PersistentObject, MemoryMapper, MemoryGovernor, IOAccelerator, StorageUtils, SystemUtils **(reviewed; fixed F-120..F-125; C-12 kept by decision)** | `src/core`, `include/pycauset/core` | 2,300 |
| 3.2 | Object model: MatrixBase/VectorBase and every concrete type; view metadata; CoW **(reviewed; fixed F-117..F-119, F-126; C-14 fixed; C-10 open)** | `include/pycauset/{matrix,vector}`, `src/{matrix,vector}` | 3,600 |
| 3.3 | Factory & promotion: ObjectFactory, Promotion/Structure/MatrixType resolvers **(reviewed; F-130, F-133)** | `src/core` | 1,100 |
| 3.4 | Dispatch & CPU kernels: ComputeContext, AutoSolver, CpuDevice, **CpuSolver**, ParallelUtils, SIMD **(reviewed, F-137; mostly fixed; open: C-16 rest and the "Open:" lines in the area file)** | `src/compute` | 7,800 |
| 3.5 | Streaming / out-of-core **(reviewed: yes, mmap-only; the StreamingManager removed, F-135)** | | 1,000 |
| 3.6 | Math entry & expressions: LinearAlgebra.cpp, Eigen.cpp, expression templates, LazyMatrix **(reviewed, F-136; most fixed; open: C-16 rest, C-5 rest, C-14)** | `src/math`, `matrix/expression` | 1,900 |
| 3.7 | Bindings **(reviewed, F-140; fixed, session 9)** | `src/bindings*` | 7,300 |
| 3.8 | Python facade & glue: `__init__`, patching, properties, ops, factories, dtypes, lazy_allocation **(reviewed, F-138; fixed except C-22 in part: the `deps` injection)** | `python/pycauset` | 6,500 |
| 3.9 | Persistence & caches **(reviewed; F-129, F-131, F-132, F-134)** | | 2,300 |
| 3.10 | Block matrices: blockmatrix, submatrix_view, thunks, dense_python **(reviewed, F-139; fixed except C-11 prefetch and C-3 rest)** | | 1,200 |
| 3.11 | Physics: causet, spacetime, field, synthetic, Sprinkler.cpp, Spacetime.hpp **(post-R1; smoke tests only before)** | | 2,300 |
| 3.12 | Visualization: vis.py **(R1: lightweight plots only; reviewed and fixed, session 9, F-141)** | | 435 |
| 3.13 | Build, packaging, CI, release **(light pass, session 9)** | | 1,000 |
| 3.14 | Old tests: superseded by TESTS.md migration (no line-by-line review of old tests) | `tests/` | 16,700 |
| 3.15 | Benchmarks, demos, scripts, tools **(reviewed and fixed, session 9, F-141)** | | 2,200 |
| 3.16 | CUDA: **inventory only**, no review while on hold | `experimental/cuda` (moved, session 4) | 4,300 |

**Per-file review checklist** (copy into the area notes):
1. Purpose: can you say in one sentence what this file is for? Is it in the right place?
2. Liveness: check `review/deadcode/*_never_executed.txt`. Every never-executed
   function gets a verdict: keep + test, or delete (DEADCODE.md §6)
3. Correctness: view metadata (scalar/transposed/conjugated/offset) honoured;
   all dtypes handled or explicitly rejected; bounds and overflow; NaN/Inf; empty
   (0×n) and 1×1 shapes; non-square.
4. Out-of-core: does it work when operands are disk-backed? Does it materialize
   everything into RAM?
5. Errors: no silent `except: pass` or `catch (...) {}`; error messages say what to do.
6. Concurrency: shared state, singletons, thread pools, GIL release.
7. Performance: obvious waste (copies, per-element virtual calls, Python loops over N²).
8. Duplication: same logic elsewhere? (record for Phase 4)
9. Docs: is it in ARCHITECTURE.md? Do the internals/user docs describe it correctly?
10. Tests: which tests cover it? Is there a gap?

## Phase C: Operation atlas (maintainer request, session 7; design in `features/ATLAS.md`) ⟵ NEXT
Every operation × dtype × structure × view × storage, checked against NumPy and classified as
fast / written-out / generic / numpy-fallback / unsupported, with timings. Generated report
(`review/atlas/ATLAS.md`) + CI tests. Stops the "found one more slow or wrong combination"
cycle by finding all of them at once. Runs before the remaining Phase 4 items, which then
work from the report.
- [x] C.1 Instrumentation (session 8): counted element accessors (`access_counter`, NVI
      wrappers over the `element_*` virtuals), per-operation kernel log
      (`debug_trace::start_log`), NumPy export counter (`export_guard.export_count`).
      Kernel traces are completed lazily: the report lists ops with no trace.
- [x] C.2 Enumerator, oracle, classifier: `tests/atlas/atlas.py` + `report.py` (58,935 cells,
      26 s, deterministic). Runs found F-064..F-079, all fixed: **0 wrong cells** (session 8).
- [~] C.3 Timing pass: `tests/atlas/timing.py` → `review/atlas/TIMING.md` (fast cells, RAM,
      views plain/T/scaled_float/conj; n = 1024 for O(n²), 384 for O(n³), vectors 1M; lazy
      off while timing; per-call overhead table). First run found F-081 (stale caches) and
      F-083 (fast ≠ NumPy speed). Open: wire the ≥ 0.9× NumPy target into the report as a
      gate per operation once the N.2 converter lands.
- [x] C.4 CI: `tests/atlas/test_atlas.py` (fails on any ✗, harness error, or regression vs the
      committed `review/atlas/atlas.json.gz`; KNOWN_GAPS empty). `support_matrix.py` and
      `tools/check_support_matrix.py` are deleted (checked session 10); the one probe left,
      `review/probes/view_semantics_probe.py`, is LAZY.md's view probe.
- [x] C.5 Work the report down (no ✗ cells; no engine NumPy fallbacks; `generic` only where
      documented). Session 10: 0 ✗, 0 NumPy, 0 generic (the last two generic cells, a float64
      closure's matvec reading its vector per element, fixed); the atlas test now also fails on a
      generic or NumPy path (`KNOWN_SLOW`, empty). Baseline regenerated: 14,771 cells that were
      "unavailable" (windows of structured classes, complex_float16 views) are available.

## Phase N: Normalise at the boundary (session 8; maintainer-approved; a core goal of the review)
Maintainer, session 8: much of the code was AI-generated over about a year, feature on top of
feature without the features being integrated with each other; integrating them ("compounding")
is one of the reasons for this review. Phase N is that work for the operation layer; the same
lens applies to every area (one mechanism instead of N parallel special cases).
Root cause of F-043..F-075 (see LOG session 8): kernels are chosen by one property (dtype or
class) and silently assume others (dense storage, no transpose/conjugation/factor/window,
upper orientation); view flags are optional for every reader; rules are re-implemented in
several places; Python wraps engine calls in silent fallbacks. Cure, mechanism not cells:
- [ ] N.1 Every kernel declares what it accepts (dtype set, structure, "plain" or which flags
      it honours). One entry function per operation normalises any other operand
      (`write_out` / `to_dense` / cast) before dispatch; kernels assert their contract.
      Delete the ad-hoc per-branch guards and the branches the normaliser makes redundant.
      Done: matmul (F-080: 5 rules + 4 kernel contracts replace ~25 front branches and 9
      device fallbacks; atlas matmul 847/847 fast). Next by atlas generic count: norm (674),
      element-wise div/mul/add/sub, scalar ops (~2,600 together), matvec/vecmat (957), neg,
      export/save_load, sum, invert, matrix_power.
- [~] N.2 One definition of view semantics (value = conj(raw · factor), windows, transpose)
      in one header; every reader goes through it or through normalisation. Done (F-084):
      `math/ViewRead.hpp` + typed readers per class behind every conversion. Open: windows of
      structured classes (their `get` ignores windows), the bit dense `get` window bug class,
      and moving the remaining private readers (N.1b list) onto it. Original plan:
      one typed converter `to_dense(any operand, dtype)` with a typed reader per structure
      (dense, triangular, symmetric/antisymmetric, diagonal, identity, float16/complex16
      storage) and the view applied once, no per-element virtual call. Every normaliser uses
      it, so a new structure or view is taught in one place and every op is correct with it
      (fast once a kernel reads it natively). Measured need: F-083 (b); matmul's 290 generic
      cells are all conversions.
- [ ] N.1b Generalise the matmul normaliser into a shared, declarative one (operation =
      contract + plain-dense kernel + optional structure rules), then the ops that still have
      private element readers (atlas generic after N.2): norm 674 (done, F-085: 11 left), div 564, vecmat 511,
      det/slogdet 457 each, matvec 446, mul/sub/add ~250 each, export 187, save_load 172,
      sum 145, add/rsub scalar 129 each. Rewrite `protocols/Adding Operations.md` around it.
      Design (session 11): `review/features/NORMALISER.md` (contracts as data, one `normalise`
      choosing the cheapest conversion, operations as rule + kernel lists; migration order:
      element-wise, comparisons / bitwise, scalar ops, reductions, matvec, then the protocol).
      Done (session 11): step 1 (element-wise: `rows_operand`, kernel contracts, no per-element
      fallback), step 2 (comparisons: normaliser with exact dtype widening, symmetric and closure
      pairs), step 3 (scalar ops: bool symmetric class kept, stored rows, long rows in spans),
      step 5 (single-precision structured matvec on the packed kernel) and step 6 (the protocol).
      Step 4 (reductions) done in session 11 except the int8 bool counting below: structured
      extremes from stored rows, closure and cast-view rules, complex vectors in flat parallel
      chunks through the view, conjugated complex dots on ?dotc.
- [~] N.6 Per-call overhead (session 11: diagonal reads strided, trace 6.1 -> 2.4 µs native; the
      Python IO-trace wrapper still costs ~3 µs per traced call, which F-100's always-on contract
      fixes; making it opt-in is the maintainer's call) (F-083 a; F-096: `a + b` 29 -> 1.9 µs, `a @ b` 49 -> 2.8 µs;
      remaining in `pc.matmul`'s Python layer and the operator wrappers). Original item:: 30-50 µs per `+` / `@` vs NumPy's 0.3-0.7 µs; profile
      the Python wrapper stack (monkeypatches, property patches, io traces) and cut it.
- [x] N.7 Row readers for every class (the speed half of N.2). Done (F-094, F-095): typed
      `read_rows`/`read_diagonal` for every class; det/sum/trace/export/element-wise/bool
      write-out on them; matvec/vecmat through matmul. Session 9 (F-115): bulk stored-value
      reads (`math/RawRows.hpp`) for dense (windows, transposes), triangular, symmetric
      family, diagonal, bit, complex_float16 and closure storage; the atlas has no generic
      per-element cell left (1,556 at the start of N.7). Structured windows read per element
      by design (no class has a window layout).
      Original item:: extend `StridedReader`
      (row-at-a-time, typed, `view_value`) from dense storage to every class through
      `visit_matrix` (packed triangular/symmetric rows are contiguous). Element-wise ops
      (dense and structured results) read rows only; delete `exact_int_reader` and the
      virtual fallback in `binary_op_impl`. Timing pass: typed per-element `get` paths run at
      0.3-0.6x NumPy; contiguous rows are what NumPy-speed needs. Also fold ViewRead.cpp's
      dynamic_cast chain into `visit_matrix` (one dispatch mechanism).
- [x] C.3b Timing harness: integer operands overflow at timing size (values 1-4, n = 384) and
      the int8 linalg recipe adds n to the diagonal; use small values at timing size. (Session
      9: integer linalg operands are sparse 0/1 + 3I; `outer` times n-element vectors, an
      n^2-element pair asked NumPy for terabytes. The 390 error cells were these.)
- [x] N.5 Structure × dtype completeness (all eight steps done) (maintainer, session 8: "the heart of PyCauset:
      specialised matrix types for every occasion"; complex symmetric and Hermitian are
      different and both supported as separate flags). Steps, each gated by the atlas
      (new combinations turn from "unavailable" into live cells automatically):
  - [x] N.5.1 One catalogue: a single constexpr predicate of which (structure, dtype) exist
        and a single class map; ObjectFactory, visit_matrix, open_storage (load) and the
        constructor bindings all consult it (today three hand-kept tables).
  - [x] N.5.2 Diagonal and identity for float16, float32, complex64, complex128.
  - [x] N.5.3 Triangular, symmetric, antisymmetric for complex64/complex128.
  - [x] N.5.4 Hermitian and skew-Hermitian (A = Aᴴ, A = -Aᴴ) as flags on the symmetric class
        (as antisymmetric is): packed upper triangle, lower read as conj(±upper), real
        (resp. imaginary) diagonal enforced on set. Complex dtypes only (for real dtypes they
        are symmetric/antisymmetric). Atlas structures `hermitian`, `skew_hermitian`.
  - [x] N.5.5 complex_float16 structured classes: an interleaved `complex_half` element
        type (pair of float16) for TriangularMatrix/Symmetric/Diagonal/Identity<T>.
  - [x] N.5.6 Bit triangular with diagonal (packed rows of n - i bits).
  - [x] N.5.7 UnitVector for every dtype.
  - [x] N.5.8 `Adding Types.md` rewritten around the catalogue (what a new structure or
        dtype must provide: class template, catalogue entry, typed get/set, view reader,
        persistence layout, atlas entry).
- [x] N.3 No silent fallbacks (F-090, F-091): every linear-algebra and vector-product entry
      runs in the engine for every dtype, structure and view; `_internal/ops.py` makes no
      NumPy computation (it imports array-likes only). Pattern: one engine entry that
      normalises to dense in the LAPACK dtype (`to_dense` + `solve_dtype`) and one templated
      LAPACK kernel for float32/float64/complex64/complex128 (`compute/cpu/CpuLinalg.cpp`).
  - [x] N.3b The "properties" layer removed entirely (maintainer decision, session 8: no
        flags, no user notes; F-092). Structure is the class; computed metadata is phase D.
- [x] N.4 The atlas CI gate proves it: the ✗ count must reach 0 and stay there. (It is 0;
      `tests/atlas/test_atlas.py` fails on any ✗, and since session 10 on generic / NumPy paths.)

## Phase 4: Structural cleanup (after the RESTRUCTURE decisions)
Behaviour-preserving moves in their own commits, then logic consolidation.
- [x] 4.0 CUDA moved to `experimental/cuda` (code, bindings, `pycauset.cuda`, GPU tests, docs,
      `[gpu]` extra). Dormant core hooks listed in `experimental/cuda/README.md`.
- [x] 4.1 Dead code Tiers B–D (DEADCODE.md) and debug leftovers (F-019). Session 11: coverage
      passes over Python and C++ (91 of 1,412 C++ functions never run, each triaged in DEADCODE.md
      "Session 11": removed, now tested, kept by design, or interface members); F-019 fixed earlier.
  - session 9: tool re-run (vulture, cppcheck). Removed 4 Python + 20 C++ dead helpers and the
    uncalled device methods inverse / multiply_scalar / preferred_precision with their
    CPU, AutoSolver and CUDA implementations (~900 lines). Still open: the C++ coverage run
    (runtime never-executed list). (`_safe_rows_cols`: one definition, `coercion.safe_rows_cols`,
    imported by the others; checked session 10.)
- [x] 4.1b Remove `precision_mode` / `set_precision_mode` / `get_precision_mode` end to end
      (code, C++ mode, docs, tests); update the under-promotion warning text
- [x] 4.1d (now tracked by the atlas, Phase C) Dtype matrix completeness: every one of the 16 dtypes works with every other
      in every op of the spec table (the conformance grid is the gate). Session 5: structured
      results (triangular/symmetric/antisymmetric/diagonal) for every real dtype the factory
      instantiates (was int32/float64 only). Gaps left: diagonal/identity float16/float32,
      complex structured storage. Session 9: closed (N.5); the atlas's 103 "unsupported"
      cells are all deliberate raises (integer matmul overflow raises where NumPy wraps;
      signed x uint64 raises, F-035b).
- [x] 4.1e Fold `ComplexFloat16Matrix/Vector` into the generic templates (session 10). Dense
      complex_float16 is `DenseMatrix<complex_half>` / `DenseVector<complex_half>`, interleaved
      like every structured complex_float16 class; the two hand-written classes (279 lines), the
      `complex_float16_marker` / `structured_element_t` indirection and the plane code paths
      (element-wise, convert, RawRows, export, indexing) are gone. Saved complex_float16 files
      changed layout (pre-alpha). The atlas caught three places that relied on the old class's
      complex128 accessors (window gathers, a unit vector's row, `element_as_double`): fixed.
      Element-wise on two plain operands has a direct path: 1024^2 `m + n` 9.7 -> 6-8 ms,
      `m * n` 10.5 -> 7.6-9.4 ms; casts and `@` within noise. `test_4_1e_complex_float16_is_one_generic_class`.
      Found on the way: F-142 (slow complex_float16 import from complex64).
- [x] 4.1c bit/bool arithmetic = integer counting everywhere (RESTRUCTURE §3.2 B, F-013).
      Checked session 9: + - @ and scalar products count in int32, * is AND (the 0/1
      product), unary minus raises as in NumPy; documented in DType System section 6.
- [x] 4.2 Split CpuSolver.cpp, bind_matrix.cpp and `__init__.py` (pure moves). Session 9:
      bind_matrix.cpp 1769 -> 1043 lines (indexing into `src/bindings/matrix_indexing.hpp`);
      CpuSolver.cpp is 864 lines after the earlier kernel-file splits; `__init__.py` waits for
      4.4 (its wrappers need `_OPS_DEPS`, a module split there is a circular import).
  - session 11: ScalarOps.cpp (1,504) -> ScalarOps.cpp (1,086: kernels, views, entry points) +
    Conversions.cpp (469: convert, write_out, pack_as, has_structure, diagonal_from_vector; the
    exact multiply-by-one shared through the internal `src/math/ScalarOpsDetail.hpp`).
    LinearAlgebra.cpp (1,969) -> LinearAlgebra.cpp (1,378: element-wise, vectors, matvec,
    matmul) + Decompositions.cpp (645: LAPACK solvers, eigen, norms, rank, pinv, compute_k).
    Pure moves. `__init__.py` (1,609 -> ~330 lines, a facade): its functions moved unchanged to
    `_internal/api/` (settings, construct, compute, io, methods, plots); `_internal/context.py`
    loads the extension and builds the shared objects; `_internal/debug.py` reads `pc.debug_mode`
    at each call (the module-globals obstacle). Public surface identical (`__all__`, signatures,
    stub). `test_phase_4_2_init_is_a_facade`.
  - session 9: CpuSolver.cpp (2,574 lines) -> CpuMatmul.cpp, CpuElementwise.cpp,
    CpuIterative.cpp, CpuSolver.cpp (vector ops, norms, svd, solve) + internal
    CpuKernelsCommon.hpp. bind_matrix.cpp 2,268 -> 1,784 lines: the NumPy importer shared
    with bind_vector.cpp (numpy_import.hpp; bind_vector's copy had diverged). Open: the
    indexing section of bind_matrix.cpp; `__init__.py`, which is not a pure move (its
    functions read module globals such as `debug_mode`): do it with 4.3/4.4.
- [x] 4.3 Single source of truth for operators and properties (RESTRUCTURE §3.1 items 1–2); delete the monkeypatch stack
  - session 10, closed: the last Python operator patch (a debug-mode timer wrapped around every
    class's `__matmul__`, 0.1 us per product) is gone; `pc.matmul` writes the debug line.
    Properties: the layer is removed (N.3b, structure is the class). `__iadd__`: `+=` rebinds by
    decision (F-086), documented in the Matrix Guide.
  - session 7: matrix `+ - * /` (and reflected) are one binding path (`matrix_arith`); vectors
    reuse the matrix machinery (F-058). Open: properties, `__iadd__`, the Python patch stack.
  - session 9, design for the patch stack (`_internal/patching.py` + `track_matrix` /
    `mark_temporary_if_auto` threaded through ops.py, matrix_api.py, `__init__.py`):
    * It wraps 9 fixed methods per class to "register" results; `@`, `/`, `+=`, reflected ops
      and every `pc.*` function not in ops.py are not wrapped, so tracking is partial anyway.
    * Temporary marking is redundant: the engine marks every file it creates (`*.tmp`, from
      `make_unique_storage_file`) temporary itself (`PersistentObject` ctor). The Python rule
      ("under the storage root -> temporary") would also delete a user's own non-.tmp file
      saved there.
    * Tracking feeds two things: the `set_backing_dir` "live matrices" warning (which fires for
      `pc.TriangularMatrix(...)` but not for `pc.matrix(...)` results) and closing
      live matrices before the exit-time `.tmp` sweep (needed on Windows, where a mapped file
      can't be deleted).
    * Plan: a native live-object count (a member counter in PersistentObject: ctor/copy++,
      dtor--) for the warning; at exit the sweep deletes what it can and the engine's
      destructors delete the rest; then delete patching.py, `track_matrix`,
      `mark_temporary_if_auto` and the `__init__` float->int argument coercion (NumPy raises
      for float sizes). Needs a Windows run before merging (exit-time cleanup).
  - session 9, done: patching.py, `track_matrix`, `mark_temporary_if_auto`, the live-object
    WeakSet, the Python temp-file tracker and the float -> int size coercion are removed. The
    `set_backing_dir` warning checks for this process's own `.tmp` files in the old root
    (pid in the name, F-121), and the exit sweep deletes this process's files (temp files
    already go with their storage, F-123). Open: properties, `__iadd__`. Windows: a file still
    mapped at exit cannot be deleted; the next import's sweep removes it (dead pid).
- [x] 4.4 Python `_internal/` subpackages; `.pyi` generation (F-007). Session 11 (tech lead): the
      public functions are the `_internal/api/` subpackage (4.2); the other 19 modules stay flat.
      RESTRUCTURE's grouping was for 30 modules; with 19, each listed with what it owns in
      internals/Python Internals.md, regrouping would rewrite ~70 test imports for no navigation
      gain. The stub is generated since session 9 (`tools/gen_stub.py`, F-007).
- [x] 4.5 Retire the old test suite per TESTS.md §4 migration rules (session 9: 72 files retired by coverage, 4 removed with OpRegistry, 19 moved to tests/physics, 9 to tests/blockmatrix; stress substance restored in test_stress.py)
- [x] 4.6a **Structure classes** (§3.1 item 4, revised): `MatrixType`→`Structure` enum; one
      Python class per structure with `.dtype` (F-032 fixed by construction); persistence keyed
      by (structure, dtype); old per-dtype names removed from code, tests and docs
      (migration script: `review/scripts/migrate_class_names.py`).
- [x] 4.6b Naming sweep: milestone names out of code and docs (session 9; the plan files
      under documentation/*/plans keep theirs, they are the milestones).
- [x] 4.7 One StreamingManager (F-100: the Python planner is gone), then none (F-135: slower than paging and over-allocating; out of core is the mapping); one Minkowski implementation (native; F-105)
- [x] 4.8 Silent-exception sweep (126 sites). Python first pass done (F-101); C++ sites done
      (session 9: the warning-category and NumPy-scalar fallbacks removed; the remaining
      catch sites rethrow; the parked CUDA hooks in AutoSolver are listed in experimental/cuda).
- [x] 4.9 Per-directory README.md files (what lives here, what doesn't): src/, tests/,
      benchmarks/, tools/ (demos/, experimental/*, review/ had one)

## Phase L: Feature: Lazy evaluation (maintainer request; spec in `features/LAZY.md`)
Views and deferred expressions for every dtype, structure and vector. Rule: laziness is
unobservable except through speed and memory. Order: L0 is Phase 4.3 + 4.6 + F-043;
then L1 → L2 → F1 → L3 → L4 → L5 (only if measured worthwhile) → L6.
- [x] L0 Prerequisites (4.6a, 4.3, F-043 all done): structure classes (4.6a ✅), single operator path
      (4.3), views read at kernel speed (F-043)
- [~] L1 `ViewSpec`: typed exact factors, scale/negate/conj/transpose/cast views for all
      16 dtypes × all structures × matrices and vectors; free transposes (F-044); streaming
      reads views (F-040 follow-up); lazy≡eager oracle switch `_set_lazy(False)`
      Session 10 probe (`_storage_version` per op, every dtype x structure): float / complex
      scale, negate, conj and transpose are views everywhere; integer scales were views for
      dense / triangular / symmetric and copies for diagonal matrices and integer and
      complex_float16 vectors: now views too (the vector element read, gather and write paths
      learned the integer factor). `test_L1_integer_scale_views_on_diagonals_and_vectors`. The
      oracle switch exists (`_set_lazy`, PYCAUSET_LAZY=0). Cast views (session 10): `k * C`,
      `C / k` of a causal (bool triangular) matrix, int32 / float64 result, are
      `BitScaledMatrix<T>` over C's bits with the eager packed result's two cell values (as the
      float64 closures; `BitView` is their common interface: materialization, the cache key's
      cell values); real scalar ops on them stay views; matmul converts them (the triangular
      kernels' contract), matvec / vecmat read the bits (`cpu.matvec.bit_scaled`, 1.2 ms vs
      eager 0.9 ms at n = 4000; through the block reader it was 20 ms). Element-wise ops and
      reductions unpack the bits: 1.7x / 5x the eager time at n = 4000, after eager's 19 ms build.
      `test_cast_view*` (test_closures.py). Left: cast views of dense bool and of integer
      matrices (`2.5 * A` int32 -> float64), `K + K.T` of a cast view as a closure (`K - K.T` is
      one since session 10: `try_view_closure`), the value-recipe part of the spec. The lazy contract is now a test for the class too
      (`tests/engine/test_lazy_contract.py`: class, dtype and values with lazy on and off for 7
      structures x 8 dtypes x 16 ops); it found the eager integer diagonal scale going dense
      while the lazy one is a diagonal view: the eager kernel keeps the diagonal now.
- [~] L2 Closures `A ± Aᵀ` over triangular storage, diagonal shift `A + cI`; eigensolvers
      consume them without materializing (Pauli–Jordan)
      Session 10: `C ± C.T` over causal bits are closures (BitClosureMatrix, sessions 5 / 9) and
      the eigensolvers and matvec read them without materializing. Session 10: scalar ops on a
      closure that are not integer views came out dense where the eager result is packed
      (0.5 * (C - C.T), (C + C.T) + 1): computed on the packed form now (the eager class);
      complex multiples of real (anti)symmetric storage keep the structure (1j * (C - C.T) is
      packed complex antisymmetric, half of dense). `test_closure_scalar_ops_have_the_eager_class`.
      Session 10: float factors are views too. `BitClosure<T>` (int32, float64) under a base
      `BitClosureMatrix`; a real scalar times or divided by a closure is a float64 closure whose
      two cell values (`one` where C's bit is set, `zero` elsewhere) are the eager packed
      result's, computed by the one scalar `apply`, so values match bit for bit (signed zeros,
      inf, nan); further `*` composes the view factor as the float classes do. Matvec, vecmat and
      eigvals_arnoldi read the bits (`bit_unit()`); the derived-cache key holds the cell values.
      Lead: eigvals_skew / eig_skew are a dense zheevd (3.4 C-3, for orthonormal eigenvectors):
      at n = 12,000 on a closure, 167 s and 3.3 GB; a top-k Lanczos on the bit matvec would need no
      n x n buffer for the eigenvalues (the vectors need the 3.4 C-3 care). 0.5 * (C - C.T) at n = 20,000: 25 MB of bits instead of 1.6 GB.
      `test_float_closures_*` (test_closures.py). Diagonal shift (session 10): `C + cI`,
      `C - cI`, `cI - C` of a strict causal C are `BitScaledMatrix` views with a third value on
      the diagonal (`bit_shift` in LinearAlgebra.cpp reads the three values off the eager
      operation on a 3 x 3 probe, so they are the eager ones); matvec reads the bits (L C x + D x);
      `test_shift*`. Session 11: complex factors are closures too (`BitClosure<complex128>`:
      `0.5j * (C - C.T)`, the Pauli-Jordan operator, over C's bits; matvec through the real bit
      kernel; `test_complex_closure*`, `test_pauli_jordan_matvec_uses_the_bits`), and the eager
      rule now keeps complex symmetric / antisymmetric structure under any scalar. Deferred (low
      payoff for the cost, session 11): the shift of other matrices (`A - lambda I` of a dense A
      is a copy) and of closures; L1's cast views of dense integer matrices (`2.5 * A`: at most
      2x memory). Revisit with L3.
- [x] L3 `ExprNode`: sums, products with chain ordering, powers, inverse-as-solve;
      matvec/trace/sum/diag consumers; asymptotic tests via kernel trace
      Session 11, L3.1 done (LAZY.md "L3 implementation plan"): deferred storage instead of a node
      class. `A @ B` (float / complex dense, >= 2^16 elements) and the path count `C @ C` return the
      eager class with a pending `MemoryMapper`: the first touch of the storage computes it by the
      eager path (`matmul_now`) once, thread-safely, and adopts the result's storage (checked
      against the planned class). Consumers that read the recipe: matvec / vecmat (`A (B x)`,
      recursive, so chains), `P @ X` for a narrow X (chain ordering by multiply-add count), `sum`
      (`(1^T A)(B 1)`, exact for `C @ C`), `trace` (`sum(A * B^T)`). n = 2000: `(A@B)@v` 58.6 ->
      1.2 ms; n = 8000: `sum(C@C)` 785 -> 9.8 ms. IO traces record a pending operand without
      computing it (`_pending`). `tests/engine/test_lazy_products.py`. Views of pending products
      (a factor, a transpose, nested anywhere in a chain) are read through the recipe too:
      `pending_product_view` gives factor * (L @ R) with (L, R) = (A, B) or (B^T, A^T), and each
      consumer applies the factor once (on x, on the narrow operand, or on the reduction), so
      nothing is per expression. L3.3 (float powers) comes free: `matrix_power` is binary
      exponentiation through `@`, so `matrix_power(A, 6) @ v` is 6 matvecs (n = 2000: 201 ->
      2.2 ms). Integer powers (`matrix_power(C, k)`) cannot be planned: the dtype of each
      intermediate product comes from its exact extremes (value bounds), so they are computed.
      L3.2 (inverse as a solve) built, measured and backed out: keeping A's LU (getrf at inv(A),
      so a singular A still raises there) made the first `inv(A) @ v` 2.5x faster (n = 2000: 177
      -> 72 ms) but every later product 8x slower than eager's cached inverse (5.9 vs 0.76 ms:
      two triangular solves vs one gemv), the NumPy habit `Ai = inv(A); Ai @ v ...` included;
      switching after a few uses would make the bits depend on the call history (§3 rule 1).
      `pc.solve` is the one-shot solve. L3.4 (sums `aA + bB` read by matvec) not adopted for
      the same reason: two matvecs per product instead of one over the stored sum pays once and
      loses from the third product on, and iterative eigensolvers (the use) apply it many
      times. L3.5 (chain ordering) is the pairwise rule at creation: `P @ X` with P pending
      takes the cheaper association by multiply-add count (`reordered_product`), so a chain is
      ordered as it is built. Closed; `diagonal(A @ B)` (O(n^2)) is left as a possible
      consumer. Was next: L3.2
      `inv(A)` as a solve, L3.3 `matrix_power(C, k) @ v`, L3.4 sums `aA + bB` for matvec, `diagonal`.
- [ ] L4 Property propagation through views and nodes (needs C++-owned properties). Its
  derived-value half (a view's quantities from another view's cached ones) is built (session 12,
  maintainer decision 3; DERIVED_CACHE.md "L4"); properties of expression nodes remain.
- [ ] L5 Element-wise fusion via sum nodes (only after F-012; benchmark gate)
- [ ] L6 Constant matrices, slice views

## Phase F1: Feature: Value bounds (maintainer request; spec in `features/VALUE_BOUNDS.md`)
Runs after Phase 4.3 (single C++ operator/result-type path) and after lazy L1/L2 (it
shares the `ViewSpec`), before Phase 6.
Design decided in session 10 (maintainer: no silent wrapping, OverflowError past int64; tech
lead: how). Bounds are the **exact** extremes of an object's logical values: one engine
reduction (`extremes`, also NumPy's `max` / `min`), held in the derived-value cache (so any
write drops them, and they are saved with the file), computed by a scan when absent and
recorded by writers that already know them (sources, kernels that measure). A result dtype
then depends on the input values only, never on what happens to be cached (deterministic).
Lower limit of a bounds-chosen dtype: NumPy's result dtype for integer operands (no shrinking
of the user's types), the smallest integer type for counting results of bool operands
(bit + bit, C @ C). Past int64: compute in int64 with overflow detection, raise OverflowError
only on an actual overflow (a loose bound must not refuse a valid computation).
- [x] F1.1 `extremes` reduction (pc.max / pc.min / methods) on every class and view, cached and
      persisted; `A.value_bounds` (session 10: `extremes` in Reductions.cpp; dense matrices by a
      typed loop, parity with NumPy at n = 4000; atlas ops max / min, 1,812 cells each fast;
      `test_max_min_and_value_bounds_as_numpy`, `test_value_bounds_are_saved_with_the_file`).
      Next: F1.2 writers that know their range record it (imports, factories, sprinkling,
      kernels that measure) so scans are rare; then F1.3 / F1.4, the dtype rule.
- [~] F1.2 Sources (bit=[0,1], factories, NumPy import min/max, setitem widening, unknown on opaque writes).
      With exact extremes (the design above) a source needs nothing to be correct: any write
      drops them and the next use scans. What is left is speed: writers that know their range
      record it (done: scalar ops, negation, widening, and + - * of two arrays measuring while
      they write, session 11; open, minor: products, factories). Imports measured and not
      adopted (session 11): measuring while copying a 4000 x 4000 int32 array cost 7.6 ms on top
      of the 5.9 ms copy, while a later scan costs 1.8 ms; recording at import only moves a
      small cost.
- [~] F1.3 Propagation rules for every op in the spec table. Done: + - * (arrays, scalars), -A,
      matmul / matvec / vecmat / dot, outer and cross (session 11: they wrapped), C @ C, sums
      and trace (exact Python ints), uint64 with signed. No integer result elsewhere: division,
      linear algebra and norms are float; bitwise and comparisons cannot overflow; `abs`, `//`,
      `%` and `**` do not exist on PyCauset objects (if added, they follow this rule).
- [~] F1.4 Bounds-aware integer result dtype; delete the heuristic overflow preflight.
      F1.4a (session 10): `+ - *` between integer matrices / vectors (`bounded_elementwise` in
      LinearAlgebra.cpp, `math/ValueBounds.hpp`; the Python oracle `tests/value_bounds.py`, used
      by the atlas and the tests; `test_value_bounds_choose_the_elementwise_dtype`). F1.4a-2
      (session 10): scalar ops, negation and integer scale views (`bounded_scalar` in
      ScalarOps.cpp; a scalar outside the dtype widens instead of raising; identities' extremes
      in O(1)). F1.4c (session 10): integer products (`bounded_matmul`: k x the corner products;
      matvec / vecmat / dot go through it), widening instead of F-055's OverflowError. F-035b
      (session 10): uint64 with a signed integer computes exactly in int64 / uint64 (element-wise
      and scalars per element from the operands; products when both operands fit). F1.4b
      (session 10, part): the causal path counts `C @ C` in int8 / int16 / int32 by n (bound
      n - 2; the bit kernel writes any of them). Done (session 12): `C + C.T` and the other bool
      counting results below int32 (int8 closures and cast views, widened as views). Plan
      (session 11, deferred behind the speed work): int8 / int16 variants of BitClosure and
      BitScaledMatrix (about 25 dispatch sites plus visit_matrix compile time), then a bool sum
      picks int8 / int16 / int32 by its operand count, as `C @ C` does by n; F1.2
      (session 10, part: scalar results record their exact extremes from the operand's, a
      monotone map; still to do: + - * of two arrays and products measuring while writing) recording at the writers (speed: a cold op scans its
      operands); an explicit `dtype=` asking for NumPy's wrapping (dropped for R1, maintainer, session 11). The sampled int32
      matmul overflow estimate is deleted (session 10).
- [~] F1.5 Soundness invariant (session 10: `tests/engine/test_value_bounds.py`, random integer
      chains: exact values, the dtype holds them, never narrower than NumPy, value_bounds exact);
      memory on causal `C @ C`: n = 8,000 is a 64 MB int16 triangle (int32: 128 MB), 1.4 s
- [x] F1.6 Docs page + NumPy-divergence note (session 10: guides/Value Bounds.md, DType System
      §5.1 / §7, the function pages)

## Phase D: Feature: Derived-value cache (maintainer request, session 8; spec in `features/DERIVED_CACHE.md`)
Computed results (det, trace, eigenvalues, norms, rank, ...) are kept with the matrix and saved
with it; any change to the storage discards them first; scaled / conjugated / transposed views
derive their answer from the cached one (det(4A) = 4^n det(A)). After N.7 and with F1 (both
are engine-owned metadata on the storage).
- [x] D.1 Storage version counter; every mutable path invalidates (test walks every writer).
      Session 9: `MemoryMapper::version`, bumped by `PersistentObject::ensure_unique` (the
      copy-on-write gate every writer passes); `tests/engine/test_derived_cache.py`.
- [x] D.2 Cache map + view rules for scalar and vector quantities. Session 9: the map on the
      storage and `cached()` (math/DerivedCache.hpp) for det, slogdet, trace, sum, matrix
      norms, rank. Keyed on the exact view instead of the spec's view rules (bit-identical to
      recomputation; the rules round differently). eigvals / eigvalsh too (a copy-on-write clone
      per call); svdvals and every compute_uv=False SVD (session 10, test_D2_singular_values_are_cached).
- [x] D.3 Persistence with invalidate-before-mutate on memory-mapped files (session 9: a
      `derived` metadata list written by save, restored by load; loaded files are private
      copy-on-write mappings, so a write copies and drops the entries and the file never
      changes; the crash case of the spec does not arise)
- [x] D.4 Matrix-valued results (inverse, eigenvectors, factors) as container sections. Session
      10: in memory for `inv`, `eig`, `eigh` (`cached_matrix` / `cached_pair`, DerivedCache.hpp):
      copy-on-write clones, kept only for RAM results of at most 64 MiB (a kept result lives as
      long as its matrix). `test_D4_inverse_and_eigenvectors_are_cached_while_small`; the
      factorizations too (cholesky, lu, qr per mode, full svd per full_matrices: `cached_tuple`,
      `test_D4_factorizations_are_cached`). Saved as container sections (session 10): every
      object-valued entry (also the eigenvalue vectors) after the payload, `derived_objects` in
      the metadata, each part checksummed; `test_D4_matrix_valued_results_are_saved_as_container_sections`,
      `test_D4_saved_sections_are_never_served_stale`.
- [ ] D.5 Closures and expression nodes (with phase L)

## Phase 5: Documentation truth pass
- session 9 (started with the pages physics touched): README, Quickstart, User Guide,
  Examples, Saving and Loading, the three index pages, save/load, Public API Contract. Their
  code runs in `tests/engine/test_doc_snippets.py` (add each page as it is rewritten).
  Then internals/ (Compute Architecture, Algorithms, Memory and Data, Block Matrices) and
  dev/ (all pages; four historical ones deleted), BENCHMARKS.md, the Visualization guide.
  Every public name now needs a doc page (test). Next: documentation/project (Philosophy,
  Contributing, protocols, Public API Contract) and the R2 plans under project/plans.
- [x] 5.1 Fix every broken snippet (F-008); the snippet test is green (every page with code,
      81 pages, session 9). Includes removing GPU
      prose from guides/internals (pages moved in 4.0; prose left for this pass)
- [x] 5.2 API reference generated from docstrings, one page per public function/class
      (NumPy-style); no pages for missing symbols. **Style rules:** lead with what it
      does in one sentence; signature, parameters, returns, raises; one minimal
      runnable example; NumPy differences called out explicitly. No marketing words,
      no restating the name as a sentence, no "powerful/seamless/robust", no padding
      sections. Every example is executed in CI.
      Session 11: `tools/gen_api_docs.py` writes a function's page from its NumPy-style docstring
      and its real signature (a Parameters list that differs from the signature is refused);
      `tests/engine/test_api_docs.py` keeps the pages current and lists the functions not
      migrated yet (`NOT_YET`, which must shrink; a new function needs the docstring). Before:
      73 of 83 function pages disagreed with the code (no Parameters section, wrong parameter
      lists, stale signatures). Migrated by area: settings (5), io and plots (13), construct (14), compute (25 + 23 linear algebra): every public Python function (`NOT_YET` is
      empty). The class pages stay prose (the engine classes' docstrings are in the bindings) and
      are drift-tested instead: a base class's page names every public member, another class's
      page every member it adds (`test_class_pages_name_every_public_member`; it found 14
      undocumented MatrixBase / VectorBase members and a stale AccessPattern page). Five native
      entries (get / set_num_threads, I, bool, synthetic) stay hand-written. Done.
- [x] 5.3 Delete historical plans/archive (done); one ROADMAP (done, session 9:
      `documentation/project/Roadmap.md` replaces internals/plans/TODO.md, whose "R1 is
      complete" was no longer true; the R2 physics plans moved to
      `experimental/physics/docs/plans/` with the other parked physics plans); merge dev/ +
      internals/ (done: one `documentation/internals/` with one index, "Developers" in the nav)
- [~] 5.4 README and BENCHMARKS claims re-measured (BENCHMARKS done on Linux, F-108; the
      maintainer's Windows numbers next) ("≥0.90× NumPy", "bigger than RAM")
- [x] 5.5 ARCHITECTURE.md moves into `documentation/internals/` as the canonical map (rewritten
      to the code, session 9)

## Phase 6: Performance (only after correctness)
- [x] 6.0 The engine's BLAS (was: "one OpenBLAS per process"). Session 10, maintainer + tech lead
      decision (`features/ONE_OPENBLAS.md`): the pinned `scipy-openblas64` package (the prebuilt
      OpenBLAS NumPy and SciPy are built from) linked at build time and shipped in the wheel,
      ILP64, symbols renamed `scipy_*64_`; sharing NumPy's own copy at run time was built and
      dropped as unstable (NumPy's private packaging; no OpenBLAS in NumPy on macOS arm64 or
      conda). No OpenBLAS source build or system OpenBLAS any more. Done on Linux; the Windows /
      macOS / CI list is in the feature file.
- [x] 6.0a LAPACK without row-major LAPACKE transposes (F-108; done: see BENCHMARKS.md): solve / invert / det / eigh at
      0.5-0.7x NumPy, the column-major call on the same buffer is 2x faster than NumPy
- [x] 6.0b `lstsq` through `?gelsd` (NumPy's routine) instead of `pinv(a) @ b` (0.65x)
- [~] 6.1 Elementwise/vector parity (F-012): profile the wrapper stack vs the kernels.
      Session 9: char-type aliasing (ParallelForRange), packed structured kernels (F-099),
      bulk stored-value reads (F-115), compile-time operator loops, structured matvec over
      packed storage, chunked sums, unit-vector dot, gemv forwarding. Left: per-call
      overhead (~2 us of Python layers per op), complex32 and bool structured operands,
      symmetric matvec (0.3x: needs a blocked symv-style kernel), page-faulting fresh results.
- [~] 6.2 Thread-pool consolidation (F-014). Session 10: one OpenBLAS thread count, set once (the
      per-GEMM raise was a race with the GIL released); no OpenMP (Eigen single-threaded, no
      runtime linked). Left, only if measured worth it: OpenBLAS's work on our pool
      (`openblas_set_threads_callback_function`, exported by scipy-openblas64), and the `dot`
      gap (pool wake-up latency, see below). Session 11: `ParallelFor` with a lower item
      threshold for `dot`'s 8,192-element blocks (fixed blocks: the bits do not change) made it
      slower (n = 32,768: ~10 -> 40 us; n = 147,456: 48 -> 63 us; NumPy 3.5 / 9 us): a hand-off
      costs ~35 us, more than the serial work below ~30 blocks. Reverted; the gap needs a
      cheaper hand-off (spinning workers lost elsewhere, session 9) or OpenBLAS on our pool.
      - Tried and reverted (session 9): workers spinning 100 us before sleeping, plus the
        caller taking a share of the chunks. `dot` of 10^5 / 10^6 did not improve (0.0146 /
        0.13 ms; NumPy 0.005 / 0.036 ms, whose OpenBLAS threads spin between calls),
        `(C @ C) @ C` at n = 2000 went 24 -> 32 ms and parity matmul 1.2x -> 0.9x (spinning
        workers compete with OpenBLAS's threads). The `dot` gap is wake-up latency (~25 us
        per pool dispatch); 2,048-element blocks made a 10^5 dot slower for that reason. A fix
        needs one thread budget shared with OpenBLAS (6.0, one OpenBLAS per process), not a
        second spinning pool.
      - Session 12: the caller takes chunks and waits only for chunks in flight (no spinning,
        no wait for idle workers' futures): 5-22% off mid-size ops at n = 1024, matmul unchanged.
- [x] 6.3 Out-of-core paths for eigh/svd/rank (F-011) or document them as in-RAM only
      (documented, session 9)
- [ ] 6.7 **Causal-set hot paths first (maintainer, session 11).** Not every dtype x structure x
      view cell must reach 0.9x NumPy for R1; the operations causal-set work uses most must, and
      should go well beyond parity ("optimized beyond what we usually go for"): bool / bit
      matrices (causal matrices, `C @ C`, `C + C.T`, comparisons, `&` `|` `~`, row / column sums,
      transposes), sprinkling, the order methods (links, longest chain, layers, intervals,
      Myrheim-Meyer), float64 / complex128 on dense and structured classes (propagators,
      Pauli-Jordan, eigensolvers, matvec). Rare combinations (bool with complex128) keep working
      and correct, at lower priority. Parallelism is part of it: every loop that can run on
      several cores does (small inputs serial by design: a pool hand-off costs ~35 us).
      Audit (session 11, 4 cores, n = 4000 unless noted; cores used = CPU time / wall time):
      serial: sprinkling (n = 20,000: 2.3 s, 1.0 core), `longest_chain` / `layers` (50 ms, 1.2),
      `C + C.T` written out (107 ms, 1.9); slow: `C == C` (22 ms) and `C & C.T` (34 ms) on causal
      matrices (the dense-bit fast paths do not take triangles). Parallel already: C @ C (3.9),
      bit matvec and row sums (3.5), validation (3.0), links (2.7), element-wise floats (3.4), BLAS.
      Done: **sprinkling** (session 11): rows of packed words from a vectorised kernel (64 pairs
      a word, AVX2 at run time, `CausalSpacetime::causal_row`), rows on the pool in balanced
      rounds, Ctrl-C between rounds, no GIL held; bits identical to the serial loop. n = 20,000
      in 4D: 1.39 -> 0.052 s; ~1.5 (4D) / 2.5 (2D) billion pairs a second per core.
      Done: **comparisons and bit ops of causal matrices** (packed words; `!=` `<` `>` stay the
      triangle; transposes written out by 64 x 64 bit blocks: `C != D` 22 -> 0.15 ms, `C & C.T`
      19 -> 2.3, NumPy 2.4 / 9.0), **`C + C.T` written out** on the pool (107 -> 12 ms),
      **`longest_chain` / `layers`** native (50 -> 1.5 ms; any labelling). Left from the audit:
      nothing serial. Done besides (session 11, a panel against NumPy): slicing and window copies
      in bulk (`C[a:b, c:d]` 144 -> 0.27 ms; any dense window's copy 80-90 -> 6-8 ms), bits
      unpacked eight at a time (`np.asarray(C)` 5.0 -> 0.8 ms), the `causal_matrix` input check by
      words (38 -> 1.2-4.3 ms). Below NumPy in the panel: none (session 11).
      Float side (session 11): triangle products by ?trmm (141 -> 43 ms at n = 2000), triangular
      inverse by ?trtri, cast views packed directly: K_R = a C (I - ab C)^-1 238 -> 112 ms (NumPy
      231); `compute_k` by one ?trtri (143 -> 55 ms). `C * 2 + 1`: 2.4x NumPy (session 11, the
      cast view read from its bits). Eigensolvers: at parity (the same LAPACK zheevd; eigvals_skew
      1.28 s vs NumPy 1.11 at n = 2000); beyond it needs a real skew-symmetric tridiagonal
      reduction (blocked, Householder, then a bidiagonal SVD: ~2x), not started. Matvec (late
      session 11): the packed kernel is one fused four-row pass for every layout with an AVX2
      copy (complex Hermitian / symmetric at n = 4000 1.0-1.6x NumPy's dense gemv, float64
      symmetric parity); causal panel at n = 4000: everything above NumPy but v @ C (0.78x).
      Late session 11 (overnight): causal matvec by byte tables (C @ x and x @ C at n = 8000
      ~1.8x NumPy's float32 gemv, at parity at n = 4000); bit products read only overlapping
      set-word ranges, M M^T / M^T M symmetric over one set of rows, POPCNT copies (C.T @ C,
      C @ C.T 3-4x NumPy); norm(C) from the popcount (70x); scalar ops on cast views by bulk rows
      ((C * 2.5) * 1j 37 -> 2.1 ms); & | ^ ~ of C + C^T closures from the bits (3.9 -> 0.46 ms).
      Panel at n = 4000 below NumPy: np.asarray(C) 0.89x (an export at the memory-write floor).
- [ ] 6.4 Large-N out-of-core benchmark on a real disk (README's headline claim)
- [x] 6.5 Causal-matrix kernels against NumPy's float32 BLAS route (benchmarks/scenario_benchmarks.py,
      review 3.15 C-15). Was, at n = 256: `C @ ones(int32)` 0.26 ms vs 0.004 ms, `C @ C` 0.39 vs
      0.14 ms, `(C @ C) @ C` 3.0 vs 0.3 ms; at n = 2000 `C @ C` 72 vs 25 ms. Fixed (session 9):
      a bit matvec over the packed bits (gather / scatter; 0.007 ms at n = 256), the path-count
      kernel adds bit rows in place (AVX2-vectorised; n = 2000: 6 ms), the triangular kernel sums
      in int32 / int64 when the bounds allow (128-bit checked otherwise) with an AVX2 row update,
      and the triangular cast runs per stored row (a bit -> int32 cast at n = 2000 was 165 ms, now
      1.6 ms). `(C @ C) @ C` at n = 2000: 221 -> 24 ms (NumPy 72 ms). Left: n = 256 powers at
      0.66x (per-call costs: the cast, pool wake-ups).
- [x] 6.6 I/O rows of parity.py: `pc.matrix(ndarray)` 0.80x, `pc.save` 0.85x (both fsync'd).
      Session 10: the import zeroed its storage and then overwrote it; it no longer zeroes
      (bool aside): 1024^2 0.61 -> 0.30 ms (NumPy 0.61). Objects of 32 MiB and more (a fresh
      glibc mapping each time) ask for transparent huge pages, as NumPy does: a 2048^2 import
      7.5 -> 3-5 ms (NumPy 4.5), `C + D` 7.5 -> 2-5 ms. A/B: F-096's first-call slowdown blamed
      on the hint does not reproduce; for smaller, reused heap blocks the hint made `A + B`
      slower, so it is not used there. parity.py import 2.2x. `save` stays 0.81x: it is the
      crash-safe write (staging file, rename, directory fsync); NumPy written the same way is
      13.7 ms against our 15.4 ms (NumPy's plain save 11.2 ms). Closed: the rest is the design.

---

## Potential future features (not scheduled; maintainer decides when)
- Per-block payload checksum in the container (detects modification of a saved file by
  another program; lets the derived-value cache survive that case). DERIVED_CACHE.md, limits.

## Area-notes template (`review/areas/<area>.md`)
```
# Area: <name>
Reviewer(s): <agent/session>   Status: in progress | done
Files: <list, with lines>
## What it does (2–5 sentences, then update ARCHITECTURE.md if it differs)
## File-by-file notes
### path/to/file  (checklist items 1–10, terse)
## Findings raised: F-0xx, ...
## Proposed changes (feed into Phase 4)
```
