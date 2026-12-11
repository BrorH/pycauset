# Work Log

One entry per working session, newest at the bottom. Say what you did, what you
found, and what you left half-done, so the next agent can continue without
re-deriving anything. Keep entries factual and short. Details belong in
FINDINGS / ARCHITECTURE / area notes; link to them.

---

## Session 1: 2026-11-24, kickoff (Claude Code, branch `ccr-366933fe-71cbew`)

**Brief from the maintainer:** start a thorough review and health check of the
whole repository: catalog everything, plan the multi-week overhaul, document it in a
dedicated directory for future agents, test heavily, and propose cleanup and
restructuring. Pre-alpha, so no backwards compatibility. GPU work is on hold. Mid-session the
maintainer asked for an overview and plan *before* deep testing, and for more
verbose progress reporting. The documents below were written after that steer.

**Done**
1. Built from source (pip/scikit-build, plus standalone CMake with `BUILD_TESTS`,
   plus an ASan+UBSan build). Environment gotchas recorded in BASELINE.md.
2. Baseline: Python suite 799 passed / 34 skipped. 6/6 wired gtests pass. Lint and
   warning counts recorded.
3. Un-skipped the three "crash/segfault/unverified" tests: all pass (F-009).
4. Built the three orphaned gtests: `test_parallel_utils` hangs → **F-004** (nested
   ParallelFor deadlock). Reading the code also gave F-005.
5. Wrote four probes (`review/probes/`):
   - NumPy-fallback detector → eigh/eigvalsh/svdvals/matrix_rank always use NumPy
     (F-011); `cond` uses the wrong default norm (F-003).
   - Out-of-core consistency → core ops correct when forced to disk.
   - dtype × op grid → **F-001** (int32 `A*3` is a silent no-op), F-002 (no `-A`,
     `3*A` fails, ...), F-013 (bool semantics).
   - Doc-snippet runner → F-008 (≈20 broken examples).
6. ASan+UBSan run (first attempt, UB fatal): stopped at the first UB, signed overflow
   in the int32 add kernel → **F-006**. A second build with UB set to recoverable was
   started to get a full pass. See "Left open".
7. Stray `_vals`/`_vecs` files in the repo root led to **F-024**: every `eig`
   result is backed by the same `./_vals` file, so a second `pc.eig()` silently
   corrupts the first. It was masked by `.gitignore` entries.
8. Read the architecture end to end and wrote ARCHITECTURE.md. Wrote INVENTORY.md
   (154 source files with a review column), FINDINGS.md (F-001…F-024), PLAN.md
   (phases 0–6), RESTRUCTURE.md (proposal plus 8 open decisions), BASELINE.md.

**Incidents**
- The first uncapped doc-snippet run filled the disk (a doc example allocates a
  ~125 GB causal set; see F-008). That killed the parallel ASan build. Fixed by
  capping file size in the runner and deleting the working dirs.

**Left open / next steps**
- Maintainer to answer RESTRUCTURE.md §3 decisions.
- Finish the full ASan+UBSan pass and log the results (BASELINE row, new F-ids).
- Start PLAN Phase 1 (safety net). Suggested first PRs: 1.1 test harness/conftest,
  1.2 wire gtests into CI, 1.4 remove stale skips.
- Not yet done: coverage measurement (1.9); checking whether any production
  code path actually nests ParallelFor (affects F-004 severity).

## Session 1, part 2: 2026-11-24, new direction from the maintainer

**Steer:** (1) design a new, compact, smarter test suite instead of keeping the
16.7k-line one; (2) the maintainer is creative director and the agent is technical
lead, so make technical calls and ask only plain-language product questions;
(3) make dead-code elimination a first-class part of the overhaul, and look for
existing tools; (4) R1 = the engine; physics is deprioritized.

**Done**
1. Full ASan+UBSan pass: no memory errors; UB in int32 add/mul (F-006) and a null
   memcpy (F-025). Learned that pytest capture hides UBSan output (F-027).
2. Dead-code tooling researched and trialled: Skylos (best static Python), Vulture
   (noisy), cppcheck (useful only intersected with coverage), coverage.py with
   per-test contexts, and gcov/gcovr. Wrote `scripts/coverage_analysis.py` and
   `scripts/cpp_unexecuted.py`; snapshots in `review/deadcode/`. Wrote DEADCODE.md.
3. Coverage results: Python 76% (87 never-executed functions); C++ 35% lines /
   489 of 1,562 functions never executed; **StreamingManager.cpp 0%** (F-026); a
   pure-Python fallback matrix still wired into `pc.matrix` but never reached.
4. Test redundancy: 47/121 test files contribute zero unique Python lines. Wrote
   TESTS.md (oracle-first, table-driven, invariant-based; ~3–4k lines target;
   migrate, then retire old files only with coverage proof).
5. RESTRUCTURE §3 rewritten: 9 technical decisions made (vetoable), 2 product
   questions left open. PLAN updated: R1 engine priority, Phase 1 = new suite core,
   new Phase 1b = Tier-A dead code, physics review moved post-R1.

**Next:** Phase 1 (new-suite core, CI wiring) and Phase 1b (Tier-A removals), in
parallel. The C++ coverage run should be repeated with the gtests included before
removing MemoryGovernor's pinning API.

## Session 1, part 3: 2026-11-24, maintainer answers the decisions

- Confirmed: operators in C++ only (Python stays a thin packaging layer: "the module
  is Python, the engine is C++"); CUDA → `experimental/`; renames; generated API
  reference, one page per function like NumPy, short and slop-free; export guard by
  size only.
- Delegated to the tech lead: properties ownership (→ C++); dtype scope (→ NumPy's
  numeric set + bit; drop complex_float16; add none).
- Reversed: spill dir stays `./.pycauset` (maintainer wants full control over file
  lifetime). F-017 → wontfix.
- bit/bool addition = integer counting (F-013 decided).
- **New feature accepted:** value bounds and bounds-aware dtype selection.
  Spec: `features/VALUE_BOUNDS.md`; PLAN Phase F1. It replaces the existing
  heuristic int32 matmul overflow preflight (`bind_matrix.cpp:231-305`), which
  samples a few elements and is therefore unsound.

## Session 1, part 4: 2026-11-24, R1 scope answers

- **All 16 dtypes stay** (maintainer: small dtypes are the under-promotion mantra).
  Reverses the tech lead's "drop complex_float16". int64 is the ceiling.
- Keep the skew-symmetric eigensolvers and Arnoldi: their untested C++ paths become
  must-test items in Phase 2.
- `precision_mode` (+ set/get) deferred out of R1: to be removed (PLAN 4.1b).
- bool/bit addition counts into integers, documented (reconfirmed).

## Session 1, part 5: 2026-11-24, value-bounds refinements (maintainer)

- Maintainer's framing: track the "highest-resolution element" through chains of
  ops, with rules for every op, cheap per-element writes, and "unknown" as an
  allowed state. Working names: `value_bounds` internally, `A.minimal_dtype` user-facing
  (final name is the maintainer's call).
- Tech-lead decisions added to the spec: guaranteed bounds vs observed values are
  kept separate; **no sampling for dtype choice** (unsound); a **predict-then-measure**
  design (rules choose the dtype before the op; the kernel records exact min/max while
  writing), so bounds don't loosen over long chains; out-of-scope list.

## Session 1, part 6: 2026-11-24, execution begins (maintainer: "start executing")

**Policy added:** deterministic only, no sampling/guessing in R1 (README rule 12).

**Commits / changes**
1. `fix(F-028)`: removed the sampled int32 matmul overflow preflight (the exact
   int64-accumulator overflow check remains). Full guesswork audit in FINDINGS F-028;
   float reductions verified bit-identical across runs.
2. New suite started: `tests/conftest.py`, `tests/engine/` (isolated storage and cwd),
   `test_regressions.py` (F-024 and F-028 tests; strict-xfail for open F-001/2/3).
3. **F-029 found and fixed:** the old suite imported a stale site-packages copy, so
   local runs weren't testing the source tree. pyproject now sets `pythonpath = ["python"]`.
4. `fix(F-024)`: eig/eig_skew results get unique backing files; `.gitignore` masking removed.
5. Tier-A dead code batch 1 (Python + C++), see DEADCODE.md: lazy_ufunc.py,
   interop.py, WorkloadPartitioner, main.cpp, unused AutoSolver/CpuSolver/SystemUtils/
   binding_warnings functions, test-only ObjectFactory load_* / flush_async /
   promote_to_ram (and their test cases), unused Python helpers, unreachable code.
   CMake leftovers, `#pragma message`, `_GNU_SOURCE` redefinition, all 15 `src/`
   compiler warnings (incl. a zombie "Send Memory Hints" block that sent nothing).
   Wired 2 orphaned gtests (ctest 8/8).
6. New findings: F-030 (eigvals_arnoldi silently uses dense NumPy; the native solver
   reportedly crashes), F-031 (a C++ test file asserts nothing in release builds).

**State:** old+new Python suites 802 passed / 34 skipped / 9 xfailed; ctest 8/8;
0 compiler warnings in `src/`.

## Session 1, part 7: 2026-11-24, critical fixes

- `fix(F-004,F-005)`: ParallelFor no longer deadlocks when nested (runs inline on pool
  workers) and waits for all tasks before rethrowing. Atomic thread count. New gtests
  verified to hang/fail on the old code. ctest 9/9.
- `fix(F-006,F-025)`: integer + - * wrap without UB (one set of wrapping functors in
  ScalarUtils.hpp); null memcpy guarded. **ASan+UBSan: 0 errors, 0 UB** (811 tests).
- F-001 root-caused; design decided and written into FINDINGS (integers never carry a
  lazy scalar; typed kernel with NumPy result dtypes). Implementation deferred to the
  next session because it belongs with the C++ operator-table consolidation (PLAN 4.3).
- **Benchmark correction:** the first parity baseline was taken under build load and is
  invalid. Quiet-machine numbers: only 2/8 ops at ≥0.90× NumPy; dot is ~100× slower
  (F-012). BENCHMARKS.md's "8/8" claim must be re-measured on the maintainer's machine.

**State at end of session 1:** Python 811 passed / 34 skipped / 9 strict-xfail (open bugs
F-001, F-002, F-003); ctest 9/9; 0 compiler warnings in src/; sanitizers clean.

**Next session, suggested order:**
1. F-001 (typed integer scalar kernel), then F-002 (`-A`, `int * A`, `A - int`) and
   F-003 (`cond`), which flips the 9 strict-xfails.
2. F-030: native Arnoldi crash (needed for R1); then skew eigensolver tests.
3. TESTS.md core: `tests/spec.py` and the conformance grid over all 16 dtypes.
4. CI: build and run the gtests; a UBSan job with `-s`; ruff-F and Skylos gates.
5. F-026: decide whether the C++ StreamingManager lives or dies (real larger-than-RAM run).

## Session 1, part 8: 2026-11-24, policy clarification: guesses may inform, never decide

- Maintainer clarified: guesswork is fine for warnings, advice and explicitly
  statistical operations; it must never change results (values, dtype, success/failure).
- The sampled int32 matmul overflow preflight (removed in `fix(F-028)`) was therefore
  allowed after all, and useful (an early warning before a long run ends in
  OverflowError). **Restored**, labelled advisory in code and message, garbled "≈"
  fixed, its test restored. F-028 tests now assert exactness whether or not it fires.
- README rule 12, FINDINGS F-028, VALUE_BOUNDS spec, and the warnings/dtype developer
  docs updated to the clarified rule.

## Session 2: 2026-11-24, scalar operators, export, cond, Arnoldi diagnosis

- **ScalarOps** (`include/pycauset/math/ScalarOps.hpp`, `src/math/ScalarOps.cpp`): one C++
  entry point for `A ⊕ s` (+ − * / and reversed, `-A`) with NumPy 2 result-dtype rules
  (weak Python scalars, strong NumPy scalars), exact typed kernels for integer/bit
  matrices, and triangular structure kept when 0 ↦ 0. Bindings: early exits in 17 typed
  overloads, 7 catch-alls now understand numbers (the pybind overload-order bug behind
  `A - 1` / `3 * A`), strict `py::int_` instead of `int64_t` (NumPy ints were losing their
  strong dtype via `__index__`). Fixes F-001 (wider than recorded: every int AND bit dtype,
  incl. causal matrices), F-002.
- **F-003:** `cond` now follows NumPy for every `p`.
- **F-033:** native NumPy export existed for only 3 of 13 dense dtypes; replaced ~150
  duplicated lines with one generic exporter; the Python fallback reads ints exactly.
- **F-032** found: unregistered template instantiations reach Python as bare `MatrixBase`.
- Two old tests that **encoded bugs** were corrected (int32 × 3.5 "should remain
  IntegerMatrix"; cond "should be Frobenius").
- **F-030 diagnosed:** the native Arnoldi no longer crashes, but it's an unrestarted
  single pass that ignores `tol` (silently inaccurate, ~1e-3). Plan: restarted method with
  convergence check (Spectra or Krylov–Schur). Public function stays on the exact NumPy path.
- New test file `tests/engine/test_scalar_ops.py`: 566 cases vs NumPy (values + dtypes).
- State: 1,398 passed / 34 skipped / 0 xfail; ctest 9/9; ASan+UBSan clean; the dtype probe
  is all "ok" except the documented bool counting policy.

## Session 2, continued: CI, F-034, conformance grid

- CI: `cpp-tests` job; ASan+UBSan (fatal) on PRs; both suites run (not yet observed on
  GitHub: workflows trigger on main/PRs only).
- Dtype-pair survey (980 combos) → **F-034 fixed**: int ⊕ float could overflow to inf
  (int32 100000 + float16 = inf) and int32 / int32 was float32; cross-kind results now hold
  the integer dtype; within-float under-promotion unchanged. **F-035 recorded**: mixed
  matmul with float16/complex has no kernel (64 combos); signed int ⊕ uint64 raises (32).
- `tests/engine/test_conformance.py`: every dtype pair × 5 ops; 894 pass, 104 xfail (F-035).
  Two of my own test-reference mistakes were fixed along the way (unsigned wraparound,
  complex16 export name); the library was right in both cases.
- F-032 (unregistered instantiations) scheduled with the rename sweep (PLAN 4.6).
- State: 2,295 passed / 34 skipped / 104 xfailed in ~20 s; ctest 9/9.
- `fix(F-035a)`: mixed-dtype matmul with float16/complex promotes operands via new
  `pycauset::cast_to` (72 grid cases now pass). F-036: the identity-matmul shortcut
  bypassed dtype rules and F-001's invariant; fixed, and `matrix_power` no longer seeds
  with a float64 identity. F-035b (signed ⊕ uint64) keeps raising by decision until value
  bounds. Gap cases in the grid now *run* under xfail so fixes surface as XPASS.
- State: 2,368 passed / 33 skipped / 32 xfailed (F-035b); ctest 9/9; ASan+UBSan clean.
- `tests/engine/test_invariants.py`: 400 cases (catalog of dtypes, views, causal powers,
  structured types × RAM/disk): element access, export, sum, transpose, @I, save/load agree.
  It found **F-037** (save/load of transposed views returned the untransposed matrix:
  silent corruption), fixed, and **F-038** (LazyMatrix lacks sum/.T/save), open.
- State: 2,760 passed / 33 skipped / 44 xfailed (F-035b, F-038).

## Session 3: 2026-11-24

- **precision_mode removed end to end** (R1 scope): C++ mode enum, thread-local and scoped
  guard; `set/get_precision_mode` bindings; `pc.precision_mode`; the `precision_mode` argument
  of `_debug_resolve_promotion`; 3 tests; 3 API pages, nav and index entries; guide
  sections. The under-promotion warning now says "Cast both inputs to float64". Also fixed a
  guide that claimed float32+float64 → float64 (it's float32, documented under-promotion).
- **F-030 fixed:** `eigvals_arnoldi` rewritten on Spectra (new dependency, header-only,
  MPL-2.0, system or fetched; THIRD_PARTY_NOTICES updated). Symmetric → Lanczos (float64),
  general → Arnoldi (complex128), raises on non-convergence, deterministic, works on
  disk-backed matrices via our matvec. Public function routed to native; NumPy fallback,
  stale crash comment and the Python streaming variant deleted. Accuracy 1e-3 → 1e-14.
  New `tests/engine/test_eigensolvers.py` (14 cases incl. skew solvers on causal matrices).
  API page rewritten (example verified by the snippet runner).
- Note: a "must raise on non-convergence" test proved unreliable (Spectra's residual
  estimate can underflow to 0 after many restarts), so it was replaced by a clustered-
  spectrum accuracy test. The raise path is covered by code review only.
- **F-038/F-039:** measured lazy vs eager (no benefit) → operators eager; found and fixed
  `C + C.T` / `C - C.T` silently dropping the lower half (two inconsistent structure
  resolvers, neither orientation-aware; now one). Then **deleted the expression engine**:
  `include/pycauset/matrix/expression/` (8 headers), `MatrixOps.{hpp,cpp}`,
  `bind_expression.cpp`, `MatrixBase`'s expression-based assignment operators (the compiler
  confirmed no other users; they also copied through a double buffer, which drops imaginary
  parts), 2 C++ lazy test files, the lazy-only Python test file, `LazyMatrix` names in
  Python, the internals page and lazy claims in 4 guides. The NumPy-ufunc section of the
  NumPy guide (false since before; F-008) now states the truth.
- State: 2,787 passed / 32 xfailed (F-035b); ctest 7/7 (2 lazy test programs removed).
- **F-026 resolved / F-040 fixed:** the C++ streaming engine is live but was unreachable
  in tests (it keys off real free RAM, not `set_memory_threshold`). Added internal
  safety-margin helpers and a trace to force and verify it: matmul and element-wise
  streaming are correct for plain operands, but views (transpose, slices, scalar views)
  silently produced wrong results and complex/mixed dtypes threw. Streaming is now
  restricted to what it handles; everything else uses the direct kernels.
  `tests/engine/test_streaming.py` (54 cases).
- Sanitizer builds now use `-j1`: two parallel sanitized compiles of the monolith files
  exceed the container's memory (OOM-killed twice). Another argument for splitting them.
- F-041a: `pc.TriangularMatrix` was a constructible pure-Python toy matrix; now an abstract
  isinstance type (its docs already said so); ~60 dead lines removed. F-041b (dtype-deferred
  `zeros()` wrapper) left for the maintainer: it was a deliberate R1 product feature.

## 2026-11-24 session 4
- Maintainer: lazy evaluation is a wanted feature for ALL dtypes and structures; plan it thoroughly.
- Probe `review/probes/view_semantics_probe.py`: views exist for float scale and all transposes; integer/bit/vector scaling copies (F-042); no mutation leaks; Diagonal/Symmetric .T copies (F-044).
- Measured: 2A+3B costs 2x A+B (F-043); (A@B)@v 236 ms vs A@(B@v) 41 ms at n=3000.
- Wrote features/LAZY.md (exactness tiers E/A, catalogue L1-L6, architecture ViewSpec/ExprNode, test oracle, phases). PLAN Phase L added.
- CUDA moved to experimental/cuda (dormant core hooks listed in its README).
- MatrixType -> Structure enum (causal = TRIANGULAR + BIT).
- One Python class per structure with .dtype (RESTRUCTURE 3.1 item 4 revised): DTypeDispatch.hpp
  visitor, polymorphic type hook, generic element access; Python facade, persistence, tests and
  docs migrated. Findings: F-045 (view get/set wrong), F-046 (size-based float32 + structure
  inference), F-047 (eig float32 -> float64, open), F-048 (stale installed package in tests/probe).
- Suite: 2,825 passed / 7 skipped / 33 xfailed; ctest 7/7; doc pages failing 70 -> 60 (F-008).

## 2026-11-24 session 5
- Causal-set lazy forms checked (n=600): K strictly upper triangular; W = (sqrt(AᵀA)+iA)/2 holds (rel 6e-8 via the squared route); real eigh 22 ms vs complex 87 ms; sum(C@C) = (1ᵀC)(C1) exactly. Added LAZY.md L7.
- F-043 fixed for element-wise ops (StridedReader); F-049 int64 view precision, F-050 conj/transpose/symmetric-clone view bugs fixed; tests/engine/test_views.py (326 cases). Suite 3,151 passed.
- L1: integer scale views (dense+triangular) on; readers: get/getitem/export/strided/matvec/fold/~ via materialize; 5*(3*(2*A)) int32 85 -> 0.21 ms.
- ASan+UBSan clean on the engine suite after the session-5 kernel/reader changes (2,830 passed). L2a done: A±Aᵀ packed.
- L2b: BitClosureMatrix (C±Cᵀ over bits), _set_lazy oracle, is_lazy, pc.materialize; test_closures.py (61 cases). 3,671 passed.
- Closure matvec word-level: n=20000 top-6 PJ-like spectrum 1.8 s, 99 MB peak. eigvals_skew via zheevd (1.8x).
- ASan+UBSan clean after closures/bit kernels/zheevd (engine suite 2,899 passed, 0 reports).

## 2026-11-25 session 6
- Investigation: arbitrary-width integer dtypes (features/BIT_PLANES.md). No new user dtypes;
  F-055 (exact int matmul through float64 BLAS, 50x) is the bigger lever; bit planes later as
  an internal encoding behind value bounds. F-054 bit ops word path restored.
- Maintainer decisions: zeros/ones/empty default float64 with `dtype=` (F-041b done); tier-A
  last-digit float differences accepted for laziness.
- F-047/F-056 (eigen precision, float32 vectors), F-057 (RAM storage = anonymous memory;
  element-wise 3x faster than NumPy here), gemv matvec (23.6 -> 1.6 ms).

## 2026-11-25 session 7
- F-012: thread-pool spinning (OpenMP + our OpenBLAS + NumPy's OpenBLAS) was the dominant
  slowdown; `import pycauset` sets OMP_WAIT_POLICY / OPENBLAS_THREAD_TIMEOUT defaults.
  Export 250 -> 0.56 ms; dot via BLAS. r2_parity: most ops 0.8-1.1x (determinant 0.68x open).
  Benchmark no longer times an export inside every op.
- Warnings: removed the C++ warn-once set (it overrode Python's filter: simplefilter("always")
  could not re-enable a warning); removed accumulator-detail warnings (noise, no surprise).
- F-051: integer dot is an exact Python int (`vector_dot`); `v @ u` for int32/int16 had ignored
  the vector's factor (wrong result).
- Found: vectors lack `/`, `v - s`, `s - v`, unary `-`, `abs`, element-wise `*` and `/`; vector
  scalar ops turn int8/int64/uint* into float64 through double. Next: route vector ops through
  the matrix machinery (a dense vector is an n x 1 matrix over the same storage).
- F-058: vectors = 1 x n matrices over the same storage (`math/VectorOps.hpp`); vector
  arithmetic complete and NumPy-typed; matrix operators one binding path (`matrix_arith`,
  adds the missing `s / A`); ~1,400 lines of vector kernels/overloads deleted. Scalar kernels:
  contiguous same-dtype fast path + flat-block parallelism (`2*v` 6.4 -> 1.2 ms).
- Build note: ScalarOps.cpp instantiations are memory-hungry; the contiguous fast path is
  limited to same-dtype results (all-pairs OOMed a 15 GB container at -j1).
- F-051 closed: `pc.sum` (`math/Reductions.cpp`) returns NumPy kinds (exact int / float /
  complex), deterministic float order, popcount for bit storage (|C| n=20,000 in 2 ms), O(1)
  for closures; old device/solver sum (complex, OpenMP reduction, virtual per element) deleted.
- Linear algebra × views probe found F-059..F-063 (complex det/trace/inverse lost imaginary
  parts; matmul ignored conjugation incl. A.H @ B; eigvals ignored scale views; zero-offset
  windows read as contiguous in export/solve/svd; triangular det 0 for most dtypes). Fixed at
  the root: `is_subview()` replaces `has_view_offset()`, `write_out`/`is_plain`, LA entry
  guards. test_linalg_views.py (287 cases).
- Maintainer: the recurring "op X on dtype/structure/view Y is wrong or slow" class must be
  catalogued exhaustively, not found by accident: PLAN Phase C (operation atlas).
- Build note: the normal build OOMs at -j2 now (CpuSolver + ScalarOps); use -j1.

## 2026-11-25 session 8
- Atlas C.1 done, C.2 first run: 60,738 cells. Wrong cells traced to 12 engine bugs
  (F-064..F-075, all fixed and verified by direct reproduction) plus oracle bugs (integer
  cast overflow, np.conj(bool) -> int8, complex inputs cast to real for norm, 6-digit sort
  for spectra, signed zeros). Engine changes: triangular clone keeps has_diagonal;
  antisymmetric needs a signed dtype; triangular matmul orientation/diagonal; native solve
  for every dtype/structure + vectors (?gesv), solve_triangular/lstsq/slogdet rebuilt on it;
  device `determinant` replaced by `lu_pivots`; conj-view complex factor; window save; ~ on
  structures; mixed int kernel dense-only. Python: matmul/solve/matrix_power shortcuts and
  silent fallbacks removed (F-067, F-068, F-073).
- Maintainer asked why so many simple bugs exist. Answer recorded as Phase N in PLAN: four
  patterns (dtype-selected kernels that assume layout; optional view flags; duplicated rules;
  silent fallbacks) plus example-based tests that never enumerated combinations.
- Decisions taken (maintainer may veto): `~` follows NumPy (complements every element of a
  structured matrix); user-set properties no longer steer dispatch or change results (old
  tests asserting that removed: test_properties_dispatch.py, two others).
- Maintainer approved Phase N and stated the review's purpose: the code was grown feature by
  feature (AI-generated over ~a year) without integration; integrating it is part of the review.
- Atlas reruns: 2,446 wrong cells → 101 → 6 → 0 (F-076..F-079 fixed on the way; oracle made
  deterministic: CRC32 seeds instead of per-process str hash, well-conditioned operands for
  linear algebra, float16 overflow compared as float16). CI test passes (40 ops, 34 s).
  Remaining report: 8,942 generic and 3,056 NumPy-round-trip cells, 1,399 unsupported → Phase N.
- Phase N.1 started with matmul (F-080). The device kernels now state their contracts and
  throw on anything else; `dispatch_matmul` is five rules plus one normaliser. Removed: ~25
  front branches, 9 per-element device loops, 4 member `multiply` entry points (net -930
  lines). Atlas: matmul generic 519 -> 0, total generic 8,942 -> 6,386; still 0 wrong cells.
  Classifier: on O(n³) ops up to 4n² accessor calls are normalisation (documented).
  Old test `test_bit_mixed_fastpaths.py` now asserts the one `cpu.matmul.bit_x_dense` tag.
- Maintainer asked: does Phase N scale to new views/structures/ops; why no float16 diagonal;
  is "fast" NumPy speed. Answers: a shared converter (N.2) + declarative normaliser (N.1b)
  make a new view/structure one change; the structure gaps have no obstacle (N.5, one
  decision on complex symmetric vs Hermitian); "fast" was only a path label, so the timing
  pass (C.3) was built first.
- Timing pass findings: F-081 (cached sum/det/trace/norm/eigen/inverse went stale on
  `M[i,j] = v`; trace/det answered from user flags; file-backed inverse forced to NumPy):
  all result caching removed (~1,000 lines, 2 modules, 2 test files). F-083: per-call
  overhead 30-50 µs; virtual-call conversions dominate cubic kernels; the interim
  "4n² is normalisation" classifier rule reverted (matmul honest count: 557 fast, 290 generic).
- N.2 converter (F-084): one written view rule + typed readers per class in its own TU (the
  first attempt instantiated one reader per result dtype x class and OOM-killed the compiler;
  narrowing through int64/float64/complex128 fixed it). First version recursed for complex
  results (stack overflow) and gave +0.0 for 0.0 x (-1-0j): both caught at once by the
  atlas. Generic 8,598 -> 4,986, matmul 837/847 fast. Atlas window no longer includes the
  export of the result (it double-charged export reads to the op).
- Maintainer: the operation procedure must be documented and survive; the missing types are
  a big hole ("the heart of PyCauset"); complex symmetric and Hermitian are separate. Done:
  `Adding Operations.md` rewritten (Phase N procedure), `Adding Types.md` rewritten (the
  catalogue), `CLAUDE.md` entry point. N.5.1-N.5.4: one catalogue (F-087), 9 new structure x
  dtype pairs + Hermitian/skew-Hermitian; the new pairs found 5 existing bugs (45 atlas ✗),
  all fixed at the root. Atlas 77,372 cells, 0 ✗.

- N.3 (F-090, F-091): every linear-algebra and vector-product entry in the engine.
  `CpuLinalg.cpp` templated LAPACK kernels (eigh, eig, cholesky, qr, lu) for the four
  LAPACK dtypes; native pinv, qr modes, outer (any lengths), cross, norm(ord), matrix_rank,
  cond. `_internal/ops.py` makes no NumPy computation. Found on the way: matrix_rank of a
  triangular matrix counted its diagonal (every causal matrix had rank 0); four property
  shortcuts changed results; file-backed operands sent matmul/invert through a per-element
  NumPy path (float results). New atlas ops eig, eigh (residual checks; eigh against the
  Hermitian matrix of the lower triangle, as LAPACK reads it). Atlas 79,781 cells: 0 ✗,
  NumPy round trips 4,209 -> 0, ok 39,123 -> 41,570 (lu's 908 raises gone).
- Properties removed (maintainer: flags, then user notes too; F-092) with their C++ bitmask,
  GPU-routing hook, wrappers and saved-file namespace; F-082 helpers return structured classes
  (`pack_as`); `pc.hermitian`. F-093: loaded files were written in place; now copy-on-write
  mappings and atomic saves. F-094: typed row/diagonal readers for every class; det/slogdet
  (structure rules + one ?getrf template in NumPy's precision), sum, trace, bool write-out,
  one NumPy exporter, element-wise rows. Atlas harness: single-precision linear algebra is
  checked against NumPy in single precision with single-precision tolerances (the tolerance
  came from det's float64 result dtype). Atlas: 0 ✗, generic 10,152 -> 3,730, fast 31,379 ->
  37,599. N.6 first cut: debug strings were built on every allocation (~28 µs per op).
- F-095: matvec/vecmat are matmul with the vector as a column/row (~1,160 lines of kernels
  and device interface deleted; the bit-closure kernel kept as a structure rule). Moving them
  surfaced F-097: hand-built view copies (multiply_scalar / transpose per class) passed the
  transposed shape as the storage shape and swapped window offsets; the square-only atlas
  never saw it. Now two shared O(1) views (scaled_clone, transposed_clone) and atlas views
  rect_T / rect_T_scaled. F-096: per-call overhead first pass (debug strings, trace
  deep-copy, pool wake-ups for tiny loops): pc.sum 51 -> 0.7 µs, pc.matmul 136 -> 54 µs.
  Atlas 88,361 cells, 0 ✗, fast 40,212, generic 1,556 (from 10,152 this morning).
- N.6: stack sampling (gdb) found the MemoryGovernor re-reading /proc/meminfo on every
  allocation; with that, heap storage for small objects and the earlier cuts, `a + b` on
  4 x 4 went 29 -> 1.9 µs. F-098: export's silent Python fallback removed; dot, diagonal
  matmul, inverse rules and complex32 element-wise typed. Atlas: 88,361 cells, 0 ✗, fast
  41,529, generic 239 (10,152 at the start of the night).
- Timing pass with pycauset imported first and paired sampling (11,292 cells, n = 1024 for
  O(n^2), 384 for O(n^3)): linear algebra is near NumPy (dense float64: det 0.97x, slogdet
  0.97x, solve 1.7x, svdvals 1.4x, eig 0.75x, eigvals 0.74x, inv 0.82x; medians over every
  structure: eigh 0.81, cholesky 0.75); element-wise O(n^2) is the gap (dense float64 add
  0.81x, add_scalar 0.33x, complex-factor scaling 0.21x; structured element-wise ~0.1x;
  per-call-bound ops such as trace and dot at 0.05-0.2x). The 0.9x target is met for 2,847
  of 11,292 cells. Found on the way: two OpenBLAS pools (NumPy's and ours) spin against
  each other when NumPy is imported first (warning + import order; one-pool build = PLAN 6.0);
  fresh 8 MB results page-fault on every write (calloc storage, in build).

## Session 9 (2026-11-27): order changed to cleanup first
- Maintainer asked whether cleanup should precede features. Agreed: the safety net (atlas,
  suites) exists now, and speed/features built on code about to be split or deleted would be
  done twice. PLAN order: Phase 4 cleanup -> test health -> docs truth -> speed and features.
- F-099: packed-storage element-wise rule (sym+sym 1.5x NumPy, diag+diag 21x); tri+tri needs
  `has_diagonal` in the resolved result shape (open, with 4.3).
- 4.1: dead-code tools re-run; ~900 lines of dead C++/Python removed (helpers, uncalled
  device methods and their CPU/AutoSolver/CUDA implementations).
- 4.7 / F-100: the IO trace reported a Python routing guess that the engine never read;
  `set_io_streaming_threshold` controlled nothing (a test that "forced streaming" with it never
  streamed). Planner deleted; traces now carry operand facts and the engine's kernel log.
  Gates: 4,448 + 3,735 passed, atlas 88,361 cells 0 wrong, CI gate 42 passed.
- Test retirement (4.5, TESTS.md §4): per-file Python coverage plus a C++ coverage build
  (`build/cov`) comparison. 40 old files deleted once their unique lines were covered by three
  new files (warnings, API surface, interop); 19 physics files moved to `tests/physics/`.
  The new interop tests found and fixed F-102 (matrix + vector), F-104 (`m[...]` broken by
  a null `py::slice()`, list / NumPy-integer indices, `ndarray @ matrix`); the five matmul
  bindings are one helper and `.multiply` is gone. F-103 (Python int -> int32 vs NumPy int64)
  is open for the maintainer. Gates: 4,443 + 3,923 passed, atlas 0 wrong, CI gate 42.
- Maintainer decisions: F-103, Python integers stay int32 (documented rule; no value-based
  narrowing in constructors); order stays cleanup -> tests -> docs -> speed -> features, F1
  (value bounds) included, which later makes minimal-dtype storage safe.
- 4.5 done: `tests/python/` retired (72 files deleted after coverage checks, ~8,100 lines; 19
  physics files -> tests/physics, 9 block-matrix files -> tests/blockmatrix). New engine
  files: test_storage, test_persistence (one container header reader now, the duplicate
  removed; tie-break documented), test_stress (fuzz, threads, leaks: coverage can't see
  them; threaded I/O verified on Linux, 20/20). F-106: OpRegistry removed. storage_debug.py
  (unused) removed.
- Physics parked (maintainer): `experimental/physics/` holds causet/spacetime/field/
  synthetic/vis, the native sprinkler and spacetimes, their bindings, tests, docs and
  guides, and the gallery script (README with a bring-back checklist). The link-matrix
  kernel moved into the engine (`src/math/CausalMatrix.cpp`; windowed views rejected,
  portable `countr_zero`). Docs pass started with the pages physics touched: README,
  Quickstart, Examples, the three index pages; their code runs in `test_doc_snippets.py`
  (which caught `pc.inverse` in my own Quickstart draft).
- Maintainer: causal sets are R1. Back in the package: CausalSet / causet, spacetime
  (MinkowskiDiamond only), synthetic, the native sprinkler. F-105 fixed (true d-dimensional
  diamond, one native implementation), F-107 fixed (validation path counts). Fields, plots,
  other spacetimes stay parked. No backwards-compatibility shims (no users). Causal-set docs
  and guides back, edited to R1 and run in test_doc_snippets.py.
- Maintainer: lightweight plotting is R1 (a later release is about visualization). Back in
  the package: `pc.vis` (embedding, Hasse diagram, causal matrix, `show`), the CausalSet plot
  methods; `MinkowskiDiamond` declares `boundary()` / `display_axes()`. Tests in
  tests/engine/test_plots*.py (cylinder / box / custom-spacetime cases dropped); the
  Visualization guide and vis pages edited to the diamond and run in test_doc_snippets.py
  (`fig.show()` stubbed).
- `plot_hasse` drew links from a NumPy `C & ~(C @ C)` product; it now uses the engine's
  transitive reduction (`CausalSet.links()`, or of the induced suborder when subsampled).
  The unused `to_embedding` hook is gone from vis.py.
- Docs truth pass (Phase 5): Compute Architecture rewritten (CPU-only path, kernel file map,
  LAPACK routines per operation, dormant GPU hooks named); Algorithms rewritten (no GPU, the
  real sprinkler: it holds all coordinates while it runs, serial O(n²) pair loop, on the
  Phase 6 list); Memory and Data direct-path rule (no pinning tiers); Block Matrices leaf
  dispatch (by type, no fallback); NumPy Integration (`copy=False` never gave a view:
  export is always one copy). Next: documentation/dev and documentation/project.
- Docs truth pass, documentation/dev: Codebase Structure, Bindings & Dispatch, Python
  Internals, Testing & Benchmarks, Build System, Square-only Assumptions rewritten to the
  code; Warnings & Exceptions gains "the engine never prints"; Restructure Plan,
  performance_optimizations, R2_QA_AUDIT, R2_PERF_FINDINGS deleted (history, wrong now).
  BENCHMARKS.md rewritten: how to measure, today's numbers (LAPACK ops 0.5-0.7x, F-108),
  where PyCauset is ahead by construction; the stale Windows-era graphs deleted.
- Scripts: benchmarks/bench_coverage and bench_structures (superseded by the atlas and its
  timing; bench_structures used the removed properties), tools/stress_100gb_matrix
  (FloatMatrix, a maintainer-local path), tools/macos_hang_diagnose (its bug is fixed),
  tools/check_native_exports (a list of class names removed long ago),
  tools/audit_public_surface (now a test) and tests/stability (FloatMatrix; test_stress
  covers it) deleted. bench_ram fixed. The continuum-limit benchmark and the field /
  spacetime demos moved to experimental/physics/scripts, install_cuda12.ps1 to
  experimental/cuda/tools. Empty tests/physics removed.
- F-109 (engine prints; header mapped as data) and F-110 (internal native helpers public;
  dead `pc.seed`) fixed. `_debug_resolve_promotion` is the native function (the Python
  wrapper only re-checked that it exists).
- C++ tests: `tests/test_symmetric_matrix.cpp` no longer compiled (old SymmetricMatrix
  constructor and AntiSymmetricMatrix class; an assert-based main linked with gtest_main),
  so the CI C++ job could not build. Deleted; its one uncovered behaviour (antisymmetric
  diagonal writes raise, lower writes store the negation) is `test_antisymmetric_storage_writes`.
  ctest: 5/5 suites pass. Stale binaries of removed tests (op registry, lazy) cleared.
- Gates: 4,111 + 4,053 (lazy off) passed, atlas CI 42, ctest 5/5.
- Docs truth pass, documentation/project: Contributing (C++20, CMake 3.24, OpenBLAS/LAPACKE,
  the real test commands, no CUDA), Philosophy (integer scaling is a view too), Release
  Process rewritten (publish.yml runs on a published GitHub Release, not on push to main;
  tagging alone publishes nothing), Installation guide (build.ps1 flags that do not exist).
  `requires-python` 3.8 -> 3.10 (`Path | None` in _storage.py already needed it) and
  `numpy>=2.0` (NumPy 2 is the oracle).
- PLAN 5.3 (part): the executed plan archive (20 files) and R1_EXECUTION.md deleted (the
  live plan is review/PLAN.md; git keeps them); the R2 physics plans and the causal-math
  catalog moved to experimental/physics/docs/plans. Merging TODO.md / R2_ROADMAP /
  R2_PLAN_MAP into one roadmap waits for the maintainer (it decides release content).
- The docs site did not build: an empty "Concepts:" nav section made mkdocs abort, so
  docs.yml could not deploy. Fixed; four broken links fixed; the nav now lists every page
  (the Functions list is generated from the files; a Developers section holds dev/ and
  project/). docs.yml installs requirements-docs.txt. Remaining build warnings are
  roamlinks reading `[[1, 2], [3, 4]]` in code blocks as links (rendering is correct).
- PLAN 5.1 done: `test_doc_snippets.py` now runs every page with Python code (README, all
  guides, all API pages: 81 pages; blocks from the first `import` on, earlier ones are
  signatures). Running them all found: F-111 (docs said slices write through; views are
  copy-on-write: docs fixed, maintainer question), F-112 (integer / paired-array indices
  kept two axes: fixed), `pc.I` documented with `identity`'s input forms (it is the
  IdentityMatrix class), asarray's class names, `pc.np` in the Matrix Guide, examples using
  files they never created, an inverse of a 2 x 3 matrix, CausalSet method signatures
  tagged as runnable code. The Visualization guide sprinkled 100,000 points (90 s); now
  5,000. Pages run with lazy results on (the default) under PYCAUSET_LAZY=0 too.
- Gates: 4,191 + 4,133 (lazy off) passed, atlas CI 42, docs build clean.
- PLAN 5.2 (API pages against the code): a signature checker over every function page
  found the svd page saying "not available" (it is), the invert page describing a NumPy
  fallback, Gaussian elimination, no integer support and a 1e-12 tolerance (all false:
  `?gesv`, every dtype, structure kept), slogdet "uses determinant()", causal_matrix /
  set_memory_threshold parameter names. Rewritten. `bitwise_not` / `invert` take `a` (as
  documented and in NumPy). Every `getattr(_native, name, None)` guard in the Python layer
  (a fallback for a symbol the build always provides) replaced by the direct reference;
  set_memory_threshold / get_memory_threshold / norm simplified. CMake asks for Python 3.10.
- PLAN 5.5: `documentation/internals/Architecture.md` is the map (rewritten to the code);
  review/ARCHITECTURE.md is a pointer. CLAUDE.md and review/README point to it.
- Gates: 4,192 + 4,134 passed; docs build clean.
- Phase 6 started with F-108 (6.0a): LAPACK column-major on the row-major buffers (solve /
  invert / det / slogdet / cholesky / eigh / svd / qr), svd values-only mode, and the
  OpenBLAS thread timeout 4 -> 18 after measuring 4..28 for factorization speed and
  NumPy / PyCauset interleaving. r2_parity 9/9 at parity; BENCHMARKS.md, Performance Guide,
  Compute Architecture updated. QR now equals NumPy's to the last bit of sign convention.
  Gates: 4,192 + 4,134 passed, atlas CI 42.
- 6.0b: `lstsq` is an engine operation (entry in LinearAlgebra.cpp, device method, CPU
  kernel ?gelsd with NumPy's cutoff, column-major copies): 0.65x -> 1.2x NumPy, same
  answers (rank-deficient minimum-norm included). The lstsq page described the normal
  equations; rewritten. experimental/cuda README notes the new device method.
  Gates: 4,193 + 4,135, atlas CI 42, ctest 5/5.
- 6.1 started (element-wise), from the atlas timing of `add` (219 of 441 cells below 0.9):
  * the packed element-wise kernel accepts transposed diagonal / symmetric operands
    (transposing them changes no element): diag.T + diag.T 7.1 -> 0.04 ms (1.14x NumPy);
  * Hermitian +- Hermitian, Hermitian * Hermitian, skew-Hermitian +- skew-Hermitian keep
    their class (StructureResolver), when both operands are plain and of the result dtype so
    the packed kernel computes them (the per-element structured paths are real-only):
    13 -> 1.1 ms (1.12x), and the result is a HermitianMatrix (was dense);
  * normaliser rule A.T op B.T = (A op B).T for dense operands (add, subtract, multiply,
    divide): contiguous reads, result returned viewed transposed as NumPy keeps column
    order: 2.2 -> 0.33 ms (1.8x);
  * the atlas CI caught two regressions on the way: complex32 Hermitian (own storage class,
    now excluded) and F-113 (fixed). tests/atlas/timing.py: a subset run merges into
    timing.json instead of overwriting the report with one operation.
  Still open: bool structured operands (bit storage into int32 results, ~11 ms), small
  per-call overhead, complex32 vectors.
- Findings sweep (status of every "open" finding checked against the code): F-007 (stub
  missing 42 public names + a nonexistent MatrixMixin: generated, test keeps it complete),
  F-016 (export guard by size only, as decided: implemented in the engine and Python
  guards, docs in eight places), F-008 / F-009 / F-015 / F-031 / F-082 closed (fixed
  earlier or by this session's work), F-013 documented, F-011 documented as an in-RAM
  limit (PLAN 6.3), F-114 new (NumPy import refused arrays that would be file-backed).
- Dead code: DenseMatrix's float64-only `submatrix` / `qr` / `lu` / `eigh` / `eigvalsh` /
  `eig` / `eigvals` members (~180 lines, no caller), `MemoryGovernor::should_use_direct_path`,
  export_guard's `backing_kind`, a duplicated benchmark function, unused imports / locals
  (ruff F401 / F841 / F811 clean for python/, tests/, benchmarks/). Built after the timing
  run (building during it would skew the numbers).
- Structured rows / columns: `M[i, :]` and `M[:, j]` of every structure return a vector (they
  raised NotImplementedError for all structured classes); `CausalSet.past` / `future` use
  them (O(n) instead of exporting the n x n matrix), `relation_fraction` counts with the
  engine's popcount `sum`, `is_chain` / `is_antichain` read single elements.
- 4.8 (C++ silent fallbacks: warning category, NumPy-scalar check), 4.9 (directory READMEs),
  4.6b (milestone names out of code and docs; benchmarks/r2_parity.py -> parity.py) done.
- Full atlas timing (11,295 cells): 6,306 below 0.9x (8,445 before this session's work);
  slowest: dot 0.05, bitwise 0.1, matvec / vecmat 0.13, trace 0.29, scalar add / sub and
  div ~0.3. Gates: 4,199 + 4,141 passed, atlas CI 42, ctest 5/5, docs build clean.
- 6.1 continued, from the full timing: matrix-vector / vector-matrix products forward to BLAS
  gemv (OpenBLAS 0.3.26 ran ?gemm with one column through the full packing: float64 197 ->
  71 us); exact integer dot reads raw storage with per-width exact accumulators (int64 for
  8/16-bit, 128-bit without checks for 32-bit; 8.5 ms -> 0.3-0.9 ms, 0.04x -> 0.5-1.5x);
  complex dot through BLAS ?dotu / ?dotc for every conjugation (16 ms -> 0.34 ms, parity;
  the typed path no longer uses std::complex's operator*, which calls the C99 recovery
  routine per element). Unit-vector dot keeps the O(n) read: a shortcut would differ from
  NumPy when the other vector holds inf / NaN (0 * inf). Gates green.
- The in-tree build (build/cpp) was configured RelWithDebInfo (-O2): GCC 13 at -O2 does not
  vectorize loops that need a runtime alias check, so element-wise kernels measured several
  times slower than in the Release (-O3) wheels users get. Reconfigured Release; CLAUDE.md
  and the Build System page say to time Release builds only.
- Scalar ops (add / sub / mul / div by a scalar): the contiguous fast path loops over flat
  spans (no per-element row / column bookkeeping), hoists the view-factor test and uses
  restrict locals: int8 / uint8 are char types that may alias anything, which kept the loop
  scalar. int8 + 7: 408 -> 68 us; int16 / int32 / int64 / float32 + s now 1.6-2.3x NumPy.
- Char-type aliasing, fixed where it costs: `ParallelForRange` (func(begin, end)) for kernels
  that write their own loop with restrict locals; used by the dense and packed element-wise
  kernels and the bitwise kernels (whose per-element operator switch also moved out of the
  loop, and whose output is no longer zeroed first). int8 & int8 320 -> 125 us (parity);
  element-wise add beats NumPy for every dtype but int8 (0.8x). Scalar ops on symmetric /
  antisymmetric inputs of the same element type run over the packed storage (int8 sym + 7:
  ~8 ms -> 0.19 ms, parity; still a SymmetricMatrix). Full atlas: 0 wrong of 88,361.
  Per-call: the IO-trace context manager is a class (3.2 -> 2.9 us for pc.trace).
- Frobenius norm: a transposed / conjugated dense matrix reads its whole storage (it took the
  per-element path, 0.03x); other dense dtypes one contiguous pass; complex through BLAS ?dotc
  (2x NumPy). Full atlas timing after this round: 6,057 of 11,295 cells below 0.9x (8,445 at
  the session start).
- Structured matvec / vecmat (float64 / complex128 results) run over the packed storage: one
  pass over the stored rows gathers row . x (BLAS dot) and scatters the mirrored half into a
  per-chunk buffer (symmetric, antisymmetric, Hermitian, skew-Hermitian, triangular, with
  every view). Diagonal: 9 us (5-13x NumPy). Symmetric 1024: per-element path -> ~190 us, still
  0.3x NumPy's dense gemv (which reads twice the bytes but runs a tuned kernel); a hand-fused
  gather+scatter loop measured slower (390 us), so the BLAS gather stays. Remaining gap is
  logged in BENCHMARKS (open: a blocked symv-style kernel). Atlas report: a subset run
  (`python -m tests.atlas.report matvec`) now merges into the full report instead of
  replacing it, like the timing harness. Full atlas: 0 wrong of 88,361.
- Bulk stored-value reader (`include/pycauset/math/RawRows.hpp`): rows of a dense (windows,
  transposes), triangular, symmetric-family or diagonal matrix straight from the packed
  storage, 16 columns at a time for transposed reads (one column at a time hit a single cache
  set). The typed row reader (ViewRead), the scalar-op / to_dense loop and the element-wise
  row loader use it; the view rule is still applied per element by `view_value`. Also: the
  scalar-op arithmetic runs with the operator fixed at compile time in every loop
  (`apply_span`; the generic loops switched per element), the row reader tiles so ParallelFor
  gets >= 32 items (8 tiles ran inline), and scratch buffers / wide copies are not zeroed.
  int32 1024: tri & tri 2.6 -> 0.64 ms, ~tri 1.9 -> 0.34 ms, ~(D.T) 3.5 -> 0.67 ms,
  diag / diag 6.1 -> 1.9 ms, tri / tri 6.2 -> 2.0 ms (NumPy 0.3 / 0.9 ms). Full atlas: 0 wrong.
- dot with a unit vector: u_k y_k, plus the 0 * y_i terms only where they matter (an inf /
  NaN y_i makes NumPy's sum NaN; checked with one vectorized pass over y's exponent bits).
  float64 1M: 6.8 ms -> 0.16 ms (NumPy 0.05-0.35 ms by run), float32 faster than NumPy.
  Integer unit vectors with integer vectors return an exact Python int like every other
  integer dot (they returned a float).
- sum: integer and float32/float64 sums run in parallel chunks over the flat storage (full
  dense matrices and vectors) or bulk-read row tiles (triangular, symmetric family, transposed
  and windowed dense); small integer types accumulate in int64 per chunk (exact), 64-bit ones
  in 128 bits; floats with four accumulators. Chunks combine in order (deterministic). 1M
  elements: int32 vector 2.3 ms -> 0.12 ms, dense float64 0.69 -> 0.15 ms, symmetric int32
  0.81 -> 0.38 ms (NumPy ~0.29 ms). Full atlas: 0 wrong.
- IO trace (F-100) keeps raw operand facts (shape, dtype, backing file) and the kernel list
  per call and formats the record when `last_io_trace()` reads it: pc.trace on a 64 x 64
  3.4 -> 2.5 us (the engine call is 0.6 us; the rest is the Python wrapper layers).
- Python dead code (coverage run of the whole suite: 84% lines, 27 never-executed functions,
  from 76% / 87 at the session start): NumPy is a dependency, so every `_np is None` /
  `np_module is None` branch is gone; the pure-Python nested-list coercion of
  `causal_matrix` (coerce_general_matrix, coerce_sequence_rows) became `np.asarray` into the
  NumPy path; `ops._as_pycauset_vector` (no callers) removed. Newly tested: pc.matmul with
  array-like operands, causal_matrix from lists / matrices.
- Silent-exception sweep (Python, second pass, 4.8): import guards around our own modules
  (BlockMatrix, SubmatrixView, ThunkBlock, NumPy in persistence; 6 sites) turned any import
  error into "feature absent" with `X is not None` checks downstream; they are plain imports
  now. Saving a BlockMatrix no longer drops a child's integrity pin (payload_uuid) when
  reading the just-written child fails: that raises. Kept: the Windows DLL search probes in
  `_internal/native.py` (best-effort path discovery; to narrow after the Windows run).
- Bit storage in the bulk reader: dense and triangular bit matrices (and transposes) unpack
  64 bits per word into byte rows; their `get` is an out-of-line call per element. Scalar ops
  on bit sources take the tile path for every result type (bit arithmetic counts in int32).
  The Frobenius norm reads structured, windowed and bit storage through bulk tiles too
  (`cpu.norm.bulk`). 1024 x 1024 bool: M + 3 1.1-1.5 ms -> 0.24-0.40 ms (NumPy 0.6), M / (M + 1)
  9-11 ms -> 2.2-3.2 ms (NumPy 1.9-3.4), norm 1.5 ms -> 0.32-0.48 ms (NumPy 0.64). Full atlas
  0 wrong.
- Element-wise row loop (`rows_binary`): an operand stored in the result type with no view is
  read in bulk straight into the row buffer, and a plain dense one in place (no copy); a
  structured result computes only its stored columns (half, for symmetric / triangular) and is
  written straight into its packed rows (`set()` per element paid ensure_unique and the
  triangle checks). The bulk reader's dense transpose is a branch-free blocked gather, and it
  reads the antisymmetric diagonal as +0 (F-078; a materialized `anti * -1.0` stores -0.0).
  1024 float64: `D.T + D` (a SymmetricMatrix result) 3.2 -> 1.9 ms (NumPy on the same
  transposed view 7-10 ms), tri * dense 1.55 -> 1.27 ms (NumPy 1.26), sym + dense 1.9 -> 1.6.
- Dead code: `batch_gemv` (device interface, AutoSolver, CpuDevice, CpuSolver; F-116). Full atlas
  0 wrong.
- Derived-value cache, D.1 + D.2 (scalar results). `MemoryMapper` (the storage every view of a
  payload shares) carries a version and a cache map; `PersistentObject::ensure_unique`, the
  copy-on-write gate every writer passes before changing bytes, bumps the version and drops the
  map. `cached()` (`include/pycauset/math/DerivedCache.hpp`) wraps det, slogdet, trace, sum,
  the matrix norms and rank; entries are keyed on the exact view (class, structure, factor,
  conjugation, transposition) plus parameters, so a hit is bit-for-bit the recomputed value
  (the spec's view rules would round differently: not used). Windows and storage-less classes
  are not cached; an entry is stored only if the version did not move during the computation.
  The atlas, the timing harness and the benchmarks switch it off (they measure computation).
  Tests: `tests/engine/test_derived_cache.py` (every writer invalidates, views, copy-on-write,
  closures, vectors, integer results, parameters, the switch).
- Derived-value cache, D.3 and vector results: `pc.save` writes the scalar entries into the
  file's metadata (`derived`: key, kind, values; 128-bit integer sums as decimal text) and
  `pc.load` restores them, so a determinant computed once comes back with the file; a loaded
  snapshot copies on write, which drops them, and the file never changes. Keys are portable
  (dtype + structure + diagonal + view, no compiler type names). eigvals / eigvalsh are cached
  as one copy-on-write clone, a new clone per call (not saved). Container format and guide
  pages updated.
- Scalar ops: `apply` is force-inlined (out of line it was a call per element: int16 vector *
  2j 3.8 -> 0.64 ms, NumPy 1.4 ms). dot of two unit vectors (real, complex, integer: exact
  int) is one product or none (0.3 us; it read every element). Full atlas 0 wrong.
- Integer & | ^ ~ read structured, transposed and windowed operands stored in the result
  type a tile of rows at a time (no written-out copy of each operand): int32 1024 tri & tri
  0.64 -> 0.28 ms, diag & diag 1.2 -> 0.23 ms, ~tri 0.34 -> 0.24 ms (NumPy 0.28-0.35 ms).
  Atlas 0 wrong.
- Complex scalar ops: structured complex inputs (triangular, symmetric family) take the typed
  bulk-tile path, and the complex128 wide path applies the operator through apply_span (it
  had a per-element switch): complex128 1024 tri + (1+2j) 5.6 -> 0.9 ms (NumPy 1.3). Atlas
  0 wrong.
- Vectors: a float / complex view (-v, s * v, v.conj()) stays an O(1) view instead of being
  written out (complex -v 1M: 12 ms -> 0.8 us); `DenseVector` element access uses the one
  view rule (`view_value`; it re-derived it as `v * scalar_`, a complex multiply that loses
  signed zeros). Integer vector views are still written out (they need NumPy's wrap). Atlas
  0 wrong; test `test_float_and_complex_vector_views_stay_views`.
- Real symmetric / antisymmetric matvec: four rows at a time, each stored element read once
  for the gather and the mirrored scatter, the row reductions vectorized with `omp simd`
  (reassociation), partial scatter buffers one per thread (claimed by tasks) instead of 64,
  one thread below 2^19 elements. float64: n = 1024 190 -> 100 us (NumPy dense gemv 45-60),
  2048 parity, 4096 1.2 ms vs NumPy 1.5 ms, 512 31 vs 39 us. Atlas 0 wrong.
- complex_float16: a bulk reader for its two float16 planes; scalar ops read it through the
  typed tile path and write a complex32 result straight from the complex64 computation (no
  complex128 copy): 1024 c16 + (1+1j) 12 -> 3.6 ms (NumPy has no complex32; complex64 0.7 ms,
  the float16 conversions are the floor without F16C). Atlas 0 wrong.
- Lazy closures (`C + C.T`, `C - C.T` over causal bits) get a bulk reader (int32 rows from C's
  bits: row i's own bits above the diagonal, column i of the rows above it below), and the typed
  row reader no longer sends them to the per-element accessor: the atlas's generic
  per-element cells 190 -> 6 (all were closures). Atlas 0 wrong. C++ core library: no warnings
  under -Wall -Wextra (unused parameters aside), GCC 13.
- Build: `PYCAUSET_WERROR` (CMake option, -Wall -Wextra -Wno-unused-parameter -Werror on the
  core library) builds clean here (GCC 13, Release); the Linux CI job turns it on. The
  bindings are not under it yet.
- Phase 3 started: area reviews 3.1 (storage core) and 3.2 (object model) by review agents,
  notes in `review/areas/`. Fixed at once from 3.2: F-117 (closure cache), F-118 (bool vector
  copy-on-write), F-119 (indexing copies lost the view; the F-112 vector path too). The 3.1
  list (two serious: temp-file name collisions between processes, spill of live operands under
  memory pressure) is next.
- Area 3.1 fixes (storage core): temp names carry the pid and the exit sweep spares live
  other processes' files (F-121, C-1); no eviction: placement is fixed when an object is made,
  `request_ram` only answers (F-120, C-2; spill/touch code and its gtests removed); msync is
  page-aligned and checked, and RAM storage skips it (F-122, C-5; madvise too: discard skips copy-on-write snapshots). Docs (guides,
  internals, README) describe the no-spill model. Gates: 4,320 main, 4,266 lazy-off, gtests 5/5.
- Area 3.1, storage ownership (F-123): the storage deletes its temp file when its last
  owner goes (not at exit), keeps no fd on POSIX, O_CLOEXEC; `fill_random` writes through
  the plain mapping (the leaking 64 MB window remaps and the whole region / pin API
  removed); the governor's registry removed (`can_fit_in_ram` is the one check); copies
  placed like new objects; `pc.keep_temp_files` removed.
- Area 3.1, the rest of the urgent and medium items: the RAM budget follows cgroup limits
  (F-124, C-11); cache entries carry their version (F-125, C-15); `get_accelerator` replaced
  by per-call `_io_prefetch` / `_io_discard` (F-125, C-16).
- Area 3.2, medium and low items (F-126): Hermitian x non-real computes eagerly; `fill` /
  `set_identity` honour views and windows; `from_triangular` reads the view; one write fold
  (Hermitian kinds, complex, conj of real); triangular bounds; element accessors through
  `view_value`; random `p` checked and the seed kept; zero outside a triangle accepted.
  C-10 and C-14 stay open (reasons in FINDINGS).
- Silent-exception sweep (Phase 4): Python catch-alls narrowed or removed; it exposed
  F-127 (`np.asarray(BlockMatrix)` recursed forever, hidden by a catch-all and a test that
  passed on any exception). C++ is clean apart from the dormant GPU fallbacks (F-116).
- Areas 3.3 (factory / promotion) and 3.9 (persistence / caches) reviewed by agents; notes in
  `review/areas/`. Fixed the same night:
  - 3.3: broadcast-safe structure rules and exact identity matmul (two silent-wrong-value
    bugs), NumPy scalars recognised, one promotion rule for matrix-with-scalar (C-3 decided:
    the scalar is an operand of its dtype; DType System §9), the complex rule documented
    (§4.3), one dtype parser for Python and the native constructors (NumPy codes mean what
    NumPy says), the dtype warning for every narrower float result, ObjectFactory vectors
    through the catalogue, resolver dead branches. Tests against the documented rules, not
    the resolver: `test_dtype_rules` (1,125 pairs), `test_scalar_ops` (566).
  - 3.9: unique staging files (concurrent saves swapped payloads), fsync of the container,
    one payload copy (`_write_payload`; 488 MiB 1.2-1.5 s -> 0.6-0.8 s), engine-stamped
    derived values, payload-length check on load, ThunkBlock staleness via process-unique
    storage versions, export guard (dtype, copy=False, BlockMatrix as a whole), block saves
    without silent fallbacks, mmap'd `.npy` loads, docs rewritten to the code.
  - Also: the Python patch stack is gone (PLAN 4.3), `size` is an attribute,
    `pc.zeros` no longer fills zeroed storage (4000²: 18 -> 0.2 ms), `a + b` 0.8 µs, C++
    coverage re-measured (194 of 1,234 functions never run). Atlas 0 wrong after each step.
- Night of 2026-11-28, autonomous (areas 3.4, 3.5, 3.6, 3.7, 3.8, 3.10 reviewed, by agents for
  3.4 / 3.7 / 3.8 / 3.10; notes in `review/areas/`, F-135 to F-140). Fixed the same night, each
  with regression tests and the gates (suite, lazy off, atlas, ruff, mkdocs):
  - Silent wrong values: integer matmul in unchecked int64 (128-bit now); real view factors
    composed in complex (`A * inf`); the bit-vector dot counted padding bits; eig_skew's
    eigenvectors not orthonormal on repeated eigenvalues (the Sorkin-Johnston W was off);
    `compute_k(C.T)` ignored the transpose; printing applied the view factor twice; norm and dot
    overflowed through the factor; `A[[0, 2]]` read one element; NumPy import ignored byte
    order and strides; `M == M2` compared identity (comparisons are element-wise ops now, with
    NumPy's truth value); `eigvals_skew` trusted non-skew input.
  - Crashes and hangs: export of a closed matrix segfaulted; a forked child hung in the first
    parallel kernel; storage freed by another thread during export / save.
  - User data: the temp-file sweep deleted every `*.tmp` under the backing directory (temp files
    are `<prefix>_<pid>_<n>.pycauset-tmp` now, and only those are swept); import created
    `./.pycauset` and failed in read-only directories.
  - NumPy contract: `pc.inv` is the inverse and `pc.invert` NumPy's NOT; `pc.asarray` is NumPy's;
    `add` / `subtract` / `multiply`; `ndim`; `v @ M` is 1-D; one `dot` (matmul's rule); bool
    scalars are bool operands; singular matrices raise `np.linalg.LinAlgError`; NaN input to
    eig / svd / lstsq raises NumPy's messages instead of LAPACK printing; exception classes for
    casts and indices; slice assignment broadcasts as NumPy; bitwise ops broadcast.
  - Engine structure: the forwarding device layers (AutoSolver, CpuDevice, ComputeDevice) and
    the CUDA plugin load at start are gone (-1,060 lines); one thread budget (pool + OpenBLAS;
    the environment and affinity respected); per-thread placement for `storage="disk"`; one
    construction path for `matrix` / `vector` / `zeros`; one set of dtype predicates; one
    element-wise device function instead of four ladders; RUNPATH `$ORIGIN` (the copied
    extension loaded `build/cpp`'s core, and the current directory was searched).
  - Cost noted: dot / norm now sum fixed blocks (thread-count independent), 0.19 ms vs NumPy's
    0.05-0.09 ms for 10^6 elements (TIMING.md); speed phase item.
- Rest of the night of 2026-11-28 (same gates after every step; 35 commits):
  - Bindings (3.7, all but nits):
    - The view flags, seed and temporary flag are read-only.
    - Indexing is NumPy's for every class: `A[0]`, iteration, 2-D masks (`A[A > 5]`), vector
      keys, structured and complex_float16 slices through one gather. A fold into a structured
      complex_float16 view dropped every imaginary part.
    - `& | ^` take scalars, ndarrays and reflected operands; `v + 2-D` broadcasts; `float64 M +
      2**64` computes.
    - One under-promotion warning for every operand kind.
    - The first write into a scale view folds in place (it held 4x the matrix).
    - One NumPy importer and one dtype table (65 ladder branches gone; a bool operand import
      100x faster).
    - No duplicate methods, named arguments, Python types in every signature, a stub without
      stale entries.
    - NumPy's element values (None is NaN, string parsing, bool truthiness) and argument
      errors.
    - Structured slice assignment is all or nothing.
    - GIL-safe cached lookups, a local translator, `pycauset::interrupted`.
  - Facade (3.8):
    - One array-like rule for the public functions.
    - `len(A)`; NumPy's sizes, empties and inhomogeneous errors.
    - `identity(dtype=)`; int32 for Python ints in the structured constructors.
    - `.dtype` compares equal to NumPy dtypes (`A.dtype == np.float64`), one dtype map.
    - Debug lines and warning classes; the docs and docstrings.
  - Block matrices (3.10):
    - Scalars, negation, transposes, sub-grid slices, NumPy indices.
    - One element-wise orchestrator; DensePythonMatrix gone; cut tiles are engine slices.
    - Exports through the one guard; every grid saves.
    - Nested and flat grids pin their leaves alike; `pc.StaleThunkError`.
  - Persistence (3.9, closed):
    - Generational block saves: an interrupted overwrite keeps the old snapshot.
    - FILE_SHARE_DELETE on Windows.
    - A payload checksum guards saved derived values (an `np.memmap` edit served the old det).
  - Kernels (3.4, 3.6):
    - Products and LAPACK calls release the GIL (operands pinned).
    - `v @ (C - C.T)` uses the bit kernel; a triangular solve is one `trsm` (n = 2000: 5.7 ms,
      LU 38.6).
    - The bit matmul transposes packed words and writes its buffer (1500²: 8 ms).
    - OS-aware AVX checks; view contracts asserted; a BLAS dimension guard.
    - One element-wise entry; `A / s` is NumPy's quotient (the O(1) view only for powers of
      two).
  - Windows run to-do added: the GIL release, FILE_SHARE_DELETE, the generational block saves.
  - Benchmarks, demos, tools (3.15, closed): five harnesses deleted; parity.py adds I/O rows;
    scenario_benchmarks.py compares against NumPy's int64 and float32 routes; build.ps1
    `-Clean` deletes only build outputs; release.ps1 checks git exit codes. Gallery script
    `tools/make_gallery.py` (3.12 C-5).
  - Causal-matrix speed (PLAN 6.5), against NumPy's float32 BLAS route:
    - Bit matvec over the packed bits: n = 256, 0.27 -> 0.007 ms (NumPy 0.004).
    - `C @ C` adds bit rows in place (AVX2): n = 2000, 72 -> 6 ms (NumPy 25).
    - Triangular products sum in int32 / int64 when bounded; the triangular cast runs per
      stored row (165 -> 1.6 ms at n = 2000): `(C @ C) @ C` 221 -> 24 ms (NumPy 72).
  - Tried and reverted: a spinning thread pool and smaller dot blocks (PLAN 6.2 says why).
  - 3.8 C-4 rest designed (area file), not implemented.
  - Handoff written: `review/NEXT.md` (branch, setup, gates, rules, state, ordered queue);
    session 9 decisions recorded in RESTRUCTURE §3.1 item 12.

## Session 10 (2026-11-28, from `review/NEXT.md`)
- Setup in a container without GitHub downloads (CMake's FetchContent of OpenBLAS, pybind11,
  Spectra and googletest returns 403): apt `libopenblas-dev liblapacke-dev libspectra-dev
  libgtest-dev`, pip `pybind11==2.12.0` (3.x fails in `bind_vector.cpp`: typed tuples), LAPACKE
  linked by flag (NEXT.md §3). Baseline gates on the handoff commit: 6,063 / 6,057 / 45 / 4,
  ruff and mkdocs clean.
- 3.8 C-4 finished: structured constructors and `causal_matrix(data)` checked and packed in
  the engine (`has_structure`, `causal_input_check`, row-wise `pack_as`, `diagonal_from_vector`);
  no NumPy export of PyCauset input; `causal_matrix(1500^2)` 154 -> 7.5 ms, `diagonal(4000)`
  92 -> 0.06 ms. Gates 6,068 / 6,062 / 45 / 4.
- 3.6 C-16 finished: one normaliser `convert(a, dt, Keep)` + `write_out` (materialize /
  cast_to / to_dense deleted), BitClosureMatrix on `view_value`, eight ignored `result_file`
  parameters deleted. Gates 6,070 / 6,064 / 45 / 4.
- 3.4 C-16 / C-18 / C-5 rest: element-wise, scalar and sum calls release the GIL on large
  operands; int-via-dgemm work buffers are storage; Arnoldi's dense path one typed read;
  `-fopenmp-simd` always; integer matmul asserts factor 1. eig/lu row-major kept (reasons in the
  area file). Gates 6,072 / 6,066 / 45 / 4.
- 3.2 C-10 decided: documented (signed zero on the antisymmetric diagonal), RESTRUCTURE §3.1 item 13.
- 3.8 C-9 finished: stub classes and __all__ generated from the bindings (tools/gen_stub.py); stubtest and mypy in tests/engine/test_typing.py found missing int8/int64/uint tokens, a placeholder CausalSet and wrong zeros/ones/empty defaults (fixed). Gates 6,076 / 6,070 / 45 / 4.
- PLAN 1.8 finished: bindings under PYCAUSET_WERROR (dangling-reference false positives, a visibility warning); ruff gates E/F/I/UP at 120 columns with pycauset imported before NumPy as a lint rule (31 files had it the other way). Gates 6,076 / 6,070 / 45 / 4.
- PLAN 6.6 (part): the NumPy import skips zeroing storage it overwrites (1024^2: 0.8x -> 2x NumPy's copy); the 2048^2 gap is NumPy's MADV_HUGEPAGE (shown by turning NumPy's off).
- PLAN 6.6 closed: huge pages for RAM objects >= 32 MiB (A/B: F-096's slowdown not reproduced; smaller reused blocks slower with it); parity import 2.2x; save at the crash-safe floor (NumPy atomic 13.7 ms vs ours 15.4). Gates 6,078 / 6,072 / 45 / 4.
- PLAN 6.0 designed (features/ONE_OPENBLAS.md): NumPy's scipy-openblas is ILP64 with prefixed symbols and callable from outside (thread count settable); 51 functions, 70 call sites to move onto a runtime table.
- PLAN 6.0 done on Linux. The maintainer asked for the most stable option; NumPy's own OpenBLAS
  borrowed at run time was built and dropped (depends on NumPy's private packaging; absent on
  macOS arm64 / conda). Chosen: the pinned scipy-openblas64 package linked at build time
  (Blas.hpp: 51 ILP64 functions from one list, same-named wrappers; ~210 lines of OpenBLAS
  find/download/build CMake removed). Windows / macOS / CI to-do in features/ONE_OPENBLAS.md.
  Gates 6,079 / 6,073 / 45 / 4; parity unchanged or better (eigh 0.95 -> 1.16x).
- PLAN 6.2 (part): OpenBLAS's thread count set once (budget for every call); the per-GEMM raise raced with other threads in OpenBLAS. Gates 6,080 / 6,074 / 45 / 4.
- PLAN 6.2: OpenMP removed (Eigen single-threaded, no runtime linked, OMP_WAIT_POLICY no longer set): pools are now ours + our OpenBLAS + NumPy's. parity.py 10/12 (dot 0.47x; save 0.70x, which is the disk: NumPy's atomic save is within 5-9%). Gates 6,081 / 6,075 / 45 / 4.
- PLAN 4.1e assessed (feasible; plan written in PLAN.md); not started in this session (long refactor, needs a fresh context).
- PLAN 4.1e done: complex_float16 dense is DenseMatrix<complex_half> (two classes and the marker indirection gone); the atlas caught three dependent spots (fixed); element-wise faster with a direct path. F-142 logged (slow complex_float16 import). Gates 6,082 / 6,076 / 45 / 4.
- F-142 fixed: complex_float16 import from NumPy is one engine conversion (850 -> 5.5 ms). Gates 6,083 / 6,077 / 45 / 4.
- PLAN L1 (part): probe of view-vs-copy for every dtype x structure; integer scale views extended to diagonal matrices and integer / complex_float16 vectors (vector element read, gather and write learned the integer factor). PLAN L1 / L2 boxes now say what is left (cast views, diagonal shift). Gates 6,084 / 6,078 / 45 / 4.
- PLAN D.2: singular values cached (svdvals, compute_uv=False SVDs). Gates 6,085 / 6,079 / 45 / 4.
- PLAN D.4 (part): inv, eig, eigh cached in memory (RAM results <= 64 MiB, copy-on-write clones). Gates 6,086 / 6,080 / 45 / 4.
- PLAN D.4: factorizations cached too (cholesky, lu, qr, full svd). Gates 6,087 / 6,081 / 45 / 4.
- PLAN L2: scalar ops on closures have the eager class (they came out dense); complex multiples of real (anti)symmetric matrices keep the structure (1j * (C - C.T) packed complex antisymmetric). Gates 6,104 / 6,098 / 45 / 4.
- Lazy contract test (class, dtype, values; lazy on / off; 47 structure x dtype cases x 16 ops). Found and fixed: eager diagonal scalar ops went dense while the lazy integer view is diagonal. Gates 6,151 / 6,145 / 45 / 4.
- Bitwise & | ^ (and the bool product) of two causal matrices stay packed triangular (they went dense). Gates 6,152 / 6,146 / 45 / 4.
- Diagonal @ triangular / triangular @ diagonal (causal too) are triangular (were dense). Structure-retention sweep: the other real-dtype pairs were right; complex element-wise structured results stay dense (N.7, open). Gates 6,153 / 6,147 / 45 / 4.
- N.7 rest: complex element-wise results keep their structure (were dense; views raised 'Unsupported result type'); complex scalar multiples of triangular / causal keep the triangle. Left: complex triangular @ (no kernel). Gates 6,154 / 6,148 / 45 / 4.
- Complex upper @ upper is triangular (dense GEMM packed: NumPy's values; a packed complex kernel without SIMD was 0.6x NumPy, not kept). The structure sweep is clean for every pair. Gates 6,154 / 6,148 / 45 / 4.
- Structure retention is a test now (`tests/engine/test_structure_retention.py`, 147 cases):
  for every pair of 7 structures under + - * @ in int32 / float64 / complex128 the result is
  at least as structured as the mathematics implies (the session's sweep, made permanent).
- PLAN L2, float factors on closures: `BitClosure<T>` (int32, float64) under the base
  `BitClosureMatrix`. A real scalar times or divided by `C +- C.T` is a float64 closure whose two
  cell values (bit set / clear) are the eager packed result's, computed with the one scalar
  `apply`: bit-identical to eager, signed zeros, inf and nan included (`(C - C.T) * inf` has a nan
  diagonal and stays dense, as eager). `0.5 * (C - C.T)` at n = 12,000: O(1) and no memory
  (eager: 3 s, 3.3 GB peak). Matvec / vecmat / eigvals_arnoldi read the bits; the derived-cache key
  holds the cell values. `eigvals_skew` / `eig_skew` are a dense zheevd and write a copy out (as
  for int32 closures): lead in PLAN L2. Found on the way: a float64 / float32 symmetric or
  antisymmetric matrix divided by a non-power-of-two scalar came out dense (the packed path was
  tried for complex results only); fixed, limited to packed results so the antisymmetric
  diagonal stays +0.0 in every reader (an unlimited first try broke
  `test_antisymmetric_diagonal_reads_plus_zero_in_bulk_reads` and the atlas's rdiv rows).
  Tests: `test_float_closures_*` (test_closures.py, 65), `test_float_symmetric_divided_by_a_scalar_stays_packed`.
- PLAN L1, cast views: `k * C` / `C / k` of a causal matrix (int32 / float64) is a
  `BitScaledMatrix<T>` over C's bits (two cell values, as the float64 closures; the common
  `BitView` interface carries materialization and the cache key's cell values: `2 * C` and
  `3 * C` share C's storage with the factor 1). Matmul converts them (`mm_triangular_ready`
  passed the view to a kernel that needs `TriangularMatrix<r>`), `run_for_result` reads them as
  the triangular class (one rule for the empty triangle's signed zero), matvec / vecmat read the
  bits (`cpu.matvec.bit_scaled`; the block reader was 14x slower than eager).
- Area 3.6 item 13: a lower triangular operand (and none upper) under + - * gave a dense result
  (the structure rules know the upper triangle); normaliser rule `lower_pair`: A op B =
  (A^T op B^T)^T, a lower triangular result.
- PLAN L2, diagonal shift: `C + cI`, `C - cI`, `cI - C` of a strict causal C are
  `BitScaledMatrix` views with a diagonal value (n = 6000: `I - C` O(1) instead of 0.27 s and
  144 MB; its matvec 2.5 ms vs 3.8 ms eager). The three cell values come from the same
  operation on a 3 x 3 probe (`bit_shift`), so they are the eager values by construction.
  Found on the way: `test_lower_triangular_results_stay_lower_triangular` checked
  `r.is_transposed` (a bound method, always true); it calls it now (and passes).
- Atlas: report regenerated (96,191 cells: ok 60,770, raises 4,746, unsupported 121 (int8 / uint8
  matmul overflow on newly available windows, the deliberate rule), fast 60,474, written-out
  296, generic 0, NumPy 0, wrong 0). The two generic cells were the float64 closure's matvec
  reading its vector per element: the typed row reader now. PLAN C.5 and N.4 closed; the atlas
  test fails on generic / NumPy paths too.
- PLAN D.4 done: object-valued derived entries (eigenvalue vectors, inverse, eigenvectors, lu /
  qr / svd / cholesky factors) are saved as payload sections after the payload
  (`_derived_cache_export_objects` / `_derived_cache_import_objects`; `derived_objects` in the
  metadata, no format bump: older readers ignore the key). Each part is mapped copy-on-write and
  trusted only when its own checksum matches (a tampered section is dropped, the rest kept).
  C.4's leftover deletions were already done.
- `K - K.T` for a cast view `K = k * C` (the retarded minus the advanced propagator) is a closure
  over C's bits (`try_view_closure`; int32 closures may now store a set bit as k, so `bit_unit`,
  the sum shortcut and the closure scalar ops use the stored values). Found on the way, a lazy
  contract break from the cast views: `(2 * C) - (2 * C).T` (two evaluations) was antisymmetric
  lazily and dense eagerly, as the two views share C's storage. The lazy contract test now has
  two-view expressions (made once, made twice): it found the same for every integer scale view
  (`(2 * A) + (2 * A).T`, all structures). Fix: `PersistentObject::view_origin`, a fresh id for
  each lazy-only view made (integer scale views, cast views), kept by every clone; the
  transpose-pair rule requires one. `test_two_evaluations_of_a_cast_view_are_two_matrices`,
  the extended `test_lazy_contract.py`.
- Lazy / eager sweep (random expressions of depth 1-3 over causal, int32, float triangular, float
  symmetric, int32 diagonal and complex sources, 18,000 expressions, class + dtype + values): one
  difference, `-((-D).conj())` of an int diagonal dense lazily (an integer view with a
  conjugation flag was not "plain" and int_scale_view refused it; conjugation changes no integer
  value). Fixed; the sweep is clean. Its expressions with two views of one source are in
  `test_lazy_contract.py` now.
- Random compositions against NumPy (`tests/engine/test_numpy_sweep.py`): chains of scalar ops,
  transposes, conjugation, identity shifts, windows (stepped too) and + - * @ over five sources,
  in RAM and file-backed. 15,000 + 12,000 + 2,400 expressions in the exploratory runs: no value,
  dtype or raise difference (with the causal source, only the documented bool counting, F-013).
  Also the linear algebra of the composed views (det, slogdet, trace, sum, norms, inv, solve,
  eigvals, singular values, rank, pinv, matvec, each twice for the cache): 11,000 comparisons
  clean once ill-conditioned inputs are left out (the first run's 23 "differences" were all
  singular matrices, where both libraries return round-off).
  And the causal matrix's compositions (k * C, C +- C.T, I - C, K - K.T, products, the same
  consumers) against NumPy with C as int32 (bool arithmetic counts, F-013): 5,300 comparisons
  clean; the 3 "differences" were the test's eigenvalue order (sort_complex orders a purely
  imaginary spectrum by round-off real parts), fixed in the comparator.
- PLAN 4.3 closed: the last Python operator patch (a debug-mode timer on every class's
  `__matmul__`) is gone, `pc.matmul` writes the debug line (once, 3.8 C-21 kept); the stub lost
  the per-class `__matmul__` overrides it produced. Properties and `__iadd__` were settled
  earlier (N.3b; F-086, documented).
- Review 3.7 C-6 leftovers: the export size guard raises MemoryError (NumPy's class for an
  array it cannot allocate; engine and Python guards), `= None` on a complex element is
  nan + nan j. Area 3.6's float-symmetric `materialize` note was fixed by the packed path
  (test added).
- Review 3.10 C-8 leftover: block-matrix comparisons are element-wise (a bool BlockMatrix through
  the one element-wise orchestrator; grids and scalars); `bm == bm` was Python identity.
- Review 3.3 C-6 (vectors): v @ M, pc.dot and the NumPy-operand products warn about a float32
  result of float32 and float64 operands, as the matrix products do (one `warn_product` helper).
- Review 3.7 C-5 leftover: `A[...] = B` with B a PyCauset matrix of A's dtype uses the engine's
  typed copy (B's view applied), not an export to NumPy (which the export guard could refuse).
- Principal windows of structured matrices keep the structure (engine slicing; a causal
  matrix's is the sub-causet; block-matrix tiles of structured leaves too). Recorded with the
  session's other technical decisions in RESTRUCTURE §3.1 item 13.
- sum of an integer cast view (k * C, C + cI) is an exact popcount (n = 4000: 0.3 ms; the block
  reader took ~19 ms). Parity benchmark re-run after the session's changes: 9/12 as before.
- F-143 (found by a vector sweep against NumPy): complex norm with an infinite element (nan,
  NumPy inf), the complex view product (Annex G recovery instead of NumPy's formula; -1 now a
  componentwise negation), and the missing notice for 8 / 16-bit integer division to float32.
  The vector sweep is a test (`test_vector_compositions_match_numpy`, RAM and file-backed).
- Division sweep over matrices (exploratory): the 1 / -1 / inf / -inf norms skipped nan
  (std::max_element), fixed. Otherwise only documented rules: structural zeros skip 0 * nan and
  are +0.0 in a computed structured result (now documented beside the 0 * nan rule), and chained
  factors fold (`2 * (0.5 * x)` keeps an inf + inf j that NumPy's middle step makes nan).
- Special-value sweep of the linear-algebra functions against NumPy (nan, inf, complex nan
  inputs): with nan everything matched; with an infinite element the SVD family raised where
  NumPy passes it to LAPACK (nan singular values, rank 0, cond inf, pinv / norm 2 / nuc nan), and
  lstsq raised for a non-finite b. The SVD refuses NaN only now; cond applies NumPy's nan -> inf
  rule; lstsq checks A only.
- Wider special-value sweep (float32 / float64 / complex128, inf / -inf / nan / 1e308 in several
  places, 17 functions): `eigh` non-convergence is LinAlgError now; the rest are inf-only
  differences recorded as F-144 (open, low).
- Shape sweep (0 x 0, 0 x 3, 3 x 0, 1 x 1, 1 x 3, 3 x 1, 2 x 3; area 3.6 item 12): non-square
  operands of the NumPy-named square-only functions raise LinAlgError with NumPy's message (they
  raised ValueError), cond of an empty matrix raises NumPy's LinAlgError, and eig of 0 x 0 is
  empty (geev rejected ldvr = 0 with a RuntimeError).
- Element-wise ops on empty / 1 x 1 / row / column matrices: all as NumPy (bool's documented
  counting rules aside) except `-B` of a bool matrix: ValueError, NumPy TypeError; fixed.
- Round trips of every new view kind (save / load: all 23 kinds clean; pickle / deepcopy / copy):
  F-145, a lower triangular matrix pickled as all zeros (older than the views), fixed.
- Indexing sweep over the 27 round-trip kinds (scalars, negative, step and reversed slices, index
  arrays, masks, `...`): matrices as NumPy; vectors: `v[..., 1]` raised (fixed: `...` fills no
  dimension) and `v.T` (shape (1, n)) was indexed as 1-D (fixed: as NumPy's (1, n) array, reads
  and writes; F-118's test now writes `w[0, 0]`). Documented on the VectorBase page.
- `pc.sum(x, axis=0 / 1)`, NumPy's column / row sums with NumPy's dtypes, through the engine's
  products with a ones vector (a causal matrix's row sums, each element's future, use the bit
  kernel: n = 4000 in 1.6 ms, NumPy on the bool array 6.8 ms).
- ndarray methods `sum(axis)`, `mean(axis)`, `any(axis)`, `all(axis)`, `astype`, `copy`, `dot`,
  `tolist` on matrices and vectors (each the module function or one engine call; `_cast` for
  vectors added). They take NumPy's signatures, as NumPy's functions dispatch to them (the first
  version broke `np.mean(v)`, caught by the doc-snippet test).
- Bitwise & | ^ keep the implied structure (they were dense except bit triangle & bit triangle):
  & with the product's zero pattern, | ^ with the sum's (A | A.T symmetric), scalars by whether
  they keep zero; antisymmetric operands give no symmetry. Computed dense and packed
  (`bitwise_structure`, Bitwise.cpp).
- Comparisons keep a triangle or diagonal where a comparison of two zeros is False ((C @ C) > 0 is
  a bool triangle; for a scalar, f(0, k) is computed by the same comparison on a 1 x 1 zero), and
  bool results of & | ^ between two matrices keep the structure too (the resolver's rules asked
  for a writable stand-in dtype): the links C & ~((C @ C) > 0) are a bool triangle.
- Speed of the scalar forms (n = 4000, after the structure change above showed them slow): a
  scalar operand of & | ^ was broadcast into an n x n copy element by element (`A & 3` 0.24 s,
  NumPy 0.015 s); comparisons widened the matrix to int64 first and switched on the operator per
  element (`T > 4` 0.049 s, NumPy 0.008 s); a bit triangle went out to dense bits through int64
  rows (`~C`, `C == 0` 0.05 s). Now the broadcast fills or copies rows, a comparison against a
  1 x 1 operand reads the matrix in its own dtype (in place or a tile of rows; a bool matrix by
  its words from f(0, k) and f(1, k)), the operator is a template argument, and a plain bit
  triangle is written out by word shifts. After: `A & 3` 0.012 s, `T > 4` 0.007 s, `C & True`
  0.0013 s, `C == 0` 0.0006 s (NumPy 0.008-0.015 s). The tile helpers moved to
  `math/TileRead.hpp` (Bitwise.cpp and Compare.cpp share them).
- `pytest tests` (atlas and the rest in one run) failed three derived-cache tests: importing
  tests/atlas/atlas.py turns the cache off for the process. The root conftest now sets it per
  test (off in tests/atlas, on elsewhere).
- Atlas timing of & | ^ ~ after the structure change: medians 0.69-0.90x NumPy (they were
  ~1.0x): structured results were computed dense and packed (an identity or symmetric operand
  written out n x n, then packed). Now the structure rule's kernel runs over the stored elements
  when the operands share the result's packed layout (`bitwise_packed`, as + - * in
  CpuElementwise; an identity is read as its diagonal, other dtypes converted keeping the
  structure), `~` of a symmetric matrix is symmetric (it was dense; as `S | k`), the bool
  symmetric storage (bytes: `C | C.T`) is packed by unpacking rows and combined byte-wise, and
  closures and cast views (`C + C.T`, `2 * C`) materialize a stored row at a time from the bits
  (set() per element: 8 ms at n = 1024; now 3.6 ms, still a serial bit loop). After: medians 1.0
  (~) and 2.1-2.2x (& | ^). Left: `& | ^` of two int32 closures materialize both (8 ms at
  n = 1024; NumPy's int32 op ~0.5 ms); combining the bits would be the fix.
- F-146 (found there): an integer identity times a scalar was dense; fixed.
- Maintainer decisions (session 10 morning): `pc.diag` / `pc.diagonal` follow NumPy (`diagonal_of`
  in VectorOps.cpp, the typed diagonal reader with an offset in ViewRead; `A.diagonal()`; atlas
  op `diagonal`, 1,512 cells fast; 46 uses of the old constructor moved to `pc.diag`);
  `CausalSet.links()` returns the engine's bool triangle; value bounds: no silent wrapping
  (RESTRUCTURE §3.2 C). `pc.diagonal(A, 1)` at n = 4000: 51 us, NumPy's copy 17 us: the binding
  and vector creation (TIMING.md's per-call costs); not timed in TIMING.md (a subset run needs
  the full run's timing.json).
- PLAN F1.1 (value bounds, first part): the maintainer's direction decided (no silent wrapping;
  OverflowError past int64), the design written into PLAN F1 (exact extremes as a derived value,
  so a bounds-chosen dtype depends on the values only). New engine reduction `extremes`: NumPy's
  `max` / `min` (exact for every dtype, nan and complex order as NumPy, implicit zeros counted,
  bool from the popcount) and `A.value_bounds`, cached until a write and saved with the file
  (cache entry kind "extremes"). Dense matrices by a typed loop: n = 4000 float64 9.9 ms (NumPy
  8.9), int32 3.3 ms (3.4); `max(A * -2)` 9.6 ms (NumPy 42, it builds the product).
- PLAN F1.4a: integer `+ - *` between matrices / vectors no longer wrap. The operands' exact
  extremes give the result's interval; the dtype is NumPy's when it holds it, otherwise the
  smallest wider integer dtype (signed with the unsigned floor's range when a sign is needed);
  past 64 bits an exact per-element int64 / uint64 computation raising OverflowError on an
  actual overflow (a loose bound does not refuse). The Python oracle (`tests/value_bounds.py`)
  replaced the NumPy-wrap expectations in 54 tests (conformance, boundary sweep, F-006, F-099,
  views, vectors) and the atlas's resolver check. Cost: a cold int32 `A + B` at n = 4000 scans
  both operands: 14.7 ms, NumPy 15.8 ms (warm, extremes kept: 7.1 ms).
- PLAN F1.4a-2: the value-bounds dtype for scalar ops (`A + k`, `A * k`, `k - A`) and `-A` of
  integer matrices: `bounded_scalar` in ScalarOps.cpp before the factor views (a view only where
  the values fit; otherwise the widened copy's view), a scalar outside the dtype widens (NumPy
  raises), `-A` of a non-zero unsigned matrix is signed, past 64 bits an exact checked
  computation. Found on the way: extremes of an identity scanned its diagonal (2^40 entries for
  `identity(2**40) * 2`, bad_alloc): O(1) now. 209 tests moved from NumPy's wrap to the oracle
  (most in test_int_scale_views.py, rewritten around exact values).
- PLAN F1.4c: integer products take the value-bounds dtype (k x the operands' corner products):
  `int8 @ int8` with large entries computes in int16 / int32 instead of raising OverflowError
  (F-055's rule, which was itself the no-wrap rule before value bounds); past 64 bits the kernels'
  exact accumulation still raises. matvec / vecmat / dot reach it through dispatch_matmul. 15
  tests moved from "raises" to the widened exact result.
- F-035b (signed int with uint64, which raised) fixed with value bounds: + - * (matrices,
  vectors, NumPy scalars) compute exactly per element from the operands in int64 when the
  result's interval fits it, else uint64 when non-negative, OverflowError on an element past the
  chosen type; a product only when both operands' values fit the type (a conversion must not
  wrap an operand), else the error. Found while writing it: widening uint64 to int64 wraps the
  operand, and `widen` recorded the source's extremes on it: it records them only when the target
  holds them now. The last 32 xfails (conformance) pass.
- PLAN F1.5 / F1.6: the soundness sweep (`test_value_bounds.py`: 40 random integer chains from
  boundary values, exact values, dtype holds them and is never narrower than NumPy's,
  value_bounds exact after every step, in both lazy modes) and the user page
  guides/Value Bounds.md. The sampled int32 matmul overflow estimate (an advisory warning from 64
  sampled entries) is deleted: the bounds decide exactly. Corrected the records: an explicit
  `dtype=` for NumPy's wrapping was described as part of the rule but is not built (planned).
- PLAN F1.4b (part): `C @ C` of a causal matrix is int8 / int16 / int32 by n (a path count is at
  most n - 2): the path-count kernel accumulates a row in int32 and writes the chosen type. n =
  8,000: a 64 MB int16 triangle (int32 was 128 MB), 1.4 s. `C + C.T` keeps its int32 closure.
- PLAN F1.2 (part): A + k, A - k, k - A, A * k and -A record their exact extremes from A's kept
  ones (a monotone map), so a chain of scalar ops scans once. Full atlas timing (cache off, as the
  harness runs): integer + - * and scalar ops fell to a median 0.64x NumPy (each cold call scans
  its operands); the extremes kernel's chunking was the main cost (16 chunks ran inline on one
  thread: 1024^2 int8 max 985 us, now 76 us; NumPy 15 us). TIMING.md not committed from that run
  (it predates the fix); regenerate it (NEXT.md §6).
- Session 11: the Windows run's branch merged (fast-forward; portable int128, Windows fixes,
  review/WINDOWS_RUN.md). Its notes: (1) maintainer decision, SVD-based functions raise
  "SVD did not converge" for an infinite element as for a NaN (gesdd is undefined there: NumPy
  2.5.3 on Linux returns nan values with LAPACK "illegal value" messages, on Windows it raises);
  (2) Linux / macOS source installs linked OpenBLAS in pip's deleted build environment: the library
  is installed beside the core now (tested: `pip install .` in a fresh venv imports and uses
  `pycauset/libscipy_openblas64_.so`; the build environment is gone); (3) ruff 0.8 flags two F811s
  0.16 does not: fixed, and CI pins ruff 0.16.9.
- Session 11 speed (after a full atlas timing on the merged branch, the baseline): integer dot has
  its own kernel (in place, int64 accumulation where the bound fits, the matmul dtype rule;
  2^20 int32 11.9 ms -> 0.56 ms, NumPy 0.53; int8 0.22 ms, NumPy 0.49); complex dot of plain
  vectors (zdotu blocks for complex128: 3.4 ms -> 0.21 ms, NumPy 0.16; complex64 a double loop,
  0.73 ms, NumPy 0.33); the extremes loop is a typed span with an AVX2 copy and 256 KiB chunks
  (int8 1024^2 max 985 -> 22 us, NumPy 17), floats through an omp simd reduction with the nan test
  as a sum of v - v (float32 1024^2 1475 -> 209 us, NumPy 160; float64 at 3000^2 2x NumPy).
- TIMING.md regenerated: a full run on the merged branch (6,616 of 14,321 below 0.9x), then the
  twelve changed operations re-timed: 6,466 below. dot's median 0.04x -> 0.49x, max / min 0.6x
  -> 0.7x (structured classes and views read through the row reader), add / sub / mul 0.74-0.81x
  -> 0.82-0.87x. The open speed items are in NEXT.md §6.
- Plan check (maintainer asked, session 11): re-read README / PLAN / NEXT §7. The work since the
  value-bounds decision is PLAN Phase F1 (taken before the optional L1 / L2 leftovers, PLAN's
  feature order L1 -> L2 -> F1 -> L3) and its speed gate (C.3 / 6.1). The bookkeeping lagged:
  F1.2 / F1.3 statuses and the NEXT §7 queue are current now. Found by the F1.3 check: outer and
  cross still multiplied in NumPy's dtype and wrapped (int8 100 * 100 = 16): they take the value-
  bounds dtype now (`int_plan`; exact 128-bit elements where the operands would wrap on
  conversion or the result passes 64 bits).
- PLAN F1.2 (speed half): + - * of two integer arrays measure their result's extremes while
  writing (`BlockExtremes` in CpuElementwise: one min / max per written block, in cache; the SIMD
  path and the plain dense path), so a chain of integer operations scans its inputs once (int32
  1024^2 add with kept bounds 307 us, NumPy 283). The value-bounds widening of an operand went
  through the per-element general loop (int8 -> int16 1.5 ms): `convert` has an integer cast loop
  for plain dense matrices now (115 us, NumPy astype 118). A widened int8 add is 412 us, NumPy's
  same exact computation (astype + add) 394 us.
- PLAN L2 leftover (session 11): complex closures. `0.5j * (C - C.T)` (the Pauli-Jordan operator)
  and every complex multiple / quotient of `C +- C.T` is a `BitClosure<complex128>` over C's bits
  (n = 2,000: 0.26 MB, the packed complex result 32 MB), the cells the eager result's; matvec is the
  real bit kernel times the logical cell (one pass per real / imaginary part of x). The eager rule
  now keeps complex symmetric / antisymmetric structure under any scalar (complex antisymmetric / 3
  went dense; only the Hermitian kinds must not keep it). ScalarOps.cpp then needed more than
  13.6 GB to compile (killed): CMake gives it GCC's `--param ggc-min-expand=10
  ggc-min-heapsize=65536` (peak 7.7 GB). The other L1 / L2 leftovers (shifts of other matrices,
  cast views of dense integer matrices) are deferred, recorded in PLAN.
- Branches (maintainer asked to consolidate onto main, then allowed it): `main` fast-forwarded to
  the review branch (046c5ab -> 30e5c2c). The git proxy refuses tag pushes and branch deletion
  (403); the archive tags and deletions are listed for the maintainer in NEXT.md §1, with the
  assessment branch's PyPI release guards to port.
- PLAN 4.1 (session 11), Python half: a coverage run of the full suite listed 14 public functions
  never executed. The module wrappers `block_add` / `block_sub` / `block_mul` / `block_div`
  duplicated the BlockMatrix operators (same `_block_elementwise` call) and are removed; the
  others (CausalSet len / repr, MinkowskiDiamond repr / is_causal, SubmatrixView str, the
  block-manifest value codec, BlockMatrix transpose and thunk indexing) are tested now
  (`test_phase_4_1_public_methods_the_coverage_run_found_unexecuted`,
  `test_block_matrix_transpose_and_thunk_indexing`). The C++ half (gcov) follows.
- PLAN 4.1 (session 11), C++ half, closed: a `--coverage -O0` build ran the whole suite and the
  demos. 91 of 1,412 source functions never execute (194 of 1,234 in session 9); merged over
  template instantiations 90% of executable lines run. Removed (no caller): `copy_storage`,
  `MemoryMapper::flush` + `msync_range`, SystemUtils (`get_home_directory`); the storage guide's
  "save() msyncs" corrected (save fsyncs the container). Tested now: uint64 scalars, `hint`,
  `is_temporary`, `m[...]`, the zgemv row-block matvec, float32 / complex64 lstsq and more
  (`test_phase_4_1_engine_paths_the_cpp_coverage_run_found_unexecuted`). The rest is kept by
  design (non-AVX2 loops, CUDA's pinning budget, kernel contracts), listed in DEADCODE.md.
  Found: writing into an identity raised RuntimeError, into a scaled identity TypeError; every
  write now checks for an identity first (TypeError, "read-only"), as UnitVector does.
- PLAN 4.2 (session 11): the two files that grew past 1,500 lines in sessions 10-11 are split by
  pure moves. ScalarOps.cpp -> + Conversions.cpp (the conversions; `run_exact` moved from an
  anonymous namespace into `pycauset::detail`, declared in src/math/ScalarOpsDetail.hpp).
  LinearAlgebra.cpp -> + Decompositions.cpp (everything LAPACK). Gates unchanged.
- PLAN 4.2 closed (session 11): `__init__.py` 1,609 -> ~330 lines, a facade (environment, re-exports,
  dtype tokens, `__all__`). The functions moved unchanged into `_internal/api/` (settings,
  construct, compute, io, methods with one `install()`, plots); `_internal/context.py` loads the
  extension once and builds `OpsDeps`; `_internal/debug.py` reads `pc.debug_mode` at call time,
  which is what blocked the split before. Checked: `__all__`, every public name and signature,
  and the generated stub are identical; only private names and two leaked globals
  (`cleanup_storage`, the stdlib `warnings`) left the package namespace. Pickles now name
  `pycauset._internal.api.methods._unpickle` (pre-alpha: old pickles do not load).
- PLAN 4.4 closed (session 11, tech lead's call): `_internal/api/` is the one subpackage; the 19
  other modules stay flat (RESTRUCTURE's grouping targeted 30; the module table in Python
  Internals lists what each owns). The stub half (F-007) was done in session 9.
- PLAN L3.1 (session 11): lazy products by deferred storage (LAZY.md "L3 implementation plan").
  A product is its eager class (DenseMatrix, the int8 / int16 / int32 TriangularMatrix of path
  counts) whose MemoryMapper is pending: every storage accessor (`get_data`, file name, size,
  temporary-ness) computes it once (`std::call_once`; a failed producer leaves it pending) by
  the eager path and adopts the eager result's storage (field swap), so every existing consumer
  is correct at eager cost with no change. matvec / vecmat, narrow products, sum and trace read
  the recipe: n = 2000 `(A@B)@v` 58.6 -> 1.2 ms, n = 8000 `sum(C@C)` 785 -> 9.8 ms. Found on the
  way: the planner and reorderer asked the promotion resolver before the eager path's own
  int / uint64 handling (it raises for those pairs): guarded; the IO trace's backing-file fact
  computed a pending operand (`pc.trace(P)` computed P): it records "pending" now; the bit
  arithmetic warning claimed "result is int32" for `C @ C`, which value bounds make int8 /
  int16 / int32: it states the NumPy difference only. test_6_5 asserts kernels at creation:
  runs eager.
- L3.1, views (session 11; maintainer asked how chains nest): views of pending products (a factor,
  a transpose, nested in a chain) are read through the recipe, one rule for all depths:
  `pending_product_view(m)` = factor * (L @ R), (L, R) = (A, B) or (B^T, A^T); matvec, vecmat,
  narrow products, sum and trace apply the factor once. The eager product of scaled operands
  carries a view factor: the producer writes it out before adopting the storage (the planned
  class check caught it). An integer multiple of `C @ C` still computes the product: its dtype
  needs the exact extremes (value bounds).
- L3.2 / L3.3 (session 11): float `matrix_power(A, k) @ v` is k matvecs without new code (binary
  exponentiation through lazy `@`; n = 2000, k = 6: 201 -> 2.2 ms). The lazy inverse (LU kept from
  inv(A), products as solves, LU as a derived value, the realized inverse cached as eager's) was
  built and measured: first `inv(A) @ v` 177 -> 72 ms, but repeated products 0.76 -> 5.9 ms (two
  triangular solves cost ~3.5 ms at any nrhs, gemv 0.5 ms), so the common `Ai = inv(A)` then
  many `Ai @ v` got slower; a switch after k uses would make the bits depend on history (LAZY.md
  §3 rule 1). Backed out; kept: `realize` refuses a produced storage that is shared (adopting it
  would take it from its other owner, e.g. a cached result's clone).
- PLAN L3 closed (session 11): L3.1 products and views, L3.3 float powers, L3.5 pairwise chain
  ordering at creation are in; L3.2 (inverse as solve) and L3.4 (sums for matvec) not adopted:
  both make each repeated product slower than eager's stored result (measured for L3.2; for L3.4
  two passes over n^2 per matvec instead of one), and their use is repeated products.
- PLAN 5.2 (session 11), started: the function pages are generated from NumPy-style docstrings
  (`tools/gen_api_docs.py`; `test_api_docs.py` checks they are current and that every public
  function is migrated or listed). A drift check first: 73 of 83 pages disagreed with the code.
  Batch 1, settings: set_backing_dir (its page was wrapped in a stray markdown fence),
  get / set_memory_threshold, last_io_trace (it still described streaming; now lists the
  "pending" storage of a lazy product), clear_io_traces.
- 5.2 batch 2 (session 11): io and plots (13 functions) generated from docstrings. Stale claims
  gone: to_numpy's "RuntimeError if NumPy is unavailable" (NumPy is a dependency), save_npz's
  "resolved Path" (it returns `path`); added what the pages omitted: load is copy-on-write
  O(1), saved derived values come back, save is atomic and computes lazy results.
- 5.2 batch 3 (session 11): the constructors (14). `matrix`, `vector`, `zeros`, `ones`, `empty`
  name `storage` / `max_in_ram_bytes` in their signatures (they were in `**kwargs`, invisible to
  signatures, IDEs and the stub; other keywords still raise TypeError, now Python's), and
  `causal_matrix` names `seed` (its only accepted keyword); `seed` with `populate=False` raises a
  plain TypeError instead of pybind's constructor dump. Stub updated.
- 5.2 batch 4a (session 11): element-wise ops, products, reductions, bitwise (25), max / min
  included (they have pages but stay out of `__all__`: the generator and test now cover every
  function with a page). Stale claims fixed against the code: outer / cross / sum "integers
  wrap" (value bounds widen), matmul "bit operands promote to int32" (C @ C is int8 / int16 /
  int32 by n), vecdot "float for real inputs" (an exact int for integers); matmul documents the
  lazy products.
- 5.2 batch 4b (session 11): the linear algebra (23 incl. the det / rank aliases): every public
  Python function's page is generated from its docstring now. Fixed: svdvals "implemented via
  NumPy SVD" (the engine's), inv's derived-value caching qualified (kept while in RAM and at most
  64 MB). Each example asserts its result.
- 5.2 closed (session 11): the class pages are drift-tested (every public member of the base
  classes named on their pages, every member a class adds on its own). Added the 14 MatrixBase /
  VectorBase members no page named (is_lazy, is_transposed / is_conjugated, scalar, seed,
  get_backing_file, is_temporary, hint, close, save, conj, ndim, get_element_as_double /
  complex; vectors' get / set / size), MinkowskiDiamond.boundary / display_axes; AccessPattern's
  page described the removed streaming manager. Question for the maintainer in NEXT §8: the
  duplicate get_element_as_* accessors.
- Session 11: the Python `get_element_as_double` / `get_element_as_complex` accessors of matrices
  and vectors are removed (maintainer: duplicates of `A[i, j]`; the engine keeps its virtual
  accessors). Tests read `A[i, j]`. Speed: `dot`'s mid-size gap retried with a lower pool
  threshold: slower (a hand-off ~35 us), reverted; it is PLAN 6.2's pool latency.
- Speed (session 11, NEXT §6 matvec): dense float / complex matvec and vecmat with any view
  (transpose, conjugation, factor; a scaled vector too) are one ?gemv with the view folded into
  its arguments (`CpuSolver::dense_gemv`; the conjugate of row-major storage is ConjTrans on its
  column-major reading). n = 1024: complex64 0.29 -> 0.05 ms (NumPy 0.05), complex128 0.29 ->
  0.19 (0.20), a conjugated view 5.0 -> 0.20 ms (NumPy, which copies, 1.4). cgemv declared.
  `test_dense_matvec_is_one_gemv_with_the_view_folded_in`.
- CI (session 11): the first GitHub runs on main failed in every job but Windows and ruff. Docs:
  the strict gate was ineffective locally (`-q` hides warnings, so strict passes); 72 warnings
  fixed (nested lists in code read as wiki links: written `[ [`; the generator refuses `[[` that
  is not a link; a removed page in the nav). C++ job: install scipy-openblas64. Linux and ASan
  builds: killed by memory (parallel compiles of ~8 GB units): CMAKE_BUILD_PARALLEL_LEVEL 2 / 1.
  macOS (5 failures): Clang contracts a*b + c into FMA by default on ARM, so sum([1e308,
  -1e308] * 10) was inf (NumPy nan) and dot compositions differed: `-ffp-contract=off` for GCC /
  Clang; a memory test read ru_maxrss as KiB (bytes on macOS); and a real regression from L3:
  a lazy product computed inside an element read ran with the GIL held, freezing other Python
  threads (the GIL test's `B @ B` was lazy, so it tested nothing): the bindings install a
  MemoryMapper runner that releases the GIL around the wait and the computation (waiting with
  the GIL held would deadlock against the computing thread).
- PLAN 1b (session 11): Skylos in CI (`tools/check_dead_code.py`, lint job, pinned 5.8.0). Its
  one finding: causet.py imported the extension through a try / except fallback and treated
  NumPy as optional (a dependency): it uses `_internal.context.native` and NumPy directly.
- Speed (session 11): comparisons, the largest slow group in TIMING.md (eq 430 / 447 cells below
  0.9x). Two plain dense operands of one integer / real float dtype compare in that dtype (both
  were widened to 64 bits first), two bool matrices word by word (~(x ^ y), ~x & y, ...), and a
  row's results are packed eight per multiply (0x0102040810204080) instead of one bit at a
  time. n = 1024: int8 a == b 3.9 -> 0.095 ms (NumPy 0.15), int32 0.84 -> 0.20 (0.53), float64
  0.51 -> 0.25 (0.85), bool 4.7 -> 0.013 (0.09). `test_same_dtype_comparisons_run_in_their_own_type`.
- Comparisons with a scalar (session 11): an integer scalar that fits the integer dtype compares
  in it (int8 A >= 2: 0.22 -> 0.086 ms, NumPy 0.082); one outside it answers every element at
  once. Found: a Python int beyond 64 bits raised TypeError in a comparison (NumPy 2 answers):
  integer and bool operands get a constant dense result, float / complex ones compare with
  float(k). `test_integer_scalar_comparisons_inside_and_outside_the_dtype`,
  `test_comparisons_with_ints_beyond_64_bits_answer_as_numpy`.
- CI round 2 (session 11): Linux and the sanitizer build now complete (memory). Left: the stub
  check (CI's Python 3.12 keeps a docstring's last indentation-only line, 3.13 empties it; the
  migrated docstrings end that way: stub docstrings now have empty blank lines on both,
  checked by running the generator with 3.12-style docstrings; `--check` prints a diff), and
  stubtest listing the OpenBLAS library installed beside the engine as a module (allowlisted).
- CI round 3 (session 11): macOS passes but for the dot sweep: a complex dot with infinities is
  BLAS ?dotu on both sides and BLAS's handling of complex infinities is unspecified (arm64 inf
  where x86 nan), so NumPy's answer depends on its BLAS: the sweep compares a non-finite dot by
  which components are non-finite (the finite parts exactly). Job limits: C++ 30 -> 90 minutes,
  ASan 60 -> 240 (both were cancelled at the limit with the bounded parallelism).
- Session 11: `pc.causet(matrix=C)` raised "Must provide either 'n' or 'density'" (the size of the
  order is the matrix's): fixed, `test_causet_from_a_matrix_alone_takes_its_size`. Found by a
  parallelism audit (cores used per causal-set operation; NEXT §6).
- PLAN 6.7, sprinkling (session 11; the maintainer: efficient Minkowski-diamond sprinkling is
  R1). The pair loop was serial, one `set()` per relation through `std::vector` points (n =
  20,000 in 4D: 1.39 s on one core). Now: the sorted points coordinate-major,
  `CausalSpacetime::causal_row` writes a packed row (the Minkowski one in `src/causet/Spacetime.cpp`:
  64 pairs a word in vectorised loops, an AVX2 build picked at run time, eight results packed
  per multiply; each pair's arithmetic exactly `causality()`'s), rows on the pool visited
  0, n-1, 1, n-2, ... (equal work per chunk) in rounds of ~2^25 pairs with the Ctrl-C poll
  between rounds, and the GIL released. 0.052 s (27x); 2D n = 50,000 0.15 s. Bits identical
  to the old output on 64 (d, n, seed) cases. `CpuKernelsCommon.hpp` now includes what it uses.
  `test_sprinkle_kernel_matches_the_interval_bit_for_bit`,
  `test_sprinkle_releases_the_gil_and_stops_on_ctrl_c`.
- PLAN 6.7, causal-matrix fast paths (session 11). Comparisons of bool operands that are not
  plain dense (causal matrices, transposes, views) ran on int64 rows: now written out as packed
  bits and compared word by word, and `!=` `<` `>` of two causal matrices stay the triangle,
  word by word over the packed rows. A transposed bool matrix (`C.T`, `D.T`) is written out by
  64 x 64 bit-block transposes (it went through int64 rows); `C & C.T`, `C | C.T` and every
  other consumer of `write_out` gain. The `C +- C.T` closure writes its packed result on the
  pool (rows visited 0, n-1, 1, ...). n = 4000 (NumPy in brackets): `C != D` 22 -> 0.15 ms
  (2.4), `C == D` 20 -> 1.1 (2.5), `C == C.T` 21 -> 2.6 (9.1), `C & C.T` 19 -> 2.3 (9.0),
  `C | C.T` 24 -> 4.3 (8.4), materialized `C + C.T` 107 -> 12.
  `test_causal_matrix_comparisons_and_bit_ops_on_the_bits`, `test_bit_closure_written_out_in_parallel`.
- Found (session 11): `C.T.copy()`, `D.T.copy()` and `materialize(D.T)` of bool matrices raised
  ValueError ("scalar operation: unsupported result dtype bool": `convert(Keep::Structure)`
  sent bits to the scalar kernel). Bits without a factor are their own values: a causal matrix
  keeps its class (a transpose stays a flag, as other triangles), a dense view is written out.
  `test_bool_transposes_copy_and_write_out_by_bit_blocks`.
- PLAN 6.7, order methods (session 11): `longest_chain` / `layers` exported the matrix to a dense
  NumPy array (n^2 bytes) and looped in Python. Native now (`chain_ranks`, `longest_chain` in
  math/CausalMatrix.cpp, no GIL): a causal matrix by an in-order push over its bits (blocks of
  256 rows, then the block's rows push to later columns, column ranges on the pool); any other
  bool matrix by level sets on dense bits (R_{k+1} = future of R_k; a cycle raises). The chain's
  tie choices are the old loop's. n = 4000 4D: 50 -> 1.5 ms; n = 20,000: 19 ms (4D), 40 (2D).
  Found: both assumed time labels (predecessors at smaller indices), as did `is_chain` /
  `is_antichain` (they read only C[i, j], i < j): for a valid order given in another labelling
  (2 < 1 < 0) the chain was [0] and one layer. Fixed for any labelling.
  `test_chain_ranks_and_layers_of_a_sprinkle_are_the_definitions`,
  `test_order_methods_do_not_assume_time_labels`, `test_chain_ranks_reject_a_cycle`.
- CI round 4 (session 11): Skylos (CI's Python 3.12) flagged `matrix_api._np` (assigned, never
  read; removed); macOS's stubtest: the OpenBLAS `.dylib` is no module, so its allowlist entry
  was unused (added only for an extension-module suffix now); the C++ job's runner died at
  `-j 2` (memory): `-j 1`, 120 minutes. A newer push now cancels a run in progress
  (`concurrency`): every push had started its own four-hour sanitizer run.
- PLAN 6.7, slicing and conversions (session 11; a panel of causal-set operations against
  NumPy found them). Slices of bool matrices, `copy()` of any dense window, and slices of
  structured matrices (`C[a:b, c:d]` of a causal matrix) went element by element: 75-90 ms for a
  1900 x 2950 window in every dtype (NumPy 1-13 ms). `window_copy` (math/Conversions.cpp) copies
  rows in bulk and in parallel: bit rows shifted a word at a time (a triangle's zeros before its
  first column included), other dtypes read by the class's row reader in their own type; slicing,
  gather and the write-out of a dense window use it, and `pack_as(DENSE)` returns the write-out
  (or one storage copy) instead of a second element-by-element copy. Bits unpack to bytes eight
  at a time (a table of 256 words; `unpack_bits`), and a causal matrix exports straight from its
  rows. The bool input check of `pc.causal_matrix` reads words (it widened to int64 rows). n =
  4000: `C[100:2000, 50:3000]` 144 -> 0.27 ms (NumPy 0.54), bool slice 85 -> 0.4, float64 window
  copy 89 -> 8 (NumPy 16.5), `np.asarray(C)` 5.0 -> 0.8 (NumPy's copy 1.2), `pc.causal_matrix(A)`
  38 -> 1.2-4.3. `test_windows_slices_and_copies_read_rows_in_bulk`,
  `test_causal_matrix_input_checks_bits_by_words`.
- PLAN 6.7, float propagators (session 11; a second panel: K_R = a C (I - ab C)^-1 and its
  parts at n = 2000). A product of float triangles ran a row-update loop (~22 GFLOP/s): float32 /
  float64 triangles now go through BLAS ?trmm (B unpacked dense, multiplied in place by A's upper
  triangle; up to 2 GiB of scratch, the row kernel past it and below n = 128): `M @ M` 141 -> 43 ms
  (NumPy's dense product 56). A triangle's inverse was solve(A, I) (?trsm on n right-hand sides,
  92 ms): ?trtri on a dense copy (`CpuSolver::triangular_inverse`, all four LAPACK dtypes). A cast
  view `0.5 * C` converted to a float triangle element by element (130 ms; its packed copy 6):
  `convert(Keep::Structure)` of a bit view in its own dtype is its packed result. The whole
  K_R: 238 -> 112 ms (NumPy 231). Left: `compute_k` (the bit back-substitution kernel for the
  same K) takes 143 ms, slower now than the generic route.
  `test_triangular_products_and_inverse_through_blas`.
- `compute_k` (session 11): K = C (aI + C)^-1 = I - a (aI + C)^-1, since C commutes with aI + C:
  K's strict upper part is -a times the inverse's, one ?trtri on the dense aI + C (the column back
  substitution stays past 2 GiB of scratch and below n = 64). n = 2000: 143 -> 55 ms.
  `test_compute_k_by_one_triangular_inverse`.
- Session 11 (panel 3, bool / integer causal-set operations at n = 4000): `C + D` / `C - D` of two
  causal matrices read int64 rows and wrote element by element (98 / 94 ms; NumPy's int32 20 /
  34): each stored row's bits now pick one of op(0 | 1, 0 | 1) (`binary_op_impl`): 6.2 / 5.5 ms.
  The rest of the panel is ahead of NumPy's float32 / int32 routes (C.T @ C 2.5x, (C @ C) > 0 4.4x,
  C @ C @ C 2.5x, C | D 8.7x). `test_causal_matrix_sums_combine_the_bits_row_by_row`.
- CI round 4 result (session 11): every CI job passes on 83a6ffe (Linux, macOS, Windows, C++ unit
  tests at -j 1, lint with Skylos, docs). The sanitizer run (four hours) is cancelled by each
  later push; it completes on a quiet branch.
- Atlas timing, full run (session 11): 6,221 of 14,321 cells below 0.9x (6,466 before this
  session's speed work). Its slow cells in the causal-set dtypes, all per-element or 64-bit-copy
  paths (5-16 ms at n = 1024, NumPy 0.1-1): comparisons with a transposed dense operand (widened
  to int64: `A == A.T` int32 16 -> 0.43 ms; now tiles read and compared in the dtype); symmetric /
  antisymmetric operands with a factor (an antisymmetric K.T is K with factor -1; `K.T + K.T`
  12 -> ~1 ms, `K.T * K` 14.5; now the stored upper triangles row by row, factor -1 an exact
  negation); bool symmetric operands (`S + S` 13 -> 0.2 ms; `S == S` 7.9 -> 1.0, its bit
  write-out packs the stored rows and ORs in their transpose by 64 x 64 blocks); bits counted in
  a float or integer dtype (`B / B` 7.8 -> 3.9 ms, the rows unpacked to bytes and cast).
  `test_symmetric_family_and_transposed_operands_take_bulk_paths`.
- Session 11, closures and structured extremes: arithmetic between `C +- C.T` closures read them
  element by element (X + X 7.7 ms at n = 1024, NumPy 0.15): the element-wise entry packs a bit
  view operand first (one parallel pass), so the symmetric-family kernel takes it (3.1 ms, most of
  it the packing). max / min (and every integer op's value-bounds scan) of triangular and
  symmetric-family matrices went through the row reader (3 ms for an int32 symmetric): now the
  stored rows through the dense min / max kernel, widened by the values the class implies (a
  triangle's zeros, an antisymmetric matrix's mirror; an int antisymmetric holding the dtype's
  minimum, whose mirror wraps, keeps the scan): 0.9 ms. `X + 1` 4.9 -> 2.7 ms.
  `test_structured_extremes_from_stored_rows_and_closures_packed_first`.
- Kernel scratch as storage (session 11): the ?trmm product and `compute_k` held their n x n
  scratch on the heap (Adding Operations §7: an operand-sized work buffer is a temporary matrix,
  placed like one). Now DenseMatrix temporaries; same speed.
- PLAN N.1b design (session 11): `review/features/NORMALISER.md`.
- matvec / vecmat (session 11; NORMALISER.md step 5): float32 / complex64 structured matrices
  were written out to an n x n dense matrix before each product (the packed kernel took float64
  / complex128 storage only): the packed kernel now runs in the result type (?sdot / ?cdotu for
  the gathers), for triangles, the symmetric family and diagonals of the result dtype. A float32
  symmetric matvec at n = 1024: 0.67 -> 0.24 ms. `test_single_precision_structured_matvec_reads_the_packed_storage`.
- Session 11 (the Pauli-Jordan pipeline at n = 2000: K by compute_k 53 ms vs NumPy 240,
  eigvalsh 632 vs 714, eigh 3.6 s vs 3.2 s): `1j * (K - K.T)` widened the real antisymmetric
  matrix to complex through get / set on one thread (39 ms, NumPy 26): the stored rows convert in
  parallel (7 ms). `test_complex_multiple_of_a_real_symmetric_family_matrix_runs_on_the_rows`.
- Closures in the atlas (session 11): the `c_plus_ct` cells (X op Y of two C +- C.T closures, lazy
  off in timing) still took ~10 ms: each integer op scanned both closures' extremes through the
  view, then packed both. Extremes of an unmaterialized closure now follow from its cells and C's
  popcount (exact, O(n^2 / 64)); two closures go to a closure-pair kernel (each stored result cell
  from a four-value table of the two bits). X + Y at n = 1024: 10.5 -> 0.57 ms.
  `test_closure_pairs_and_closure_extremes_read_the_bits`.
- Session 11 (atlas cells, cast views and symmetric scalar ops): a cast view k * C packed one row
  at a time (3.2 ms at n = 1024) and had no extremes rule (1.6 ms through the view), so
  `0.5 * C + 0.5 * D` took 7 ms: its packing runs on the pool and its extremes follow from its
  cells, the shift's diagonal and C's popcount. A scalar op on a symmetric-family matrix with a
  factor or a transposed antisymmetric one (`2.5 * S + 1`, `-K.T`, `K.T * 3`) went through set()
  on one thread (7 ms, NumPy 0.5): the same reads, rows in parallel, written into the packed
  rows. `test_cast_view_extremes_and_symmetric_scalar_ops_with_a_view`.
- CI (session 11): 61478a7 failed the Linux -Werror build: GCC's -Wreturn-type on a lambda
  whose `if constexpr` branches each returned (the closure-pair kernel); one return now. The
  local build now configures with PYCAUSET_WERROR=ON, as CI's Linux job does (NEXT §4).
- PLAN N.1b step 1 (session 11), element-wise ops: the entry normalises its operands
  (`math/Normaliser.hpp`, `rows_operand`: an unmaterialized bit view packed unless both operands
  are closures, a row-unreadable operand written out, anything else as is; `rows_readable` in
  ViewRead.hpp); the device kernels are listed with their contracts at the top of
  `binary_op_impl` (identity result, closure pair, symmetric rows, bit triangles, packed, dense
  plain, dense strided, rows) and the element-by-element fallbacks (dense, triangular, diagonal,
  symmetric results, complex32) are gone: an operand outside every contract is a logic error.
  `test_N1b_elementwise_operands_are_normalised_never_read_per_element` (19 operand kinds, + - * /,
  ~450 pairings: NumPy's values on the exported operands, O(1) per-element reads). Timing note:
  the container restarted on another host mid-session; atlas medians moved by up to 0.2 between
  runs of the same build there (add 0.93-0.98), so compare TIMING.md runs on one host only.
- PLAN N.1b step 2 (session 11), comparisons: the entry normalises (bit views packed; of two
  dtypes where one holds the other exactly, the narrower converted keeping its structure, which
  is NumPy's comparison in the common dtype) before the kernels; two symmetric matrices compare
  their stored upper rows (lower triangle by 64 x 64 bit-block transposes, `mirror_upper_bits`
  now shared in RawRows.hpp); two C + C.T closures compare a 64-bit word at a time from C's bits
  (a 4-value table as masks). n = 2000: int32 < float64 5.9 -> 3.9 ms (NumPy 3.7), with a
  transpose 16.9 -> 4.8 (9.1), 0.5 * C < D 16.8 -> 9.5, X == Y of closures 8.3 -> 0.35 (1.6).
  `test_N1b_comparisons_normalise_mixed_dtypes_views_and_symmetric_pairs` (10 x 10 dtypes x 6 ops
  x plain / transposed against NumPy, closures at sizes around 64).
- PLAN N.1b step 3 (session 11), scalar ops: a bool symmetric matrix (C | C.T) under a scalar was
  read element by element through the wide reader into a DENSE result (`S * 2.5`: 10.5 ms at
  n = 1024, and the structure rule "every scalar op keeps A == A^T" broken): it now takes the
  typed symmetric path, from its stored rows (1.3 ms; `S + 1` 5 -> 0.4). The symmetric fallback
  reads stored rows through the factor (`TypedReader::scale`) instead of the checked get; a few
  long rows (a vector) are read whole into a temporary matrix and mapped over parallel spans (a
  bool vector * 2.5, 2^20 elements: 5 -> 1.7 ms; one thread before). Step 4 (reductions): the
  remaining slow cells in the causal-set dtypes are complex vectors (one long row: the row
  reader is serial; needs a column-range reader), left open. Step 6: Adding Operations §1, §4
  (the normaliser), the shared-tools table and the performance notes rewritten around
  `rows_operand`. `test_scalar_ops_on_bool_symmetric_and_long_rows_in_bulk`.
- Differential fuzz (session 11) of this session's paths against NumPy: random operands (eleven
  kinds incl. closures, cast views and bool symmetric; plain, transposed, scaled, negated; nine
  dtypes; sizes around 64) through comparisons, + - *, scalar ops, extremes, slices and copies
  (2,000 cases), and the linear algebra paths (triangle products, triangular inverse, matvec /
  vecmat in single precision, compute_k, bit ops with transposes; 300 cases). One bug: copy() of a
  transposed bool diagonal raised "unsupported result dtype bool" (the C.T.copy() fix covered bit
  triangles only; now every structured bool class without a factor). The operand sweep is kept as
  `tests/engine/test_paths_sweep.py` (four seeds).
- N.1b step 4 (session 11), vectors: a complex vector (one row) was summed and scanned for min /
  max on one thread (the row-tiled readers): sums now take the flat parallel chunks (`bulk_sum`)
  with each value through the view, extremes of a whole dense matrix flat chunks merged in order
  (2^20 complex128: sum 4.9 -> 0.7 ms, max 8.2 -> 1.7; NumPy 0.6 / 2.5). `x.conj() @ y` and the
  other conjugated complex dots went to the generic product (10.7 ms, NumPy 0.4): ?dotc / a
  conjugated sum, 0.7 ms. Also run in session 11: the operand fuzz with lazy results off (600
  cases) and products of random operand kinds with save / load round trips (900 cases): clean.
  `test_complex_vector_reductions_and_conjugate_dot_in_parallel`.
- Vectors (session 11, PLAN 6.7 / N.1b): a vector is one long row, and the kernels that split
  work by rows ran it on one thread; several also copied it whole first, and a fresh
  operand-sized buffer pays its page faults (8 MB: ~3 ms, several NumPy passes). Fixed, measured
  at 2^20 elements against NumPy on the same logical data: element-wise with views (dense
  strided kernel over row tiles x column spans; float16 / complex32 operands in the strided
  reader: complex32 conj + 50 -> 3.9 ms), the row reader (a few long dense rows read straight
  from storage over spans, no copy), comparisons (word-aligned spans; dense views compared
  through the view rule from storage: complex128 conj == 27 -> 2.7 ms, NumPy 1.8), bool
  counts and bool / bool (spans; 18 -> 4.8 ms, NumPy 1.2; a conj-flagged bool vector still 13: open), the exact 64-bit integer paths (when the
  result's exact range fits the target, + - * modulo 2^64 with no 128-bit arithmetic or check:
  uint64 - uint64 12 -> 3.8 ms, NumPy's wrapping 1.0), complex scalar ops with a conj / complex
  factor view (from storage, no complex128 copy: 14.5 -> 1.6 ms, NumPy 1.3), half-precision
  results rounded in flat blocks, and dot: bool . bool by popcount (11.7 -> 0.03 ms), any views
  of one dtype through the view rule in blocks (scaled float64 8.1 -> 0.54 ms, NumPy 0.17).
  Adding Operations §6: read operands in place, not copied. `test_long_vectors_in_parallel_spans`,
  `test_long_bool_vectors_count_and_divide_in_spans`.
- Build time and size (session 11, maintainer request): the per-unit cost was measured (GCC 13,
  -O3, each unit alone): 45 minutes of compiling, 78% in four units needing 5-8.7 GB each
  (ScalarOps 1,102 s / 8.7 GB, Compare 381 s / 6.8, CpuElementwise 365 s / 7.1, ViewRead 225 s /
  5.0), so builds ran one compile at a time. Each is now a header of templates compiled by small
  units along the dimension that multiplies the work (result dtype, operator, wide type); every
  unit at most 2.35 GB. Clean build 10.8 min with 4 jobs (peak 9.4 GB), the scalar-op rules 9 s
  to rebuild (was ~18 min), a kernel header 2-3.4 min. `tools/build.sh` (all cores; rebuilds
  sources edited during the build, so the "do not edit during a build" rule is gone; strips its
  copies: the core 136 -> 68 MB, the symbol table was half of it); wheels strip
  (`install.strip`). Build System.md "Compile time and memory" has the table and the rule (no
  unit over ~2.5 GB). Also fixed: the MSVC build of bc03a11 (a lambda parameter typed by an
  enclosing generic lambda's T).
- Atlas timing, full run (session 11, after the vector and build work): 5,554 of 14,321 cells
  below 0.9x (5,739 before). Then: an integer + - * whose exact range needs a wider dtype
  computes in it from the operands as they are (the strided and row readers convert while
  reading) instead of widened copies of both first (uint8 - uint8 into int16 at 2^20: 1.3 ->
  0.47 ms; identities and bit operands keep the widening, for their O(1) and bit rules), and the
  dense strided kernel measures integer results' extremes while writing (PLAN F1.2, as the
  plain kernel). conj() / .H of real (non-complex) objects set no conjugation flag (the flag
  changed no value but sent every kernel down its view path: a bool vector's conj / itself 13.5
  -> 4.8 ms). Tried and reverted: the scalar ops' widening the same way (3 - x of a uint8 vector
  0.8 -> 2.1 ms: run_exact's per-element path for a mixed pair). 
  `test_bounded_widening_reads_operands_in_place_and_real_conj_is_plain`.
- The atlas timing's slowest cells (session 11): the comparability matrix S = C | C.T (bool
  symmetric, a byte per stored element): S @ x / x @ S packed into dense bits (8 bytes to a byte
  by one multiply) and the bit kernel: 2.7 -> 0.43 ms at n = 1024; max / min from its stored
  bytes: 1.06 -> 0.006 ms. Bool diagonals and identities: element-wise results that are
  diagonal computed from the two diagonals, O(n) (D + E 6.6 -> 0.03 ms), and their dense-bit
  form set in O(n) (D == E 3.2 -> 0.05 ms). v @ S of a float32 / complex64 structured matrix
  goes to the packed single-precision kernel as M @ v does (1.1 -> 0.17 ms). Left: complex32
  matrix-vector products (3-5 ms; the cost is the software half-precision conversion: a bulk
  F16C converter would serve every half-precision path). `test_bool_symmetric_and_diagonal_paths`.
- PLAN 6.7 panel items (session 11): `C * 2 + 1` (listed at 0.88x) measured 25.6 ms against
  NumPy's int32 39.5 at n = 4000 (1.5x); + / - on a cast view k * C no longer materializes the
  int32 triangle (the typed kernel reads the view from its bits; the bits unpacked eight at a
  time, only the empty part zeroed): (C * 2) + 1 24 -> 16 ms (2.4x NumPy). Eigensolvers on
  Pauli-Jordan operators: eigvals_skew at n = 2000 1.28 s vs NumPy's eigvalsh(1j * A) 1.11 s
  (the same zheevd; the difference is the complex copy). A real singular-value route (dgesdd
  values only) measured 1.23 s, no gain; a skew-symmetric tridiagonal reduction (real arithmetic,
  then a bidiagonal SVD) would be ~2x but is a custom blocked kernel: recorded in PLAN 6.7.
  `test_cast_view_scalar_ops_read_the_bits`.
- Comparisons against a scalar whose result keeps a triangle or diagonal (False on the zeros,
  session 11): computed in that structure from the stored values instead of dense and packed. A
  plain triangle's rows straight into the bool triangle's rows (the same layout); a diagonal or
  identity from its diagonal, O(n). (C @ C) > 0 (the 2-chain relation) at n = 4000: 2.16 ->
  0.86 ms (NumPy 2.58); a 1024 x 1024 identity >= 3: 1.7 -> 0.02 ms; triangles 1.3-1.9x NumPy.
  F1.2 imports: measuring extremes while copying cost more than the later scan it saves (PLAN).
  `test_structured_scalar_comparisons_in_their_structure`.
- Symmetric / antisymmetric matrices against a scalar (session 11): the upper rows' bits from the
  stored values (an integer k the dtype holds compared in the dtype), the lower triangle by 64 x 64
  bit transposes (antisymmetric: the mirrored values' bits first, transposed down, then the
  upper rows'). They were read through the tile reader, which mirrors element by element:
  symmetric 0.42-0.58x -> ~0.8-1.1x NumPy, antisymmetric 0.29-0.4x -> ~0.4-0.7x at n = 1024
  (two passes and the transposes; noisy at 0.3 ms). `test_symmetric_family_scalar_comparisons_from_the_stored_rows`.
- Complex symmetric-family matrix-vector products (session 11; the stored Pauli-Jordan
  operator's kind): the fused four-row pass of the real case, on the interleaved real and
  imaginary parts (each stored element read once for the gather and the conjugated or plain
  scatter, the per-thread partial buffer read once a pass). It was a BLAS zdotu per row plus a
  separate scatter loop: complex128 Hermitian / symmetric / antisymmetric / skew-Hermitian at
  n = 4000 0.62-0.78x -> 1.04-1.43x NumPy's dense gemv (n = 1024: 0.1-0.3x -> 0.3-0.6x; there
  NumPy's gemv is in cache). The lazy Pauli-Jordan closure 1j * 0.5 * (C - C.T) reads C's bits
  and is 2.1x. `test_complex_symmetric_family_matvec_fused`.
- The packed matrix-vector kernel's fused four-row loop (real and complex) has an AVX2 copy
  chosen at run time (the baseline build is SSE2, so the loop ran two doubles a vector while
  OpenBLAS's gemv runs four): float64 symmetric at n = 4000 2.4 -> 1.85 ms (parity with NumPy's
  dense gemv, reading half its bytes), antisymmetric 1.12x, complex128 symmetric 4.4 -> 3.5 ms
  (1.6x). n = 1024 stays below (0.4-0.7x: NumPy's gemv runs from cache there).
- The packed matrix-vector kernel is one fused pass for every stored layout (session 11): the
  symmetric family gathers and scatters, an upper triangle gathers, a transposed one scatters
  with its diagonal; four rows at a time, the inner loop templated on gather / scatter with its
  AVX2 copy. Triangles took a BLAS dot per row and a separate scatter loop; the per-row path is
  gone (one code path). Complex triangular M.T @ v at n = 1024 0.76-0.85 -> 0.28 ms, float64
  0.26 -> 0.15; float64 triangular M @ v at n = 4000 2.18 -> 1.42 ms. CI's parallel build levels
  raised with the split units (Linux / Windows 4, macOS 2, C++ tests 3, ASan 2).
  `test_packed_matvec_one_fused_pass_for_every_layout`.
- Frobenius norms of packed storage (session 11): a triangle's, a symmetric-family matrix's and a
  diagonal's stored values (off-diagonal symmetric-family values twice: each stands for two
  elements; squares ignore mirrors' signs and conjugation), in BLAS dot pieces of at most 8,192
  (one thread each: the same result for any thread count). They read all n^2 logical elements:
  float / complex at n = 1024 0.14-0.6x -> 0.5-2.6x NumPy; a diagonal O(n).
  `test_frobenius_norm_of_packed_storage`.
- A causal-set panel at n = 4000 (session 11, NumPy on its usual routes: float32 products, bool
  ops): sum(C @ C) 104x, intervals (C @ C) * C 5.2x, links C & ~(C @ C > 0) 9.9x, C & C.T 3.8x,
  C == C.T 4.0x, causal_matrix(c) 10.6x, row sums 8.5x, C @ v 1.8x. Two below, fixed: a principal
  window C[:2000, :2000] (a causal matrix) was gathered element by element: 62 -> 0.43 ms through
  the bulk window copy (a strided one, C[::2, ::2], still gathers: 60 ms); v @ C (0.42x): the
  scatter's column blocks each scanned every row; now 32 tasks scatter whole rows into private
  buffers summed in task order (deterministic; up to 8 MB of buffers, column blocks beyond),
  dense words by 0 / 1 lanes: 1.79 -> 1.2 ms at 10% density (0.78x; the rest is the per-bit
  work against an AVX2 float gemv). `test_principal_windows_in_bulk_and_bit_scatter_by_rows`.
- Per-call cost of diagonal reads (session 11, PLAN N.6): the typed diagonal reader called the
  class's get() per element, which reaches the storage through a call each time; dense storage
  is now a strided walk (windows, transposes, offsets as index arithmetic). trace of a
  1024 x 1024 float64 matrix: native 6.1 -> 2.4 us (pc.trace 8.4 -> 5.5 us with the Python layer;
  NumPy 1.5), pc.diagonal 5.5 -> 3.0 us (NumPy's diagonal copy 2.2; its view 0.7).
- Integer scalar ops whose exact range needs a wider dtype (session 11): a plain dense operand
  goes in one pass into that dtype, arithmetic modulo 2^bits in its unsigned type (exact: the
  result fits; the scalar itself need not). It copied the operand into the wider dtype first:
  3 - x of a uint8 vector (into int16) 0.72 -> 0.19 ms at 2^20 with the derived cache off (the
  bounds scan included), -x 0.40 -> 0.2. Structured, viewed and bit operands keep the widening.
  `test_widened_scalar_ops_in_one_pass`.
- The element-wise rows kernel (structured and mixed-dtype operands): with 64 rows or more, each
  task loads its own tile of about 16K elements into small buffers (one pair of 2^18-element
  block buffers, fresh each call, paid their page faults): X / X of a 1024 x 1024 float64 triangle
  2.1 -> 0.78 ms (parity), symmetric / antisymmetric / identity 0.25-0.5x -> 0.45-0.83x (the
  mirror of the lower half remains). Dots of scaled views: the viewed values into small buffers,
  then a vectorized reduction (complex128 at 2^20: 2.1 -> 1.4 ms). The container restarted
  during a full timing run (lost; rerun).
- Atlas timing, full run (late session 11): 4,942 of 14,321 cells below 0.9x (5,554 at the start
  of the overnight run, 5,739 before; medians: div 0.55 -> 1.18, ge_scalar 0.67 -> 1.28, matvec
  0.53 -> 0.68, vecmat 0.64 -> 0.85, eq 0.68 -> 0.77). Windows CI found a wrong value: the widened
  scalar ops' loop, a lambda nested in the dtype visits, had R and its unsigned type resolved by
  MSVC from another instantiation (int8 * 70000 into int32 through 16 bits); now a function
  template (the second MSVC fault of the kind tonight: the rule is in CLAUDE.md and
  WINDOWS_RUN.md; the packed matvec's nested lambdas take `auto` too). Grid selections (slices
  with steps, or a slice with an index array) read each selected row once through the typed
  reader into the result's storage: C[::2, ::2] at n = 4000 60 -> 6.3 ms.
  `test_grid_selections_read_rows_in_bulk`.
- Symmetric-family float matrices written out dense without a view (a product's operand): the
  typed kernel from the stored rows in one pass (the generic route made a wide copy, then the
  narrowing one). S @ S float64 at n = 384: 1.3 -> 1.0 ms (NumPy 0.5-0.6: the rest is the dense
  dgemm both run); antisymmetric 0.4 -> 1.3x. `test_symmetric_family_to_dense_in_one_pass`.
- Two causal matrices + - *: the bit-triangles kernel takes its 4-value table as t0 + x c1 + y c2
  + x y c3 (exact: small integers) over bits unpacked eight at a time (it extracted a bit pair at
  a time). No measurable gain: C + D is an int32 triangle (bit arithmetic counts in int32), and
  its output's page faults dominate (n = 4000: 32 MB, 6-8 ms; NumPy's bool add writes 16 MB of
  bools, 2.1 ms). The lever is F1.4b (counting in int8), recorded in PLAN.

- Conjugated dense complex operands of a product: zgemm / cgemm take BLAS's conj ops
  (ConjNoTrans, ConjTrans; OpenBLAS's extension) and the result carries conj of the operand's
  factor, instead of writing the conjugate out first. conj(A) @ conj(B) complex128 at n = 384:
  8.0 -> 2.9 ms (NumPy 3.0). complex64 stays near 2x its plain product. A conjugated operand with
  a transposed result is refused (a logic error: not reachable). `test_conjugated_dense_operands_go_to_gemm`.
- Half precision (float16 / complex32): the scalar conversions are branch-free (masks, so loops
  of them vectorize; bit-exact with the old ones over every half and every float, checked
  exhaustively), and negation / conj flip the sign bit (exact; the antisymmetric and Hermitian
  mirrors converted through float per element). Matrix-vector products with a half-precision
  result read tiles of stored rows (raw_rows) and convert and dot each row in L1
  (`half_row_dot`, an AVX2 + F16C copy chosen at run time), then apply the view; they wrote the
  matrix out widened to float32 / complex64 first. complex32 dense matvec at n = 1024
  3.5-4.3 -> 0.47 ms (NumPy's complex64 0.08-0.17: below parity, the conversion is the floor),
  triangular 3.4 -> 0.43, Hermitian 3.0 -> 0.79, skew-Hermitian 5.9 -> 0.65; float16 every
  structure 5-40x faster than NumPy's float16.
  `test_half_precision_matvec_reads_rows`.
- trace / diagonal of packed triangles and the symmetric family read each row's first stored
  value by offset (get() per element), a plain view without the complex view product; integer
  traces sum the typed diagonal reader's values. Trace at n = 1024: triangular float64 9.6 ->
  3.1 us (NumPy 1.5), int32 8.6 -> 1.5 (NumPy 2.3). `test_trace_and_diagonal_read_packed_row_starts`.
- Comparisons: -x op -y is x mirror(op) y, so two negated operands (an antisymmetric A^T is the
  view -A) compare their stored values in the bulk kernels: A.T < B.T int8 at n = 1024 5 ms ->
  the tiles kernel. Two diagonal-class operands (finite factors) compare as one fill off the
  diagonal plus the diagonal: I == I uint8 1.9 ms -> O(n) plus the n^2 bits.
  `test_negated_operands_compare_stored_values`, `test_diagonal_pair_compares_fill_and_diagonal`.
  Found: structural zeros of an infinite view read nan through export and 0 through the row
  reader and structured results (NEXT §6, open for the maintainer).
- tools/build.sh: a failed build still touches the files edited while it ran (the next build
  kept an object compiled from the old text: a rebuilt library without the edit, session 11);
  run one build at a time (two in one build directory raced, an error with no message).
- CI (178f444) failed to build on macOS and Windows: the diagonal-pair compare used a generic
  lambda's dtype aliases inside a nested lambda (Clang and MSVC alike). Now a function template
  per wide-type pair, which must be static: each compare unit compiles its own operator into it,
  and the refactor's first version (external linkage) shared one instantiation across the six
  units, so every operator but one hit "routed to the wrong unit" (the local gates caught it).
  The half-precision matvec moved into function templates too (same rule).
- Integer scalar ops widening a transposed dense operand: A^T op k = (A op k)^T over the storage
  in order (-A.T of uint8 at n = 1024 2.6 -> 0.37 ms, NumPy's wrapping 0.05; the bounds scan is
  the rest). `test_widened_scalar_ops_of_a_transposed_operand`.
- Atlas timing, full run: 4,738 of 14,321 cells below 0.9x (4,942 before).
- Diagonal-class operands (identity, diagonal) with a dense result: a fill of the one
  off-diagonal value plus the diagonal, for scalar ops (I + 3 of int8 at n = 1024 0.93 -> 0.074
  ms, NumPy 0.065) and ~ (1.06 -> 0.075); norm(I * s) is |s| sqrt(n), O(1) (0.45 ms); the
  half-precision matvec rule leaves identities to the product's scaling rule (complex32 I @ v
  5.5 -> 0.11 ms). `test_identity_and_diagonal_fill_paths`.
- tiles_and_spans: large work in fewer than 32 row tiles (a 1024 x 1024 matrix in 64-row tiles
  is 16) is split into column spans for 32 tasks, ParallelFor's floor below which it runs inline:
  complex32 element-wise with views ran on one thread (X.conj() + Y.conj() at n = 1024 15.8 ->
  6.6 ms, scaled 17 -> 6.5; every tiles_and_spans kernel with few row tiles gains). A.T op B.T
  and the lower-triangle rule take complex32 too (its dense class is the generic one since 4.1e):
  X.T + Y.T 21.6 -> 3.7 ms. `test_complex32_elementwise_views_and_transposed_pairs`.
- Half-precision span conversions (`halves_to_floats` / `floats_to_halves`, CpuKernelsCommon):
  F16C (eight per instruction, chosen at run time) or the branch-free scalar ones; bit for bit
  the same except that the hardware quiets a signalling NaN. Two plain complex32 operands of an
  element-wise op convert in 256-element spans and compute in double as before: X + Y at n =
  1024 3.7 -> 0.47 ms (NumPy's complex64 1.4), X * Y 3.3 -> 1.45 (1.6), X / Y 6.0 -> 3.7 (10.6).
  `test_complex32_plain_elementwise_is_bit_exact`.
- Half-precision scalar ops (float16 -> float16, complex32 -> complex32, plain dense): spans
  converted with the F16C helpers, the op in double as the wide path computes it, rounded once;
  the wide path wrote an n x n float64 / complex128 intermediate. complex32 X + 3 at n = 1024
  2.4 -> 0.61 ms (NumPy's complex64 0.98), float16 H + 3 0.30 ms (NumPy's float16 8.3).
  `test_half_scalar_ops_in_spans_are_bit_exact`.
- complex32 operands with views: the strided reader converts contiguous rows a span at a time
  and the element-wise kernel rounds its results in spans (F16C helpers): X.conj() + Y.conj() at
  n = 1024 6.6 -> 1.6 ms (NumPy 2.4), X * 2 + Y * 2 6.5 -> 1.7. Same values (the bit-exact test
  covers the views).
- Windows CI (48db657): a local variable named `small` in Float16.hpp, a macro for `char` in the
  Windows SDK (rpcndr.h): renamed (and one in LinearAlgebra.cpp that compiled only because its
  unit does not include the SDK); the rule is in CLAUDE.md and WINDOWS_RUN.md.
- Unit vectors: sum / extremes (min, max) / norm through a length-2 one-hot proxy with the same
  dtype and view (`unit_reduction_proxy`, VectorOps): the same values without writing n
  elements out (sum of a 2^20 complex128 unit vector 0.002 ms, NumPy 0.92).
  `test_unit_vector_reductions_by_proxy`.
- Integer matrix-vector products (not bit x bit) exactly in float64 when the bound keeps every
  partial sum below 2^53 (`int_matvec_rule`): the blocked row reader and ?gemv, then the product
  rule's dtype (product_int_dtype). The blocked reader's blocks are at most 8K elements (heap
  buffers, no fresh pages) and at least 32 (it ran 1024-row matrices on one thread). Dense int32
  X @ v at n = 1024 1.0 -> 0.72 ms with the derived cache (NumPy 0.57; the bounds scans are the
  rest when it is off), every v @ X faster than NumPy. The device's packed matvec assumed a
  square operand: a dense 4 x 6 one (sum along an axis) overran its buffer; now guarded.
  `test_integer_matvec_exact_in_float64`.
- Packed element-wise with views: float / complex packed operands with a finite factor or
  conjugation (no window, not a transposed layout other than symmetric / diagonal, not
  antisymmetric, whose diagonal reads +0) run the packed kernel, each stored element through the
  view rule; the structure rules keep a Hermitian kind for such views (H * 2.5 + H * 2.5 and
  conj(H) + conj(H) were dense; the same conditions in StructureResolver's `packed_operand`).
  complex64 S * 2.5 + S * 2.5 at n = 1024 6.4 -> 1.3 ms (NumPy 1.2), Hermitian ~5 -> ~1 ms.
  Values bit for bit those of the dense general kernel.
  `test_packed_elementwise_with_views_matches_the_general_path`.
- Causal matrix-vector products by byte tables (the "four Russians" method), above ~5% set bits
  (estimated from every 16th row), unchecked sums (floats; integers whose bound fits int64):
  C @ v takes, per 8-column group, the 256 subset sums of x and one lookup per row byte, rows in
  blocks of 32 so a chunk's tables stay in L1, eight lane accumulators per row; v @ C gives each
  task a 64-column chunk and adds x_i into the bucket of row i's byte (branch-free), then each
  bucket into its columns. Fixed summation orders (deterministic). n = 8000, 10%: C @ v 7.1 ->
  1.8 ms, v @ C 9.0 -> 2.2 (NumPy's float32 gemv 3.8 / 3.6); n = 4000: at NumPy's level
  (0.5-0.9 ms; the call's fixed cost is 0.12 ms). `test_bit_matvec_byte_tables`.
- norm of a bit matrix (factor 1) is sqrt(sum's popcount), the same value as summing ones: norm(C)
  at n = 4000 8.2 -> 0.12 ms (NumPy's float32 3.0); it unpacked all n^2 bits. The bit counts use
  POPCNT where the CPU has it (`popcount_words`, a target copy: the baseline x86-64 build makes
  std::popcount a libgcc call per word). `test_norm_of_bits_is_the_root_of_the_count`.
- Bit x bit products: every dot product reads only the overlap of the two packed rows' set-word
  ranges (a causal triangle's rows and columns are empty on one side of the diagonal), the scalar
  popcount uses POPCNT where the CPU has it (a libgcc call per word without AVX-512), and M @ M.T
  / M.T @ M of one stored bit matrix compute the symmetric half over one set of packed rows (the
  entry writes a causal triangle out once for both operands). n = 4000 causal set: C.T @ C
  91 -> 54 ms, C @ C.T 95 -> 37 (NumPy's float32 175 / 157; the 64 MB int32 result's page faults
  are most of the rest). `test_bit_gram_products_and_word_ranges`.
- Atlas timing, full run: 4,577 of 14,321 cells below 0.9x (4,738 before).
- Comparisons of row-readable operands of one shape (structured classes, views; finite factors;
  not uint64): tiles of rows read in the wide type (int64 / float64 / complex128, the general
  kernel's element rules), compared per tile; the general kernel wrote both operands out whole
  first. complex32 triangle == triangle at n = 1024 25 -> 6 ms, complex64 / complex128 ~2.7-5.5
  ms (NumPy 1.8-2.4). `test_compare_wide_tiles_every_kind`.
- Half-precision scalar ops with a dense result from a view, or from a triangle / diagonal under
  an op that does not keep zeros (finite factors): tiles of rows read in float64 / complex128,
  the op, rounded in spans; the wide path wrote an n x n complex128 intermediate first. complex32
  triangle + 3 at n = 1024 12.5 -> 2.6 ms, views of dense 3.2-4.4 (NumPy's complex64 0.6-1.1).
  `test_half_scalar_ops_from_any_operand_in_tiles` (a scaled half view's values are the stored
  values times the factor in double, as before: not rounded to half first).
- Half-precision storage in the typed row reader: spans converted with the F16C helpers, then
  the view rule on the same values (`logical_span`, ViewReadKernels); sums of row-readable
  operands read rows in parallel tiles (rows summed in order, row sums in row order: the same
  values). complex32 at n = 1024: sum 3-5 -> 0.9-2.2 ms, triangle == triangle 6 -> 1.4 (NumPy's
  complex64 1.9), triangle + 3 2.6 -> 0.85. `test_half_rows_read_in_spans`.
- The tiled half-precision scalar path takes every row-readable operand (the wide path's result
  for a half dtype is always dense): the symmetric family too, complex32 S + 3 at n = 1024
  3.7-9.4 -> 1.5-2.4 ms.
- Unit vectors under element-wise operations (u op w, -u, u op k): one fill plus the active
  positions, read off the same op on one-hot proxies of length 2 or 3 (same dtype, bounds and
  values); the n elements were written out first. 2^20 elements: U + W complex128 0.38 ms
  (NumPy 2.3), int32 0.16 (0.53). `test_unit_vector_elementwise_by_proxy` (a folded factor's
  signed zero, -(u * 3) complex, is the general path's: (0 + 0j) * -3 is -0 + 0j).
- dot of two unit vectors with a float / complex result: the dot of length-3 one-hot proxies
  (same products, the other terms exact zeros); both were written out first (2^20 complex128: 6
  ms, NumPy 0.3). Integer results keep the general path (their dtype depends on the length).
  `test_unit_vector_dot_by_proxy`.
- A unit vector compared with a scalar: a word fill plus the active bit, read off the length-2
  proxy's comparison (`unit_vector_compare`, VectorOps; the binding tries it before writing the
  vector out). 2^20 elements: u >= 0.5 0.01 ms (NumPy 0.36). `test_unit_vector_compare_with_a_scalar`.
- Scalar ops keeping the triangle of a cast view over causal bits (k * C, C + cI; upper): the
  view's bulk rows a block at a time, then the span loop (as for stored triangles); it went
  through get / set per element. (C * 2.5) * 1j at n = 1024 37 -> 2.1 ms (NumPy 1.8).
  `test_scalar_ops_on_causal_cast_views_by_rows`.
- & | ^ of two C + C^T closures (int32 cells, exact integer factors; the structure rule's
  symmetric int32 result) and ~ of one: a cell table indexed by the bit pattern, written into
  the packed result; both closures were packed first. n = 1024: X & Y 3.9 -> 0.46 ms, ~X 2.0 ->
  1.1. `test_bitwise_on_causal_closure_pairs`.
- Atlas timing, full run: 4,316 of 14,321 cells below 0.9x (4,577 before; 5,554 at the start of the overnight run).
- eigvals of triangular (either orientation), diagonal and identity matrices: their diagonal
  entries, exactly, in ?geev's result dtype (single precision rounded as the LAPACK input would
  be); any inf / nan element still raises (an O(n^2) scan for float / complex dtypes). n = 384:
  1.3-16 ms -> 0.2-0.6 (NumPy's dense solve 0.8-9.3). The order is the diagonal's (?geev's
  differed for a lower triangle; NumPy promises none). `test_eigvals_of_triangular_and_diagonal_are_their_diagonal`.
- Two cast views over causal bits with the same values (k * C, C + cI; finite, a set bit's
  value differing from a clear bit's) compare as their bit matrices (the mirrored operator when
  a set bit's value is the smaller): the causal kernels. (2.5 C) < (2.5 D) at n = 1024 3.0 ->
  0.012 ms, == 3.2 -> 0.13 (NumPy 0.64). `test_compare_cast_views_by_their_bits`.
- A cast view over causal bits against a scalar: when the clear-bit and structural-zero cells
  compare alike (strict triangles, no diagonal shift; an integer scalar below 2^53), the result
  is the bits compared with 0 (!=, ==, >= or <) through the causal kernels: (2.5 C) >= 1 at n =
  1024 1.15 -> 0.19 ms (NumPy 0.37). Classes as for a stored float triangle.
  `test_compare_cast_view_with_a_scalar_by_its_bits`.
- Bulk sums of structured matrices keep a per-thread tile buffer between calls (a fresh 256 KB
  tile came back as fresh pages each time): the same tiles and chunks, the same values;
  triangular float64 sum at n = 1024 ~0.25 ms (NumPy 0.31). `test_bulk_sum_reuses_its_tile_buffers`.
- Product operands: a symmetric-family float operand with a real, finite factor is written out
  from its stored values (the one-pass rule) with the factor kept for the kernel to fold, as a
  dense operand's; one operand used twice (A @ A) is written out once. float32 (2.5 S) @ (2.5 S)
  at n = 384 1.1 -> ~0.5 ms (NumPy 0.23-0.33). `test_scaled_symmetric_product_operands`.
- Sanitizers (ASan + UBSan) had been failing since ab061e7: the checked int64/uint64 element-wise
  product multiplied two 64-bit values in int128 unchecked, which overflows int128 near 2^64
  (undefined). It now uses `mul_overflow` and raises OverflowError as any other overflow (the
  uint16 scalar-op promotion seen in ab061e7's run was already unsigned 64-bit).
  `test_checked_int64_elementwise_product_no_int128_overflow`.
- diagonal / trace overhead (atlas medians 0.36x / 0.48x, NEXT §6): the bool diagonal result is
  packed a word at a time (set() per bit); the diagonal reader reads dense bits, bit triangles
  and cast views of causal bits (`k C`, `C + cI`) from their words, and a DiagonalMatrix from its
  stored values (get() per element, out of line or virtual, 11-15 ns each); float16 /
  complex32 diagonal results round in bulk (F16C); the half conversions are forced inline (GCC
  called them through the PLT); bool traces take the typed reader; real / complex traces sum
  with four accumulators; complex32 / float16 diagonals of dense and packed storage are
  gathered, then converted in bulk (one complex32 element at a time was ~40 instructions). At
  n = 1024: bool diagonal 30 -> ~4.5 us (NumPy 1.6-2.8), 2.5 C diagonal 15 -> 4.9, float16
  DiagonalMatrix trace 15 -> 3.6 us (NumPy 4.7), bool trace 13 -> 4.2 (NumPy 3.1), complex32
  dense diagonal / trace 11 -> 5.7 (NumPy 2). The IO trace's per-call bookkeeping (nesting depth, operand facts, the
  kernel log) is one native call, `_trace_open` / `_trace_close`: ~2.6 -> ~1.6 us per traced
  call (F-100's always-on contract kept). `test_diagonal_and_trace_fast_readers`.
- complex32 / float16 matvec: a plain dense matrix is dotted in place (no tile copy), complex32
  rows by an interleaved F16C kernel (x duplicated per part once per call: two FMAs per 8
  floats, no per-step de-interleaving), and v @ A of a plain dense A by column blocks of the
  stored rows (accumulators in L1, no transposing copy). At n = 1024: A @ v 0.31-0.34 ->
  0.15 ms, v @ A 0.59 -> 0.31 ms (NumPy's complex64 0.06-0.14 on this noisy host; ~0.5x, the
  half-conversion floor in NEXT). `test_half_matvec_interleaved_and_column_kernels`.
- complex32 structured element-wise: X + Y, X - Y, X * Y of two complex_float16 operands of
  one packed layout (triangular with one triangle, diagonal, symmetric, antisymmetric,
  Hermitian kinds; plain or a stored view) keep their structure (StructureResolver's complex32
  rule) and run over the stored halves in F16C spans (`packed_complex16`, the counterpart of
  the packed kernel). They were dense results through the general kernel: symmetric X + Y at
  n = 1024 5.4 -> 0.6 ms (NumPy's complex64 1.0-1.4), diagonal 4.9 ms -> 3 us.
  `test_complex32_structured_elementwise_keeps_structure`.
- Symmetric-family element-wise (the symmetric-rows kernel): each operand's sign (a factor -1,
  an antisymmetric transpose) is fixed per call, so the row loop has no per-element branch and
  vectorizes; narrower integer storage is read into a wider bounds dtype (uint16 S - S is int32)
  instead of the general kernel. Packed extremes scan row groups of equal size (one pass below
  ~2M stored elements; a task per row was slower on 4 threads than one). At n = 1024: int8
  S + S 0.66 -> 0.16 ms (NumPy 0.11; ~0.14 of it the two operands' extremes with the cache
  off), uint16 S - S 2.9 -> 0.5 ms (NumPy 0.24), int8 max of a symmetric matrix 64 -> 26 us.
  `test_symmetric_rows_signs_widening_and_grouped_extremes`.
- UBSan (Sanitizers since ab061e7, a second report after the first fix): int_dot and the
  diagonal product rules multiplied uint64 values in int128 unchecked (2^128 past int128); now
  mul_overflow / add_overflow, an OverflowError past 128 bits. `test_uint64_products_past_128_bits_raise`.
- bool max / min of dense bits and bit triangles stop at the first set and clear bits (a word
  scan, as NumPy's any / all stop): 31 -> 2 us at n = 1024 (NumPy 2). Dense complex and float16
  vectors sum in parallel 4K chunks through the view rule (half storage in F16C spans; as a
  1 x n row it was one n-element complex128 buffer on one thread): complex32 sum of 2^20
  elements 1.9 -> 0.52 ms (NumPy's complex64 0.48). k - T, T + k, T - k (k != 0) of an integer
  triangle into a wider bounds dtype are one pass from the packed rows into the dense result
  (it widened the triangle first): uint8 at n = 1024 0.78 -> 0.24 ms (NumPy's wrapping uint8
  0.05; the int16 result is twice its bytes).
  `test_bool_extremes_word_scan_vector_chunk_sums_and_widened_triangles`.
- A local UBSan build (`-fsanitize=undefined -fno-sanitize-recover`, each test file in its own
  process against it) runs the whole suite clean after the int128 fixes above.
- Two float symmetric matrices with real finite factors (2.5 S == 2.5 T) compare on the
  upper stored rows as double(x) * f, the bits mirrored (the symmetric-pair kernel took factor-1
  operands only; the tile reader assembled each full row of both): float32 at n = 1024 3.9 ->
  0.57 ms (NumPy 0.35). `test_compare_scaled_symmetric_pairs_on_the_upper_triangle`.
- Half-precision scalar ops: a dense operand's view (finite factor, conjugation, transpose) is
  read from its storage in F16C spans (the view rule on each value; a transpose computed in the
  storage's order, returned viewed transposed), and a diagonal / identity operand is a fill plus
  its diagonal. A vector's view went through one row tile on one thread, an identity's through
  n^2 row reads: complex32 v * 2.5 + 3 of 2^20 elements 3.5 -> 1.4 ms (NumPy's complex64 0.7),
  I.T + 3 at n = 1024 3 -> 0.22 ms (NumPy 0.83). `test_half_scalar_ops_on_views_and_diagonal_classes`.
- Scalar ops over storage, int8 / uint8 especially: apply_span's loop bound was a captured
  reference, which an int8 / uint8 / bool store may alias, so it was reloaded every iteration
  and the loop did not vectorize (1.4 ns an element); now a local. The flat symmetric path uses
  apply_span (the op chosen outside the loop), skips zeroing a result it writes whole, and
  runs on one thread below 1 MB; a narrower integer storage widens there too; the widened
  dense / triangle kernels choose the op outside the loop; a transposed dense or triangular
  source is computed in its storage's orientation and viewed transposed (not for conversions:
  convert materializes, and svd of a transposed view recursed on the transposed result before
  the guard). At n = 1024: int8 S + 3 0.71 -> 0.05 ms (NumPy 0.05), float32 S + 3 0.26 -> 0.13
  (NumPy 0.33), int8 3 - A.T 0.30 -> 0.15, T.T + 3 0.38 -> 0.13 (NumPy 0.05-0.07).
  `test_scalar_ops_flat_vectorized_and_transposed_in_storage_order`.
- Atlas timing, full run (end of session 12): 3,768 of 14,321 cells below 0.9x (4,316 before;
  5,554 at the start of the overnight run). 73.7% of cells at or above 0.9x, 66.9% faster than
  NumPy, median 1.57x. Medians moved: eigvals 0.86 -> 2.98, trace 0.48 -> 0.87, matvec 0.84 ->
  0.96, rsub_scalar 1.09 -> 1.46, radd_scalar 1.15 -> 1.63. Slowest left: diagonal (0.41, call
  overhead against NumPy's view), the dense linear-algebra solvers at ~0.93 (the same LAPACK).
- Handoff for a Windows session (NEXT §0): the SIMD copies are GCC / Clang only, so MSVC builds
  run the baseline loops of tonight's F16C / AVX2 / POPCNT kernels; real-hardware timing, PLAN
  6.4 and 5.4.
- PLAN F1.4b (maintainer's direction, session 12): bool + bool and bool - bool count in int8
  (values in [-1, 2]; int32 before) and a Python int with a bool matrix takes part as int8, the
  value bounds widening as far as the value needs (2 * C int8, 300 * C int16, 70000 * C int32).
  The closures C +- C^T and the cast views k * C have int8 / int16 / int32 cells
  (`BitClosure<T>`, `BitScaledMatrix<T>`, dispatched by `with_int_cells`; every int32-only cast
  generalised: sums and extremes from the popcount, the pair kernels, compares, bitwise tables,
  scalar views), stay views when they widen (`widen` re-types a view's cells; `bounded_scalar`
  tries the cast view in the wider dtype first), and K - K^T declines to a closure when a cell
  or its mirror would leave the dtype (the eager path widens; int8 -128 * C). Nested lambdas over
  the cell type take `auto` parameters or became function templates (CLAUDE.md's MSVC rule: three
  integer instantiations now). The maintainer chose option A for division: an integer or bool
  matrix divided by (or dividing) a Python int is float64, as NumPy (the 8 / 16-bit float32 rule
  stays for two arrays or a NumPy scalar), so (C - C.T) / 2 and C / 3 stay float64 views. C + D
  of two causal matrices and B + B write a quarter of the bytes (int8). Docs: DType System 2.5 /
  5.1 / 9, Value Bounds, Lazy Evaluation, Vector Guide, Warnings, Architecture.
  `test_bool_counts_in_int8_and_views_widen_lazily`.
- The IO trace is off by default (maintainer, session 12): `pc.set_io_trace(True)` or
  PYCAUSET_IO_TRACE=1 turns it on (the observer is set on the ops' dependency bundle; off, a
  traced function calls straight through). A 4 x 4 `pc.matmul` 5.5 -> 2.9 us, `pc.trace` 3.3 ->
  1.4 us; operators were never traced. Docs: the new function page, Storage and Memory, Out of
  Core. `test_trace_is_off_by_default_and_switchable`.
- Memory pool (maintainer, session 12): freed RAM storage blocks of 128 KiB up to half the limit
  are kept by size (64 KiB classes) and reused by the next result of the size
  (`core/BufferPool`, from MemoryMapper's heap path; cleared only where zeroed storage is
  asked for); `pc.set_memory_pool(bytes)` (default 256 MiB, 0 off, None default) and
  `pc.get_memory_pool()`. Below 32 MiB glibc already reuses blocks (no measurable change);
  above, every result was a fresh mapping: float64 A + B at n = 2048 3.9-5.0 -> 1.4-1.9 ms
  (NumPy 7.6-8.6), n = 4000 16 -> 7.6-10 ms (NumPy 45-51). A block over half the limit is not
  kept (a freed 200 MB matrix returns to the system: test_stress's release check).
  `test_memory_pool_reuses_freed_storage_and_clears_when_asked`.
- PyPI release guards ported from `archive/repo-assessment-2026-11` (maintainer, session 12):
  publish.yml uploads only for a published, non-pre-release GitHub Release tagged vX.Y.Z (manual
  runs and pre-releases build only), a preflight checks the tag and PyPI's quota before the
  wheel builds, verify-dist refuses any other version or an upload over 450 MB
  (`tools/check_pypi_release.py`); release.ps1 creates the Release; Release Process.md
  rewritten with main's checklist. The sdist excludes the docs, the review workspace and the
  demos (0.79 MB; built and listed).
- Structural zeros are 0 under infinite and nan views everywhere (maintainer decision 1,
  session 12; a documented deviation from NumPy, whose 0 * inf is nan): a diagonal matrix's
  off-diagonal, a triangle's empty part and an identity's zeros read 0 (signed as the view
  rule's finite case: -inf gives -0.0) through export, `M[i, j]`, comparisons, the row reader,
  diagonals and sums. One definition, `structural_zero<T>(s, conj)` in ViewValue.hpp (a
  non-finite factor part counts as +-1); the classes' `element_as_complex`, the bit triangle's
  `element_as_double`, the row reader (`patch_structural` after `fill_rows`), the diagonal
  readers (`patch_structural_diagonal`), the scalar kernels' export (`run_for_result`: such a
  view is not a plain copy) and `sum` (the generic reader for a non-finite factor) use it.
  Before, export / `M[i, j]` / compare gave nan and the row reader / `+ 0` / structured results
  0 (NEXT §6's open item). Docs: User Guide, TriangularMatrix, DiagonalMatrix.
  `test_structural_zeros_are_zero_under_infinite_and_nan_views`.
- Sums and Frobenius norms of closures C +- C^T of every cell type and factor by value counts
  (maintainer decision 5, session 12): each logical value times how often it appears (C's
  popcount), O(n^2 / 64) instead of n^2 reads (`closure_count_sum`, `closure_frobenius_norm`,
  called by `pc.norm` first); differs from NumPy's summation order only in rounding (1e-12
  relative in the test). n = 2048, cache off: sum of 0.5 (C - C^T) 0.056 ms (NumPy 1.66, 30x),
  its norm 0.064 ms (NumPy 0.42, 7x); 0.5j (C - C^T) sum 0.052 ms (NumPy 7.9, 152x), norm 0.050
  ms (NumPy 2.0, 40x). `test_float_and_complex_closure_sums_and_norms_by_value_counts`.
- PLAN L4, derived-value algebra (maintainer decision 3, session 12): a view's whole-matrix
  quantity from another view of the same storage when that one is cached, m = r * op(m0)
  (`math/DerivedAlgebra.hpp`, a second lookup after the exact key; records keyed on the
  storage, quantity, dtype class and structure): sum, trace, det, slogdet, norms, matrix_rank
  (default tolerance), eigvals, eigvalsh, svdvals, and inv as an O(1) view of the cached
  inverse. One or two roundings from computing (stored under the view's key afterwards, so it
  stays the same bits); transposition alone exact. float64 / complex128 share; integer views
  share by transposition, and join float64 for LAPACK-computed quantities where their values
  are exactly k times a pattern (closures) or k = 1. det beyond double range keeps the exponent
  apart. n = 1000: after eigvals(C - C^T) (506 ms), eigvals(0.5j (C - C^T)) 0.35 ms (NumPy 1,018
  ms: 2,900x) and eigvals(0.5 (C - C^T)) 0.33 ms (NumPy 439 ms: 1,300x), within 1.3e-13; after
  inv(A) / svdvals(A), inv(2.5 A) 0.07 ms (NumPy 57 ms: 810x), svdvals(2.5 A) 0.10 ms (NumPy
  168 ms: 1,770x). Docs: Storage and Memory, Matrix Guide, DERIVED_CACHE.md.
  `test_L4_*` (4 tests).
- Bool vector times bit matrix by popcount (atlas: bool matvec / vecmat 0.02x, the worst
  cells): M x counts popcount(row & x) per row (triangle rows read one of 64 pre-shifted
  copies of x, n words in all; a POPCNT copy where the CPU has it, the baseline build's
  std::popcount being a libgcc call per word); x M adds the selected rows' words into bit-sliced
  column counters through a Harley-Seal carry-save tree (eight rows per tree; output-word blocks
  in parallel without a merge). It read x as int64 into the byte tables before. n = 1024: B @ v
  0.183 -> 0.019 ms, C @ v (causal) 0.016, v @ B 0.263 -> 0.026, v @ C 0.045 ms; n = 8000:
  B @ v 3.4 -> 0.34 ms, C @ v 0.20, v @ B 4.7 -> 1.33 ms (NumPy's float32 gemv 4.8-5.1 ms;
  NumPy's bool product is an any(), short-circuiting: 0.006 ms at 1024, a different
  operation). Bool symmetric (packed to bits first) 0.41 -> 0.28 ms, the packing left.
  `test_bool_vector_times_bit_matrix_counts_by_popcount`.
- TIMING.md from a full run (session 12, late): 3,505 of 14,321 cells below 0.9x NumPy (3,768
  at the session's previous full run, 5,649 at session 11's); 75.5% at or above 0.9x, median
  1.63x. Worst now: bool symmetric matvec / vecmat (0.03x, the packing), complex_float16 dot
  (0.05x), bool min / max of diagonals and closures (0.06x, ~40 us), norms of float-scaled
  causal triangles (0.06x), uint8 / int8 neg, outer and scalar ops on structured classes
  (~0.1x: the widened dtype's packed write).
- Worst atlas cells after the full run (session 12, late), each measured at n = 1024 against
  NumPy:
  * Norms of cast views k * C, C + cI from C's popcount (`closure_frobenius_norm` covers
    BitScaledMatrix): 2.5 * C 1.0 ms -> 0.015 ms (NumPy 0.16). Popcounts of small bit
    matrices on one thread (`sum_rows` takes a row cost; the pool's wake-up cost more than the
    work): sum(C) 54 -> 16 us (NumPy 416).
  * Bool symmetric matvec: the stored upper triangle packed to bits, S x = U x + U^T x - diag x
    through the popcount kernels (no mirror into dense bits): 0.20 -> 0.14 ms (NumPy's float32
    gemv 0.35; its bool product short-circuits, 0.006).
  * complex32 dot: blocks of halves widened by F16C, summed in double with four chains, rounded
    once (the general 1 x n @ n x 1 product before): 2^20 elements 8.7 -> 0.81 ms (NumPy's
    complex64 dot 0.33). Results unchanged bit for bit.
  * Bool diagonal / identity max / min from the n diagonal bits: 57 -> 3.7 us.
  * The row reader's lower triangle (symmetric family, transposed triangles) for 1- and 2-byte
    elements: 16 x 16 / 8 x 8 SSE2 register transposes in `gather_columns` (MSVC x64 too;
    4- and 8-byte elements measured no gain). int8 antisymmetric A + 3 (dense result) 0.227 ->
    0.127 ms (NumPy 0.056), int16 0.255 -> 0.189 (NumPy 0.162); uint8 T.T + 1 0.086 (NumPy 1.1).
    (A per-element-test split of the old loop measured slower and was reverted.)
  * outer: integer products in the bounds-chosen dtype by a plain multiply (it called the
    wrapping functor), and the result created uninitialized (every element is written; the
    zeroing of a reused pool block was half the time): uint8 0.26 -> 0.091 ms (NumPy 0.067,
    whose result is uint8 and wraps), int16 0.26 -> 0.090 (NumPy 0.17), int32 0.53 -> 0.15
    (NumPy 0.55), float64 0.82 -> 0.25 (NumPy 1.31).
  Tests: `test_norm_of_cast_views_over_causal_bits_by_counts`, the symmetric case in
  `test_bool_vector_times_bit_matrix_counts_by_popcount`, `test_complex32_dot_in_blocks`,
  `test_bool_diagonal_extremes_from_the_diagonal`, `test_structured_lower_reads_of_small_elements`.
- More worst cells (session 12, late), n = 1024:
  * Narrow integer triangles / diagonals into the bounds dtype (uint8 T - T2 is int16): a
    "packed narrow" elementwise kernel, each stored row widened on read (the general kernel
    before): 0.95 -> 0.15 ms, the same as int16 operands (NumPy's wrapping uint8 0.05).
  * Structure-preserving integer scalar ops into a wider dtype keep the packed class in one pass
    (`widened_scalar_packed`: -T and k * T of triangles, S +- k / k * S of symmetric, -A / k * A
    of antisymmetric, -D / k * D of diagonals): 3 - S of uint8 0.25 -> 0.16 ms, -T 0.17 -> 0.16.
    (A widened copy then the op before.)
  * ParallelFor: the calling thread takes chunks too and waits only for chunks in flight, not for
    every worker's future (a worker wakes ~25-35 us after the hand-off; a late one finds every
    chunk claimed and leaves without calling the loop body, F-005 kept; exceptions recorded and
    rethrown once nothing is in flight). A * 2.5 + 1 0.337 -> 0.262 ms, dot of 2^18 0.062 ->
    0.052, A + B 0.40 -> 0.37, A == B 0.25 -> 0.235; matmul at n = 1024 at parity (10.2 ms,
    NumPy 10.9), C @ C at n = 2000 10.9 ms (no spinning: PLAN 6.2's session-9 regression came
    from spinning workers competing with OpenBLAS).
  Tests: `test_narrow_integer_triangles_and_diagonals_widen_on_read`,
  `test_widening_scalar_ops_keep_packed_classes` (ParallelFor: the whole suite, the atlas).
- Causal-matrix cells (PLAN 6.7) from the new timing, n = 1024:
  * Integer closure times integer / bool vector (and v @ closure): k (C v +- C^T v) over C's bits
    through the bit kernels (popcounts for a bool v), exact in int64, then the product rule's
    dtype. It wrote the closure out as float64 for a dgemm: (C + C.T) @ v of bools 4.5 ->
    0.11 ms (NumPy's int8 product 1.09; its bool product short-circuits, 0.009).
  * Closure against a scalar: each result word is a word of C's or C^T's bits, its complement,
    all or none (five comparisons decide), C and C^T as dense bits first. (C + C.T) * 2.5 >= 1
    2.67 -> 0.33 ms (NumPy's bool 0.60, float64 1.01).
  * Two cast views over causal bits (k * C op m * D, or with a bit triangle) stay views through
    the normaliser and a bit-pair kernel picks each stored cell from a four-value table (an
    index, not branches: random bits mispredicted half the time, 1.9 ms); both were packed to
    float64 triangles first: (C * 2.5) + (D * 2.5) 3.8 -> 0.50 ms (NumPy 1.24).
  * The closure-pair kernel (X + Y of two closures) unpacks its bits a block at a time and
    indexes its table (a shift per element kept it scalar): 0.53 -> 0.26 ms (NumPy's bool
    or 0.15, a 1-byte dense result).
  * Sums of float cast views k * C by the value counts (as the closures, decision 5):
    sum(2.5 * C) 1.07 -> 0.020 ms (NumPy 1.02).
  Tests: `test_integer_closure_times_integer_vector_over_the_bits`,
  `test_closure_against_a_scalar_by_bit_words`, `test_cast_views_over_causal_bits_pair_by_table`, the sum case of
  `test_norm_of_cast_views_over_causal_bits_by_counts`.
- Two transposed bit triangles compare on the stored triangles, (C op D)^T returned as its
  transposed view: C.T == D.T 0.35 -> 0.14 ms at n = 1024 (NumPy 0.27; both were written out
  as transposed dense bits). The bit-triangle kernel (C + D, C - D into int8) builds integer
  cells by masks in the result's unsigned type instead of int64 products: C + D 0.13 ms at
  n = 1024 (NumPy's bool or 0.13), 1.5 ms at n = 4096 (NumPy 2.5).
  `test_transposed_bit_triangles_compare_in_stored_orientation`.
- TIMING.md from a full run again (session 12, late; run in operation groups, each merged into
  timing.json, after two container restarts killed whole runs): 3,190 of 14,321 cells below
  0.9x NumPy (3,505 at the previous run tonight), 77.7% at or above, median 1.77x (1.63x). The
  causal panel (causal and C + C^T cells, 198): 80 below 0.9x, median 0.99x.
- Closure materialization (BitClosure / BitScaledMatrix `packed`) picks each value by a table
  index, not a branch on a random bit (`spread_bits`): with laziness off (the atlas timing),
  (C + C.T) * 2.5 1.57 -> 0.95 ms (NumPy 0.82), (C + C.T) + 3 1.07 -> 0.49 (NumPy 0.79),
  ((C + C.T) * 2.5) + 1 1.89 -> 1.15 (NumPy 1.23).
- Symmetric / symmetric division is a SymmetricMatrix (StructureResolver; the division entry
  now asks it): the quotient is the same below the diagonal, 0 / 0 = nan included. Real
  dtypes; antisymmetric / antisymmetric stays dense ((-a) / 0 = -(a / 0) where the zero has no
  sign: found by the test). The symmetric-rows kernel widens integer storage into a float that
  holds it. X / Y of two closures C + C^T 5.6 -> 0.44 ms (NumPy 1.2). Docs: SymmetricMatrix.
  `test_symmetric_division_stays_symmetric`.
- Per-call cost of small element-wise ops: three dense operands skip the structured and
  bit-view kernels outright, and the entry / normaliser test the structure before a
  dynamic_cast (a failing cast compares type names with strcmp across the shared libraries:
  21% of a 2 x 2 A + B's instructions, now 6%). 2 x 2 A + B 1.20 -> 1.02 us, A * B 1.15 ->
  0.94, vector + vector 1.38 -> 1.21 (NumPy 0.3; the rest is mostly pybind's argument and
  result type lookups). The closure cell-table writes go a word at a time (`spread_bits`).
- `A.copy()` of a plain packed class (triangle, symmetric family, diagonal) copies its packed
  storage (`pack_as` to its own class): it was written out dense and packed again. int16
  triangle at n = 1024 0.49 -> 0.09 ms. (Found timing a lazy C @ D with .copy(): the pending
  product itself materializes through the eager bit kernel, 2.5 ms.)
  `test_copy_of_a_packed_class_copies_its_storage`.
- Compile memory back under the 2.5 GB rule (CI's Linux job lost its runner at 4 parallel
  compiles: the integer element-wise units had grown to 3.6 GB and the compare units to 3.7 GB
  with the session's kernels). Split: 32 / 64-bit integer element-wise results in
  `CpuElementwise*IntWide.cpp` (`kIntegerWidth`), and each comparison operator in three units
  (two matrices; a float / complex 1 x 1 operand; an integer / bool one: `kCompareUnit`, the
  pair unit forwarding scalar cases, the other kinds' kernels compiled out by `if constexpr` on a
  template parameter). Per unit now 1.9 / 2.1 GB and 1.3 / 2.1 / 2.1 GB. Build System.md.
- TIMING.md from a full run (session 12, late, after the causal-cell and division work): 3,113
  of 14,321 cells below 0.9x NumPy (3,190 before), 78.3% at or above, median 1.81x; the causal
  panel: 63 of 198 below, median 1.16x (80 / 0.99x before).
- The scalar-op kernel units split too (3.4-3.7 GB each): one integer result type per unit, the
  float / complex result types into dense-source and structured-source units
  (`run_for_result<R, Part>`; `run_exact` routes by the source's structure): 2.1 GB, 1.2 /
  2.6 GB. CpuSolver.cpp (3.3 GB) gave its matrix-vector products to CpuSolverMatvec.cpp: 2.4 /
  0.9 GB. Every unit is now at most 2.64 GB.
- A closure written out dense (float64 / float32: matmul's operands, casts) comes from the bits:
  the upper rows from C's, the lower from C^T's (one bit transpose), each through a two-value
  table (`closure_dense`). 0.5 (C - C^T) to float64 at n = 1024 2.8 -> 0.68 ms; a closure @
  closure product 15.4 -> 12.7 ms (NumPy 9.9, dgemm-bound). `test_closure_written_out_dense_from_the_bits`.
- Decision 1 held for computed scalar products too: a triangle / diagonal / identity times a
  complex or non-finite scalar whose result is dense (T * (inf + 1j), int32 T * inf, D * nan)
  had nan in its empty part (the kernels apply the op to the empty part's zero). Patched after
  the kernels, in the logical orientation (`zero_structural`, ScalarOps.cpp; only for Mul by an
  infinite or nan scalar). Stored zeros stay nan, as NumPy's.
  `test_structural_zeros_times_a_nonfinite_scalar_are_zero`.
- A real matrix times a complex scalar (A * 1.5j): each element is a real x times s, computed as
  (x sr - 0 si, x si + 0 sr) (NumPy's values exactly, inf and nan included: the zero imaginary
  part's products are kept), not a full complex product per element. And float32 -> complex64
  is one of the contiguous kernel's pairs (`fast_pair`): float32 A * 1.5j at n = 1024
  2.45 -> 0.32 ms (NumPy 0.78; 0.27x -> 2.4x), A.T * 1.5j 3.90 -> 0.24 ms (0.19x -> 3.2x).
  float64 / int32 dense 3.4-3.9x, triangles 1.4-1.8x NumPy.
- Two closures into a dense result (a symmetric and an antisymmetric one: X + Y, X / Y have no
  structure) from the bits: the closure-pair kernel's four-value table above the diagonal, the
  mirrored cells' table below it from C^T's bits, op(diagonals) between. They went through the
  row reader: int8 X + Y at n = 1024 4.7 -> 0.37 ms (NumPy 0.10; 0.02x -> 0.27x, the rest is the
  fresh result's page faults and the picks), float32 X / Y 5.0 -> 0.9 ms (NumPy 1.2; 0.27x ->
  1.3x). The table picks are masks on the cells' bit patterns (`pick4`; 1-byte cells eight at a
  time from a byte of each row, `pick4_bits`), also for the symmetric-result closure pair and
  the bit-triangle pair (int8 X + X 0.17 -> 0.14 ms). A transposed causal matrix written out
  as dense bits gathers its 64 x 64 blocks straight from the packed rows, only those below the
  diagonal (it wrote the triangle out dense first: X + Y's two transposes took 0.35 ms of its
  0.62; with the direct gather X + Y is 0.37 ms). `test_closure_pair_into_a_dense_result`.
- Build fix (68a58f9 broke the macOS and Windows wheels): the complex-scalar loop named
  `R::value_type` inside apply_span's generic lambda, which clang and MSVC check for every R
  (int8 included) although the `if constexpr` discards it; GCC accepts it. Moved into a function
  template (`complex_times_real_span`), CLAUDE.md's rule. Checked locally with clang 18
  (`-fsyntax-only` with each unit's compile_commands.json line, every unit including
  ScalarKernels.hpp); clang 18 itself crashes (exit 139) on the element-wise units, before and
  after this session's changes, so those are left to CI's Apple clang.
- Watch: CI's ASan job failed `test_repeated_large_allocations_do_not_accumulate` once on
  68a58f9 (160 MB kept of five 200 MB cycles, limit 100; it passed on 3f880a2 and 12a14e5).
  ASan's quarantine (256 MB by default) holds freed chunks; nothing in the commit touches
  allocation.
- TIMING.md from a full run (session 12, end, on b1d102a): 3,169 of 14,321 cells below 0.9x
  NumPy (3,113 the run before), 77.9% at or above, median 1.79x (1.81x); the causal panel
  (causal and C + C^T cells, 198): 57 below, median 1.18x (63 / 1.16x before); mul_scalar_complex
  35 below, median 3.95x (46 / 2.68x). The small bitwise and scalar cells (0.05-0.1 ms) moved
  both ways by up to 2x between runs on this 4-core VM; the per-cell differences show no pattern
  in the session's changes (none of and / or / xor of integer matrices reads a bit transpose).
- Bitwise & | ^ of two transposed dense integer matrices: (A op B)^T on the stored orientation
  (the rule + - * / have, `transposed_pair`): int8 A.T & B.T at n = 1024 0.44 -> 0.13 ms (NumPy
  0.11; 0.28x -> 0.9x), A.T ^ B.T 1.3x. `test_bitwise_of_two_transposed_dense_matrices`.
- Found, not fixed (NEXT section 6 lead 9): dense element-wise ops whose operands are not of the
  result dtype are 5-10x NumPy's time: int8 + int16 at n = 1024 2.7 ms (NumPy 0.28), int8 + int8
  widened by the value bounds to int16 1.2-1.4 ms, uint8 - uint8 1.7 ms, int8 * int8 2.0 ms. The
  pieces cost 0.4 ms (int8 -> int16 cast 0.10 ms each, int16 + int16 0.19). The kernels read
  mixed operands through the converting row readers (bounded_elementwise passes them unwidened
  on purpose, session 11). The atlas times one dtype per cell with small values, so TIMING.md
  does not show it.
- CI's ASan job: `test_repeated_large_allocations_do_not_accumulate` failed on 68a58f9 and
  b1d102a (+152 MiB). ASan's quarantine, not a leak: with the ASan runtime preloaded over the
  normal build the test fails alone with the default quarantine (256 MB: a freed 200 MB matrix
  stays resident, +222 MB) and passes with `quarantine_size_mb=0` or `128` (a chunk larger than
  the quarantine is released at once). asan.yml sets 128 MB; smaller freed chunks are still
  quarantined for use-after-free detection.

## Session 13 (2026-12-03, maintainer's Windows machine): health check, R1 replanned
- **Health check of the process.** The local checkout sat on `windows-testing`, 155 commits
  behind `main` (moved to `main`). NEXT.md had grown to 418 lines with stale sections (its
  reading order still said "LOG session 9"); README's status line said session 10; the
  takeover note listed integer division A / B as pending although LOG (session 12) records
  the maintainer's choice of A; the Roadmap's R1 goal was ">= 0.9x NumPy on every atlas cell",
  which session 11's "causal-set hot paths first" decision never replaced, so the timing
  table's 14,321 cells kept steering work toward rare cells (complex32 structured views,
  closure pairs, unit vectors). review/ is ~21,000 lines; code comments hold ~270 session
  numbers and ~150 review ids.
- **Maintainer decisions** (R1.md §8): two dtype tiers (fast: bool, int8-64, float32/64,
  complex64/128; storage: uint*, float16, complex32, computed through a fast-tier type); R1
  workloads = order / counting + the Pauli-Jordan matrix and its eigendecomposition (not the
  retarded propagator, actions, walks); bigger than RAM is the headline; done = R1.md §5
  checklist including the fast tier at NumPy speed; no PyPI until R1 is finished; feature
  freeze.
- **New records layout:** `review/R1.md` governs (definition of done, queue); NEXT.md rewritten
  to ~120 lines (the old one: `git show 4f3b2140:review/NEXT.md`); README rules for keeping
  the records healthy; PLAN.md banner; Roadmap R1 section; CLAUDE.md points to R1.md;
  TAKEOVER_WINDOWS.md removed (superseded by NEXT.md).
- **Windows measurements (fresh MSVC Release build of 4f3b2140):** clean build 4.1 min wall
  on 20 threads = 4,604 CPU-seconds; core DLL 105 MB, extension 12 MB. Heaviest units
  85-115 s each: ScalarKernels* (per result dtype), Compare*Scalar*, CpuElementwise*,
  ViewRead*. Suites: engine + blockmatrix 7,204 passed, 7 skipped, 0 failed (2.7 min).
- Stale binaries in `python/pycauset/` (CUDA DLLs, MinGW runtime, an old libopenblas.dll and
  libpycauset_core.dll) moved to `build/stale_package_binaries/` (ignored), so Windows cannot
  load them instead of the new build.
- **R1 item 1 (SIMD on MSVC), measured and closed.** A second build with `/arch:AVX2` on every
  unit (the ceiling of per-path dispatch), same machine, two alternating rounds: sprinkle 4D
  n = 40,000 151 -> 121 ms, 2D 107 -> 95; `C @ C` 2D n = 8000 234 -> 194; `C^3` n = 8000
  575-592 -> 524-553; `C.T @ C`, norm(C), bool bit matvec, int32 max, int16 + int16, packed
  symmetric matvec, float64 A + A within noise (MSVC's `std::popcount` checks
  `__isa_available` and uses POPCNT). Not ported; sprinkling's row kernel is a post-R1 lead.
- **R1 item 2: `benchmarks/causal.py`** (replaces scenario_benchmarks.py): order / counting at
  n = 2000 / 8000 / 20,000 and Pauli-Jordan at 1000 / 3000 against the best NumPy / SciPy
  route. 42 rows, all above NumPy, geometric mean 18.8x; full Pauli-Jordan eigensolves 1.06-1.3x
  in complex128 (the same `?heevd`). Table in BENCHMARKS.md.
- Fixed on the way: `pc.materialize` returned a deferred product still pending (the first
  benchmark run "timed" `C @ C` at n = 8000 in 0.16 ms); `astype` of a bit view went dense
  (`(C - C.T).astype(complex64)`: the complex64 Pauli-Jordan matrix); `relation_fraction`'s
  docstring said 1/4 in 1+1 (measured 0.498; 4D 0.100). Tests in test_regressions.py.
- `review/features/TIERS.md`: the two-tier design (normaliser step, exactness, migration order).
- **R1 item 3 (two tiers), steps 1-2: scalar ops and element-wise.** Storage-tier (unsigned)
  operands widen to their compute dtype and results narrow back (ScalarOps.cpp
  `storage_tier_scalar` / `negate_compute`, LinearAlgebra.cpp top of `elementwise_entry`);
  `convert` routes every storage-tier pair through the compute dtypes (typed pairs kept only
  per storage type and its compute type: `PYCAUSET_TRY_WIDENING` and the uint units' compute
  entries in ScalarKernels.hpp); `packed_cast` (Conversions.cpp) widens / narrows packed
  float16 / complex32 classes; the complex32 element-wise kernels (155 lines) are gone. uint64
  from 2^63 uses the existing exact 64-bit loops (raise only past 64 bits). First test runs
  found class losses (uint structured results dense: `convert` to uint went through the
  generic dense path), measured bounds not carried through the narrowing, and uint64 edges;
  all fixed. Core DLL 105 -> 86.5 (scalar) -> 81.9 MB (element-wise). Gates: atlas 48, engine
  7,211, lazy off 7,156, ruff, stub. causal.py rows unchanged.
- **Two tiers, step 3: comparisons and bitwise.** `compare` widens storage-tier operands at its
  entry (uint64 from 2^63 stays and takes the general uint64 kernel; the matrix-vs-scalar path
  keeps uint64 for it: the first gate run raised "unexpected element type" there); bitwise
  `& | ^ ~` widen unsigned operands and narrow back (modular, exact for every value). Typed
  comparison and bitwise paths drop the storage-tier types. Core DLL 81.9 -> 72.9 MB.
- **Clean MSVC build after the four tier steps:** 4,005 CPU-seconds (baseline 4,643 in this
  session's ninja log; per-unit times in a 20-job build are noisy), 3.7 min wall (4.1), core DLL
  72.9 MB (105). By family: Compare* 1,405 s, ScalarKernels* 745, CpuElementwise* 472, ViewRead*
  308. Tiers paused; the comparison units' per-operator compilation is the next build lever.
- **R1 item 4, out of core, first runs** (`benchmarks/out_of_core.py`, C: NVMe, maintainer's
  choice): n = 100,000: sprinkle 0.96 s, dimension 4.008, chains / layers / row sums ~0.1 s, links
  4.9 s, `C @ C` into an 18.6 GB file 74 s (1.3 GB private), top-10 Pauli-Jordan 5.1 s.
  n = 200,000 (the causal matrix file-backed, 2.3 GB): links 27 s, `C @ C` 76.8 GB file 1,023 s
  (0.85 GB private; overlapped a disk scan and froze the machine for minutes), top-10 19 s.
- **The freeze, diagnosed and fixed.** Windows counters (typeperf) with a watchdog: `C @ C` at
  n = 140,000 into 39 GB took the available memory from 26.7 to 1.2 GB in 163 s at the write
  rate (~170 MB/s), with the private memory and the modified list flat: the written pages stay
  in the process's working set until eviction, which waits on the disk. `core/WriteBehind.hpp`:
  registered shared file mappings (MemoryMapper) are flushed (FlushViewOfFile / msync) and
  released (VirtualUnlock / POSIX_MADV_DONTNEED) every 0.5 s while the mapped files could fill
  the memory above the reserve; kernels pause in ParallelFor below the reserve (episodes of at
  most 1 s). A first version passed only below twice the reserve: its first pass had ~20 GB to
  write and the memory still ran out. Final: the same run kept >= 14.5 GB available and took
  258 s (unthrottled estimate ~205 s from n = 100,000). One forced pass on a 3.2 GB dirty view:
  6.7 s, working set 6.0 -> 0.04 GB; a clean pass 0.07 s. The reserve is the governor's safety
  margin, now public: `pc.set_memory_reserve` / `get_memory_reserve`.
- **Ctrl-C and progress** (`core/LongRun.hpp`): ParallelFor's calling thread ticks after each of
  its chunks (rate-limited to 100 ms): the bindings' poll checks Python's signals (GIL only for
  that) and an interrupt throws `pycauset::interrupted` through ParallelFor's error path; loops
  over 5 s report fraction and time left on stderr (`pc.set_progress`). Chunks ~16 per thread
  (was 4; one was ~13 s in C @ C at n = 200,000). parity.py unchanged (11 / 12, save 0.85x as
  before). Demo: 2D `C @ C` at n = 60,000 (~2 min; 2D orders are dense, n = 20,000 3.4 s):
  "7% after 9 s, about 2 min 12 s left" ... "46% after 55 s, about 1 min 04 s left".
  `tests/engine/test_long_runs.py`.
- **Code comments without history** (R1 item 7): every session number, review id (F-NNN,
  review 3.x C-y) and PLAN section removed from src/, include/ and python/ (~420), each
  comment's explanation kept; scripted passes plus ~60 hand rewordings (the scripts mangled a
  dozen wrapped comments, fixed). Pointers to design specs (LAZY.md, TIERS.md, NORMALISER.md)
  stay until those specs move out of review/.
- **Write-behind, two fixes from the n = 10^6 sprinkle:** whole-view passes released pages
  written during the pass dirty, onto the modified list (19 GB; available 0.46 GB for about a
  minute): passes now flush and release 256 MB slices one at a time. And a pause was renewed by
  any uptick of the free-memory figure, which hung macOS CI (a test's reserve of 2^62): pauses
  end after 1 s without a 64 MB improvement and after 5 s in any case, and never happen for a
  reserve above half the RAM.
- **README:** the NumPy pitch lists the deliberate differences (each verified), "Fast" states
  the measured causal-set numbers, the atlas count corrected (~70,000 combinations computed and
  compared; the Roadmap said 96,000, the README 88,000).
- **Timing gate:** `tests/atlas/timing.py` reports the R1 gate first (fast-tier medians per
  operation, cells below 0.5x, GATE_EXCEPTIONS with reasons) and takes `--tag` for another
  machine's run.
- Leads found: `v @ C` is 4.6x slower than `C @ v` at n = 200,000 (2,970 vs 640 ms); an
  out-of-core Pauli-Jordan product at n = 10^6 seems to read the 62.5 GB matrix several times.
- **The n = 10^6 top-k Pauli-Jordan run, killed after 3 h 20 min (old kernel).** Before it: sprinkle
  247 s (58.2 GiB file), relation fraction 42 s (dimension 4.001), row sums 65 s, longest chain
  (height 69) and layers 245 s each. Its progress lines alternated "done in 40 s" (C x, rows in
  order) and "done in 8 min 52 s" (C^T x): the scatter's column blocks each scanned every row
  for a strip, so out of core the threads jumped through the 62.5 GB file and re-read pages
  (~20 products in 3 h). In RAM the same design made v @ C 4.6x C @ v at n = 200,000.
- **bit_rows_pass** (CpuSolverMatvec.cpp): up to 64 contiguous row ranges of equal bit counts
  (fixed by the matrix: deterministic sums), each read front to back in 128-row blocks with a
  64 MB read-ahead (`core::read_ahead`: PrefetchVirtualMemory / POSIX_MADV_WILLNEED), each block
  by 8,192-column tiles (x and the range's buffer slice stay in L2; untiled it was 1.4x slower
  in RAM). It serves C x, C^T x and both at once (the Pauli-Jordan closure) from n >= 32,768.
  In RAM at n = 200,000: v @ C 1,863 -> 271 ms, C @ v 378 -> 221, D @ v 534 -> 359, top-10
  17.5 -> 11.3 s; n = 40,000 20-25% faster; n = 8,000 unchanged (the old kernels below the
  threshold). Chain ranks (longest chain, layers) read ahead too.
- **The n = 10^6 "slow in benchmark order" mystery: a stale engine.** `python\pycauset\` held
  the 16:06 DLL (before read-ahead and bit_rows_pass: the copy had failed while a benchmark had
  the package loaded); the fast numbers came from a side build. On the current engine, the
  benchmark's steps in order at n = 10^6 (62.5 GB matrix, 32 GB RAM): sprinkle 226 s, relation
  count 36 s (twice), row sums 31 s, longest chain 36 s (height backtracking ~2 s), layers
  34 s; a chain-rank pass (34 s) and a Pauli-Jordan product (31.5 s) after every step, steady.
  Old engine: chain ranks 240 s, longest chain 246 s, layers 481 s. Write-behind on vs off
  (`_set_io_hints`, kept for measurements): on was not slower; the "release only when memory
  is low" idea was dropped unmeasured.
- **The n = 10^6 benchmark on the current engine** (BENCHMARKS.md "Bigger than RAM"): sprinkle
  223 s, relation count 36 s, row sums 31 s, longest chain 34 s, layers 34 s, top-10
  Pauli-Jordan 1,137 s (36 products of ~31.5 s, every one), peak private memory 1.51 GB.
- **R1 scope (maintainer, late 2026-12-03):** item 4 gains (b) the disk's ceiling, (c) the
  eigensolver's subspace size, (d) RAM residency (2 days); the block eigensolver and the real
  skew-symmetric Pauli-Jordan solver go after R1 (R1.md section 7 also lists two rejected ideas).
- **The disk's ceiling, item 4(b) measured** (Samsung 970 EVO 1 TB, rated 3.4 GB/s; plain
  ReadFile of the saved 62.5 GB causal matrix, scratch script, 20 GB per run): unbuffered, 1
  request in flight 16 MB blocks 3.05 GB/s; 4 in flight 3.48 GB/s; 8 x 4 MB 3.44 GB/s; 16 x 1 MB
  1.85 GB/s. Buffered (cache manager) single reader 2.24 GB/s over the whole file. The mapped
  scans run at ~2.0 GB/s, so the device has ~1.7x more for large requests with several in
  flight: the read-ahead (one 64 MB PrefetchVirtualMemory renewed at half the window) is the
  knob to try first (several windows in flight / split requests), not a new read path. (A
  buffered 8-reader run gave 4.09 GB/s only because the previous run had left the file's end
  in the cache.)
- **Handover (end of session 13):** gates on the current Windows engine: engine + blockmatrix
  7,219 passed / 7 skipped, lazy off 7,091 / 62, atlas 48, ruff / stub / strict mkdocs clean.
  NEXT.md rewritten: which R1 items need the Windows machine and which run in the cloud.
- **Item 4(b) closed by measurement (handover):** scans through a read-only mapping of the
  saved 62.5 GB file (scratch scripts; one byte touched per 4 KB page; each strategy on its own
  6 GB region left cold by a churn read). No prefetch 1.38 GB/s; today's shape (one 64 MB
  PrefetchVirtualMemory window per stream, renewed at half) 1.90 / 1.88 GB/s (1 / 8 streams);
  larger windows worse (256 MB as 4 entries 1.37, 1 GB 0.83); 8 streams with 256 MB windows
  0.69. PrefetchVirtualMemory blocks its caller (1.8 s of a 3.1 s scan inside the calls; 22.5
  thread-seconds of 3.2 s with 8 streams). A helper thread prefetching ahead of the consumer:
  1.31-1.43 GB/s (the helper is always inside the call); 4-8 helpers 0.45-0.77 GB/s (concurrent
  prefetches on one mapping serialize). The same strategy varies ~30% by region of the file
  (1.90 vs 1.32 GB/s). Conclusion: through the mapping ~2 GB/s is the ceiling; the device's
  3.45 GB/s needs explicit reads (R1.md section 7).
- **Residency probe (handover, Windows, normal user):** SetProcessWorkingSetSizeEx(min 12.5 GB)
  and VirtualLock of the first 12 GB of a read-only mapping of the 62.5 GB file succeeded
  (10.9 s, available 26.6 -> 14.6 GB). Two full scans: the locked 12 GB at 21-22 GB/s each pass,
  the next 12 GB 1.88 / 1.38 GB/s, the rest 39 GB ~30 s; available memory fell to 0.1 GB during
  the scans (pages read through the mapping stay in the working set; nothing trims an
  unregistered mapping) and came back at process exit. Found: private mappings (opened files)
  are not registered with the write-behind, so a read scan of an opened file larger than RAM
  is not covered by the memory reserve.

## Session 14 (2026-12-03, night, Linux cloud VM): R1 item 4(c), build items, CI wheels
- **Setup (Linux VM, 4 cores, 15 GB):** `main` at e40f662. pybind11 2.12.0, scipy-openblas64
  pinned, libspectra-dev / libgtest-dev / libeigen3-dev from apt; `tools/build.sh all` 13 min
  from scratch.
- **Item 4(c), the Krylov subspace size, measured by product counts** (`benchmarks/
  arnoldi_subspace.py`: the kernel log has one `cpu.matvec.bit_closure` entry per product of
  `pc.eigvals_arnoldi(0.5 * (C - C.T), k, m)`; 4D diamond sprinkles in RAM; tol 1e-6). k = 10,
  products by m, identical at n = 20,000 / 50,000 / 100,000 / 200,000 and for seeds 2026 and 7:
  m = 21: 31, 25: 39, 30: 31, 35: 36, 40: 41, 60: 61. n = 400,000 (seed 2026): m = 21: **36**
  (the n = 10^6 Windows run's count), 30: **31**, 40: 41. The eigenvalues agree between all m
  to <= 3e-13 of the largest. Wall time in RAM at n = 200,000: m = 30 37-38 s, m = 21 44-47 s,
  m = 60 71-75 s. A run whose first m-step factorization converges takes m + 1 products, so a
  larger subspace only adds products once ~30 suffice.
  Why ~30: the spectrum (n = 50,000, |mu| one per +-pair) is one isolated pair (3,898), a
  cluster of four (1,235, 1,226, 1,223, 1,173), then 679 and a cluster near 510-540. Any k that
  cuts into the four-pair cluster needs ~30 Krylov vectors to separate it. Products by k at
  n = 50,000 (seeds 2026 / 7 where they differ): k = 2: m = 5: 12, m = 10: 11, m = 30: 31;
  k = 4: m = 9: 324 / 135, m = 15: 43 / 61, m = 20: 49, m = 30: 31; k = 6: m = 13: 47 / 37,
  m = 20: 33 / 43, m = 30: 31; k = 8: m = 17: 32, m = 30: 31; k = 12: m = 25: 37, m = 30: 39,
  m = 35: 36; k = 16: m = 33: 79, m = 48: 69; k = 20: m = 41: 75, m = 45: 72; k = 30: m = 61:
  81 (best); k = 40: m = 81: 145 (best). Tolerance (k = 10, n = 50,000): m = 21 31 / 31 / 40 /
  45 products at tol 1e-3 / 1e-6 / 1e-9 / 1e-12, m = 30 31 / 31 / 49 / 49 (a looser tol buys
  nothing here: the values converge abruptly, to ~1e-13).
  **Decision:** `m` is optional, default max(2k + 1, 30) (`KRYLOV_MIN_SUBSPACE` in
  `_internal/ops.py`): k = 4-10 take 31 products where 2k + 1 took 31-324; k = 2 alone is
  cheaper with m = 10 (11 against 31), documented. Expected at n = 10^6: 31 passes instead of
  36 (~980 s instead of 1,137 s), to be confirmed on Windows: `benchmarks/out_of_core.py`
  uses the default and prints the product count. `benchmarks/causal.py` uses the default too
  (k = 20 there: max(41, 30) = 41, unchanged). Test:
  `test_arnoldi_default_subspace_on_the_pauli_jordan_closure` (top 10 against the dense
  Hermitian solve of iD, default = explicit m = 30, k = 4 default = 30).
- **Found by the 4(c) test under PYCAUSET_LAZY=0: the packed matvec was not deterministic.**
  With laziness off, `0.5 * (C - C.T)` is a stored antisymmetric float64 matrix and its products
  run the packed kernel (`cpu.matvec.packed_*`), whose parallel tasks claimed whichever of
  threads + 1 scatter buffers was free: each buffer's sum depended on the schedule, so repeated
  products of one stored symmetric / antisymmetric / Hermitian / transposed triangular matrix
  differed in their last bits, and `eigvals_arnoldi` of it from call to call. Now each chunk
  scatters into its own buffer, summed in chunk order (as `bit_rows_pass` does). Chunk count
  32: `ParallelFor` runs fewer than 32 items on the calling thread (16 chunks: n = 4000 float64
  0.85 -> 2.8 ms), and 64 buffers cost cache (n = 1024 float64 0.18 ms). Measured, best of
  200 / 20 on the noisy VM, before -> after (32 chunks): n = 1024 float64 symmetric 0.129 ->
  0.105-0.116 ms, complex128 Hermitian 0.27 -> 0.27-0.30, float32 0.080 -> 0.067-0.076; n = 4000
  float64 0.85-0.90 -> 0.76-0.98, complex128 2.2 -> 2.6-3.2, float32 0.40 -> 0.45-0.53. The old
  kernel fails `test_packed_matvec_is_deterministic` (5 / 5), the new passes. Still below 0.5x
  NumPy at n = 1024 for float32 / float64 (NumPy's gemv of the cached 8 MB dense matrix is
  0.014-0.045 ms): an item-6 cell.
- **Small build items (NEXT §8).** CMakeLists: `find_package(pybind11 2.12...<3 CONFIG)` (an
  installed 3.x is passed over and 2.12.0 fetched, with a status line; checked with a fake
  pybind11 3.0.1 config: refused, 2.12.0: found); an installed Eigen 3.4 is used instead of the
  download (`find_package(Eigen3 3.4...<3.5 CONFIG QUIET)`; checked: configure says "Eigen 3.4.0:
  installed copy" and CpuIterative.cpp (Eigen + Spectra) compiles against /usr/include/eigen3).
  A build directory configured before keeps its fetched copy only if configured with
  `-DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=TRUE` (otherwise the include path changes and every unit
  recompiles once). Doc-snippet tests skip a page whose code needs plotly when plotly is not
  installed (six pages; checked with plotly hidden: 117 passed, 6 skipped; they failed before).
- **CI wheels (R1 item 8), not yet run:** `.github/workflows/wheels.yml` is the one definition of
  the cibuildwheel build. As a check (Linux and Windows, cp312) it runs by hand and on pushes
  to `main` that change the build (CMakeLists, pyproject, the workflows, the repair and test
  helpers); every wheel installs in a clean environment and runs `tools/test_wheel.py` (a smoke
  test; on Python 3.12 the engine and block-matrix suites against the installed wheel).
  `publish.yml` calls it for every Python on Linux, Windows and macOS (its upload job and
  preflight unchanged). Dropped from the Linux before-all: `openblas-devel lapack-devel` (the
  engine uses scipy-openblas64). Release Process.md says how to run it.
- **CI wheels, first run (bd35641):** the Linux wheel built (manylinux_2_28) and passed the
  engine and block-matrix suites against the installed wheel; the Windows wheel failed at the
  repair step: cibuildwheel's repair command has no `{project}` placeholder (passed through as
  is; the same line was in publish.yml before, never run). Fixed (6edacc6: a relative path; the
  command runs in the project directory). The macOS CI job (continue-on-error) times out after
  10 minutes at ~65% of the suite on every run today (a937d8a, e40f662, bd35641): not a
  regression of tonight's commits; the hang is near test_linalg_views' trace / export cells
  (macOS is not an R1 platform; noted for after R1).
- **CI wheels, second run (6edacc6):** both wheels built and repaired; Linux passed; the
  Windows wheel ran the engine and block-matrix suites against the installed wheel: 7224
  passed, 1 failed: `test_phase_4_2_init_is_a_facade` counts the functions in
  `pycauset/__init__.py`, and delvewheel adds its DLL-directory patch function there. The test
  now ignores `_delvewheel_patch*`.
- **CI wheels, third run (0ddde80, dispatched by hand): green.** Windows wheel (delvewheel-
  repaired, installed in a clean environment): 7282 passed, 13 skipped; Linux wheel
  (manylinux_2_28): 7290 passed, 7 skipped; CI and the sanitizer job green on the same commit.
  R1 item 8's CI half is done; the release decision is the maintainer's.
- **Item 6: the full atlas timed on Linux (3930aaf, 4-core cloud VM), split by tier.** 14,576
  cells; fast tier 9,046. Gate FAIL: medians diagonal 0.51, matrix_power 0.77, matmul 0.86
  (every other op >= 0.94); 444 fast-tier cells below 0.5x. The 444 by cause: diagonal 100
  (per-call cost: NumPy's copy of a 1023-element diagonal is 2 us), unit vectors 63, packed
  matvec 50 / vecmat 38 (n = 1024: 0.05-0.1 ms against NumPy's 0.015-0.05 of a cached dense
  gemv), matmul 37 (structured float32 / complex64 operands at n = 384), ge_scalar 21,
  causal 15, then 1-9 per op (int8 at 0.03-0.05 ms, antisymmetric float32 / complex64 views).
  Fixed so far (cellprof, the timing harness's measurement per cell, before -> after):
  - Causal first: `max` / `min` of `C + C.T` (bool cells, an int8 closure) 0.18x -> 1.2-1.3x:
    the closure and k C extremes counted every bit of C (`count_ones`); now `bit_presence`, the
    word scan that stops once a set and a clear bit are seen (the scan `extremes.bits` already
    used for causal matrices, now one function for both). `diagonal(C + C.T, 1)` 13 us ->
    3 us (0.18x -> 0.6x; the rest is per-call cost): a closure branch in `diagonal_values`
    reads each cell from its bit's word, as the k C branch does, instead of get() per element.
  - Unit vectors: `u.T + w.T`, `-u.T`, `u.T + 2` (int8-int64, bool) 0.2-0.47x -> 1.2-4x: the
    unit-vector shortcut (`spread`) required its proxy result to be transposed like the
    operand, and a proxy never is, so every transposed unit vector was written out. `u == w`,
    `u < w` (two unit vectors) 0.32-0.47x -> 19-77x: the comparison of length-2 / length-3
    proxies spread into the bit result (`unit_vector_compare(a, b)`), as against a scalar.
  - The thread pool: workers sleep on a condition variable and take ~25-35 us to wake, the
    whole of a parallel loop at n = 1024. Now an idle worker spins (pause) on a `queued`
    counter for 200 us before sleeping, as OpenBLAS's and OpenMP's workers do. A/B, best of
    the harness's paired runs, two passes each (ms, spin / no spin): matvec float32 symmetric
    0.058, 0.042 / 0.071, 0.094; float64 symmetric 0.086, 0.079 / 0.121, 0.154; float32
    triangular 0.037, 0.030 / 0.050, 0.079; add_scalar int8 0.071, 0.058 / 0.104, 0.115; neg
    int8 0.065, 0.051 / 0.096, 0.086; sum float64 0.108, 0.091 / 0.163, 0.130; solve float64
    n = 384 1.18, 1.23 / 1.32, 1.31; eigvals 50, 54 / 53, 53. Structured matmul (our unpacking
    loop, then OpenBLAS) within noise, possibly 10-20% slower (float32 symmetric 0.62, 0.71 /
    0.63, 0.52): the spinning workers and OpenBLAS's threads share 4 cores for up to 0.2 ms. A
    variant that yields every few microseconds gave structured matmul back (0.50, 0.54) but
    most of the small-op gain away (matvec float64 symmetric 0.10, 0.17): pure spin kept; to
    recheck on the Windows timing run (more cores).
  Tests: `test_extremes_and_diagonals_of_views_over_causal_bits` (empty, full, one relation,
  all but one, random; n = 2 and 70; eight views; every diagonal offset class),
  `test_unit_vector_operations_on_transposed_and_paired_operands` (shortcut = the dense
  vectors' result, shape and dtype included, = NumPy).
- **Item 6, diagonal and trace (atlas timing rerun for both ops):** diagonal median 0.51 ->
  1.05, cells below 0.5x 103 -> 2 (complex64 antisymmetric / skew-Hermitian under a factor,
  0.47-0.50, ~4 us against NumPy's 2); trace 8 -> 0 below 0.5 (median 1.59). The fixes, all in
  `diagonal_values` (ViewReadKernels.hpp) unless named:
  - A view (factor, conjugation) applied the rule per element through a call (~40
    instructions: complex symmetric / Hermitian under a view 7.5 us, plain 1.5): the stored
    values are now gathered and the rule applied once over the span (`logical_span`, marked
    flatten so the rule is inlined and its factor tests hoisted). Plain views of real, bool and
    complex storage write straight through.
  - Packed triangles and symmetric classes off the main diagonal read each element through
    get() (bounds check, row lookup): a diagonal keeps c - r, so it lies wholly in the stored
    part, a triangle's empty part or the mirrored half; one test, then a fixed offset into each
    packed row. Bool symmetric matrices (byte storage) take the same path (0.43 -> 0.8x).
  - complex64: GCC converted a local copy of the stored pair through the stack (two 4-byte
    stores read back as one 8-byte load, a failed store forward: 7.5 us for 1023 elements,
    complex128 1.5); the value is now passed by reference and loads straight into cvtps2pd.
  - `C + C.T` off its diagonal: every cell of a diagonal is the same bit of its row's word
    (c - r - 1), so the scan is one load and test per row (0.4 -> 0.9-1.0x).
  - `diagonal_of` (VectorOps.cpp) reads straight into the result when the wide type is the
    dtype (int64, float64, complex128), and `pc.diagonal` checks for a matrix first (the vector
    / block checks cost ~0.7 us of a 2 us call).
  Test: `test_diagonals_of_packed_matrices_under_views` (triangular, strict, symmetric,
  antisymmetric, Hermitian, diagonal; bool, int32, float16-64, complex32-128; seven or eight
  views; every offset; against NumPy and the exported view).
- **Item 6, matmul and matrix_power (atlas timing rerun for both): matmul median 0.87 -> 1.01,
  cells below 0.5x 27 -> 8; matrix_power 0.84 -> 0.97, 4 below 0.5x.** Every op's median now
  passes the gate on Linux (lowest: eig and solve 0.94); 188 fast-tier cells are below 0.5x.
  The fixes:
  - A packed matrix written out dense (a structured matmul operand, export, write_out) went
    through the scalar kernel's row reader, which gathered each mirrored element from its own
    packed row: float32 symmetric n = 384 85 us, NumPy's copy 14. `packed_dense_copy`
    (Conversions.cpp) copies the stored rows (through the mirror when transposed), then the
    mirrored half from the packed rows by 32 x 32 tiles through a small buffer. Written
    directly, either side walks a row's stride: 4 KiB at n = 1024 float32, every line of a
    tile in one L1 set (2.4 ms against a 0.3 ms copy). One thread below 2 MiB: at n = 384 four
    threads took 140-270 us, one 55. Export (the dense copy, then NumPy's) of a float32
    symmetric: 384 85 -> 57 us; 1024 1.0 ms on one thread, 0.5 on four (NumPy's own transposed
    copy takes 9 ms).
  - A packed operand's factor and conjugation stay on its dense copy for BLAS to apply
    (`mm_dense_operand`, LinearAlgebra.cpp): scaled and conjugated packed operands were
    written out through the view rule element by element (complex64 conj(T) @ conj(T) at
    n = 384 2.1 ms, NumPy 1.0). Before, only float symmetric / antisymmetric operands with a
    real factor had this.
  - The product's result was zeroed before ?gemm, which overwrites it (beta = 0): 42 us of a
    400 us float32 product at n = 384 (`mm_dense_result`). The dense cells 0.86-0.89 -> ~1.0.
  - `dot` of two integer unit vectors wrote the proxies' product through the general integer
    route (int8 at 2^20 1.8 ms, NumPy 0.44); the proxies now go through `int_dot`, its dtype
    chosen for the full length (the proxies are short; the dtype depends on the length): 3 us,
    every integer dtype. dot: 8 cells below 0.5x -> 0.
  Tests: `test_packed_matrices_written_out_dense_by_tiles` (six classes, eight dtypes, n from 1
  to 400 across the tile edges and the parallel threshold, m and m.T against NumPy, signed
  zeros), `test_matmul_of_scaled_and_conjugated_packed_operands` (real and complex factors,
  conjugation, transposition), `test_matmul_results_are_written_whole_over_reused_storage`
  (storage that held NaN; k = 0, a row, a column), `test_dot_of_integer_unit_vectors_keeps_the_full_length_dtype`.

- **Item 6, triangle products through ?gemm by block rows.** Float triangles went through
  ?trmm (B unpacked dense, multiplied in place by A's triangle: half a product's flops, at
  ?trmm's speed) and complex ones through a full dense product packed afterwards. Now one
  kernel for float and complex (`triangular_gemm`, CpuMatmul.cpp): A and B unpacked dense
  (zeros below their triangles), then block row I of the product is A[I, Ib:] @ B[Ib:, Ib:]
  (B's blocks below its diagonal are zero, so these are all the terms), packed into C a block
  row at a time from a b x n buffer. About a third of a full product's flops, every one at
  ?gemm speed; b = 128, n / 8 rounded to 64 from n = 1024. Best of 40, ms (pc / NumPy's dense
  product; ?trmm route before, same machine): float32 384 0.47 / 0.38 (0.58 / 0.46), 1024
  3.96 / 6.06 (3.79 / 5.06), 2000 20.6 / 31.5 (30.7 / 50.4); float64 384 0.80 / 0.70
  (1.11 / 0.88), 1024 7.8 / 9.6 (7.8 / 10.4), 2000 39.4 / 69.4 (44.1 / 68.7); complex64 384
  1.07 / 1.08 (the dense-and-pack route 1.69 / 1.10). The unpacking runs on one thread below
  2 MiB an operand, as the packed copy does. Real triangles below n = 128 keep the row kernel.
  Test: `test_triangle_products_through_gemm_by_block_rows` (n = 1, 2, 127-129, 300, 1100;
  four dtypes; every diagonal combination; factors).

- **Item 6, element-wise ops and scalar comparisons of symmetric-family views.** (1) The packed
  element-wise kernel (`CpuElementwiseKernels.hpp`) refused antisymmetric operands under a view
  (their diagonal reads +0 whatever the factor) and operands of different symmetric-family
  classes (S * K, H * S): those read every logical element through the row reader, the mirrored
  half element by element (complex64 2.5 K + 2.5 K at n = 1024 3.5 ms, NumPy 1.0). The family
  shares one packed layout, so the kernel now runs over the stored values for any mix of kinds
  and then rewrites the diagonal slots a class fixes (an antisymmetric operand reads +0 there, an
  antisymmetric result is +0). `.T` of these classes is a factor and a conjugation, never a
  transposed layout, so no mirror pass is needed. (2) Structure rule: the element-wise product of
  two skew-Hermitian matrices is Hermitian ((-conj x)(-conj y) = conj(xy)), a Hermitian times a
  skew-Hermitian one skew-Hermitian (`StructureResolver.cpp`); S1 * S2 was dense (complex64
  n = 1024 3.1 ms, NumPy 0.92; now ~1.1). (3) A symmetric / antisymmetric matrix under a factor
  compared with a scalar (`compare_scalar`, CompareKernels.hpp) reads its stored rows as a plain
  one does (the lower half by 64 x 64 bit transposes): a float factor that is a value of the
  dtype (the product in the dtype is then the view rule's double product rounded once), an
  integer factor wrapping as NumPy (K.T of an antisymmetric K is K * -1). It went through the
  tile reader (float32 2.5 S >= k 0.75 ms, NumPy 0.19). `wrap_scale` (ScalarUtils.hpp, the
  integer factor's one definition) multiplies in 32-bit unsigned arithmetic for types up to 32
  bits (the same residue; the 64-bit product did not vectorize).
  Atlas timing rerun (add sub mul div eq ge_scalar lt; cells below 0.5x before -> after):
  add 10 -> 5, sub 8 -> 3, mul 12 -> 3, eq 11 -> 8, ge_scalar 19 -> 10, lt 7 -> 7, div 10 -> 12
  (div's code is unchanged: noise around 0.45-0.5x); every median 1.6-2.4x. The cells left
  are int8 / int16 dense at 0.03-0.1 ms, bool, and antisymmetric compares (two passes and a bit
  transpose: int8 K >= k 0.19-0.22 ms, NumPy 0.05-0.08). The atlas snapshot regenerated in faf0768 (the first since 1e5b0d1) classifies the
  bool comparisons of packed or transposed operands as written-out (they write the operand out
  as bits, then compare words): 29 bool cells of eq / ge_scalar / lt left the timed fast tier
  (eq bool symmetric 0.36x, dense T 0.49x among them), and 148 cells in all moved from fast to
  written-out, 47 the other way. Tests: `test_elementwise_ops_of_symmetric_family_views_over_stored_values`
  (n = 37, every pair of kinds, seven views, + - *, result classes),
  `test_scalar_comparisons_of_symmetric_views_from_stored_rows` (int8 / int32 / float32 /
  float64, factors incl. wrapping int8 * 100 and a non-float32 factor -0.7, four operators).

- **Item 6, sum and norm of a bool symmetric matrix from its stored bytes.** `C | C.T` stored as
  a bool `SymmetricMatrix` (a byte per upper element): `sum` read every element through the row
  reader (0.68 ms at n = 1024, NumPy 0.35) and `norm` every element through `get()` (2.8 ms,
  NumPy 0.95). Now the count of non-zero stored bytes per row (the diagonal once, the rest twice),
  added in row order (`sum.bool_symmetric`, Reductions.cpp); the norm is its root, as for bit
  triangles. Cellprof: sum 0.47-0.52x -> 7.4x, norm 0.27-0.35x -> 20x. Test:
  `test_sum_and_norm_of_bool_symmetric_matrices_from_stored_bytes`.
- **Item 6, measured and not changed (leads for the next session):**
  - *Packed matrix-vector products at n = 1024* (matvec 25 cells, vecmat 14 below 0.5x): the
    kernel itself is the limit, not overhead. Standalone, the 4-row fused loop (one read of each
    stored element for both halves) runs at 0.17 ns per stored element on one thread (n = 1024
    float32 0.088 ms; the engine 0.11, 0.06 on four threads; NumPy's dense sgemv of the cached
    4 MB matrix 0.015-0.02). Each stored element costs a multiply and an add for the gather and
    again for the scatter; NumPy's OpenBLAS does one fused multiply-add per dense element (n^2 of
    them), so at cache-resident sizes the packed kernel needs about twice NumPy's instructions
    and cannot pass ~0.5x without FMA, which the build forbids (`-ffp-contract=off`, so results
    do not depend on the compiler; BLAS keeps its FMA). Eight rows a pass was slower (0.23 ns).
    Complex: the gather as two real dot products over the interleaved parts (no deinterleaving)
    was 1.2-1.7x faster in isolation but 13% at n = 512 and nothing measurable at 1024 / 2048 in
    the engine (thread overhead dominates there): reverted. Dense complex64 gemv cells timed
    0.28x in the full run measure 0.8-1.0x alone (noise of the run). A maintainer question.
  - *Norm of scaled vectors* (2^20 float64 `norm(2.5 * v)` 0.15 ms, NumPy 0.06-0.07): an AVX2
    copy of the sum-of-squares loop (it vectorized, 32-byte) and contiguous runs of blocks per
    task changed nothing: the plain BLAS-dot path is 0.10-0.11 ms too, ~80 GB/s on four threads
    against OpenBLAS's ~120; one thread 0.35 ms. Bandwidth, not the loop: reverted.
  - *Integer `-K.T`* (antisymmetric int8, timing's lazy off): 0.24 ms against `-K` 0.05: with
    laziness off the negation of the factor view is computed eagerly by the integer scalar
    kernels, which do not fold a view's factor into the operation for packed storage.
- **Item 6: the full atlas timed again on Linux (after 1c7fa13; same 4-core VM, one process
  per operation, 51 min).** Fast tier 9,063 cells. **Every operation's median passes the gate**
  (lowest: solve 0.92, eig 0.95, lstsq 0.96; matmul 0.86 -> 1.03, matrix_power 0.77 -> 1.03,
  diagonal 0.51 -> 1.04 since the baseline 3930aaf); **154 fast-tier cells below 0.5x (444 in
  the baseline).** The atlas snapshot regenerated in faf0768 moved 148 cells from fast to
  written-out and 47 back, so the two runs' cell sets differ slightly. The 154 by cause:
  - packed matrix-vector products (matvec 23, vecmat 17; complex64 26 of them): the kernel
    needs about twice NumPy's instructions without FMA (the measured-and-not-changed entry
    above): a maintainer question;
  - 27 calls under 0.2 ms (int8 compares, ~, -, scalar ops and outer at 0.03-0.15 ms against
    NumPy's 0.01-0.09; max of int8 vectors): allocation, page faults of the result and waking
    the pool are most of it;
  - 16 complex64 symmetric-family matrices under a scalar op with a view (`H * 1j` of a scaled
    or conjugated H, `k - S` of a scaled S: 1.2-1.8 ms against 0.6, all at 0.34-0.50x);
  - 8 bitwise ops of bool `C + C.T` closures (fixed below), 7 of integer antisymmetric
    matrices under `.T` (`&`, `|`, `^` at 0.43-0.50x: int32 1.0 ms against 0.45), 8 bool
    operands divided or scaled into floats (bits expanded to float: `/` 2.7-3.7 ms against
    1.1-1.2, `* 2.5` 1.5 against 0.65-0.7);
  - 48 others, 1-7 per operation: div of float32 triangle / antisymmetric views (1.2 ms
    against 0.45), eq / lt of scaled antisymmetric float matrices (1.0-1.5 ms against
    0.34-0.65; the two-pass compare), eq of complex dense `.T` (5 ms against 2), matmul of
    conjugated complex64 triangles (2.2-2.4 ms against 0.96) and of antisymmetric operands
    under `.T` (0.4-0.5x), sub of complex64 dense `2.5 * A` (2.9 ms against 1.0), rdiv of a
    complex64 unit vector under a factor (7.5 ms against 2.3), 4 complex64 diagonals of ~4 us.
    Some are noise of the VM (int16 / int64 `.T` cells at 0.43-0.48x).
- **Closure cells written eight at a time.** `spread_bits` (BitClosureMatrix.hpp) wrote a
  closure's one-byte cells one at a time (a shift, a mask and a table load each); each byte of
  C's bits now becomes eight cells in one multiply (`bits_to_bytes`: the byte copied into every
  lane, each lane's own bit kept and carried to the lane's top), xor'd onto the cell values.
  Standalone, 2^20 cells on one thread: 0.82 -> 0.10 ms. Every write-out of an int8 closure
  goes through it (export, laziness off, an operation without a closure path), and so do `~` of
  one; & | ^ of two closures (`closure_table`, Bitwise.cpp) use the same lanes for their
  two-bit table (xor-affine in the two bits: t00 ^ x (t00 ^ t10) ^ y (t00 ^ t01) ^ xy (...)).
  Atlas cells (harness's measurement): `&`, `|`, `^` of bool `C + C.T` 0.29 -> 0.115 ms (0.4x
  -> 1.0x NumPy), `~` 0.16 -> 0.085 ms (0.3x -> 0.6x; the rest is the result's allocation).
  Atlas timing rerun of & | ^ ~: their 8 bool-closure cells left the list; fast-tier cells
  below 0.5x 154 -> 145. Test: `test_closure_cells_written_eight_at_a_time` (n across word
  edges, factors that keep, and widen, int8 cells, against NumPy and the kernel trace).
- **`python -m tests.atlas.cell op structures dtypes views`:** chosen cells timed as the timing
  pass times them (one `cell_inputs` in timing.py for both), with the kernels each one ran: the
  tool behind every "cellprof" number in tonight's entries.
- **Gates at the handover (Linux):** engine + blockmatrix 7,366 passed / 7 skipped (the two
  Ctrl-C tests failed under load and the stub check before the stub was regenerated: all
  pass alone); lazy off 7,311 / 62; atlas 48; ruff, stub check, strict mkdocs clean.
- **Code comments:** the last review ids (C-N, "3.x C-y") and PLAN section references in
  src/, include/ and python/ (26 + 11) removed, each explanation kept; R1.md's readable-code box
  checked. CLAUDE.md no longer says the engine uses OpenMP (its own pool since the switch away
  from OpenMP; only `-fopenmp-simd`).
- **Item 6, scalar ops of complex symmetric-family matrices under a view** (after the handover
  commit). A complex symmetric, antisymmetric, Hermitian or skew-Hermitian matrix under any view
  (a real or complex factor, conj; `.T` of these classes is one) with a scalar skipped the typed
  kernels (`plain` required factor 1 for complex storage) and went through the wide reader, a
  complex128 copy of the whole operand, then narrowed: complex64 `(2.5 * H) * 1j` at n = 1024
  1.6 ms, NumPy 0.63, plain `H * 1j` 0.59. The typed reader now carries the complex view
  (`TypedReader::cf`, `cj`) and applies it to the stored rows a tile at a time
  (`complex_view_span`: ViewValue.hpp's `view_value`, inlined; the antisymmetric diagonal kept
  +0, as the wide reader writes it); only into the same complex type (the viewed value is
  rounded to it once, as the wide path rounds it when narrowing) and for finite factors.
  Cells (`python -m tests.atlas.cell`, complex64, before -> after): `* 1j` of Hermitian /
  skew-Hermitian `.T` / conj / scaled 1.4-1.8 -> 0.8-1.3 ms (0.34-0.47x -> 0.52-1.3x);
  `k - S`, `k + S`, `S + k` of the four kinds under views 1.2-1.5 -> 0.6-1.3 ms (0.43-0.50x ->
  0.55-1.6x). Atlas timing rerun of the four ops: mul_scalar_complex passes its gate (0 cells
  below 0.5x), add / radd / rsub keep 1-2 int8 cells each; fast-tier cells below 0.5x
  145 -> 125. Gates: engine + blockmatrix 7,367 passed / 7 skipped (the Ctrl-C pair failed
  once in a slow gate run, 190 s against 148: they pass in the rerun and alone), lazy off
  7,310 + the pair alone, atlas 48, ruff, stub, mkdocs clean. Left: a real factor costs the view
  rule's full complex product per element (scaled cells 0.52-0.63x); a branch-free span form of
  the rule belongs in ViewValue.hpp (the one definition), a full rebuild. Test:
  `test_scalar_ops_of_complex_symmetric_family_views_read_the_stored_rows` (four kinds, seven
  views, complex64 / complex128; + and - bit-equal to the dense route with signed zeros; a
  Hermitian kind times a complex scalar equal to the plain formula in the dtype).
- **Item 6, division of transposed triangles.** `A.T / B.T` of two triangles (or a triangle and a
  dense matrix) read the column-stored triangles row by row (float32 at n = 1024 1.35 ms,
  `A / B` 0.32, NumPy 0.6). `transposed_pair` (LinearAlgebra.cpp: A^T op B^T = (A op B)^T,
  computed in the storage's orientation and viewed transposed) took dense pairs only; for
  division it now takes triangles too (the quotient is dense: 0 / 0 is nan in the empty part;
  + - * keep the lower triangle through `lower_pair`). Cells: float32 triangular / strict `.T`
  1.35-1.40 -> 0.30-0.36 ms (0.42-0.45x -> 2.0x), float64 2.0-2.1 -> 0.45 ms. Antisymmetric
  pairs stay as they are: their quotient is dense by the documented rule (the sign of a zero
  under negation), at 0.35-0.53x. Atlas `div` rerun: 12 cells below 0.5x (bool 6, next;
  antisymmetric 4, the rule; float32 identity 2 at 0.48-0.50, which moved across the line between
  runs); all fast-tier cells 127 (125 before: cells near 0.5 move with the VM's noise). Gates:
  engine + blockmatrix 7,366 passed / 7 skipped, lazy off 7,311 / 62 (the Ctrl-C pair failed in
  both loaded runs and passes alone in both modes), atlas 48, ruff, stub, mkdocs clean. Test:
  `test_division_of_transposed_triangles_is_the_transposed_quotient`.
- **Item 6, bool operands into floats.** Two causes. (1) A scalar op of a bit source (`B * 2.5`,
  `B / 2.5`, `B + 1.0`) computed `op(bit, k)` per element; the compiler made the bit-to-value
  product a branch per element on random bits, mispredicted half the time (B * 2.5 at n = 1024
  4.9 ms on one thread, the same values stored as int8 0.46; found by sampling the stack with
  gdb and reading the loop). Now `apply_span` computes op(0) and op(1) once (through the same
  loop, so the values are the same) and picks per element by masks: `select_by_bytes`
  (RawRows.hpp, next to `unpack_bits`; also for the bit-to-T reads in load_rows and k * C's tile
  reader). (2) Element-wise ops with a plain bit operand (B / B, B / X, X * B) loaded whole rows
  as T first (two 8 MB buffers for a 2^20-element bool vector) and read them back: `rows_binary`
  now unpacks a span of up to 1024 columns at a time into a buffer on the stack and applies the
  op there; `B.T / B.T` is `(B / B).T` (transposed_pair takes bits for division). Cells at
  n = 1024 (ms, NumPy in brackets): div bool dense 3.05 -> 0.38 (1.18), vector 3.77 -> 0.44,
  dense / causal / triangular `.T` 2.4-3.3 -> 0.43-0.53; `* 2.5` dense `.T` 1.53 -> 0.66 (0.74),
  vector 1.52 -> 0.41; `/ 2.5` dense `.T` 1.84 -> 0.67. Every bool cell of div, div_scalar,
  mul_scalar_float, add_scalar and rsub_scalar now 0.89-7x. Test:
  `test_bool_operands_into_floats_pick_between_two_values_without_branches` (matrices and
  vectors across the word and span boundaries, scalars real, negative, integer and complex,
  float / complex operands; NumPy's values with signed zeros). Gates: engine + blockmatrix
  7,369 passed / 7 skipped, lazy off 7,314 / 62, atlas 48, ruff, stub, mkdocs clean.
- **Item 6, a scaled operand against a scalar.** `(2.5 * A) >= k` of a float32 dense matrix,
  triangle or vector wrote the view out whole (`convert`), then compared; a triangle compared
  dense and was packed afterwards. compare_scalar now reads the operand as stored (in place when
  dense in its storage layout, else tiles through `tile::bulk_readable(m, as_stored)`) and scales
  each value in the loop by the symmetric branch's rule (a real factor a T holds: the product in
  T; an exact integer factor on integer storage: wrapped); compare_structured_scalar does the
  same over a triangle's stored rows, so the triangle result is one pass. Other factors (0.1 on
  float32) still write the view out. Cells at n = 1024 (ms, NumPy in brackets): float32 dense
  0.49 -> 0.19 (0.18), triangle 0.53 -> 0.12, strict 0.62 -> 0.11, vector 0.44 -> 0.18, unit
  vector 0.45 -> 0.18. Test: `test_scaled_operands_compare_with_a_scalar_as_stored` (float32 /
  float64 / int8 / int32, dense, `.T`, vector, triangles, six operators, k in and out of the
  dtype's range; the view's own values as the oracle; the triangle kept). Gates: engine +
  blockmatrix 7,370 passed / 7 skipped, lazy off 7,315 / 62, atlas 48, ruff, stub, mkdocs clean.
- **Item 6, views over spans and antisymmetric compares.** Three groups. (1) Complex views
  (a factor, `conj`) were applied per element through `view_value`, which classified the factor
  (1, -1, other) and tested `conj` for every element. `ViewValue.hpp` now has `view_values`
  (a span: the factor classified once, six loops with the view rule fixed at compile time, the
  same per-element rule as `view_value`, which now uses the same pieces); the strided reader and
  the scalar kernels' complex-view paths call it. complex64 `conj(A) + 1` at n = 1024 0.51 ->
  0.31 ms (NumPy 0.63), `conj(A) - B` 1.25 -> 0.97; complex `2.5 * A` reads unchanged (the
  product dominates). (2) Scalar ops of a real symmetric or antisymmetric matrix under a view
  (`.T` of K is K under -1) went per element; they now run `apply_span` over each stored row
  with the view's factor (int8 `-(K.T)` 0.24 -> 0.10 ms: the rest is the value-bounds scan, as
  for every int8 op with the derived cache off). (3) Two antisymmetric matrices compared dense
  (both written out); `compare_symmetric_pair` takes them now: below the diagonal -u op -v is
  u op' v (op' the mirrored operator), so the upper triangle is compared once and mirrored with
  the mirrored operator's bits, and the diagonal is op(0, 0). `A.T op B.T` of two dense matrices
  is `(A op B).T`, as for element-wise ops. Cells at n = 1024 (ms, NumPy in brackets):
  eq float32 antisymmetric scaled 1.54 -> 0.52 (0.32), lt 1.06 -> 0.53, float64 eq / lt
  1.44-1.47 -> 0.48 (0.65). Tests: `test_scalar_ops_of_real_symmetric_family_views_run_over_spans`
  (int8 / int16 / int32 / float32 / float64, symmetric and antisymmetric, views `.T`, factors,
  `.T` with a factor; the dense route as the oracle; a factor of -4 not -3 on float32: a float
  view's factors compose in one rounding, documented), `test_antisymmetric_and_transposed_pairs_compare_from_storage`
  (n across word boundaries, NaN and signed zeros, scaled and `.T` pairs; transposed dense pairs
  of several dtypes). Gates: engine + blockmatrix 7,372 passed / 7 skipped, lazy off 7,317 / 62,
  atlas 48, ruff, stub, mkdocs clean.
- **Item 6, conjugated complex triangles and complex division.** (1) `conj(T) @ conj(U)` of
  complex triangles wrote each operand out as a plain triangle (convert, keeping the structure),
  then unpacked it again for the block-row ?gemm. The triangle kernel now takes a conjugated
  complex operand (mm_triangular_ready, as mm_dense_ready does) and passes BLAS's conj op
  (ConjNoTrans) to ?gemm, the factor conjugated onto the product. complex64 n = 384 2.45 ->
  1.23 ms (NumPy 1.33), strict 2.24 -> 1.16, complex128 1.06-1.18x. Test:
  `test_conjugated_complex_triangles_multiply_without_a_copy` (one or both conjugated, complex
  factors under and over the conjugation, strict and with diagonals, the class kept; exact).
- **Measured, not changed: products of the symmetric family.** `K @ L` (antisymmetric, float32
  n = 384 0.56-0.71 ms, NumPy 0.27; float64 `K.T @ L.T` 1.2 vs 0.6; matrix_power 0.43x) writes
  both operands out dense (convert.packed_dense) and runs ?gemm: the product alone is NumPy's
  time. With one OpenBLAS thread the two write-outs cost what a copy costs (float32 +0.14 ms,
  float64 +0.29); with four they cost twice that: OpenBLAS's workers still spin (sched_yield)
  from the previous product and share the VM's cores with the serial write-out. No BLAS routine
  takes an antisymmetric operand (?symm takes a symmetric one in a full array, which still needs
  the half written out). Left: a written exception or a parallel write-out measured on Windows.
- **Windows CI broke on c190856** (MSVC C2528 / C2440 in compare_structured_scalar): the scaled
  triangle's row lambda, nested in generic lambdas, cast to `const decltype(kk)*`, which MSVC
  resolved as a pointer to a reference (CLAUDE.md's rule on nested generic lambdas). The row is
  now a static function template, `triangle_scalar_row`, with T deduced from an argument. The
  commits between (667f133, 0cdc1ba) were checked for the same pattern: their nested lambdas use
  function-template parameters only.
- **Item 6, complex division without branches.** `2 / (2.5 * v)` of a complex64 vector took
  7.5 ms (NumPy 2.3). Sampled with gdb: the division (scalar::true_divide, Smith's method) was a
  call per element (not inlined) with a branch on |Re y| >= |Im y| that mispredicted every
  other element of random values; one thread 26 ms for 2^20 elements (NumPy 7.6). It is now
  forced inline and without branches: both orders share their operations (`big` / `small` the
  parts of y, x's parts times the ratio formed for either order), the order and NumPy's
  zero-denominator case picked by selects, so the same operations give the same bits and the loop
  vectorizes (callgrind: the same instruction count and the mispredictions gone; one thread
  26 -> 8.4 ms). Every division of complex values uses it (element-wise `/`, scalar `/`, `k / A`).
  Cells at n = 1024 (ms, NumPy in brackets): rdiv_scalar complex64 unit vector scaled 7.5 -> 1.5
  (2.3), vector conj 6.9 -> 2.0 (7.4), dense scaled 2.8 (8.0). The test found an older
  difference: complex `A / 2` was the view `A * 0.5`, whose zero signs differ from Smith's
  quotient ((-0 + 0j) / 2 is +0 + 0j in NumPy, -0 + 0j as the product); complex `/ k` is now
  always computed (complex64 dense / 2 at n = 1024 0.23 ms, NumPy 3.2), real dtypes keep the
  view. Lazy Evaluation.md says so. Test: `test_complex_division_is_smiths_method_without_branches`
  (every pair of special parts: signed zeros, infinities, NaN, tiny and huge; random values in
  both orders; views; the zero signs compared). Gates: engine + blockmatrix 7,377 passed /
  7 skipped, lazy off 7,322 / 62, atlas 48, ruff, stub, mkdocs clean.
- **Morning timing rerun (cut short at the maintainer's morning message).** add ... eq (14 of
  43 ops) re-timed on 8c3644a; the other ops keep the handover run's rows. TIMING.md: every
  fast-tier median passes; 117 cells below 0.5x (127 at the handover), an upper bound: the
  rows not re-timed predate fixes the cell tool measures above the floor (ge_scalar scaled,
  antisymmetric compares, conjugated triangle products, complex rdiv_scalar). By dtype: int8
  32, complex64 30, float32 21, bool 8 (none in the gated ops), float64 7, int16 7, int32 5,
  int64 5, complex128 2. The Windows run (`--tag win`) is the next full count.

## Session 15 (2026-12-04, day, Windows): the Windows build, item 4(d), the out-of-core reruns
- **The Windows build of the night's engine.** 8c3644a still did not compile under MSVC:
  `true_divide` (ScalarUtils.hpp) had a variable named `small`, the Windows SDK macro
  (CLAUDE.md's rule), C2760 in bind_core.cpp. Renamed (edd2eed); CI green on Linux and Windows.
- **Item 4(d), part 1: reading counts as pressure, opened files are covered.** Windows-only
  behaviour: MemoryMapper registers copy-on-write mappings (opened files) with the write-behind
  too (`writable = false`: nothing to flush, pages are only released). Scans of the saved
  62.5 GB causal matrix opened from its file (row sums, then `D @ v` products; scratch script):
  before 41.9 / 71.4 / 70.7 s a pass with the available memory at 0.0-0.1 GB; with the release
  26.5 (the cache still held the file's start) / 36.5 / 36.0 s, available >= 19 GB.
- **Item 4(d), part 2: the resident part.** Each registered view keeps its first bytes out of
  the release: min(view, 3/4 of (available - 2 x reserve) at registration, less earlier views'
  parts); halved while the available memory is below the reserve; never grows. Not locked (no
  SetProcessWorkingSetSizeEx / VirtualLock: the pages stay in the working set because nothing
  trims them while the machine has memory, which the release of the rest guarantees). Same
  scans: 15.8 GB resident, 26.6 / 25.5 / 26.3 / 25.8 s a pass, available >= 6.9 GB.
  `_set_io_hints(write_behind, read_ahead, resident)`, `_resident_bytes()` for measurements.
  Linux: unchanged (the page cache reclaims clean file pages itself; glibc's
  posix_madvise(DONTNEED) is a no-op; mlock would need RLIMIT_MEMLOCK raised from its 64 KiB -
  8 MiB default: the gap, recorded in Out of Core.md, not built around).
  Test: `test_opened_file_pages_are_released_and_values_kept`.
- **The n = 10^6 rerun** (`benchmarks/out_of_core.py`, 26.0 GB available at the start; in
  brackets session 13): sprinkle 198 s (223), relation count 26.4 (36), row sums 24.4 (31),
  longest chain 28.8 (34), layers 28.8 (34), top-10 Pauli-Jordan 747 s with 31 products (1,137
  s, 36 products: m = 21 then, the default m = 30 now), peak private 1.58 GB. 24.1 s a product.
- **The n = 200,000 rerun** (all rows): sprinkle 3.7 s, links 20.6 s (27), `C @ C` into the
  76.8 GB int32 file 769 s (1,023, which overlapped a disk scan), top-10 11.2 s (19; 31
  products); the available memory never below 8.2 GB over the whole run.
- **Item 6, the first Windows timing run** (`python -m tests.atlas.timing --tag win`, 62 min,
  TIMING_WIN.md; the report was not written: `open(..., "w")` is cp1252 on Windows and the
  page has a "≥"; timing.py and report.py now write UTF-8, the page was rendered from the saved
  rows). 9,063 fast-tier cells: 2 medians below 0.9 (solve 0.48, diagonal 0.72), 293 cells
  below 0.5: solve 95, min 48, max 48, diagonal 46, ge_scalar 37, trace 15, eq 2, lt 2. None of
  Linux's packed matvec / vecmat or int8 / int16 cells: those lists are per machine.
- **solve: OpenBLAS's threaded LU.** `pc.solve` at n = 384 float64 4.4 ms, NumPy 1.4. ?getrf of
  scipy-openblas 0.3.34 by thread count (ms; 1 / 2 / 4 / 10 / 20 threads): n = 256 0.48 / 0.63
  / 0.95 / 1.62 / 1.56; 384 1.42 / 1.41 / 1.66 / 4.37 / 6.29; 512 2.93 / 2.40 / 2.47 / 5.55 /
  11.9; 768 8.0 / 5.8 / 4.8 / - / 8.3; 1024 17.3 / 11.6 / 9.8 / 11.4 / 23.5; 1536 52 / 33 / 24
  / - / 21.5; 2048 118 / 72 / 50 / - / 50; 4096 900 / 505 / 319 / - / 288. NumPy's OpenBLAS
  (0.3.30) takes the same time at every count (serial at these sizes). Lowering the count
  around the call fixed it (1.37 ms) but breaks `test_6_2_blas_thread_count_is_set_once`: the
  count is process-wide and another Python thread may be inside OpenBLAS (F-014). Dropped.
  Instead the LU is the engine's now (`src/compute/cpu/LuFactor.hpp`): LAPACK ?getrf2's
  recursion on ?trsm / ?gemm, column panels of 16 factored directly, ?getrf's pivots and
  result; solve (so inv), det / slogdet and lu use it, the LAPACKE_?getrf declarations are
  gone. Found on the way: ?trsm threads any triangle of order >= 8 and a 32 x 32 solve cost
  tens of us (n = 64 at 0.4x NumPy), so triangles up to order 64 (32 for complex: the loop is
  not vectorized for complex products) are solved by a loop. `solve`, nrhs = 1, ms (NumPy):
  float64 n = 32 0.010 (0.014), 64 0.029 (0.032), 128 0.127 (0.108), 256 0.58 (0.54), 384 1.49
  (1.52), 512 2.67 (3.11), 768 5.75 (8.29), 1024 12.8 (18.3), 2048 56.5 (146), 4096 307
  (1,016); before at 10 threads: 384 4.37, 768 8.3, 1024 11.4, 2048 50, 4096 288. complex64:
  64 0.064 (0.061), 128 0.33 (0.26), 256 1.21 (1.80), 1024 22.8 (62.6); complex128 96-192 at
  0.64-0.77x, the lowest left. Kernel traces renamed (cpu.solve.lu_trsm, cpu.det.lu, cpu.lu).
  The 4-core VM could not show any of it. Test: `test_recursive_lu_factors_as_getrf`.
- **min / max of floats under MSVC.** The `omp simd` reduction loop of minmax_span stays scalar
  (0.9 ns an element; integer dtypes vectorize): float32 max of 2^20 0.86 ms, NumPy 0.08.
  `minmax_span_lanes` (Reductions.cpp, MSVC only): the same selects as MINPS / MAXPS over SSE2
  or AVX lanes (AVX intrinsics need no /arch switch under MSVC; chosen at run time), two
  accumulators, the nan test unchanged. float32 2^16 / 2^20: 0.059 -> 0.010, 0.864 -> 0.080 ms
  (NumPy 0.006, 0.078); float64 0.058 -> 0.015 at 2^16. Test:
  `test_float_extremes_over_lanes_match_numpy`.
- **Re-timed (solve min max inv det slogdet):** solve median 1.14, 0 cells; min 0; max 4
  (complex128 triangles at 0.46-0.49). Windows now: 1 median below 0.9 (diagonal 0.72), 106
  cells below 0.5: diagonal 46, ge_scalar 37, trace 15, max 4, eq 2, lt 2.
- **What is left on Windows, measured, not changed.** (1) Per-call cost: 4-element operands,
  PyCauset / NumPy us: v + v 2.9 / 0.4, m + m 2.7 / 0.4, m * 2.0 1.4 / 0.6 (Linux VM: 1.1,
  1.0, 0.6). A native call that does nothing 0.22 us, `m.T` 1.0, `m.copy()` 3.2,
  `pc.diagonal(m)` 2.3, `pc.trace(m)` 1.0-1.1; the same for every dtype (uint8 v + v 6.4, bool
  5.4); not lazy evaluation, the thread count, the I/O hints, or C++ exceptions (a vectored
  handler counted 0 per call). It is in creating and dispatching on the result object;
  suspects, unconfirmed: MSVC's dynamic_cast (322 sites; a failed cast compares decorated
  names), pybind11's polymorphic return casts. Needs a sampling profile of a RelWithDebInfo
  build (VSDiagnostics.exe is installed with the Build Tools). It decides diagonal (5-15 us
  calls against NumPy's 4) and trace (11-12 us for complex views against 6). (2) Complex
  views read a value at a time: diagonal of a scaled complex64 matrix 14 us (plain 7-8),
  trace of conj 11 (plain 4). (3) ge_scalar of complex structured or transposed operands goes
  through the general wide-tile kernel (complex128 at n = 1024: diagonal 6.0 ms, triangular
  conj 6.4, dense.T 5.1, identity 2.5; NumPy 1.2-1.5; dense plain 0.25): the scalar fast paths
  exclude complex dtypes. (4) float32 `(2.5 * T) == k` / `< k` of triangles 0.73-0.81 ms
  (NumPy 0.29-0.31).
- **A sampling profiler for Windows** (`tools/win_sampler.py`): a second process suspends the
  main thread every 2 ms and walks its stack with dbghelp (inside the process the sampler only
  sees the GIL wait). With PDBs from a second build directory (`/Zi`, `/DEBUG /OPT:REF /OPT:ICF`:
  Release code) it names the engine's functions. It settled the leads above:
- **Per-call cost, part 1: GetSystemInfo on every new storage.** `MemoryMapper::open_file` asked
  the allocation granularity each time, RAM storage included: two system calls, 16% of `v + v`
  on 4-element vectors. Read once now. us per call, before -> after: v + v 2.77 -> 2.23,
  m.copy() 3.16 -> 2.67, diagonal(m) 2.32 -> 1.84. What is left of `v + v` by leaf: the Windows
  heap ~25% (RtlSizeHeap inside RtlAllocateHeap, RtlFreeHeap: ~10 small allocations a call),
  pybind11's type lookups ~9% (`_std_type_info_hash`: MSVC hashes the type's name), Python
  itself ~17%; `__RTDynamicCast` 1% (not the cause guessed above). Linux VM: 1.1 us.
- **The view rule was a call per element under MSVC.** `logical_span` (ViewReadKernels.hpp)
  relies on `__attribute__((flatten))`, which MSVC does not have: `view_value` was 41-47% of a
  complex diagonal / trace under a factor or conjugation, its caller another 25%. `view_value`
  and `complex_view` are `__forceinline` under MSVC only (`PYCAUSET_VIEW_INLINE`), and complex
  spans go through `view_values` (the factor's case decided once). Build 224 s and core DLL
  87.16 MB, both unchanged. us (NumPy): diagonal of 2.5 * complex64 14 -> 7 (4), complex128
  trace of conj 11 -> 5-6 (6), float64 diagonals 5 -> 4 (4).
- **Complex scalar comparisons.** `X.T >= k` of a complex dense matrix is `(X >= k).T` (it was
  written out transposed as complex128 first): complex128 n = 1024 5.1 -> 0.25 ms (NumPy 1.45).
  A complex diagonal or identity against a scalar is compared on its diagonal
  (`compare_structured_scalar`'s diagonal case took real dtypes only): 6.0 / 2.5 -> 0.02 ms
  (NumPy 1.2). Test: `test_complex_views_and_scalar_compares_match_numpy`. Left: complex packed
  matrices (triangular, Hermitian, symmetric, antisymmetric) under conj / T / a factor against
  a scalar, 4.4-6.5 ms (NumPy 1.3-1.5): the view is written out dense first (profile: the
  mirrored half gathered by columns 20%, the view 11%, the compare 23%, the calling thread
  yielding for the pool 33%); the plain ones take convert.packed_dense, 0.8-1.2 ms.

- **The second full Windows timing run** (on 59b1b20, 61 minutes): 14,356 cells, 1,342 below
  0.9x (Linux VM: 2,808), **1 operation below the median (`diagonal`, 0.87), 33 cells below
  0.5x** of 9,063 fast-tier cells (293 in the first run, 106 after the LU and min / max): 15
  `ge_scalar` (complex packed matrices under a view, above), 14 `diagonal` (2.0-14 us a call,
  NumPy 3.7: the per-call cost; complex64 identity under conj 14 us), 2 + 2 float32 `eq` / `lt`
  of scaled triangles. `solve` median 1.39, lowest median after `diagonal`: `eig` 1.16. No
  int8 / int16 cell and no packed matrix-vector cell below 0.5x (the Linux VM's two groups);
  products of the symmetric family median 1.03 (min 0.78). The 45 errors are singular and
  not-positive-definite inputs, the same as on Linux.
- **Linux CI was red from 06e65c7 to 59b1b20** (seen only at the end of the session: CI was
  checked on the first push alone). The 4(d) test asserted a resident part for an opened file;
  off Windows opened files are not registered. And the code gave file-backed results a
  resident part there, against Out of Core.md (the page cache decides on Linux; never measured):
  `resident_share` is 0 off Windows, the test asserts each platform's case. The macOS job
  (information only) still times out between test_linalg_views and test_matmul_rules: the test
  step has `faulthandler_timeout=240`, so the log names the test.
- **Kernel scratch buffers from the memory pool (Windows).** A kernel that reads a structured
  operand a tile of rows at a time took each tile's buffer with `new[]`. The Windows heap gives
  back the pages of a freed block of 128 KiB or more. Allocate, write, free (us; the write
  alone): 64 KiB 2.4 (1.7), 128 KiB 33 (2.7), 256 KiB 12 (4.7), 1 MiB 202 (18); two blocks
  alive, as a comparison's tile: 59 / 32 / 419. So `T == U` of two 1024 x 1024 float32 triangles
  took 0.2 to 1.1 ms: 200 runs min 0.87 / median 1.11 for the first pair of a process, later
  pairs min 0.22 / median 0.35-0.65; the atlas cell 0.19 ms inside the full run and 0.92 in a
  fresh process (so TIMING_WIN.md's numbers for these cells were the lucky mode).
  `core::PoolScratch<T>` (BufferPool.hpp) takes the buffer from the pool and returns it: the
  comparisons' three tile paths, the typed row reader (`fill_rows`) and the scalar kernel's tile
  path. After: min 0.17 / median 0.20 / p90 0.23 for every pair (float64 0.22 / 0.25 / 0.28).
  Test: `test_tile_buffers_come_from_the_memory_pool`. Buffers under 128 KiB stay on the heap
  (1.5-2.4 us a cycle). Other `new[]` / `std::vector` tile buffers were not looked at (Bitwise,
  CpuElementwiseKernels, Reductions' 4K-element tiles are below the threshold).
- **Complex packed classes against a scalar** (15 of the 33 cells below 0.5x). `convert` wrote a
  packed class out through its block copy (`convert.packed_dense`) only when it had no view; a
  complex one under a finite factor or a conjugation is now copied the same way and the view
  applied to the copy in place (`view_values`; a non-finite factor keeps the general path: a
  structural zero stays 0 there, a stored zero times inf is nan; an antisymmetric diagonal is
  set back to +0, the readers' rule, which four signed-zero tests caught). And the general comparison
  kernel reads a complex64 operand as complex64 (`with_read`; `cmp` widens each value) and no
  longer as a complex128 copy. A first version (copy, then the dense kernel's view pass into a
  second buffer) reached only 3.1-3.4 ms: a fresh 16 MB buffer costs ~1 ms of page faults.
  ms at n = 1024 (NumPy): complex128 `H.conj() >= k` 2.8-5.0 -> 1.15-1.8 (1.3-1.45); complex64
  packed under a view 3.4-3.6 -> 0.46-0.56 (1.2-1.3), plain packed 1.1-1.3 -> 0.37-0.42, plain
  dense 0.79 -> 0.24, dense conj 0.80 -> 0.50. Test:
  `test_packed_classes_under_views_write_out_as_numpy`.
- **Two float operands under real factors** (`2.5 * T == 2.5 * U`, `<`: the 4 float32 cells,
  float64 at 0.6x): the same-dtype tile path took operands without a factor only; float storage
  under real, finite factors is read the same way and the view rule applied per element (two
  dense operands in their storage layout keep the in-place rule: 0.14-0.16 ms). float32
  triangles 0.71-0.82 -> 0.21 ms (NumPy 0.28), float64 0.74-0.83 -> 0.25 (0.51). Test:
  `test_scaled_float_operands_compare_from_stored_values`.
- **`diagonal`.** An identity's diagonal is one value (it was get() and the view rule per
  element), and the wide values of a narrow dtype go through a stack buffer of up to 2048
  values and, complex64, a flat conversion loop. us at n = 1024, before -> after (NumPy's
  `diagonal(a).copy()` 1.8-3.0, its view 0.65): identity float64 3.7 -> 1.9, int8 5.6 -> 2.4,
  complex64 7.6 -> 4.1 (under conj 14 -> 5), complex128 6.0 -> 3.1; dense float32 3.96 -> 3.64,
  bool 4.11 -> 3.52, complex64 5.63 -> 4.88. An empty call (identity float64) is 1.9 us: the
  per-call cost above is what is left. Test: `test_identity_diagonals_are_one_value`.
- **The third full Windows timing run** (the engine of 11e4728, TIMING_WIN.md): no operation
  below the median (`diagonal` 0.87 -> 0.92) and **6 cells below 0.5x** of 9,063 (33 in the
  second run, 293 in the first); 14,356 cells timed, 1,246 below 0.9 (1,342). The six are all
  at 0.46-0.50: `diagonal` of a bool triangle / strict triangle / causal matrix under a float
  factor (7.6-7.8 us, NumPy 3.6-3.8), `diagonal` of a complex64 Hermitian matrix and triangle
  under a float factor (7.0 us, NumPy 3.5), and `matvec` of a complex64 skew-Hermitian matrix
  (0.207 ms, NumPy 0.103). Next to them 19 cells at 0.50-0.55 (11 `diagonal`, mostly complex64
  packed classes under a view at 6.6-7.2 us; the complex64 symmetric family's `matvec` at
  0.52-0.55), which will change sides from run to run: the work list is those groups, not the
  six. The complex symmetric family's matrix-vector product takes 0.20-0.21 ms for complex64
  and complex128 alike (the real one 0.07, a complex triangle 0.09): the complex form of the
  fused gather + scatter loop (CpuSolverMatvec.cpp) stays scalar under MSVC.
- **Windows CI red on 11e4728: an internal compiler error.** CI's Windows runner compiles with
  VS 18 (MSVC 14.52). The tile loop of `compare_kernels`' same-dtype path, changed in 11e4728,
  crashed it (C1001 in msc1.cpp, reported at the function's first line; the instantiation
  context named the operator lambda inside the dtype lambda, for int8). VS 2022's 19.44, this
  machine's build, compiled it, so the local gates were green. Reproduced here with the VS 18
  Build Tools (14.51; one unit, 8 s). The loop is now a function template,
  `compare_same_tiles<T>` (CLAUDE.md's rule for MSVC and lambdas nested in generic lambdas);
  a full build with the VS 18 toolset into `build/win_msvc18` (4 min) has no other failure.
  No test can hold a compiler crash: the Windows CI job is the guard, and CLAUDE.md now says
  to compile with VS 18 after a change to a kernel header. The push also cancelled the
  sanitizer run of 4b3225e (a newer push cancels the run in progress), so no sanitizer run has
  finished since 59b1b20.
- **The complex packed matrix-vector product over lanes (MSVC).** `fused4_complex`
  (CpuSolverMatvec.cpp: four stored rows a step, the gather and the scatter of the symmetric
  family in one pass) is vectorized by GCC / Clang (`omp simd`, an AVX2 copy); MSVC left it
  scalar: 0.20-0.21 ms for a complex64 or complex128 symmetric-family matrix times a vector at
  n = 1024 (NumPy's gemv 0.10-0.14, the real kernel 0.07). `fused4_complex_lanes<L>` is the
  same loop over SSE2 or AVX lanes with the parts left interleaved (as `minmax_lanes`:
  intrinsics, chosen at run time; multiplications and additions only, no FMA). The scatter
  gives the scalar loop's values bit for bit; the gather's sums are reassociated over the
  lanes, as GCC's are. ms at n = 1024, the harness's cells: complex64 symmetric / Hermitian /
  skew-Hermitian / antisymmetric `A @ v` 0.20 -> 0.094-0.100 (0.49-0.80x -> 1.04-1.53x over
  the four views), complex128 0.21 -> 0.112-0.121 (1.10-1.80x); complex triangles 0.09 ->
  0.05-0.06 plain (2.2x); `v @ A` complex64 0.22 -> 0.107-0.113 (0.94-1.38x), complex128 0.23
  -> 0.121-0.134. The SSE2 lanes, built once with the choice forced: the test passes,
  complex64 0.113, complex128 0.153. Test:
  `test_complex_packed_matvec_matches_numpy_at_every_length` (integer-valued operands: equal
  whatever the order of the lanes).
- **`diagonal` of bit storage: the value by table.** The atlas's cell is `diagonal(x, 1)`. The
  bit readers (bit matrices and triangles, views over causal bits, closures) chose each value
  with a select on its bit, which MSVC compiled as a branch: on random bits half of them are
  mispredicted. `diagonal(2.5 * C, 1)` at n = 1024: 7.4 us on random bits, 4.1 on equal bits
  (NumPy 3.7). A two-entry table indexed by the bit, and the tests that are the same along a
  diagonal (outside the stored region, the shift's diagonal, the bit position) made once: the
  harness's bool triangle / strict triangle / causal cells under a float factor 7.6-7.8 ->
  3.4-3.7 us (0.46-0.49x -> 0.97-1.09x). Found by comparing the harness's operand with an
  empty one after two wrong guesses (the lazy view's cost, a per-call cost).
  Test: `test_bit_diagonals_are_read_by_table_at_every_offset`.
- **`diagonal` of complex64 in complex64.** The diagonal reader had three result types (int64,
  float64, complex128); a complex64 diagonal was read as complex128 into a stack buffer and
  narrowed, and under a view gathered into a heap buffer first. `read_diagonal` has a
  complex64 overload (the reader template with W = complex64: every value still through the
  view rule in complex128, rounded once), and complex storage read in its own type is
  gathered into the result and the rule applied there in place (complex128 too). us at
  n = 1024, the harness's cells (NumPy 3.4-4.1): complex64 packed classes plain 5.8-6.2 ->
  3.9-4.2, under a view 6.5-7.2 -> 4.6-5.4 (0.49-0.54x -> 0.67-0.81x); dense 5.2 -> 3.6, under
  a factor 6.4 -> 4.9; diagonal and identity classes 4.3-4.9 -> 2.5-2.6; complex128 packed
  under a view 6.0-6.6 -> 5.3-5.9. Test: `test_complex64_diagonals_are_read_as_complex64`
  (against the export, bit for bit, non-integer values).
- **The Windows speed gate passes.** `python -m tests.atlas.timing --tag win diagonal matvec
  vecmat` on the three fixes replaced those operations' rows: **no operation below the median
  (lowest `diagonal` 0.97), no fast-tier cell below 0.5x** of 9,063; 1,179 of 14,356 cells
  below 0.9 (1,246). The other operations' rows are the full run on 11e4728 (their kernels
  are unchanged since; the comparison tile loop moved into a function template). The cells
  nearest the floor, which a rerun could move: `diagonal(A.T, 1)` of an int8 antisymmetric
  matrix 0.52 (6.3 us, NumPy 3.3; int16 / int32 / int64 0.56-0.62: the integer view rule per
  element under the factor -1) and `eigvals` of a bool identity under a float factor 0.52
  (1.31 ms, NumPy 0.69, n = 384); then int8 antisymmetric `eq` / `lt` 0.56-0.61 and int64
  `max` of triangles and symmetric matrices 0.60-0.62. 8 cells below 0.6, 60 below 0.7.
- **The causal-set workloads rerun on the Windows machine** (`benchmarks/causal.py --n 2000
  8000 20000 --eig-n 1000 3000`, the engine of f7efa2a, 11 minutes): 42 rows, none below
  NumPy, geometric mean 19x. BENCHMARKS.md's table is this run. Against the 2026-12-03 table:
  links 70 / 194 / 340x -> 84 / 317 / 528x, relation count 1.4 / 17 / 25x -> 1.9 / 24 / 24x,
  `iD @ v` 1.9 / 9.6x -> 2.1 / 11x, top-20 Krylov 2.0 / 19x -> 2.8 / 17x; sprinkle (129 /
  290 / 341x), `C @ C` (20 / 36 / 37x), 3-chains (14 / 16 / 12x), row sums, chains and layers
  within the run-to-run spread of the NumPy side. The README's range for the order rows was
  10-340x: 10-500x now (lowest 11.6x, 3-chains at n = 20,000; highest 528x, links).
- **`eigvals` of a diagonal or identity matrix checks only its diagonal.** The structure rule
  (the eigenvalues are the diagonal) first scanned every row of a float or complex matrix for
  an inf or nan, as the dense solve raises for one: n row reads, 0.64-1.3 ms at n = 384 (NumPy
  0.5-0.9; the integer classes, which skip the scan, 3 us). A diagonal or identity matrix has
  no other elements than its diagonal's (the off-diagonal zeros are structural: 0 under a
  finite factor, and a non-finite factor is refused before), so the diagonal just read is
  what is checked; a triangle keeps the scan. 5-6 us (130-370x NumPy), ~50 cells. Test:
  `test_eigvals_of_diagonal_classes_check_only_their_diagonal`.
- **A bool identity under a scalar op keeps a diagonal.** The scalar kernel's identity rule
  (an op that keeps zeros and is not a factor view gives a diagonal of n values) listed every
  dtype but bool: `pc.identity(n, dtype=bool) * 2.5` was a dense n x n float64 matrix, and
  everything after it worked on that (`eigvals` 1.3 ms at n = 384, the cell at 0.52x). One
  line; `I * 2.5`, `I / 2`, `I * (1 + 2j)` of a bool identity are DiagonalMatrix now (5 us for
  `eigvals`). Test: `test_bool_identity_scalar_ops_keep_a_diagonal`.
- **Integer storage under an integer factor: the case decided once per span.** The typed
  reader's span form applied the integer rule per element, the factor's test included (MSVC
  does not hoist it): 1.5 ns an element. `diagonal(x, 1)` at n = 1024, us before -> after
  (plain 4.0-4.1; float64 under a factor 4.0-4.2 either way): int8 antisymmetric `A.T` 5.6 ->
  4.4, `3 * A` 5.6 -> 4.5; int32 5.7 -> 4.4; int64 5.2 -> 4.1 (the cells at 0.52-0.62x of
  the last table: ~0.75x). `int_factor_value` is the one statement of the rule, used by the
  element and the span form. Rows of integer storage under an integer factor read through
  the same span. Test: `test_integer_storage_under_integer_factors_reads_by_span`.
- **Documentation audit (maintainer asked for the state, 2026-12-04; nothing changed yet).**
  History: since the last commit before the review (046c5ab, 2026-09-03) the docs went from
  21,720 lines in 265 pages to 11,018 in 176 (135 pages deleted, 41 added); 173 of 176 pages
  were edited since 2026-11-01; by blame 49% of today's lines predate November, 44% are
  November's, 7% December's. Of 446 commits since 2026-11-01 that change engine or Python
  code, 196 (44%) also change documentation/, README or BENCHMARKS, 354 tests, 408 review/.
  Machine-checked: the Python blocks of README, the guides and 123 of 142 API pages run
  (test_doc_snippets); the 92 function pages are generated from docstrings and tested
  current; class pages name every public member; mkdocs --strict resolves links. A static
  check of 208 `pc.*` names, 227 repository paths and 477 C++ identifiers quoted in the docs
  found no dead reference in a tracked page (the hits were submodules loaded on demand and
  sentences about history). Not checked by any machine: prose.
  **Sampled prose audit** (three read-only reviewers, claims settled against code and tests;
  25 pages, chosen for old text or for being read first): 396 claims, 323 true, 46 false, 11
  stale references, 16 not settled by reading. Wrong or stale per page / claims checked:
  Matrix Guide 11 / 27, Vector Guide 7 / 21, Linear Algebra Operations 5 / 24, Numpy
  Integration 3 / 18, Causal Sets 2 / 18, Saving and Loading 2 / 11, Quickstart 2 / 14,
  Analyzing a Causal Set 1 / 12, Performance Guide 1 / 17, index.md 1 / 11, NxM Support 0 /
  14, Installation 0 / 11; Architecture 3 / 21, Codebase Structure 3 / 17, Storage Semantics
  3 / 12, Compute Architecture 2 / 19, Memory and Data 1 / 19, Container Format 1 / 14, Block
  Matrices 0 / 17; Roadmap 3 / 15, Documentation Protocol 2 / 9, NumPy Alignment Protocol 2 /
  12, Public API Contract 1 / 15, Contributing 1 / 21, Pre-alpha Policy 0 / 7.
  The items (doc line: what the code has):
  *Matrix Guide:* L13 identity "square-only" (rectangular exists); L35 points at a support
  matrix removed from DType System.md; L48 "dtype required" (default float64); L247
  "unsupported: slicing structured types" (supported, and L157-162 says so); L251 offset
  views rejected by matmul / qr / lu / inverse (tested to work for inv, matmul); L259-269
  promotion "Dense > TriangularFloat > Integer > Bit" and causal @ causal dense int32 (stays
  triangular, int8 / int16 / int32 by n); L277 dense matmul "IKJ" (BLAS gemm); L328
  `.raw_tmp` (a `.part` file); L348 class repr; L404 parallel "for N > 5000" (from 32 items);
  L410-413 "Block Gauss-Jordan", "Block Skew-Lanczos" (LU; dense zheevd).
  *Vector Guide:* L23 `native.asarray` import path (none); L46 NumPy constructors on vector
  classes (only `DenseVector(n, dtype)`); L60 "dtype must match" (it casts); L75-76 unit-vector
  arithmetic writes a dense float64 vector (proxies, own dtype); L141 transposing "creates a
  new file" (shares storage, a flag); L159-160 integer dot "128-bit accumulation" (raises past
  64 bits); L182 outer "float64" (NumPy's multiply dtype, value bounds).
  *Linear Algebra Operations:* L3, L112 "routing knobs", "device routing" (no such API); L67
  faster solves on triangular matrices (`solve_triangular` calls `solve`); L80 "`lu` factors
  square matrices" (any m x n); L120 slices of structured types are dense copies (principal
  windows keep the class); L140 offset views rejected (they pass inv, matmul, solve, pinv,
  det).
  *Numpy Integration:* L172 `np.add(pc_obj, np_obj)` converts (raises: `__array_ufunc__ =
  None`, as L58 says); L20-23 "import is one copy" (`np.ascontiguousarray` first: two for a
  non-contiguous array); L125 `npz_key` "first key" (alphabetically first). *Saving and
  Loading:* L57-62 snapshots live in the backing directory (at the given path); L43 `npz_key`.
  *Causal Sets:* L69, L71 the causal matrix is "backed by a file on disk" (RAM below the
  threshold; L75-76 says so); L47 "AVX-512/NEON popcount" (no NEON). *Analyzing:* L15 "the
  constructor already validated it" (only for a supplied `matrix=`). *Quickstart:* L14
  "PyCauset warns when it happens" (no import-time warning); L44 "int16 for n <= 32,769" on
  an n = 5 example (int8 to n = 129). *Performance Guide:* L82 `pc.last_io_trace(op)` (None
  unless `pc.set_io_trace(True)`). *index.md:* L34 "spacetimes, sprinkling, fields, plots"
  parked (sprinkling and plots are in R1).
  *Architecture:* L61-67, L71-85 results are computed when the operation runs except the bit
  views (dense and bit products are deferred too: `lazy_product`, `reordered_product`,
  LinearAlgebra.cpp; the Lazy Evaluation guide has it); L68 `PYCAUSET_LAZY=0` turns laziness
  off (only tests/conftest.py reads it; the engine's switch is `_native._set_lazy`); L41 "16
  dtypes" (15; R1.md says 16 too). *Codebase Structure:* L27 a "CPU worker" gtest (deleted);
  L33 export / API-surface tools (deleted: tests/engine/test_api_surface.py); L49-53 `A @ B`
  as always eager. *Compute Architecture:* L30 matrix-vector in CpuSolver.cpp
  (CpuSolverMatvec.cpp); L88-89 chunk `range / (threads * 4)` (`* 16`). *Memory and Data:*
  L58-63 `get_memory_threshold()` (`placement_threshold()`, a per-thread override).
  *Container Format:* L139 "Load is O(1)" (a file with derived values is hashed whole).
  *Storage Semantics:* L24 a loaded file cannot be replaced on Windows (it can:
  _internal/fs.py, test_file_replace.py); L26 block matrices "committed by directory renames"
  (the parent file's rename); L28 "Load is O(1)".
  *Roadmap:* L3-4 the working plan is PLAN.md (R1.md governs); L35-39, L57 out-of-core
  measurements, residency, eigensolver passes, readable comments as open or later (done in
  R1). *Documentation Protocol:* L42 every source file starts with a header block (not so,
  not enforced); L55 edit `docs/functions/` by hand (generated: tools/gen_api_docs.py).
  *NumPy Alignment Protocol:* L55 `axis` "future" (`sum` has it); L64 vectors are 1-D (`v.T`
  is (1, n)). *Public API Contract:* L22 internals live in a private namespace
  (`pycauset.MemoryGovernor` is public). *Contributing:* L103-109 fork and pull request (the
  process is push to `main`); it also welcomes features (feature freeze) and lists macOS.
  Not described by the internals pages at all: lazy products and pending storage, the RAM
  buffer pool, the placement extras (cgroup budget, `set_memory_reserve`), value-bounds dtype
  selection and the dtype tiers, the newer math units (Decompositions, Normaliser, Compare*,
  Conversions, ScalarKernels*, CpuSolverMatvec). Outside the docs: CHANGELOG.md says R1
  "corresponds to v0.6.1"; Quickstart and Installation lead with `pip install pycauset`,
  which is v0.7.1 of 2026-09-03 until R1 uploads. Local only (git-ignored, not in the repo):
  `documentation/dev/Agent Bootstrap.md` with 25 dead paths.
  Reading: the pages rewritten to the code in the November truth pass hold (Block Matrices,
  the container layout, NxM, most of the internals); the errors are (1) legacy paragraphs in
  three guides that the pass did not rewrite, (2) internals pages behind the features added
  after the pass, (3) project pages that disagree with R1.md / CLAUDE.md. 27 hand-written
  pages were not sampled (8 guides: User Guide, Storage and Memory, Lazy Evaluation, Advanced
  Usage, Examples, Visualization, Value Bounds, the guides' index; 12 internals pages, among
  them Out of Core, DType System, Algorithms, Build System, Warnings & Exceptions; 7 project
  pages, among them Adding Operations and Adding Types), nor the prose of the 23 class pages.
- **The fourth full Windows timing run** (the engine of ae76251, one run, 62 minutes): **PASS**,
  no operation below the median (lowest `diagonal` 0.97, then `eig` 1.17) and no fast-tier
  cell below 0.5x of 9,063; 1,160 of 14,356 cells below 0.9 (1,342 in the second run). The
  lowest cells outside the bool products: int8 antisymmetric `eq` / `lt` 0.55-0.61 (0.36 ms,
  NumPy 0.20), int64 `max` / `min` of triangles and symmetric matrices 0.60-0.62 (0.25 ms,
  NumPy 0.15); 5 cells below 0.6, 63 below 0.7. Measured with the value-range memory off, the
  stricter way (the maintainer's decision of the same day times with it on; the harness
  follows). The sanitizer run of f7efa2a (the lanes, the diagonal reader) is green.
- **The speed gate times with the value ranges remembered** (maintainer, 2026-12-04). The
  harness switched the whole derived-value cache off, so an integer operation scanned its
  operands for their range on every timed call. `derived_cache::ranges_kept()`
  (`_native._keep_value_ranges`) keeps the extremes entries alive with the cache off: results
  are still computed on every call. tests/atlas/timing.py and cell.py set it per cell, off
  for `max` and `min` (they are the scan). ms at n = 1024, first call on new data -> later
  calls (NumPy): int8 `A + B` 0.093 -> 0.046 (0.52), int16 0.152 -> 0.058 (0.64), int32 0.295
  -> 0.075 (0.96), int64 0.81 -> 0.39 (1.8); `A * 3` of int16 and wider 0.04-0.09 -> 0.005
  (an O(1) view once the range is known); `A >= 3` unchanged. One scan: 0.025-0.09 ms. Value
  Bounds.md has the cost; the report's header says how the cells are timed. TIMING_WIN.md
  (the fourth run) was measured the old way and passes; the next run on each machine uses
  the new one. Test: `test_value_ranges_stay_remembered_with_the_result_cache_off`.
  README: the differences list gains "results never share writes with their operands"
  (`diagonal` is a copy, `A.T` does not follow later writes to `A`; checked on the engine).
- **Item 3, the comparison units measured (nothing changed).** Each unit compiled alone on the
  idle machine (MSVC 19.44, the build's flags; CPU-seconds, peak memory, object size): one
  operator against a float / complex scalar (`CompareEqScalar.cpp`) 57 s, 0.80 GB, 79 MB;
  against an integer scalar (`CompareEqScalarInt.cpp`) 74 s, 0.96 GB, 100 MB; two matrices
  (`CompareEq.cpp`) 29 s, 0.46 GB, 52 MB. The 18 units together: ~960 CPU-seconds and 1.4 GB
  of object files (in the last parallel build's log they are 1,506 of 3,226 wall-seconds,
  47%: 20 jobs of 4 code-generation threads each oversubscribe the 20 threads). The same
  units with every operator enabled (`compiled_op` returning true): 338 s / 3.25 GB / 451 MB,
  482 s / 4.17 GB / 582 MB, 115 s / 1.21 GB / 272 MB: 5.9x, 6.5x and 4.0x one operator. So
  nothing is shared between operators in the scalar units (`compare_scalar` opens `with_op`
  around its whole body: every reader, tile loop and structure rule is instantiated per
  operator, dtype and scalar type), and little in the pair units. Merging units as they are
  gains nothing and breaks the 2.5 GB rule. The design that follows: the operator only in a
  row function (`row<O, T, K, At>(words, len, values, k, at)`, a few lines around
  `row_bits` and `cmp<O>`), chosen once per call from a table of six by the runtime operator
  and called per row or tile through a pointer; everything around it (readers, tiles, the
  symmetric and triangular rules, the range shortcuts of an integer scalar) compiled once
  per dtype pair. Then one unit per kind of right-hand side instead of six, about the cost
  of one of today's units each plus the row functions: an estimated 600-700 of the ~960
  CPU-seconds, and the object code with it. Speed: one indirect call per row of 1024
  elements. The atlas times and checks `eq`, `lt` and `ge_scalar`; the other three operators
  share the machinery after the change, and each row function needs its own check.

## Session 16 (2026-12-04, evening, Linux cloud VM): gates and timing on Linux, item 3

- **VM setup.** apt as NEXT.md lists after `apt-get update`; pip `pybind11==2.12.0`, the pinned
  `scipy-openblas64`, the test and docs requirements. CMake's download of pybind11 is refused
  here: configure with `-Dpybind11_DIR=$(python -m pybind11 --cmakedir)`. `tools/build.sh all`
  from scratch: 45.5 CPU-minutes. `ctest` finds no tests in this build (no gtest sources here);
  the C++ unit tests run in CI.
- **CI on 8071db0** (the handover): Linux, Windows, C++ unit tests, ruff, docs green.
- **Gates on the VM, first Linux run since session 14** (8071db0): engine + blockmatrix 7,413
  passed / 7 skipped; lazy off 7,285 / 62; atlas 48; ruff, stub, mkdocs clean.
- **Item 6, the full atlas timing on Linux** (8071db0, 43.9 min, the first with the value
  ranges remembered and session 15's kernels): every fast-tier median passes (lowest: solve
  0.92, eig 0.94, lstsq 0.97, matrix_power 0.98); **74 fast-tier cells below 0.5x** of 9,063
  (117 in session 14's table); 2,238 of 14,356 cells below 0.9 (2,808). The LU family holds on
  4 cores (inv 2.29, det and slogdet far above 1; solve's two cells are complex128
  antisymmetric `.T`). Each of the 74 timed again alone (`tests.atlas.cell`), by cause:
  - packed matrix-vector products, 36 (matvec 26, vecmat 10): real, 0.24-0.5x (complex64 and
    float32 0.25-0.3x, float64 0.4-0.5x). Not real: `matvec/int32/dense/scaled_float` 0.15,
    `matvec/complex_float32/dense/plain` 0.20 (above 0.6 alone).
  - int8 symmetric / antisymmetric comparisons, 8 (`ge_scalar` 0.25-0.5, `eq` / `lt` of
    antisymmetric pairs 0.35-0.42): real.
  - `invert` int8, 4 (0.38-0.46); `outer` int8, 4 (0.39-0.43); `add` bool, 3 (0.37-0.47);
    `max` / `min` int8, 6 (0.46-0.55: 24 us against 12); `norm` under a factor, 7 (0.38-0.59):
    real, all of them tens of microseconds against NumPy at memory speed.
  - `solve` / `det` complex128 antisymmetric `.T`, 3 (0.46-0.53): real, at the floor.
  - noise of the run: `cholesky/float64/symmetric/plain` (0.22 in the run, 1.72 alone),
    `div/float32/antisymmetric/T`, `sum/complex_float32/hermitian/scaled_float`.
- **Item 3: the comparison units, the operator only in the row functions.** As designed in
  session 15's entry. `CompareKernels.hpp`: `with_op` and `compiled_op` are gone; the operator
  is a template argument of `scalar_row` (values of a row against k, the view's factor and
  the antisymmetric mirror as template arguments too), `pair_row`, `view_pair_row`,
  `bits_row`, `sym_pair_upper_row`; `*_row_fn(op, ...)` picks one per call; single values go
  through `cmp_rt`. The loops that lived in operator lambdas are function templates
  (`symmetric_scalar`, `dense_scalar`, `triangle_scalar_rows`, `symmetric_pair_rows`,
  `compare_rows`, `compare_view_rows`), which is also what CLAUDE.md's MSVC rule asks for. The
  symmetric scalar kernel's first, partial word is computed from bit 0 by the row function and
  shifted into place (it was a bit loop per operator). Units: `ComparePair.cpp`,
  `CompareScalar.cpp`, `CompareScalarInt.cpp` replace 18. Measured with GCC 13 on the VM, one
  unit at a time: before, one operator 33 / 71 / 90 CPU-seconds, 1.2 / 2.2 / 3.3 GB (the
  integer-scalar unit was over the 2.5 GB rule), 4.0 / 10.0 / 12.9 MB of objects, so ~1,160
  CPU-seconds and 161 MB for the six; after, 38 / 55 / 60 CPU-seconds, 1.3 / 1.9 / 2.0 GB,
  16.5 MB. **About 1,000 of the VM's ~2,700 CPU-seconds of a clean build**; the stripped core
  library 112.7 -> 68.7 MB. Speed: `eq`, `lt`, `ge_scalar` timed again, medians 2.79 / 2.81 /
  2.58 (2.51 / 3.05 / 2.57 before: within the run's noise), the same cells below 0.5x.
  Test: `test_every_comparison_operator_through_every_row_kernel` (all six operators through
  each of the 15 kernel traces). Docs: Build System.md ("An operator in the row function"),
  CLAUDE.md (the rule). MSVC: not compiled here; the Windows CI job is its check.
- **Sanitizers: 8071db0 green** (the run the handover started; finished before this session's
  first push).
- **Item 6, the packed matrix-vector cells, measured; nothing changed.** The VM's CPU is a
  Sapphire Rapids Xeon: AVX-512 (NumPy reports X86_V4, AVX512_SPR; its OpenBLAS runs 512-bit
  kernels), 2 MB of L2 per core. Symmetric `S @ v` against NumPy's dense gemv, best of 400,
  microseconds (packed on 1 / 4 threads, NumPy):
  float32 n = 512: 18 / 18, 10-14; n = 1024: 73-82 / 48, 14-30; n = 2048: 320-390 / 130-146,
  169; n = 4096: 1,240-1,470 / 370-390, 690.
  float64 n = 1024: 160-220 / 75-79, 41; n = 2048: 610 / 220, 335; n = 4096: 2,450-2,880 /
  690-760, 1,440.
  complex64 n = 1024: 363 / 191, 48; n = 2048: 1,240 / 461, 345; n = 4096: 4,410 / 1,333, 1,650.
  So the atlas's n = 1024 is NumPy's best case here (float32 sgemv: 0.014 ns per element from
  n = 724 to 1200, threaded, each thread's part in its own L2; 0.040 at n = 2048), and the
  packed kernel is ahead from n = 2048 for real dtypes (1.2-1.9x) and from n = 4096 for
  complex64. **Tried, as the handover asked: `target("avx2,fma")` and AVX-512 copies of
  `fused4_real` / `fused4_complex`** (the same bodies, contraction on in those functions; the
  512-bit code checked in the disassembly): complex64 20-35% faster at every size (n = 1024
  191 -> 151, n = 4096 1,333 -> 1,070), real dtypes unchanged within the noise; no cell crosses
  0.5x. Not kept (R1 first: it closes nothing and changes last digits). gdb samples of the
  float32 kernel on one thread: 69% in the four-row loop, 14% in the driver (the groups'
  corners), 5% in the merge of the chunk buffers; why a loop of 8 multiplies and 8 adds per
  32 elements does not gain from fusing or widening is not explained (no `perf` on the VM).
  The other real groups (int8 comparisons, `invert`, `outer`, `max` / `min`, `add` of bools,
  `norm` under a factor: ~35 cells, 25-300 us a call) are operations where NumPy's own loops
  run at memory speed with AVX-512 here (`max` of 2^20 int8: 12 us, 87 GB/s on one thread)
  and PyCauset's are SSE2 / AVX2 on four threads; none of them is below 0.5x on the Windows
  machine (AVX2, TIMING_WIN.md). Put to the maintainer: an exception for this CPU class, or
  AVX-512 copies of those kernels (after R1 by the feature freeze, unless decided otherwise).
- **Workloads on Linux** (`benchmarks/causal.py --n 2000 8000 20000 --eig-n 1000 3000`, 9.6
  min; BENCHMARKS.md has the table): 42 rows, geometric mean 10.5x, 38 ahead of NumPy. Order
  rows all ahead (sprinkle 92-328x, links 85-230x, `C @ C` 9-19x, chains / layers 12-30x).
  Below parity: `eigvalsh` complex128 at n = 1000 (0.88-0.92 in the script's single runs;
  best of 4 with the cache off 95.6 ms against NumPy's 92.9, the same `?heevd`),
  `eigvals_skew` (0.85-0.88 at n = 1000, 0.91-0.96 at 3000: 106 ms against 93), and `iD @ v`
  at n = 1000 (0.42-0.70; 2.6-3.0x at n = 3000). complex64 spectra 1.8-2.2x. Nothing changed
  for them (the real skew solver is after R1).
- **Item 7(b) started: 23 of the audit's 57 claims corrected** (Matrix Guide 11, Vector Guide
  7, Linear Algebra Operations 5), each checked by running it first (rectangular identity,
  `zeros` defaults to float64, causal @ causal is an int8 / int16 / int32 triangle, offset
  views pass inv / matmul / qr / lu, `lu` of a 3 x 5 matrix, the `.part` staging file, vector
  casts, `v.T` shares storage, integer dot raises past 64 bits, outer's dtypes,
  `solve_triangular` is `solve`'s answer). The doc-snippet tests and mkdocs --strict pass.
- **CI on 5280d02 (the comparison units): green on Linux and Windows.** The Windows job
  (VS 18) compiled the new `CompareKernels.hpp` and passed; `wheels.yml` built and tested the
  Linux and Windows wheels; the C++ unit tests, ruff and docs passed; macOS failed in its tests
  as on every run (out of R1). **Sanitizers on 5280d02: green, in 57 minutes** (21:47-22:44
  UTC) where the run on 8071db0 took 92: the comparison units were a third of its build. With
  that R1's Correct box holds on the last engine commit.
- **Where CI's time goes** (the jobs of the runs on 8071db0, seconds): sanitizers 4,389
  building and 1,317 testing; the Linux test job 700-1,084 building; the C++ unit tests 990
  building; wheels 1,116-1,306 a platform. Every job compiled the whole engine from nothing,
  and a push of prose started (and cancelled) the sanitizer run. Changed in the workflows:
  a compiler cache (ccache, `hendrikmuhs/ccache-action`) for the three Linux builds
  (sanitizers, the Linux test job, the C++ unit tests), with pip's build isolation off and a
  fixed `SKBUILD_BUILD_DIR` there so paths repeat between runs; and `paths-ignore` on
  `asan.yml`'s push trigger (`review/**`, `documentation/**`, `**.md`, `mkdocs.yml`,
  `requirements-docs.txt`, `overrides/**`), so a prose-only push starts no sanitizer run and
  cancels none. Windows and macOS build as before (MSVC needs sccache; not tried). What it
  saves is read from the first runs after it.
- **Item 7(b) finished: all 57 audited claims corrected**, each checked against the engine or
  by running it. After the first 23: Numpy Integration (3: `np.add(pc_obj, np_obj)` raises;
  import copies twice for a non-contiguous array; `npz_key` is the alphabetically first),
  Saving and Loading (2), Causal Sets (2), Analyzing a Causal Set (1), Quickstart (2: no
  import-time warning; `C @ C` is int8 to n = 129), Performance Guide (1: `pc.last_io_trace`
  needs `pc.set_io_trace(True)`), index.md (1); Architecture (3: deferred products and the
  lazy switch described from `plan_lazy_product` / `lazy_product` / `reordered_product`;
  `_set_lazy(False)` also turns integer factor views off, float factor views, transposes and
  slices stay; 15 dtypes, not 16: also corrected in R1.md), Codebase Structure (3, and its
  `math/` and `tools/` rows brought up to the units that exist), Compute Architecture (2,
  plus the MSVC lane kernels and the pool scratch buffers session 15 left behind), Memory and
  Data (1, plus the cgroup budget, the per-thread threshold and a section on the RAM buffer
  pool), Container Format (1) and Storage Semantics (3: load reads the payload once when the
  file carries derived values; a mapped file is replaced on Windows by a POSIX rename; block
  matrices commit by the parent file's rename), Roadmap (3: R1.md governs; what is done and
  open as of today; the after-R1 list), Documentation Protocol (2), NumPy Alignment Protocol
  (2: `sum` has `axis`, `max(axis=0)` raises TypeError; `v.T` is `(1, n)`), Public API
  Contract (1: `pycauset.MemoryGovernor` resolves through `__getattr__`, kept out of
  `__all__`), Contributing (1: push to `main`, pull requests from forks, the feature freeze,
  macOS not supported). Of part (d), done with it: lazy products, the buffer pool, placement
  extras, the newer math units' names. Open in (d): value-bounds dtype selection and the
  tiers on an internals page (DType System.md to be checked), `Normaliser` and `Decompositions`
  beyond a name.
- **Two decisions from the maintainer (2026-12-04, night; R1.md §8).** (1) The Linux cells
  below the floor on an AVX-512 CPU are accepted: no AVX-512 kernels before R1, one short
  mention in the docs (Performance Guide), the kernels on the after-R1 list. The timing gate
  (`tests/atlas/timing.py`) lists those cells as exceptions when NumPy reports AVX-512F
  (`_avx512_exception`: packed `matvec` / `vecmat`, `norm`, and the int8 / bool row loops of the
  comparisons, `~`, `outer`, `max` / `min`, `add`); on a CPU without AVX-512 they are gated as
  before. Of the 73 cells below 0.5x in the stored run, 67 are that exception; six are not
  ("The six other cells", below). (2) Push rarely and in batches, shorten the sanitizer run, and no
  sanitizer run for prose-only pushes.
- **Item 7(c): the unsampled pages, read by four reviewers** (read-only agents, each claim
  checked against the code or by running it; every finding re-checked here before the page was
  changed). About 85 more false or stale statements in 40 pages, corrected:
  the internals pages (Algorithms 5, Bindings & Dispatch 5, Python Internals 2, DType System 9,
  Warnings & Exceptions 6, Square-only Assumptions 1, Build System 3, Out of Core 2, Testing &
  Benchmarks 3, index 2), the project pages (Philosophy 1, Adding Operations 8, Release Process
  1; MACOS_WHEEL_PORTABILITY rewritten as what it is: the state of a platform outside R1),
  `tests/README.md`, twelve class pages (the Hermitian pair's default dtype, UnitVector,
  VectorBase, MatrixBase, the matrix index, AntiSymmetric, Symmetric, Triangular, Identity,
  Dense, Diagonal, CausalSet), and the guides (Advanced Usage 3: no "device backend", the trace
  is off by default, the four storage values; Lazy Evaluation 6: `K - K.T` is a closure for
  one object `K` only, `A + A.T` is dense for float16 / uint8 / uint64 and for slices, `A / k`
  is a view for float dtypes only, `-A` of an unsigned matrix is computed, what a save writes
  for a view, bits are read for a real vector only; Storage and Memory 9: no `.raw_tmp` files,
  the Frobenius norm is not cached, eigenvalues and inverses are saved, the `.npy` export
  builds the array in RAM, a save replaces the whole file (no "active slot" update in place),
  the `.npz` default key; User Guide 1; `debug_mode` 1). No false statement found in Examples,
  Value Bounds, Visualization and the three index pages. Of part (d): the tiers and the
  value-bounds dtype choice are on DType System.md (§1, §5.1), checked by its reviewer.
- **Engine defects the reviewers' reading turned up, fixed with tests:**
  - `ndarray(1-D) @ M` went through its own conversion and product call, without the dtype
    warnings every other spelling of vector @ matrix gives (float32 @ float64, bool @ bool).
    One function now (`vecmat`, numpy_import.hpp) for the vector operator and the matrix's
    reflected one. Test: `test_a_1d_ndarray_times_a_matrix_warns_like_every_other_spelling`.
  - `pc.HermitianMatrix(n)` and `pc.SkewHermitianMatrix(n)` raised: the shared constructor's
    default dtype was float64, which they do not have. The default is complex128 for the two.
    Test: `test_hermitian_classes_default_to_complex128`.
  - `slogdet`, `compute_k`, `eigvals_skew`, `eig_skew` wrote no IO trace (the page lists every
    `pc.<op>` of the Python layer). Test: `test_slogdet_compute_k_and_the_skew_solvers_are_traced`.
  - A rectangular `IdentityMatrix` lost its shape in scalar operations: `IdentityMatrix(2, 3)
    * 0.5`, `/ k`, `-I`, `astype`, the comparisons with a scalar gave a square `DiagonalMatrix`
    of order `rows` (the scalar kernel's diagonal branch; a sweep of 1,900 expressions against
    `np.eye(r, c)` had 836 wrong shapes or values). The branch is for square sources now; a
    rectangular identity takes the dense path. The sweep afterwards: only the deliberate
    differences are left (integer results that widen where NumPy wraps or raises). Test:
    `test_a_rectangular_identity_keeps_its_shape_under_scalar_operations`.
  Found and left (feature freeze; in NEXT.md): the Hermitian classes become dense in
  `.astype(complex64 / complex128)` and in `.copy()` of a view; float32 `dot` runs `sgemv` and
  can differ from NumPy's `sdot` in the last digits.
- **The six other cells, and a real cost in the LU.** Re-timed alone: `cholesky` float64
  symmetric (1.75x) and `sum` complex64 Hermitian (0.83x) were noise. `solve` / `det` of a
  complex128 antisymmetric or skew-Hermitian matrix (0.47-0.50x) were not, and not the
  unpacking either: **these are the only LU cells whose matrix exchanges rows.** The atlas's
  dense, symmetric and Hermitian linear-algebra operands have n on the diagonal, so their LU
  never pivots; an antisymmetric matrix (zero diagonal) and any general matrix do in every
  column. A timed copy of `LuFactor.hpp` (complex128, n = 384, 4 OpenBLAS threads, ms):
  dominant 2.4 (exchanges 0.2), general 3.8 (exchanges 1.7, 45% of the factorization); with
  OpenBLAS on one thread the same exchange loop took 0.11 ms at n = 256 against 0.41 on four.
  Cause: after a threaded `?gemm` the trailing block's cache lines are in the worker cores'
  caches and the one thread exchanging rows fetches each from another core. Fix: exchanges of
  4,096 elements or more go to `?laswp` (`LAPACKE_?laswp_work`), which shares the columns
  among the same threads; smaller ones stay in the loop (the sizes below which the level's
  `?trsm` is the engine's loop too, so no OpenBLAS thread is woken for them). LU alone, general
  matrix, ms before -> after: complex128 n = 256 1.43 -> 1.16, 384 3.53 -> 2.83, 1024 27.4 ->
  21.8; float64 384 1.31 -> 1.02, 1024 12.1 -> 8.7, 2000 52.9 -> 39.7; no change below n = 192.
  `pc.determinant` of a general float64 matrix at n = 384: 1.47 -> 1.23 ms (NumPy 1.40);
  complex128 4.2 -> 3.4 (NumPy 2.5: OpenBLAS's own threaded `zgetrf` is 1.9 ms on this 4-core
  machine, the case the engine's LU gives up for the 10-core one, LuFactor.hpp). The cells:
  0.57-0.68x. Test: `test_lu_of_matrices_that_need_row_exchanges_at_every_block_size` (zero
  diagonal, four dtypes, square and rectangular, `P L U`, `solve`, `slogdet`). **Not measured on
  Windows** (`?laswp`'s threads there, 10 cores): the Windows session times `solve` / `det` /
  `inv` of general matrices at n = 64-1024 against session 15's engine. Lead for the harness
  (not R1): time the LU operations on matrices that pivot.
  `div` of float32 antisymmetric matrices (0.38-0.56x): computed densely on purpose (the sign of
  a quotient by a structural zero; StructureResolver.cpp), both operands written out, against
  NumPy's 16-wide float32 division here (0.45 ns an element; float64 1.26, whose cells are at
  0.95x; the Windows table has the cell above the floor). Listed with the AVX-512 exception.
- **The Linux speed gate passes** (`review/atlas/TIMING.md`, regenerated for `cholesky`, `sum`,
  `solve`, `det`, `inv`, `slogdet`, `lu`, `div`): 0 operations below the median, 0 cells below
  the floor, 67 cells listed under the AVX-512 exception.
- **CI on eae6a49** (the first run with the compiler cache, cold): CI green on Linux and
  Windows (macOS fails as before, outside R1); **sanitizers green in 68 minutes** (build 47,
  tests 21: the cold cache made the build slower, not faster). The cache is stored now.
- **Where the sanitizer run's time goes, measured here** (GCC 13, the job's flags, every unit
  compiled alone; `-O2 -g -fsanitize=address,undefined`): 5,244 CPU-seconds over 81 units.
  The largest, CPU-seconds / peak GB: Conversions.cpp 351 / 6.6; ViewReadComplex128 214 / 5.1;
  CpuSolver 201 / 4.4; ViewReadInt64 196 / 4.6; Reductions 194 / 4.2; ViewReadFloat64 192 /
  4.6; the eleven CpuElementwise units 1,259 together (the float ones 171-186 / 3.8-4.0 each);
  bind_matrix 183 / 3.7; the four comparison units 440; the sixteen ScalarKernels units
  1,181; the four ViewRead units 607. With `-g1` (function names and line tables, which is what a sanitizer report
  prints): Conversions 279 / 4.9, ViewReadComplex128 180 / 3.5, CpuElementwiseDivide 142 /
  2.9 (-16 to -24% time, -25% memory); `-g0` gains nothing more; `-O1` another third of the
  compile time but slower tests and code further from the wheels': not taken.
  Changed in `asan.yml`: `-g1`; three units at a time instead of two (the three largest
  together stay under 12 GB of the runner's 16); the tests as four pytest processes
  (`tools/pytest_shards.py`: process i runs every fourth test of the collection, `--shard i/4`
  in tests/conftest.py; the five tests that assert a wall-clock bound are marked `timed` and
  run afterwards alone; here 55 s against 110 s for the engine and block-matrix suites, all
  7,445 passing). pytest-xdist is not used: a sanitizer report goes to the process's own
  stderr and ends the process. Expected for a cold run: about 25 minutes of build and 8-10 of
  tests, against 39-47 and 17-21; less with a warm cache when few units changed. The first
  run after this push is cold (the flags changed): read its times.
  The next lever, not taken (R1 first; it rewrites the hottest kernels and Windows speed cannot
  be re-measured from the VM): the element-wise units carry the operator through ~20
  loops of the ~600-line `binary_op_impl<T, Op>`; with the operator a template argument of
  the row functions only (as CompareKernels.hpp) they would be three units, about 900
  CPU-seconds less in a sanitized build.
- **Item 7(e): the published numbers re-measured.** BENCHMARKS.md's "Current numbers" was a
  2026-11-27 table against the system OpenBLAS 0.3.26 with rows no script produced.
  `benchmarks/parity.py` gained those rows (general `solve` and `slogdet`, `cholesky`,
  `eigvalsh`, `qr`, `svd`, `svdvals`, `pinv`, `matrix_rank`, `eig`, `lstsq`; 23 rows, 22 at or
  above 0.9x on the VM, `dot` 0.40-0.48x as documented), the table is two runs of it today, the
  atlas paragraph is the current TIMING.md (14,356 cells, 2,191 below 0.9x, 1,246 of them
  storage-tier), and the Performance Guide's table follows. With this, parts (a)-(e) of item 7
  are done; (f) is for the release; one more sampled check of the corrected pages is open.
- **Gates on the final tree** (VM): engine + block matrix 7,445 passed / 7 skipped (as four
  processes, 55 s); lazy off 7,317 / 62; atlas 48; ruff, stub check, mkdocs strict clean.
- **The sampled check of the corrected pages** (one read-only reviewer, about 380 statements in
  25 pages settled against the code or by running it): **8 false or stale (2%; the first audit
  found 57 of 396, 14%)**, corrected: the Matrix Guide's product table (result dtypes are
  promoted, a triangle times a transposed triangle is dense) and "scalar multiplication is
  lazy" (only when the dtype is kept); IdentityMatrix (which factors give a DiagonalMatrix);
  Memory and Data (the block layer discards intermediates, not leaves); Storage and Memory
  (`load_npz` takes `key`, `convert_file` `npz_key`); BENCHMARKS.md (two of the scripts refuse
  to run with NumPy first, not all; `out_of_core.py` needs `--dir`; no tiled streaming: the
  kernels work on the mapped files). Not settled by the reviewer: `-A` of an unsigned matrix
  (a widened copy that carries a factor of -1), which operations release the GIL, the file
  descriptor of a mapped file.
- **CI on 746358e:** green on Linux and Windows (the Windows job compiled and linked
  `LAPACKE_?laswp_work`; macOS fails as before). With the compiler cache half warm (the BLAS
  header changed): the Linux test job's build 7 min 45 s (11 min 48 s cold), the C++ unit
  tests' 11 min 30 s (20 min 42 s). **Sanitizers: build 23 min cold** (`-g1`, three at a time;
  47 before; no out-of-memory), **but the tests ran past 45 minutes and the run was replaced
  by the next push.** Cause, read from the previous run's log: one test printed "done in 11
  min 10 s". Three tests of `test_long_runs.py` multiply a causal matrix of fixed order
  16,000-24,000 (something long to interrupt and to report progress on); an instrumented bit
  product is ~70 times slower, so they were about 20 of the 21 test minutes of every sanitizer
  run, and half of the suite's time everywhere else (51 of 105 s here). Sharing four cores
  with three other processes made them slower still. They now choose the order at which
  `C @ C` takes about two seconds on the machine and build (a probe at n = 2,000, the cubic
  law, at most the old order). Here: the engine and block-matrix suites 105 -> 61 s in one
  process, 55 -> 31 s as four; lazy off 110 -> 61 s. The lesson for the estimate above: the
  time was read per step, not per test; `--durations` on the sanitized run would have shown
  it on the first day.
- **The first complete sanitizer run on the new job (e180011) failed, and the failure was an
  engine defect: on one thread a long call could not be stopped.** The run itself: the
  sanitized build 57 s with the compiler cache warm, the four test processes 77-79 s (7,440
  tests), then the timed tests alone, where
  `test_ctrl_c_stops_a_long_product_and_the_engine_goes_on` failed: the interrupted product
  took as long as the whole one (1.98 s of 1.98 s). Cause: the job sets
  `OPENBLAS_NUM_THREADS=1`, which the engine reads for its own thread count, and
  `ParallelFor` with one thread ran the loop in its caller without a single call of
  `long_run_tick`: no check for Ctrl-C, no progress line (`set_num_threads(1)` and
  `OMP_NUM_THREADS=1` the same; reproduced here with the variable set). The test passed in
  every earlier sanitizer run by accident: two documentation pages call `set_num_threads` (4,
  then 2), `test_doc_snippets.py` did not restore the count, and every test after it in the
  one process ran on two threads. Fixed: (1) `ParallelFor` on one thread runs the loop in 16
  parts with the tick after each (17 clock reads a loop of 32 items or more; small one-thread
  operations timed before and after, below); (2) the Ctrl-C test runs on the default count
  and on one thread; (3) the doc-snippet test restores the thread count; (4) the sanitizer job
  sets two threads a process on purpose, so the parallel loops stay under the sanitizers (they
  were by the accident above). The "~70 times slower" of the entry above was this too: the
  instrumented product ran on two threads next to nothing else, not on four. The cost of the
  one-thread parts: a first version read the clock after each of the 16 parts (+0.3-0.5 us on
  a 1.5-3 us call); the parts now read it once per ~25 ms of work, so a loop of microseconds
  reads it twice: one-thread `add`, `lt`, `C & C`, `C @ C`, `sum` at n = 32 and 64 timed
  equal to before within the noise (1.4-15 us). A test-order check over the whole suite (the
  thread count, lazy evaluation, memory threshold, storage root, debug mode, progress: read
  after every test) found no other test that leaves a setting changed. Gates: 7,446 passed in
  one process; four processes on one engine thread each 7,440 + the 6 timed alone, 22 s.
- **CI on e180011:** green on Linux (test job 3 min, C++ unit tests 40 s, both with the cache
  warm) and Windows (18 min); macOS fails as before.
- **CI time, the next step (not yet measured):** with the compiler cache warm the sanitizer run
  is about 5 minutes (build 1, tests 2-3), so the Windows test job, which built without a
  cache (14 of its 18 minutes), became the longest part of a push. It now uses sccache, with
  Ninja in the MSVC environment (`ilammy/msvc-dev-cmd`), in the build directory and
  no-isolation install the Linux job uses; warnings stay errors on Linux only, as before. `/MP`
  is passed only to Visual Studio project builds (with Ninja it does nothing, and sccache wants
  one source a call); the empty CMake comment noted in NEXT.md is gone with it. A push that
  changes only other workflows starts no sanitizer run. C++ test
  `InterruptStopsALoopOnEveryThreadCount` (tests/test_parallel_utils.cpp): a pending interrupt
  stops `ParallelFor` on one and on two threads.
- **Maintainer, 2026-12-05 (morning):** (1) the Linux workload table is acceptable for R1
  (the rows not ahead are to improve after it): the Workloads box is checked, the rows are on
  R1.md's after-R1 list. (2) macOS support ends for R1: its CI job is removed (it failed on
  every push and took 12-25 runner-minutes), the release builds wheels for Linux and Windows
  only, the `Operating System :: MacOS` classifier is gone, and README, Installation,
  Contributing, Roadmap, Release Process, CHANGELOG and the macOS wheel page say "not
  supported". `wheels.yml` keeps its macOS settings for a return (no workflow names a macOS
  runner); the engine's `__APPLE__` branches stay.
- **CI on 38a8b71: green everywhere.** Linux test job 19 min and C++ unit tests 18 min (every
  unit recompiled: the fix is in `ParallelUtils.hpp`), Windows 17 min, **sanitizers green:
  build 35 min (the same full recompile, three at a time), tests 91 s** as four processes with
  two engine threads each, the timed tests alone after them. The Correct box holds on it.
- **CI on 9d54798: green everywhere, and short.** Sanitizers 3.5 min in all (build 66 s with
  the cache warm, tests 111 s). Linux test job 3 min, C++ unit tests 1 min. **Windows with the
  new build (Ninja, MSVC environment, sccache): green, 17.5 min with the cache empty** (compile
  13.5 min; sccache: 81 compile requests, all cacheable, no errors, 77 MiB stored and saved).
  The wheels workflow (started by the CMake and pyproject changes): Linux and Windows wheels
  built and tested, green. **With the cache filled (c6fc619, a prose push: no sanitizer run):
  the Windows build 78 s (14 min before), the Windows job 6 min 21 s (18 min)**; Linux 3 min.
  A push that changes a few sources now has every check back in about 6 minutes; one that
  changes a header every unit includes, in about 35 (the sanitized rebuild).
- **Handover to the Windows machine** (NEXT.md rewritten for it): what is left of R1 needs
  that machine or the maintainer: a clean, timed VS 2022 build (Build box), the gates, one
  full timing run with the LU and comparison cells read first (Fast-tier box), the workload
  script once on the final engine, then the release decision. NEXT.md section 5 lists what
  changed in the engine since that machine last built it.

## Session 17 (2026-12-05, Windows): the Build box, the last timing run

- **CI on ac3a84e:** green (Linux, Windows). Pulled; nothing red.
- **Clean VS 2022 build of ac3a84e** (MSVC 19.44, Ninja, 20 jobs, idle machine, the ninja
  log's unit durations summed as in sessions 13 and 15): **2,909 CPU-seconds, 174 s wall,
  `pycauset_core.dll` 65.1 MB, `_pycauset.pyd` 11.9 MB** (baseline 4,604 / 105 MB; session 13
  4,005 / 72.9). By family: Compare* 1,405 -> 227, ScalarKernels* 715, CpuElementwise* 636,
  ViewRead* 319. Largest units: Conversions 111 s, ViewRead{Float64,Int64,Complex128}
  97-102, CpuSolver 91, CpuElementwiseAddFloat 90, CompareScalarInt 86, CpuIterative 81.
  VS 18 (MSVC 14.51) builds it too (175 s). Gates on it: engine + block-matrix 7,438 passed /
  13 skipped, lazy off 7,310 / 68, atlas 48, stub, mkdocs strict.
- **Ruff on this machine:** `ruff check python tests benchmarks tools` reports 206 errors, all
  in 48 untracked `benchmarks/benchmark_*.py` scripts of December 2025 that exist only in
  this checkout (removed from git in a326d097). Every tracked file passes. Left for the
  maintainer to delete or keep.
- **Where the library's size was** (`dumpbin /headers`, then the section's bytes): `.text`
  26 MB, `.rdata` 12 MB, **`.data` 26 MB, 98% non-zero: 23,511 type names** (`.?AV...`, about
  1 kB each): 8,901 `std::_Func_impl_no_alloc<...>`, 4,672 `std::_Ref_count_obj2<...>`, 4,664
  `std::_Binder<...>`, 4,235 lambdas. All from `ThreadPool::enqueue` instantiated inside the
  `ParallelFor` template: each of ~4,650 call sites compiled its own scheduler, packaged
  task, bound call, future, control block and two `std::function` wrappers.
- **`ParallelFor`'s parallel part compiled once.** The template keeps the inline loop for
  short ranges and `detail::run_chunk<Func>` (the loop over one chunk); the scheduler and the
  one-thread loop are `detail::parallel_for_chunks` in ParallelUtils.cpp, the workers' task is
  one type queued with `ThreadPool::post` (no future: the scheduler catches). Same chunking,
  same seq-cst protocol, same Ctrl-C and progress points; a worker still never touches the
  caller's function object unless it claimed a chunk the caller waits for. **Clean VS 2022
  build: 1,351 CPU-seconds, 81 s wall, core 19.0 MB, extension 5.3 MB** (29% and 18% of the
  baseline: the Build box is checked). By family: ScalarKernels* 282, bindings 212,
  CpuElementwise* 194, Compare* 130, ViewRead* 90; largest unit CpuIterative 56 s. VS 18:
  85 s, core 18.7 MB. Gates: engine + block-matrix 7,438 / 13, lazy off 7,310 / 68, atlas 48;
  the C++ `test_parallel_utils` (nesting, exceptions, interrupt on one and two threads)
  7 passed. Not yet measured with GCC (CI builds it; the VM's numbers in Build System.md are
  from before).
- **A slip:** `python -m tests.atlas.timing --help` takes `--help` as an operation name and
  writes an empty `review/atlas/TIMING.md`; restored from git. The first timing run of this
  session (on the 65 MB engine) was stopped after 8 minutes: the change above touches every
  parallel kernel, so the run that counts is the one after it.
- **Leads for the build, not R1:** the core exports every symbol
  (`WINDOWS_EXPORT_ALL_SYMBOLS`: 29,580 exports, 7.7 MB of names in the 65 MB library, most
  of them template instantiations nobody imports; the extension imports ~400), which also
  keeps the linker from dropping unused functions; the bindings are 212 CPU-seconds
  (pybind11); CpuIterative.cpp 56 s for 13 kB of source (Eigen / Spectra).
- **The full Windows timing run on the final engine** (`--tag win`, 62 minutes, 14:18-15:21,
  28 C and 6-15% load at the start, a browser open): **PASS.** 14,356 cells timed, 9,063
  fast-tier; no operation below the median, no cell below the floor outside the bool
  products' exception; 970 cells below 0.9 over all dtypes (1,160 in session 15's run), 280
  of them fast-tier. Lowest medians: `diagonal` 0.97, `solve` 1.19 (1.38 in session 15: its
  dense plain cells 0.89-1.34), `eig` 1.19. The operations whose kernels changed: `eq` 2.49
  (2.08), `lt` 4.44 (3.57), `ge_scalar` 3.51 (3.22), `inv` 6.94 (7.57), `det` / `slogdet` as
  before. The 45 errors are the 45 of every run (`solve` / `inv` / `cholesky` of singular
  cells: NumPy raises LinAlgError). **The Fast-tier box is checked.**
- **`benchmarks/parity.py`:** 22 of 23; `solve general` 2.27x, `det general` 2.56x (matrices
  that exchange rows: `?laswp` costs nothing on 10 cores, `kSmallSwap` stays); `save` 0.84-0.85x
  as in every earlier run on this disk.
- **`benchmarks/causal.py --n 2000 8000 20000 --eig-n 1000 3000`:** 42 rows, 0 below parity,
  geometric mean 19.71 (session 15: none below). Every row within run-to-run variation of
  BENCHMARKS.md's Windows table (e.g. links 94 / 339 / 575x against 84 / 317 / 528; `iD @ v`
  at n = 1000 1.7x against 2.1x, a 0.4 ms call; eigh complex128 1.32 / 1.02x against 1.25 /
  1.06); the table is left as it is, with a line saying it was run again.
- Gates before the commit: engine + block-matrix 7,438 / 13, lazy off 7,310 / 68, atlas 48,
  ruff (tracked files), stub, mkdocs strict.
- **The export lead, measured (no change made):** the 19.0 MB core exports 27,700 symbols
  (5.6 MB of names in `.rdata`; Eigen internals, lambdas' call operators, `make_unique`
  instantiations); `_pycauset.pyd` and `test_parallel_utils.exe` import 170. The same object
  files linked by hand with a .def of those 170: **12.1 MB**. After R1, with an explicit
  export list.
- **CI on f5ebce8: green everywhere**, every unit recompiled (the change is in
  ParallelUtils.hpp): Linux test job 11 min (19 for the last full recompile, 38a8b71), C++
  unit tests 9 min (18), Windows 14.5 min (17), **sanitizers 19 min (35 to build alone
  before)**. The Correct box holds on it.
- **Maintainer, 2026-12-05 (evening):** R1 is not released yet. More tests first ("odd
  things, weird things", large sizes above all: "speed and stability at high matrix size" is
  the promise); then five items join R1 (a named Pauli-Jordan function, Hermitian classes
  staying packed, NumPy 2.5's inf errors, the Windows export list, the real skew-symmetric
  solver). No plot or browser windows on their machine (a trial agent ran the Visualization
  guide's `.show()` snippets: six tabs). R1.md sections 5, 6 (items 9, 10) and 8.
- **What the tests had not covered** (review/VERIFY.md, top): the atlas compares values on
  16 x 16 operands only; the timing pass (n = 1024 / 384) and `benchmarks/causal.py` never
  compare values; out-of-core tests are 64 x 64.
- **New passes:** `tests/atlas/large.py` (the atlas's check on the timing pass's operands,
  n = 1030 / 386, 36 minutes) and `tests/scale/` (the workload rows' answers at the benchmark's
  sizes against NumPy, with the causal matrix recomputed from the coordinates; dense and
  structured matrices at n = 3001 and 2503 x 3109 with untidy values, mixed dtypes, views,
  linear algebra on matrices that pivot, results in files: 132 tests, 9 minutes). Neither is
  in the default gate.
- **Two independent trials** (agents that could not read tests or sources): a user with only
  the user-facing docs (300+ checks), and random programs against NumPy (~135,000 programs).
  Their reproducers and the random tester are in `review/verify_repro/`.
- **Found: 39 entries in VERIFY.md.** The worst: the last element of a large matrix became 0
  on import, copy and export (`ParallelCopy` lost `bytes % workers` bytes when bytes / workers
  was a multiple of 64: 1547 x 1547 float64 on 9+ threads), found by the scale test and the
  user trial independently. Fixed with three more (`det` nan beyond double range, `poset`
  dropping pairs silently, the dimension estimate returning its search bound), each with a
  regression test. Open: 8 wrong-value findings of the random trial (a bit matrix after NOT
  times its own transpose counts the padding; a uint64 slice assignment from a list; float32
  norm overflow from 32 elements; ...), single-precision eigenvalues of bool / uint32
  matrices returned as complex128, about 12 calls that raise where they should work, and the
  documentation entries.
- The random tester exhausted the machine's memory twice (its own bug); the engine suite
  showed 70 failures in that window and none after. Listed as unexplained in VERIFY.md.
- Gates on the four fixes: engine + block-matrix 7,444 / 13, lazy off 7,316 / 68, atlas 48,
  scale 132, ruff, stub, mkdocs.
- **Three more wrong-value findings fixed** (VERIFY 18-20), each with a regression test:
  `~A` and `fill(True)` of a bit matrix cleared the padding in the row's last word only (a
  row is padded to 64 bytes: up to seven words), so `(~A) @ (~A).T` counted it (455 for 7);
  a slice assignment from a list with an integer >= 2^63 went through `np.asarray` (float64)
  and stored 2^63; the float32 / complex64 norm used OpenBLAS's `dsdot`, which multiplies 32
  values at a time in single precision (inf from 32 elements of 1e19, a tenth of the norm for
  1,000 values of 1e-25): widened to double, then `ddot` (norm float32 at n = 1024 still
  1.3-1.6x NumPy). Gates: 7,466 / 13, lazy off 7,338 / 68, atlas 48. Sanitizers green on 1f2a378.
- **Third batch** (VERIFY 5, 6, 7, 22): `pc.hermitian` stores a diagonal that is real within
  its tolerance as real (`pack_as`); the causal set's constructor and its element-taking
  methods check their arguments in words (`n = 2.5`, `n = "10"`, a negative n or seed,
  density next to n, a non-spacetime, an ndarray as `matrix`, an index out of range all
  raised nothing or the binding's dump); an antisymmetric matrix refuses the dtype's most
  negative integer in an element write (an older test stored it on purpose and is changed).
  **Entry 26 withdrawn: my error.** The bool / uint32 eigenvalue differences of the large pass
  are ill-conditioned test matrices (NumPy's `eigvals(a.T)` differs from `eigvals(a)` by 1e-2
  there), not single precision; the maintainer was told the wrong thing in one report.
  CI on 970c908 green, sanitizers included.
- **Docs findings** (VERIFY 9-11): the README's debug-mode section shows what is printed;
  README and Quickstart say that the headline `C @ C` warns once and how to silence it; a
  causal set has a `seed` property and shows the seed in its repr (the guide said it held
  one); the class page documents the dimension estimate's and the element methods' errors,
  the synthetic page `poset`'s rule.
- **Maintainer, 2026-12-05 (night)** (R1.md section 8): random and large-size testing is the
  main work now, repeated; float16 mixes as in NumPy, float32 with float64 stays float32;
  single precision stays single in `eig` (the session's decision on the maintainer's brief);
  `pc.array`, `pc.matrix` 2-D only, `pc.causet(100)`; R2 gets a poset builder (Roadmap).
- **Fourth batch.** Fixed (VERIFY 29, 31, 33): a bit matrix times an integer vector widens
  its result (the vector is converted to the dtype the sums need and the bit kernel runs in
  it; an older test expected the OverflowError and is changed); bool * bool with broadcasting
  (taken in int8 and compared with 0; it raised "no element-wise kernel for bool"); `mean()`
  of nothing is nan and `mean(axis)` of integers whose sums pass 64 bits is float64.
  **API (maintainer's decisions):** `pc.array` (the old `pc.matrix` body: a vector for 1-D
  data, a matrix for 2-D), `pc.matrix` raises for 1-D data, `pc.causet(100)` takes n
  positionally. Gates: 7,494 / 13, lazy off 7,366 / 68, atlas 48, stub, ruff, mkdocs.
- **The large-size pass re-run on the fixed build** (25,386 cells): 58 wrong, none a defect
  when examined: 14 `det` (determinants beyond double range: inf with a noise-signed
  imaginary part on both sides, or NumPy's float32 overflow where PyCauset's value is
  finite), 33 `pinv` / `lstsq` and 6 `eigvals` (ill-conditioned test matrices), 5 float16
  `dot`. The pass's operands and oracle need fixing there before it can be a gate.
- **Second round of independent trials started** (large sizes with every thread count and
  file-backed operands; the causal-set layer, spectral tools and block matrices), each on a
  snapshot copy of the package with memory limits and the no-window rule.
- **float16 / complex32 mixed with a wider float now widens, as NumPy** (maintainer's decision;
  `choose_rank` / `smallest_float` in PromotionResolver.cpp): float16 + float32 is float32,
  complex_float16 + complex128 complex128, a float16 matrix with a NumPy float32 scalar float32.
  float32 with float64 stays float32 with its warning. The dtype-rule oracle
  (tests/engine/test_dtype_rules.py) and the warning test follow; DType System §2-4, Warnings
  & Exceptions, Quickstart. Gates: 7,498 / 13, lazy off 7,370 / 68, atlas 48.
- **Second-round causal-set trial** (an agent that could not read tests or sources; ~1,260
  sprinkles to n = 20,000, ~55,000 random expression trees on causal matrices, 290 block
  grids, statistics over thousands of seeds): sprinkling, every order method, spectra, chained
  bit operations, determinism by seed / thread count / process, save / load round trips and
  file-backed causal matrices all agreed with NumPy; Poisson counts and uniformity tests pass.
  14 new entries (VERIFY 40-53): BlockMatrix integer results wrap; the structure constructors
  misread structured inputs; `CausalSet(matrix=)` accepts non-bool matrices; `coordinates`
  drops indices; Arnoldi on the nilpotent C; no payload checksum; a causal set exported to
  .npy is a pickle; `matrix_power` overflows on intermediates; high-d sprinkling never ends;
  many argument and message corners. Reproducers in `review/verify_repro/causet/`.
- **A workflow now reproduces every open entry on the current build**, drafts a patch and a
  regression test per entry, and a second agent reviews each draft before it is applied here
  (one build at a time).
- **Maintainer, 2026-12-05 (late)** (R1.md §8): BlockMatrix experimental in R1 (Matrix Guide
  and Block Matrices.md say so; VERIFY 52 deferred); R1's polish goes to the core cells (the
  fast-tier dtypes in the classes causal work uses), niche findings deferred and listed;
  per-call speed joins R1 (a new box): measured element read 1.02 us (NumPy 0.09; pybind11's
  bare call 0.45), write 1.20 (0.13), `B[idx]` at n = 200 127 us (3.6), `B[B > 0]` at n = 2000
  155 ms (21), save of a 2 x 2 2.9 ms (np.save 0.3; load is 12x faster than np.load at
  n = 2000). A design workflow profiles the three and drafts fixes.
- `tests/atlas/large.py`: a second look for the cells its fixed tolerance misjudges at large
  sizes (eigenvalues against NumPy's own A / A.T spread, pinv by the Moore-Penrose
  conditions, lstsq by the normal equations, det beyond range by slogdet, float16 dot against
  the exact value): det / pinv / lstsq / eigvals / dot at n = 1030 / 386 now 0 wrong of 1,470.
- **Maintainer, 2026-12-05 (late):** the deadline is **2026-12-24** (the 18th was a cutoff the
  session proposed and wrote down as if decided: corrected; their subscription ends on the
  25th). Speed: absolute time is what counts ("tens of microseconds, even milliseconds, does
  not matter; seconds do"): per-element access is no longer a goal, indexing and save are
  timed at causal-set sizes. R1.md §5 and §8, NEXT.md.
- **The fix workflow finished** (20 agents, ~1,700 tool calls): every open entry reproduced on
  the current build, a patch, a regression test and a docs change drafted, each reviewed
  adversarially; 124 rows (entries split into distinct defects), 42 maintainer questions.
  Saved, not applied: `review/drafts/` (INDEX.md, patches/, verify_fixes.json). The speed
  workflow's finished designs are in `speed_designs.json` (save, element access; fancy
  indexing still running).
- **Handover to the Linux cloud VM for the nightly run** (NEXT.md rewritten): apply the drafts
  in order, the speed designs, more random rounds. Still running on Windows: the
  deliberate-bug run, the large-size tester, the speed workflow.
- **The speed-design workflow finished** (`review/drafts/speed_designs.json`): element access
  (the pybind path builds an empty NumPy array on every key, ~40% of a read; CPython mapping
  slots projected at 0.6-1.6x NumPy; reviewed sound), fancy indexing (reviewed not sound as
  drafted; corrections in the review), save (fixed cost now mostly the deliberate fsync: kept,
  by the maintainer's rule that milliseconds do not matter).

## Session 18 (2026-12-06, night, Linux cloud VM): the drafted fixes, the speed designs, random rounds
- **Setup on a fresh VM**: CMake's FetchContent cannot reach GitHub through this VM's proxy.
  pybind11 2.12.0 from PyPI (`-Dpybind11_DIR=$(python -m pybind11 --cmakedir)`), Eigen and
  Spectra from apt (`libeigen3-dev libspectra-dev`); then the build is as CLAUDE.md says.
- CI on d951286 green (the float16 promotion change included).
- **Batch 1, the wrong values** (drafts 40, 41, 21, 22, 23a, 23b, 24a, 25, 32, 48; the
  reviewer's corrected patch and test where there was one, VERIFY / test hunks applied by
  hand). Every new test failed on the unfixed build and passes after. Two older tests asserted
  the int8 antisymmetric -128 that 22 now refuses: updated. Not as drafted:
  - **48 (matrix_power)**: the drafted order ran the capped exact power first for every
    causal matrix (its value bound always passes 64 bits), 2-5x slower than squaring
    (n = 4000, k = 8: 5.8 s against 1.1 s). Squaring now runs first; the capped power runs
    only when an intermediate square overflows (same values). Docs say so.
  - **22**: the constructor and packing refuse -128; a cast that wraps into the class
    (`antisymmetric(int16).astype(int8)`) still holds it (values equal NumPy's): left open.
- **Batch 2, the calls that raised** (27, 28, 30, 34, 35a-c, 36a-e, 43, 44a-e): drafts as
  reviewed; 35c the reviewer's version (repacking in `convert`, not in the binding); 44 the
  combined patch. **28b** had no patch: a non-finite view factor is now written out at
  `dispatch_matmul`'s entry, as `dense_gemv_rule` does. Stub regenerated. Every new test
  failed before and passes after; gates green.
- **Batch 3, arguments and messages** (42 with 50a-n, 51a-g, 6a, 7b, 7c, 52a-d, 45, 46, 47,
  53d), the maintainer's answers applied (42 refuse, 46 verify on load by default, 47 raise).
  Several corrected patches were written against the tree without 42's combined patch: 50l,
  7b, 7c, 52d's code hunk and 45's doc hunk were merged by hand (same content). Two older tests
  changed with intent: a damaged payload now raises on load (`verify=False` warns as before),
  and the package namespace has `__dir__` next to `__getattr__`.
- **38 (maintainer: consistency first)**: `view_value` / the complex span now round a scaled
  value to the storage's precision (`round_to_storage`: float32 and float16, each part for
  complex64 / complex32), then widen. Three paths applied the factor outside the rule and were
  fixed too: a half view's cast (now written out in its own dtype first), the half row
  reader (`logical_span`), the half scalar kernel (`half_scalar_dense_t`). Two older tests
  encoded the unrounded value (updated). A float32 matrix times a complex scalar already
  computed in complex64 by every route (NumPy's own values): kept.
- **Batch 4, docs** (12, 13, 14, 15, 37, 39, 53a-c, 45's text): 12's corrected patch no
  longer applied and carried a sentence fix 40 made false ("integer arithmetic can wrap"); the
  draft was applied and the reviewer's figures added by hand (single precision: 20 to 1,000
  times; solve / lstsq / svd refuse a block matrix since 52d). The page's `[[1, 2]]` code
  tripped the wiki-link plugin: spaced. 49: the MinkowskiDiamond page states the practical
  dimension limit (1,000 points: 0.01 s at d = 8, 1.2 s at 12, 3.6 s at 13).
- **Save speed design** applied (reviewed sound; the reviewer's test corrections: the NumPy
  baseline also fsyncs the directory; the layout test renamed). Merged by hand around 46's
  checksum. On this VM the fsync is ~8 ms: pc.save equals NumPy saved the same crash-safe way
  (n = 2: 10.6 ms vs 7.9; n = 200: 8.1 vs 11.8; n = 2000: 52 vs 52); plain np.save 0.1-8 ms.
- **Round 4 (random chains, Linux)**: 22,978 programs, no crash / hang / wrong integer; ten new
  entries 64-73 (VERIFY.md). **64 fixed** (the antisymmetric structure rule checked a complex
  diagonal for inf / nan only for real dtypes).
- Element access + iteration: handed to an agent in its own worktree (build of its own).
- **CI red on 164abdf (sanitizers)**: `test_synthetic_generators_do_not_loop_over_pairs_in_python`
  asserted < 1 s without `@pytest.mark.timed` (1.08 s under ASan). Marked timed, bound 1.5 s
  (it was 2.4-8 s before its fix). Pushed 6eba0cb: all green.
- **Round 5 (tester A: lifecycle and error paths)**: pickle / copy of 17,772 objects,
  multiprocessing fork / spawn / forkserver, 11,500 save/load cases, 4,410 corrupt files,
  file-backed programs, 4,804 bad-argument calls, 106 Ctrl-C runs. Twelve entries 74-85.
  Fixed: 74-76 (three segfaults: pybind11 passes None for a `std::shared_ptr` argument as a
  null pointer, so every such argument now has `.none(false)`; a ragged list index went
  through `array::ensure`, which swallows NumPy's error and returns a null array), 78 (a forked
  child's exit deleted the parent's live temporary files: only the creating pid deletes),
  79 (`save_npy(M, True)` wrote into stdout and closed it), 80, 81, 85 (and a wrong value
  found under it: `v | None`, `v ^ None`, `None & v` of an integer vector returned `~v`, None
  being the binding's inversion marker). Documented: 77 (a forked child shares file-backed
  objects; a fix is the maintainer's call), 82 (Ctrl-C inside LAPACK), 84 (truncating a mapped
  file). Open: 83 (pickling a causal matrix exports it dense).
- **Element access + iteration** (the agent's branch, reviewed and cherry-picked: a6a1d6b):
  single elements and vector iteration at 0.6-1.4x NumPy on Linux (were 8-13x). CI showed its
  timed test failing under ASan (a speed ratio in an instrumented build) and on Windows for
  `list(int32 vector)` (3.8x: the int read dispatched the class through a cross-DLL
  `dynamic_cast`). The test skips under the sanitizer; integers of up to 32 bits without a
  factor read through the virtual double accessor (exact).
- **24b done** (maintainer decision): a Hermitian diagonal is real (skew: imaginary) under every
  real factor. One rule in ViewValue.hpp (`hermitian_diagonal`: a part of the factor that is 0
  gives a 0 part, not the complex product's 0 * inf = nan), applied in the element read, the row
  and diagonal readers (ViewReadKernels.hpp's patches), the packed export and the complex
  sum (only when the factor or a diagonal element is not finite: the bulk path otherwise). A
  probe over 15 routes x 5 factors x 2 dtypes x Hermitian / skew went from 256 mismatches
  to 0. Documented in Differences from NumPy.
- **86 (new, wrong value)**: complex `sum(axis=)` was `ones @ a`; a column holding `inf + 0i`
  summed to `nan + nan i` (NumPy adds: `inf + 0i`). Now a native complex axis sum (additions
  only, blocks fixed by the shape): also fixes 67 (thread-dependent last bits); n = 2000:
  5.0 ms (was 7.5 / 4.7; NumPy 3.6 / 4.3).
- **Round 6, tester C (indexing / element access)**: about 37,000 random reads and writes, no
  crash; entries 87-97. Fixed: 87 (`v.T` writes ignored the row selection), 88 (a refused vector
  write was not atomic), 92 (by 24b), 93 (docs).
- **70 (singular solve / inv)**: the LU factored the row-major buffer, i.e. A^T, so an exactly
  singular matrix whose transpose's LU rounds its last pivot to 1e-16 gave a 5.6e15 inverse
  where NumPy raises. `solve_dense` now factors A in column-major order (interchanges forward,
  two transposed right-side trsm); det / slogdet transpose before the LU. Residual, inherent:
  which singular matrices raise depends on rounding; LuFactor's recursive getrf2 still differs
  from OpenBLAS's dgetrf on ~13% of random singular integer matrices. 98 found on the way
  (float32 det past float32 range was finite): rounded to single precision, outside the
  derived cache.
- **Tester D (causal sets)**: 99-106. 99 was a crash: a backing file sized sparse died with
  SIGBUS at the first write past the disk's free space (fallocate's ENOSPC fell back to a
  sparse ftruncate). Blocks are now reserved; no room is `pycauset::storage_error`
  (MemoryError, naming the bytes needed and free) and the file is removed. 100: the sprinkle
  allocates its matrix before drawing points (n = 10^8: MemoryError in 0.6 s, was RuntimeError
  after 68 s). 101, 102, 104, 105 argument checks / nan; 106 `?trtri` wrote -0.0, a different
  number on 1 and 2 threads (+0.0 added after the call). 103 (a seed with matrix= is not
  checked against the matrix) open: a check needs a native pair test.
- **65, 66, 68, 95**: a bit matrix @ int64 whose checked partial sums overflow is summed again
  in 128 bits; `v < M` with a (1, n) M is (1, n); the antisymmetric mirror is `0 - v` (+0.0 for
  a zero; 112 -> 16 mismatches in a 7-route probe, the rest is 94: the transpose is the view
  factor -1, indistinguishable from `-A`, a maintainer question); `M[()]` is the whole matrix.
- **Fancy indexing** (the agent's branch, cherry-picked): Gather.cpp kernels, ParallelBlocks,
  keys read in place; dense fancy reads and writes 0.2-1.2x NumPy (were 4-50x). Missed: S[idx]
  of a symmetric matrix (2-6x: the mirrored half through the row reader), small calls' fixed
  ~2 us.
- **Rounds 8-15 (testers E-R, each on a snapshot copy, no tests/ or C++ sources)**: VERIFY rows
  107-224, one section per tester with what it covered. Fixed in the commits from f5babcd to
  8f5c9ea (each with a regression test that failed before, all gates green); the VERIFY
  status column names what. The main lines:
  - **Views read as their values by every route**: half / single views rounded by sums, norms,
    products and wider ops (109, 120); factors that compose out of range written out before a
    product (119), before a fold (212), and, from the kept stored magnitudes
    (`stored_magnitudes`, `view_leaves_range`), before an axis sum or product and in the derived
    cache (186, 195); comparisons of scaled float32 symmetric pairs (211).
  - **The structural-zero rule on every route**: a vector with inf / nan against any matrix
    (194, `nonfinite_product`); the antisymmetric diagonal under scalars and element-wise
    products (193, 214); a float16 identity kept its class through float32 (192, `identity_as`).
    Matrix-matrix products against inf / nan (192's remainder) are still open.
  - **NumPy 2's weak scalars**: a Python scalar in a comparison takes the operand's precision
    (210); one a float32 / float16 result cannot hold is NumPy's rounded value (213).
  - Vector writes through the (1, n) matrix's setitem (180-182, 5-9x faster); `x in M` (183);
    one ellipsis (184); row vectors in dot / solve / lstsq / cross, row @ row raises (187, 191);
    LinAlgError for 1-D input (188); integer identity products by the value bounds (200);
    pickle of scaled integer identities (222).
  - Testers P (causal sets), Q (element-wise, ~115,000 cases) and R (persistence, threads)
    found no wrong value in the causal-set layer and no wrong integer anywhere; R's 223 (the
    reserve) is the container's cgroup limit, not a defect.
- **Lessons**: start the gates with `run_in_background`, never `( ... &)` (SIGINT reached the
  subshell); never build while the gates run; a post-pass that reads elements one by one trips
  the per-element-read test (read the diagonal in bulk); a guard that scans an operand must
  skip pending products (it materialized `2 * (A @ B)` before a reordered product).
- **Leftover**: `/nonexistent_dir/x.pycauset` on the VM (a test path; removal was refused by the
  safety check): remove by hand if the VM is reused.

## Session 19 (2026-12-06, Windows): session 18's C++ on Windows, 192, 221

- **CI** green through 1d7398f (Linux, Windows, sanitizers). Pulled 47 commits.
- **VS 2022 build of 1d7398f**: clean (no compiler warnings). `pycauset_core.dll` 19.4 MB,
  `_pycauset.pyd` 5.2 MB. Gates: engine + block-matrix all passed (4 shards, 85 s); lazy off
  7,809 passed / 72 skipped.
- **192 (matrix-matrix part)**: `nonfinite_matmul` in dispatch_matmul (LinearAlgebra.cpp), the
  matrix-vector rule's twin: when an operand has structural zeros (diagonal, antisymmetric,
  triangular incl. the bits) and either holds inf / nan outside them, the product of the
  operands with those entries 0 (matmul_now), then each output a non-finite term reaches is set
  to the sum of those terms over the k where neither factor is structural. Scans: float64 by the
  kept `stored_magnitudes` (one scan a version), a diagonal by `read_diagonal`, the rest by
  `read_rows`; pending products are not read (the reordered product). `StructuralRule` decides
  an operand's structural positions once (the matrix-vector loop called a dynamic_cast per
  element). `matrix_power`'s expectation: NumPy's order `a @ (a @ a)` (with inf the grouping
  matters).
- **225 (new, niche)**: float16 `T @ T` is dense (float32 / float64 stay triangular).
- **221, a Windows half the VM could not see**: on Windows the concurrent **save** failed
  (WinError 32): load's header reads used Python's `open`, which does not share delete, so the
  saver's POSIX rename was refused. `fs.open_for_read` opens with FILE_SHARE_DELETE (the engine's
  mapping already did). The load half: load compares the path's file identity (dev, index,
  size, mtime, ctime) before and after and reads again when a save replaced the file meanwhile
  (up to 50 times, then OSError). Without the retry 258 of 1,000 loads failed on Windows.
- **Compile cost (side work, maintainer 2026-12-06)**: this build's ninja log, 82 units, 1,434
  unit-seconds at 20 jobs. `binding_warnings.cpp` (29 lines) took 30 s and `bindings.cpp` (115)
  34 s: the binding headers (pybind11 numpy / stl / complex + the matrix headers) cost tens of
  seconds in each of the ~10 binding units. Next: time one unit alone on an idle machine, then
  try a precompiled header for the bindings. `CpuIterative.cpp` (371 lines, 55 s) is Eigen/Dense
  and Spectra's solver templates: a fixed cost, not the per-dtype growth.
- **214 (`C + C.T` route)**: not the closure-pair kernel: the structure resolver's
  `stores_diagonal` asked any operand for `TriangularMatrixBase::has_diagonal`, and the
  symmetric classes derive from the packed triangle; a `C + C.T` closure packs no diagonal, so
  `(C + C.T) * T` became a strict triangle (diagonal 0, NumPy nan). Now only a triangle
  without its diagonal and an antisymmetric class have a structural diagonal.
- **220 on Windows**: the exit half does not reproduce (a daemon thread looping `pc.solve` and
  `A @ A` at n = 1500, main exits after 0.3 s: 5 of 5 runs end in 1 s). Fork is POSIX only.
  Stays open for the Linux machine (the pool's fork handlers and exit-time join).
- **198**: three causes. (1) The scalar kernels kept a triangle / diagonal / antisymmetric class
  only where `0 op s` is 0 (`preserves_zero`), so `* inf` / `* nan` with a dtype change went
  dense (the dtype-keeping float views stayed triangular): `keeps_structural_zeros` (a product
  always) at the kernel sites and in `bit_scale_view` (C * inf: cells inf and nan, the empty
  part 0). The `C - C.T` closure views keep `preserves_zero` (their zero cell would put nan on
  the antisymmetric diagonal). (2) The half-result branch widened a real operand to complex128
  (`in == FLOAT16 ? FLOAT64 : COMPLEX_FLOAT64`): an int8 triangle / np.float16(-7) went dense.
  (3) A structured half operand into a wider result had no typed reader: widened to its
  compute dtype first. Found on the way: `T / 0.0` (226, a question) and that float64 *
  np.float32 is float32 by PyCauset's documented rule (warned), not a defect.
- **Compile cost lead**: each ScalarKernels unit is one result type against every source dtype
  and class; reading sources through the wide row reader in tiles would cut the source side
  from ~12 types to 3 (after R1; needs timing).
- **196**: a closure or cast view after a write is materialized, but the scalar kernels read no
  view class, so `S - 1`, `2.5 * S`, `A / -1.0` of a written-into `C + C.T` / `C - C.T` went
  dense: scalar_op now runs on the view's packed copy (the unmaterialized route already did).
- **`test_closures` `C*inf`**: expected dense ("0 * inf is nan below the diagonal"), the rule
  before R1.md §8's zero standard; now the triangular view, as eager.
- **203, 206, 207, 208** (tester P's one-liners): Myrheim-Meyer's f(d) in logarithms (dmax >= 115
  overflowed) and finite bounds; `compute_k` takes real numbers only; the plotters re-raise the
  export guard's MemoryError with a plot's advice; `MinkowskiDiamond` equality by dimension.
  **209** deferred with 49 (dimensions above ~12).
- **202** (docs): `validate=False` trusts the matrix; the page now says results on a non-order
  are not defined. **204**: `max_relations` checked as `max_points`, None draws all. **205**: the
  causet API's raw messages in its own words (a diamond past int, the spacetime class, plots of
  a matrix, 2-D points, malformed poset relations); `causal_matrix(-1)` keeps NumPy's wording.
  **224**: `save(A, "")` FileNotFoundError, `load(dir)` IsADirectoryError, `verify` a bool.
- **VS 18 (MSVC 14.5x) compile of a6be825** into build/win_msvc18: clean, 82 s (CI's Windows compiler).
- **Compile cost, measured alone (idle machine, VS 2022, one unit at a time)**: the ninja
  log's per-unit times at 20 jobs are ~5x inflated by contention (binding_warnings 30 s in
  the log, 5.8 s alone). Alone: CpuIterative 16.8 s (Eigen + Spectra), bind_matrix 13.7,
  Conversions 9.4, CompareScalar 8.7, LinearAlgebra 7.8, ViewReadComplex128 6.6, bindings 6.2,
  CpuElementwiseSubtractFloat 6.2, binding_warnings 5.8 (the binding headers' floor),
  ScalarKernelsFloat64Structured 4.6, ScalarKernelsFloat64 3.6. No unit dominates: what is left
  is breadth (82 units). Candidates, smallest risk first: a precompiled header for the ~10
  binding units (~5 s each of headers); Spectra / Eigen kept to one unit (already); the
  ScalarKernels source-type cross product (above). Next to measure: per-unit peak memory
  (the 2.5 GB rule) and the total CPU-seconds of a clean -j1 build.

- **CI on 3c3e3015**: green (Linux, Windows, sanitizers).
- **`pytest tests/scale`** (Windows, 8 min): 129 passed, 3 failed: `test_elementwise_between_dtypes
  [float16xfloat32-*]` still expected float16 (the rule before 2026-12-05's "half precision with
  a wider float widens"; the suite was not run after that change). Expectation fixed.
- **Round 16** started on snap16 (3c3e3015): tester A (structural zeros in products and
  dtype-changing scalars, every class pair, core dtypes), tester B (random chains, thread
  counts, file-backed storage, save / load concurrency, error paths).
- **219 (part)**: the function forms (`pc.add`, ..., `pc.bitwise_*`) take a 0-d array as a
  scalar; a vector with a row vector is a row (VectorOps `binary_op` took the first operand's
  orientation; the comparison and bitwise bindings too): `v + w.T`, `ndarray + v.T`, `v < w.T`.
- **185 (part)**: `range` keys are integer arrays (NumPy's reading), a float slice is Python's TypeError.
- **226 answered (maintainer)**: division by zero follows NumPy (no change; R1.md §8, Differences from NumPy). **227 (new)**: no RuntimeWarning on division by zero.
- **Round 16, tester A** (structural zeros in products, dtype-changing scalars; about 55,000
  cases, no crash): VERIFY 228-234. Fixed 229-232 (core, real dtypes): the matrix-vector rule
  zeroes the matrix's own non-finite values too (inf x inf was nan); an inf factor view enters
  products with its class (it was written out dense); a structured view with an inf factor is
  written out before matvec in every dtype (float32 had no kept magnitudes, so the factor went
  after the sum); the element-wise post-pass zeroes nan at every structural position. 228
  (complex products) deferred under "complex infinities are not R1"; 233, 234 niche / class.
  The shared scan is `nonfinite_entries` (LinearAlgebra.cpp).
- **Round 16, tester B** (about 27,000 programs: random chains, threads, storage, error paths;
  no crash, no wrong value with finite data): on the old snapshot; its inf x inf (229) and
  strict-triangle diagonal (232) were already fixed. New: 235 (a rectangular identity's zeros,
  in products and element-wise; the element-wise post-pass now covers any off-diagonal
  structural zero in a dense result, a lower triangle times dense too), 236 (`vector(None)`),
  and an overflowing view in the matrix-vector scan (2 * [[1e308]] holds inf: the stored
  magnitudes' shortcut is skipped when the factor leaves the range). Complex infinities (its
  F2, F5) are 228.
- **228 decided (maintainer)**: after R1; later, structural zeros absolute for complex too.
- **Round 17, tester C** (non-finite values on every route, real dtypes; about 100,000 checks,
  no crash): VERIFY 237-245. Fixed: 237 / 238 / 245 (a scaled rectangular identity: its factor
  moves to the other operand, (s I) @ X = I @ (s X), so the guards never write it out dense; a
  dtype-changing scalar keeps it an identity), 239 / 240 (a single-precision product rounds its
  double operand first on every route: the structured kernels read it in double). Open: 241
  (signed zero of a negative-factor view vs its copy), 242-244 (niche: identity norm, float16).
- **Round 17, tester D** (causal-set workflows end to end, to n = 20,000): no finding; two doc
  points fixed (2-D index arrays; causal_matrix's random fill is not an order). **227**
  documented ("No floating-point warnings"); **241** documented (a structured copy has +0.0 in
  its empty part, a negative-factor view NumPy's -0.0: pinned by tests on purpose); **242**
  fixed (the identity's norm as a sum of squares).
- **`python -m tests.atlas.large`** (Windows, 92f8105, n = 1030 / 386, RAM): 25,386 cells, ok
  16,581, unavailable 7,719, raises (as NumPy) 1,086, **no wrong cell**, 27 min.
- **Round 18 (workflow)**: the maintainer asked for deeper checks and the promised scale
  (million-element causal sets): testers on snap18 (92f8105) incl. n = 10^6 out of core, each
  finding adversarially verified by three independent refuters.
- **Round 18's first run died with the Claude Code process** (its testers' child processes
  kept running and were stopped by hand: the medium tester's `run_big.sh` loop relaunched its
  runs). Its scale run, crowded by four testers, measured 1.2-2.3x the BENCHMARKS times with
  the system's available memory at 0: contention, not a regression (below). Restarted as
  round18b: the focused testers in parallel, then the scale tester alone.
- **n = 10^6 alone (Windows, 92f8105, `benchmarks/out_of_core.py`, Chrome open)**: sprinkle
  221 s (198), relations 27.4 (26), future 24.3 (24), chain 29.6 (29), layers 29.3 (29), top-10
  Pauli-Jordan 766 s (747), private <= 1.55 GB; MM 4.001, height 69. No regression. Monitor (5 s
  samples): scans read 1.55 GB/s, the eigensolver 1.80 GB/s (peaks 2.08) at CPU ~50%, available
  RAM 6-11 GB (the resident part in use); CPU package up to 90 C, the NVMe up to 82 C (its
  warning is 84 C: a faster read path may meet the drive's thermal limit on this machine).
- **Leftover**: a 58.2 GB `c1e6.bits` from 2026-12-03 in the Claude app's redirected
  LocalAppData (`...\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\pycauset_exp`); processes
  started from the Claude app that write to %LOCALAPPDATA% land there. Not deleted (the
  maintainer's call).

## Session 19, part 2 (2026-12-06, Windows): explicit reads for out-of-core scans

- **Decision** (maintainer): the explicit-read path into R1, before anything else (R1.md §8).
- **Map and design** (two workflows: five readers + critic; five adversarial design reviewers +
  synthesis): review/features/EXPLICIT_READS.md. Probe (`benchmarks/disk_read_probe.py`, on the
  12-03 leftover 62.5 GB c1e6.bits): unbuffered 4 MB reads 3.40-3.48 GB/s with 2-24 readers on one
  overlapped handle, 2.0 at 64; 1 MB blocks ~1.8; a synchronous shared handle serializes.
- **Built**: core::RangeReader (route once per operand per call: logged `io.explicit` /
  `io.mapped: <reason>` with debug_trace::log_only), MemoryMapper's overlapped direct read handle
  (ReOpenFile at map time; sector check), the written-copy-on-write flag, the resident prefix,
  flush once per storage version (FlushViewOfFile under the write-behind lock, ERROR_LOCK_VIOLATION
  retried), io_error -> OSError. Kernels: bit_rows_pass (pieces of >= 128 rows, double buffering,
  resident ranges interleaved), count_ones (ranges of equal bytes), ranks_triangle (blocks with
  prefetch). Linux: the mapped route, unchanged.
- **What measurement changed** (each in EXPLICIT_READS.md): cached reads lost to direct ones
  (cache hits cost ~1.5 CPU-s/GB); 4 MB pieces shrank the kernel's blocks (CPU-bound); read-then-
  compute left the disk idle; resident ranges scheduled last idled it again; a per-call flush of a
  clean 62.5 GB view cost seconds. Pass at n = 10^6: 27.3 -> 14.6 s; row sums 26.8 -> 14.5 s.
- **The drive's thermal limit**: the 970 EVO throttles to 0.6-0.9 GB/s for minutes after ~2 min at
  2.5+ GB/s (controller ~100 C): top-10 eigenvalues 766 -> 696 / 801 s (throttled 27 / 44% of the
  phase). Short scans keep the gain: chain / layers 29.5 -> 22.9 s, row sums 24.3 -> 18.2 s.
- **Code review** (four lenses, a skeptic per finding): no wrong-value or crash defect; fixed: the
  tests never did a direct read (their small files lay inside the resident part: now resident off
  and a read counter asserted), the closure test wrote GB eagerly under PYCAUSET_LAZY=0 (lazy only),
  the route log overwrote the last-kernel trace, failure reasons, docs.
- **The Linux wheel (VERIFY 246)**: Wheels red on ubuntu only since 12-05 (it runs only when the
  build files change), three parametrizations of the 12-05 test of scaled single-precision
  views: `(pc.matrix(a) * s).astype("complex128")` of a 5 x 5 complex64 gives the unrounded
  double product at [4, 4] alone (kernel `scalar.complex_view`, `view_values` into complex128).
  CI's Linux job (GCC 13.3), the Windows wheel and the same loop alone under GCC 15.2 -O3
  (MinGW, 25 lengths x 3 factors) round every element; the wheel's compiler is GCC 12.2.1
  (gcc-toolset-12). The engine has `-ffp-contract=off`, so no fused multiply-add. 5aa0c051 builds
  the Linux wheel with gcc-toolset-13; not reproduced under GCC 12 here (no compiler in WSL).
- **Maintainer's questions, answered from the measurements**: (1) does pushing the disk harder
  backfire through throttling? The throttling is the NVMe's, not the CPU's (CPU below half
  during scans); short scans keep their ~1.85x, the 12-minute eigenvalue run breaks even (its
  throttled average ~1.65-1.9 GB/s against the mapped route's steady ~1.8): over a long run the
  drive's cooling sets the average whether the reads burst or are paced, so a pacing limit would
  gain little here and cost every cooled drive up to ~1.8x. Not built. (2) would a smaller dtype
  speed up the eigenvalues ~8x (n^3)? No: at n = 10^6 the Krylov solver reads the bit-packed
  matrix (1 bit per element) once per product, 31 products; the float64 vectors are 240 MB of
  the 1.45 TB read; n^3 is the dense solver's cost, and a narrower dtype keeps n (~2x there at
  most, from SIMD width and bandwidth). The lever is fewer passes (a block eigensolver).
- **Library size (side work): one module, no export tables.** The core DLL exported all its
  symbols (CMake's WINDOWS_EXPORT_ALL_SYMBOLS): 28,521 names, ~210 characters each, 5.7 MB of
  names, for the 178 the extension imports (dumpbin); the extension exported 15,794 "for plugins"
  (only experimental/cuda, on hold). Relinked from the same objects (VS 2022 Release): today 5.19 +
  19.52 MB; the extension without its exports 1.65 MB; the core's objects linked into the extension
  with no exports 13.78 MB in one file (-44%), links 1-3 s each way (no build-time change). That
  module passed test_explicit_reads + test_regressions (1,235 tests). Made it the build: the core
  an OBJECT library (a static one would drop unreferenced objects), linked into `_pycauset` and the
  C++ tests, hidden visibility on Linux; PYCAUSET_CORE_DATA (dllimport data) gone; build.sh,
  CLAUDE.md, the Windows repair script, the DLL search setup (its build-directory guesses for the
  core DLL gone) and the notices follow. experimental/cuda would get its own copy of the core:
  noted there. Adversarial review (four lenses, two skeptics per finding; 28 agents): no build,
  install or run-time defect; confirmed and fixed: the Linux module was not "init function only"
  (python_add_library sets no visibility, unlike pybind11_add_module: the bindings were default
  visibility, hence PYCAUSET_BINDINGS_HIDDEN): hidden visibility on `_pycauset` too and a version
  script (`cmake/module_exports.map`: PyInit__pycauset global, the rest local, for the standard
  library's default-visibility instances); the C++ tests take the objects from a static archive
  (`pycauset_core_tests`), each linking only what it uses (an object library put the whole engine,
  with RelWithDebInfo debug information, into each of the four); the comments and docs that still
  described a core library (ProcessState.cpp, Architecture.md, Build System.md, CHANGELOG,
  BASELINE.md recipes, wheels.yml, the CUDA README). A Linux tree that still holds
  python/pycauset/libpycauset_core.so fails the stubtest test (its allowlist entry is gone):
  tools/build.sh deletes it. CI on a56749ab green (Linux, Windows, sanitizers, both wheels); the
  Linux wheel's module exports `PyInit__pycauset` alone (nm -D in WSL), 2.7 + 20.4 MB -> 21.9 MB
  (stripped already: little to gain there), the wheel 15.2 -> 14.9 MB.
- **Checks on the one-module build (a56749ab, Windows, light background runs)**: `PYCAUSET_LONG=1`
  test_explicit_reads 18 passed (n = 120,000 both routes identical); `pytest tests/scale` 132
  passed (8 min 52 s); `python -m tests.atlas.large` 25,386 cells: ok 16,581, unavailable 7,719,
  raises (as NumPy) 1,086, **no wrong cell**, the same counts as on 92f8105 (29 min, below-normal
  priority). The n = 10^6 benchmark rerun did not run: C: had 45.6 GB free (105 GB earlier the
  same day; no visible file accounts for it: shadow storage suspected, unchecked without admin).
- **Round 18 (round18c) paused for the usage limit**: 134 agents done (five testers, all their
  skeptics), the medium tester and the scale phase left; resume with resumeFromRunId
  wf_191605f2-2b2. The medium tester again left a `timeout ... python big2.py` relaunch loop
  behind (a bash parent outliving the agent): stopped by hand. Next rounds: tell testers to run
  no shell loops at all, and check for orphans after every stop.
- **n = 10^6 benchmark again (a56749ab, explicit reads, machine quiet, 22:24)**: sprinkle 253 s,
  relation fraction 25.4, future sizes 19.9, longest chain 22.9, layers 22.8, **top-10
  Pauli-Jordan 623 s** (31 products of 19-21 s each, steady: no throttling slump this run; earlier
  runs 696 / 801 s), private <= 2.0 GB. The run left no file behind (normal exit).
- **247 (maintainer, WinDirStat)**: killed runs leave their `.pycauset-tmp` files: 40 GB from the
  stopped n = 800,000 sprinkle, deleted by hand with the 12-03 `c1e6.bits` (C: 45.6 -> 178.5 GB
  free). Open, core.
- **n = 1,400,000 (Windows, a56749ab, quiet machine)**: a 114 GB causal matrix (3.6x RAM): sprinkle
  525 s, relation fraction 46.9 (Myrheim-Meyer 4.000), future sizes 38.5, longest chain 44.4
  (height 75), layers 43.4, **top-10 Pauli-Jordan 1,257 s** (31 products, ~40 s each), private
  <= 2.7 GB; no file left. Scales as n^2 from 10^6 (1.96x the bits: 1.9-2.0x every row).

## Session 20 (2026-12-06/07, night, Linux cloud VM): the block eigensolver, 247, 220
Branch `claude/cool-franklin-vghdt0` (the session's rule: CI runs on main and pull requests only,
so it did not run on these pushes; Windows has not compiled this code). Eigen 3.4 and Spectra
1.0.1 from apt here (GitHub archive downloads refused by the VM's proxy), pybind11 2.12 from pip.
- **Block eigensolver (R1.md §8)**: the map, a NumPy prototype (`benchmarks/block_krylov_prototype.py`)
  and the design with its adversarial review (review/features/BLOCK_EIGENSOLVER.md), then built:
  `bit_rows_pass` takes a width (the outer pass shared, the inner tile loop `bit_rows_tile<..., W>`
  templated, picked once per call), each of the w products bit for bit the single one (tested
  for w = 4, 8, 16, thread counts 1 and 4); `matrix_block_multiply` / `matrix_block_width`
  (LinearAlgebra.cpp; the lazy closures k (C +- C^T) from 32,768 rows, else column by column);
  block Krylov-Schur with W = A V kept for symmetric and antisymmetric input (CpuIterative.cpp;
  antisymmetric from the Hermitian -iH, values exactly imaginary in exact pairs), every returned
  value checked with a fresh product (RuntimeError on failure), threshold max(tol max(|w|,
  eps^(2/3)), 64 eps sqrt(n) |w_1|); Spectra's Arnoldi stays for the rest. Two fixes on the way:
  a Gram-based orthonormalization lost rank at n = 70,000-100,000 ("the block basis lost its
  rank"): two eigen-based rounds with a 1e-7 floor; the w-wide scatter compiled to scalar adds
  until row i's values were copied to a local array (3.2x -> 2.05-2.2x a single pass at w = 8).
  **Measured (4 vCPUs)**: n = 600,000 out of core (22.5 GB, 1.5x RAM): single pass 36-39 s, 4-wide
  38 s, 8-wide 52.9 s; top 10 at w = 8 689 s / 14 passes, at w = 4 801 s / 19 passes, today's 31
  products ~1,160 s (estimated from the passes); the same values. In RAM level with Arnoldi
  (n = 100,000: 9.7 s against 8.5 s). Default width 8; `pc._native._set_eigen_block_width` for
  the Windows A/B.
- **247 (Linux / macOS fixed)**: a temporary file's name is removed once it is mapped
  (`MemoryMapper::set_temporary`), `_live_temp_files` lists the live ones (set_backing_dir's
  warning and the storage tests used the directory listing). Test: SIGKILL leaves no file.
  Windows: planned in VERIFY 247 (the POSIX-semantics delete disposition), not compiled.
- **220 (Linux fixed)**: reproduced both halves (fork while a thread is in `pc.solve`: the fork
  returns, the solving thread never does; exit with a daemon thread in BLAS: 1 run in 3-4 hangs).
  gdb: OpenBLAS stops its workers in its fork handler and in its destructor while another
  thread's call is in flight. NumPy hangs the same way after a fork (5 of 6 runs) and exits fine.
  `BlasGuard.cpp`: every BLAS wrapper marks its thread busy (per-thread flag); fork and exit wait
  for no busy thread and hold new calls. Both new tests time out without the guard (checked by a
  build with the install call commented out). Compiled out on Windows.
- **191 (part)**: `eigvals_arnoldi` of a matrix with inf / nan returned nan values on the dense
  route of small problems (an antisymmetric or general 3 x 3) and raised an unrelated Schur
  failure on Arnoldi's: every route raises "inf or nan" now (Spectra's operator checks its
  products as the block solver does; the dense route checks the matrix).
- **CI-equivalent Linux build** (no CI on the branch): `-DPYCAUSET_WERROR=ON -DBUILD_TESTS=ON`
  with `-Wall -Wextra` in build/ci (googletest 1.14 from apt: the proxy refuses GitHub archives),
  clean; ctest 5 of 5.
- **Block solver fuzz against NumPy** (random symmetric / antisymmetric, n = 4-1,500, k = 1-23,
  RAM or file, scaled 1e-150..1e150, low rank, repeated and clustered eigenvalues): first run 28
  of 150 off. Fixed: the relative test's floor was Spectra's absolute eps^(2/3), so matrices of
  norm 1e-16 (rounding noise) to 1e-150 returned Ritz values wrong by up to 60%; the floor is
  eps^(2/3) |w_1| now (`test_block_solver_accuracy_does_not_depend_on_the_matrix_scale`, fails
  for 1e-150 and 1e-16 without it). Documented: with one product per pass, an eigenvalue of
  multiplicity > 1 comes back once (any single-vector Krylov method; Spectra's too). Then 400
  seeds: 0 off. The 8-wide closure route against forced width 1 (4D / 3D / 2D, n = 33,000,
  k = 1-20, both closures): the same values to 2e-13 relative; from k = 10 the 8-wide route is
  also faster in RAM (2D k = 20: 5.3 s against 7.3 s).
- **189 (speed, fixed)**: `norm(M, 1 / -1 / inf / -inf)` read the matrix into a float64 /
  complex128 copy and a second copy of |M|, then summed on one thread (and the first version of
  the fix ran inline: ParallelFor runs fewer than 32 items on the calling thread). Now blocks of
  rows on the pool, each sum in the same order: 776 norms (every class, dtype, view, nan / inf)
  bit for bit as before. n = 4097: float64 120 -> 11-23 ms (NumPy 43-47), complex64 300 -> 73-96
  (NumPy 27-33; hypot per element, kept).
- **190 (speed, fixed)**: `svdvals`, `eigvalsh`, `pinv`, `cond`, `matrix_rank`, `norm(M, 2 / -2 /
  'nuc')` of a DiagonalMatrix / IdentityMatrix wrote it out and ran dense LAPACK (n = 2049:
  0.8-3.1 s). Structure rules in Decompositions.cpp read the typed diagonal, rounded to the
  LAPACK precision: |d| sorted for the singular values (the four that go through them), the real
  parts sorted for eigvalsh, a DiagonalMatrix of 1 / d above the cutoff for pinv. Inf / nan and
  windows keep the dense route. Every dtype x view (T, conj, scaled, identity x scalar) against
  NumPy: 0 off; n = 2049 under 1 ms. inverse_compute's local `set_complex` became a file-level
  function (pinv uses it).
- **191 (part)**: `eigvals_skew` / `eig_skew` of an exactly skew-symmetric matrix with inf
  returned nan (zheevd, info 0); they raise LinAlgError "Eigenvalues did not converge" now, as
  NumPy's eigvalsh (nan cannot pass the skew check).
- **218 (speed, fixed)**: bool + / - bool (int8 counts) took each bit out of its word in turn.
  A 256-entry table turns 8 bits into 8 bytes; a + b is a word add, a - b is expand(u & ~v) |
  0xFF * expand(v & ~u). n = 4000: one thread 17.4 -> 4.1 ms, four 1.4 ms (NumPy 6 on the VM).
- **233**: no longer reproduces (fixed with 239 / 240: `single_precision_product` rounds the
  closure first, complex64 by both routes); a guard test added. A patch to the complex closure
  product's dtype was written and dropped: that route is reached by complex128 vectors only.
- **234 (class, fixed)**: wider than reported. A single-precision NumPy scalar narrowing a
  structured complex128 operand to complex64 went dense for the diagonal, identity, Hermitian
  and every view (factor, conjugation) of the others: the complex64 kernels read no complex128
  structured storage. ScalarOps rounds the operand to the result dtype first, class kept (as the
  dense route rounds, 240). Also complex D / 3 (any complex dtype) was dense: the complex
  kernels gained complex diagonal / identity sources, and a view's diagonal is written out first.
  Bit for bit the dense route's values. Left: Hermitian / real scalar is dense (class only).
- **90 / 185 (part)**: the structured classes' slice / mask assignment converted an array
  right-hand side element by element (a complex array into a real class raised TypeError, uint8
  from an int64 array OverflowError); dense casts arrays as NumPy's astype. `setitem_elementwise`
  now casts a non-Python value with the dense route's warning and astype first. And 90's
  element write: `py_to_element` (matrices and vectors) casts a NumPy scalar or 0-d array that
  the Python-number rules refuse as NumPy does (unsafe astype; only on the refusal, so the
  common writes make no NumPy call). Open: 185's `UnitVector.conj` zero signs.
- **Compile cost, Linux (GCC, Release, a clean `ninja -j1`, each unit timed and its peak memory
  read by a compiler launcher; the VM, otherwise idle)**: 84 units, 987 CPU-seconds (16.5 min
  wall at one job). **Peak memory: 1.75 GB at most** (CpuIterative, Eigen + Spectra), then
  bind_matrix 1.30 GB, bind_vector 1.24, Conversions 0.90; every unit under the 2.5 GB rule,
  the scalar kernel units 0.42-0.64 GB (the complex diagonal sources added tonight: 0.59 / 0.64).
  Time: bind_matrix 48 s, Conversions 44, ViewReadComplex128 38, CompareScalarInt 36,
  CompareScalar 35, bind_vector 34, CpuIterative 34, Reductions 31, LinearAlgebra 28; the 7
  binding units 130 s in all, binding_warnings (29 lines) 7.0 s / 480 MB, so the binding
  headers' floor is ~7 s x 7 units, ~5% of the build: a precompiled header would save at most
  that. On GCC the weight is the templated view readers and comparisons (Conversions, ViewRead*,
  CompareScalar*: ~190 s, a fifth); next lead there, not the bindings.
- **201 (part)**: `(C * 0.5).astype("uint64")` was dense (lazily and eagerly now: the row's
  lazy / eager difference had become dense in both), every other dtype triangular:
  float_to_uint64 (164) writes dense and `convert` did not pack views over causal bits back.
  It packs them for that route only. 191's complex cholesky and 219's complex64 overflow
  products deferred under R1.md §8's "complex infinities are not R1".
- **201 (part)**: `(inf * S).astype("float32")` of a skew-Hermitian S raised "Diagonal of an
  antisymmetric matrix must be zero": the direct cast read the diagonal's real part as
  0 * inf = nan, then packed it antisymmetric. A Hermitian-kind view (factor, conjugation) into
  a real dtype is now written out in its own dtype first (the packed copy applies 24b), then
  cast; the same values as `.copy().astype`.
- **234 (rest)**: `H / 3` of a Hermitian (skew-Hermitian) matrix was dense in its own dtype:
  the symmetric-family branch of the scalar kernels kept the class for real sources only. A
  plain Hermitian-kind source under a finite real scalar (`*`, `/`, and `+` / `-` for a
  Hermitian) keeps its kind: one pass over the stored values; bit for bit the dense route.
- **185 (rest)**: `UnitVector.conj()` keeps its class and read `0 + 0j` at its zeros (NumPy's
  conjugate of a stored 0 is `0 - 0j`; the matrix classes' views already read it). Its element
  read now uses `structural_zero` (ViewValue.hpp), and `as_row_matrix`, which export, copies
  and every operation reading a unit vector go through, writes that value at the zeros when it
  carries a sign; complex128 / complex64, `c`, `c.copy()`, `-c`, `c * 2`, `c + u` all match
  NumPy's signs. 201's INT32_MIN cast is 22's cast decision (recorded in 201's row), not a
  one-liner.
- **191 (rest)**: `matrix_power(2.0**600 * I, k)` was a DenseMatrix (k = 2) or a DiagonalMatrix
  (k >= 3, the factor inf by then): `dispatch_matmul`'s out-of-range composed-factor guard wrote
  both identities out dense, and the non-finite-factor and view-range guards turned an inf-factor
  identity into a diagonal, all before the identity rule, which composes the factors (NumPy's
  diagonal product, inf / 0 / subnormal alike) and keeps the zeros structural. A float64 /
  complex128 identity pair the rule takes now skips those guards (a complex inf factor still
  goes the old way: complex infinities are not R1).
- **201 (sum digits)**: summation order, for the maintainer to accept (NEXT §5). Both lazy sums equal `math.fsum`'s exact value (a view
  sums its stored values and multiplies once: `sum(0.1 * C)` is 0.1 x the relation count); the
  copies add rounded terms in the engine's order (`sum(0.1 * C).copy()` 1711.2000000000032,
  NumPy's pairwise 1711.1999999999998; the AntiSymmetricMatrix copy of `-(1e300 * (C - C.T))`
  8.2e288 from 66049 terms of 1e300). Documented in Differences from NumPy.
- **243, 244 (half)**: float16 `(M * inf).sum(axis=0)` was `[inf, -inf]` (NumPy `[inf, nan]`):
  axis sums are `M @ ones`, and the half matrix-vector route let the device apply a non-finite
  factor after the sum (`view_rounds_values` covers finite factors only). It now writes such a
  view out with its class (convert, Keep::Structure; dense only if the factor stays), and a
  non-finite vector factor likewise. `(identity(2, "float16") * 2) @ B16` had nan where B's inf met
  a zero: the rounding guard of `dispatch_matmul` wrote the scaled identity out dense before the
  identity's scaling rule; square identities skip that guard (the scaling is `B * s`, the view
  rule's rounding).
- **225 (half)**: float16 `T @ T` was dense: the triangular product rule (R3) had no half kernel.
  It now brings a half pair to float32 / complex64 triangles, multiplies, and rounds once
  (`convert`, Keep::Structure), the dense rule's (R5) own widening; `matrix_power` of a float16
  triangle stays triangular and its zeros structural (an inf met them as nan). n = 1500, causal
  0/1 values: 30 ms (float32 triangle 27, the dense half product 26).
- **Atlas regenerated (Linux)**: 103,721 cells, **no wrong cell**, ok 66,239 (fast 65,604,
  written out 635), unavailable 32,948, raises 4,534; 42 s of cells. The committed atlas was from
  45a97bd (12-06 morning): 238 more cells write out first, all from earlier sessions' rules (a
  scaled half / single view is read as its rounded values: norm, matvec, vecmat; transposed
  half triangles under complex scalars), checked on a build of f6719d7 (tonight's start), which
  gives the same paths; bool comparisons of transposes read in place now (18 cells).
- **`tests.atlas.large` (Linux, 8e03191, n = 1030 / 386, RAM)**: 25,386 cells, ok 16,581,
  unavailable 7,719, raises (as NumPy) 1,086, **no wrong cell** (the Windows run's counts), 18 min.
- **107**: real float `sum(axis)` / `mean(axis)` were `M @ ones` through BLAS gemv, whose last
  bits followed the thread count (float64 n = 700 / 1500, float32 n = 1000: every axis). The
  complex axis kernel (additions in complex128, blocks fixed by the shape) is now one template
  for real and complex (`sum_axis_float`); a plain float32 / float64 DenseMatrix is read
  straight from storage (`chunk_sum_real`, the full sum's four accumulators). A real diagonal /
  identity and closures over bits keep the product route (O(n), bit kernels). Blocks hold at
  least ~32K values (64 blocks of 8 rows at n = 512 cost more in wake-ups). NumPy 2's sums
  start at +0.0 (a column of -0.0 sums to +0.0): kept. Timings (ms, PyCauset / NumPy; "old" the BLAS
  route): float64 n = 4000 4.2 / 10.6 (old 2.8), n = 512 0.13 / 0.09 (old 0.15);
  float32 n = 4000 2.7 / 4.6 (old 1.2), n = 512 0.06 / 0.03 (old 0.07); triangular float64
  n = 3000 1.9 (old 0.8, NumPy on the export 20).
- **73, 69, 242**: an integer `sum(axis)` past 64 bits names the sum in its OverflowError (it
  said "Integer matmul overflow"); `norm`'s page now says the singular-value norms are in the
  input's precision (float32 / complex64: single, as `svdvals`; it said double) and lists the
  LinAlgError for inf / nan (NumPy 2.5's `svdvals` gives nan for inf, raises for nan; PyCauset
  refuses both before LAPACK, as `svd` documents); 242 (`norm(1e300 * I)`) found fixed.
- **57**: int8 @ uint64 matrix-vector, vector-matrix and dot raised "no integer dtype holds both"
  (the dtype rule's error, from the routes' first `promotion::resolve`), while matrix @ matrix,
  `+` and `*` pick int64 / uint64 from the value bounds. The three vector routes now hand a
  uint64-with-signed pair to `dispatch_matmul` first (1 x n / n x 1), its bounded product.
- **97, 144 (docs)**: a block write into a symmetric-family matrix keeps the later of a mirrored
  pair (checked: symmetric, Hermitian, antisymmetric; the antisymmetric diagonal still refuses a
  non-zero): said in the Matrix Guide and the SymmetricMatrix page. The TriangularMatrix table
  and the Lazy page disagreed on which dtypes give a dense `A +- A.T`: all 15 checked, it is the
  storage tier (unsigned, float16, complex_float16), and uint64 differences; the half `U +- I`
  rows were already triangular.
- **89, 91, 96 (and 90's signed case)**: structured classes broadcast an assignment's
  right-hand side through NumPy's `broadcast_to` (the selection's shape: rows x cols, a scalar
  index dropping its axis, or the paired length), so a length-1 index array pairs, a row
  broadcasts, and an empty selection checks its right-hand side (shape, and one value through the
  element rules). Element errors follow NumPy: `inf` into an integer `OverflowError`, `nan`
  `ValueError`; a NumPy scalar into a signed dtype is range-checked after truncation (and by a
  complex one's real part), `OverflowError` (it was cast: `int8 M[0, 0] = np.int64(300)` stored
  44; NumPy raises for signed dtypes, casts for unsigned ones and for 0-d arrays: measured for
  every integer dtype). A non-finite NumPy float scalar raises for unsigned dtypes too, where
  NumPy stores a platform-dependent value (0 for uint8): a listed difference. Index errors:
  mismatched arrays `IndexError` "shape mismatch" (NumPy's), 2-D index arrays and 2-D bool
  arrays on one axis `IndexError` (were `TypeError`), `np.True_` the bool-scalar message, and a
  sequence for one element `ValueError` "setting an array element with a sequence" (a bool
  element took a list's truth value). `BM[0:0, 0:2]` deferred: a BlockMatrix has a block.
- **103**: `causet(matrix=M, spacetime=st, seed=s)` with `validate` re-sprinkles `st` / `s` and
  compares (`!=`, `.any()`): a mismatch raises (coordinates() would contradict the order). A
  sprinkle is an order, so the compare replaces the O(n^3) check: n = 20,000 0.09 s (sprinkle
  0.044, compare 0.04) where the order check took 12 s. `load` passes `validate=False`.
- **118 (part)**: the Vector Guide's unit-vector dtype sentence corrected; `1e300 + V` found
  right; the -0.0 cases (`-0.0 - T`, `T * np.float32(-0.0)`: +0.0 in the empty part, NumPy -0.0)
  joined to 94's maintainer question.
- **58**: past 64 bits a signed floor kept int64, so results between 2^63 and 2^64 raised
  (`int64 [5, 7] + 2**63`, an int64 dot / outer / M @ v / sum(axis) / matrix_power of 2^63) though
  Value Bounds says "int64 or uint64". One rule now (`past64_signed`): int64 when the range needs
  a sign, uint64 when it is non-negative past int64, else NumPy's family; the matmul widening
  keeps int64 for negative operands (a conversion would wrap; dot reads them in 128 bits). Side
  effect: a non-negative int64 result whose *estimate* passes 2^63 is uint64 even when its values
  fit int64 (matrix_power of [[2^31 + 1]] squared): flagged for the maintainer. Tests that
  asserted the old raise now assert the exact uint64 values (and raise past uint64).
- **126**: a float / complex BlockMatrix casts its stored leaves to the grid's dtype on
  construction (float64 beside float32: the grid is float32, as the engine promotes), so element
  reads, `==` and a slice of float64 leaves agree with the export; `+` and `@` already did (the
  tiles cast). Integer grids keep their leaves (their values are exact in each). One persistence
  test kept per-child dtypes on a float grid: it now uses an integer grid and checks the cast.
- **Atlas** (add, sub, mul, matmul after 58's oracle change): no wrong cell; ATLAS.md changed only
  in the order of tied counts.
- **133 (docs)**: `pc.save` of a closure view (`(C - C.T).T`) or a slice of a transposed view
  keeps class and values but not the view (factor 1, not transposed); the save / load pages said
  "the view". They now say which views are kept; a test pins it.
- **179 (rest)**: `pc.dot(list, v)` / `pc.dot(v, list)` / `pc.matmul(list, v)` import the
  array-like (ops.matmul's vector branch called `@` on the raw list); orientation and
  `diag([2**40, 1])` found fixed; a masked array (read as its data, as `np.asarray`) and
  `np.matrix` operands (arrays: `*` element-wise) documented; the half `/ (-D)` structural +inf
  joined to 94.
- **179 (`/ (-D)`)**: a dtype-changing scalar over a negated float16 structured view gave +inf at
  the structural zeros (NumPy -inf). Both half routes (`storage_tier_scalar` for unsigned scalars,
  the last branch of `scalar_op_compute_raw` for signed ones) widened the operand with `convert`,
  which folds the factor into a +0.0 empty part. `widened_operand` now keeps a negative finite
  factor as a view (-a converted, then the factor -1: exact, rounding is symmetric) and the last
  branch uses it. 1,512 half cases agree with NumPy in value; the +0.0 zero signs of structured
  products stay 94's question (float32 alike).
- **128**: double -> float16 was `float_to_half_bits(static_cast<float>(d))`, two roundings
  (1 + 2^-11 + 2^-40 gave 1.0, NumPy 1.001). `double_to_float_round_odd` (the float nearest d
  toward zero, last bit set when inexact; masks, no branches) before the half rounding gives the
  single correct rounding (float's 24 bits >= 2 x 11 + 2). One constructor, so every route
  follows (astype, writes, fill, the view rule, packed casts, complex_half). 20,000 random
  values and the overflow / subnormal edges agree with NumPy; dense astype 3000^2 19.8 ms
  (NumPy 49). float16 + float16 still adds in float32, as NumPy's half arithmetic does.
  The complex_float16 import of float64 / complex128 input goes through complex128 (168's route of 128).
- **168, route of 6**: a complex operand into int8 / int16 / int32 had no typed kernel and went
  through `run_generic`'s int64 wide reader, then wrapped: nan, inf and 3e9 into int32 read 0
  and -1294967296 (NumPy and the float kernels -2^31; int16 24064, NumPy 0). `run_generic` and
  the virtual reader now cast the real part (Float64 wide) straight to a signed R narrower than
  int64, the float kernels' rule; uint8 / uint16 follow through int16 / int32. uint32 of
  out-of-range floats: NumPy gives 1294967296 for -3e9 in arrays of up to 3 elements and
  2147483648 in longer ones (AVX2), so there is no oracle; PyCauset keeps the int64-wrapped
  value (documented). uint64 already matched (164). 110's route checked: every float / complex
  cast of a scaled Hermitian with an inf diagonal agrees with NumPy.
- **168, closed reads**: `close()` drops the mapper; a structural zero (a triangle's empty part,
  a diagonal's off-diagonal, an identity, a unit vector) reads no storage, so it still answered.
  `PersistentObject` keeps a `closed_` flag; `element_get` / `vector_element_get` call
  `require_open()` (one branch on the fast subscript path). An identity or unit vector still
  takes part in operations (it stores nothing; documented on MatrixBase / VectorBase).
  168's route of 132 / 68 (pickle / copy of `UnitVector.conj`): checked, values and zero signs
  kept; nothing to fix. 168 is closed apart from what 132 / 94 hold.
- **63**: a half-precision row / column from a same-dtype vector writes since 30's fix; test added.
- **83**: a bool matrix pickles as packed bits (`np.packbits` per row; `_unpickle` unpacks with
  the shape): n = 2,000 causal set 4.0 -> 0.5 MB, twice the saved file. The export before the
  packing is still dense (n^2 bytes transiently); a packed native payload would avoid it.
  Storage and Memory documents pickling.
- **61**: `D @ A`, `A @ D` (a diagonal, or an identity of any shape, with any other class) went
  to R5: D written out n x n and a GEMM. R4c scales rows (columns) of the other operand read
  in blocks (`read_rows`), with R5's values: each operand rounded to the kernel dtype (float32 /
  complex64 for the half dtypes), one product, then the result dtype; integers exact, raising
  past the result dtype; structural zeros skipped (R1.md §8's rule, as R4 / R4b). The result is
  not zeroed when every element is written. n = 4000 float64: `D @ A` 470 -> 27 ms (NumPy's
  broadcast here 35), `A @ D` 26 ms, `A @ IdentityMatrix(n, n + 7)` 41 ms (NumPy 33).
  The loop is a function template (no lambda nested in a generic one: MSVC).
- **62**: a dense vector's slice went through a position list (3e7 uint64) and a copy element by
  element through get / set; a matrix's 1-D slice (`A[0, 1:]`, `A[:, 2]`) built a position list
  for `gather_dense_points` (0.41 s at 3e7). `gather_dense_line` (Gather.cpp): one strided copy
  of a row or column slice (memcpy in parallel blocks for a unit stride), the view kept as
  gather_dense_points keeps it; a vector's slice is its 1 x n row's. 3e7 float64: `v[1:]`
  340 -> 23 ms (NumPy's copy 67 here; NumPy's slice itself is a view), `v[::-1]` 26 ms,
  `v[::3]` 7 ms; row iteration of 4000 x 4000 29 ms (NumPy's row copies 23); `A[::-1, ::-1]`
  8 ms (NumPy's copy 37). Bits keep the packed gather.
- **60**: past one dgemm's exact range the integer product took the 128-bit triple loop (7.1 s
  at n = 1000 with values from 2^22; int64 n = 1537 52 s). `int_matmul_via_split_dgemm`
  (CpuMatmul.cpp): balanced base-2^w digits (w = (55 - bit_width(k)) / 2, so k 2^(2w-2) < 2^53;
  -1 is one digit, so digits are small where values are), one dgemm per pair of non-zero digit
  matrices, the terms summed in 128 bits with overflow checks (a partial sum past 128 bits
  hands the product back to the 128-bit loop, which raises); the result range-checked into R.
  int64 values to 2^28: n = 1000 0.10 s (NumPy 0.91), n = 1537 0.27 s (NumPy 3.4); uint64
  values from 2^63 exact.
- **117 / 151 / 224 (thread-count last bits)**: fixed (docs). Measured at n = 1000 on 1 / 2 / 4
  threads: PyCauset's own kernels (sums along every axis, element-wise, norm, dot, trace, mean,
  max, the symmetric product) give identical bits; `A @ v` and `A @ A` (OpenBLAS) differ in the
  last bits, as NumPy's do. Lazy Evaluation promised "the same bits on every run and machine";
  it now promises deterministic folding and thread-independent bits for PyCauset's kernels,
  and says BLAS / LAPACK results can differ between thread counts and CPUs. 151's other
  routes: 120 / 121 checked (slogdet of a scaled complex_float16 skew-Hermitian within 2e-8;
  test added), 57 fixed earlier.
- **56 (and 191's route)**: `eigvals_arnoldi` of a general matrix skips a nearly-equal-modulus
  eigenvalue on random matrices (the spectrum's edge: 53.59, 53.15, 53.08). Measured n = 1025,
  8 seeds, k = 1-10, A and A.T: 52 of 368 values replaced by a slightly smaller eigenvalue;
  m = 40 37, m = 50 27; SciPy's ARPACK `eigs` 62 of 184. Inherent in Krylov methods (a value never
  found has no residual to test); fixed (docs): the docstring says the set is the largest Arnoldi
  converged to, with the case and the remedies.
- **59**: an explicit thread count (set_num_threads, the environment variables) went to OpenBLAS
  as given. Reproduced here: 4-core VM, qr n = 1500 0.27 s on 4 threads, 3.2 s on 8, 6.6 s on 16
  (OpenBLAS's workers oversubscribe the CPUs). `blas_threads()` caps every count at the physical
  cores (the default did already); `threads_limited` had no other user and is removed. Now 8 / 16:
  0.18 / 0.17 s (NumPy 0.21). The pool keeps the count. The maintainer's 19-20-thread case on
  the 10-core CPU is the same cap (16 there was fast; 10 is the default): to confirm there.
- **22 / 201 (rest)**: an integer cast of an antisymmetric matrix that reaches the dtype's most
  negative value (int16 128 -> int8 -128) kept the class holding a value without a mirror; `-r`
  of the int32 case read the mirror as +2^31 (NumPy's values are -2^31 on both sides). An integer
  cast is modular, so it keeps antisymmetry everywhere but at that value: `convert` scans the
  result's stored triangle (`stores_lowest`, parallel, rows of the packed storage) and writes it
  out dense when it is there. AntiSymmetricMatrix's page says so.
- **R1 9(c), deliberate defects in tonight's kernels** (the Windows deliberate-bug run left no
  record; this one covers the code written tonight). Eleven one-line defects, each built and run
  against the engine and block-matrix suites, then the atlas, then restored
  (scratchpad script, not kept). Caught at once: the diagonal product's skipped zeroing on the
  wrong side, the strided slice copy's offset past its first block, the antisymmetric cast's
  scan missing the last column, OpenBLAS's thread cap, the block product's scatter and gather
  dropping a column. **Survived (holes, now closed):** the split dgemm's digit width one bit
  wider than k 2^(2w - 2) < 2^53 allows, one digit fewer than the balanced carry needs, its
  128-bit sum unchecked (random operands never reach the edges); the diagonal product's row
  offset past its first block of 2^18 / cols rows (every test had one block); the eigensolver's
  fresh residual check disabled (a correct product never fails it). New tests:
  `test_an_integer_matmul_by_split_dgemms_is_exact_at_its_digit_bounds` (operands designed in a
  NumPy model of the split: k = 2^kb - 1 products of 2^j with one odd term; every power of two
  for the carry; a k = 524,287 sum past 2^128 whose terms each fit, which wrapped to
  -1.28e16), `test_a_diagonal_times_a_wide_matrix_reads_it_in_several_row_blocks`,
  `test_the_eigensolvers_fresh_residual_check_raises_when_it_fails` (through a test hook,
  `_set_eigen_check_offset`: the check multiplies by A + offset I).
  Rerun of the five with the new tests: each caught by its test.
- **R1 9(c), batch 2: older kernels.** Eight defects: the LU pivots' parity and permutation,
  the float min / max nan test, the links' word carry, the layers' row union, the flipped
  comparison for a scalar on the left: caught. **Survived, now closed:** the value-bounds
  product without lo * lo (every test range was non-negative or symmetric:
  `test_an_integer_product_range_takes_the_product_of_two_negative_lows`, int64 operands in
  [-3.5 2^30, -2^30] whose squares are uint64); a bit column broadcast across 70 columns
  leaving its last word's padding set (`B | col`): every element reader masks the padding, but
  bits @ bits counts whole words, and `g @ g.T` was wrong
  (`test_a_bit_column_broadcast_against_a_wide_bit_matrix_keeps_its_padding_clear`; found by
  probing twenty readers with the defect built).
- **R1 9(c), batch 3.** Six defects: the element-wise bit tables (two operands' patterns
  swapped; the second row read from the first), compute_k's last column, the view reader's
  parallel spans past the first, the generic axis sums' row blocks past the first: caught. The
  scaled float32 view's column sums adding x * k unrounded (not the view's float32 value)
  survived: `test_a_scaled_float32_view_sums_its_rounded_values_along_an_axis` (a view's axis
  sums are its copy's, bit for bit) now catches it. Running total: 25 defects, 8 holes, each
  closed with a test.
- **R1 9(c), batch 4.** Caught: a spatial dimension dropped from the 64-wide sprinkle rows, the
  contiguous gather's last element, the row packer's bit 63. Survived: two defects in
  CpuSolver::dot's scaled branch (the tail element, the product's rounding). The branch was
  dead: its one caller sends plain (factor 1) vectors, scaled ones go through dot_views.
  Removed (the function refuses a factor now, as its contract says), and the live path checked
  the same way: dot_views' first element of a chunk dropped, a value one ulp off: both caught.
  `test_a_dot_of_scaled_vectors_multiplies_each_viewed_value` added for the views' product
  (integer values exact at every length, one element pins the rounding). Running total: 32
  defects (2 of them in dead code), 8 holes, each closed with a test.
- **R1 9(c), batches 5-6.** Caught: the bit matvec's byte tables (a triangle's early stop, a
  negative bucket skipped, a lane summed twice), the 1-norm's column sums past the first row
  block, the temp file's unlink once mapped, the metadata CRC, the payload checksum's check on
  load. Survived: the payload checksum ignoring the fourth 8-byte lane of each 32-byte block
  (its test flipped one byte in the first lane). `test_the_payload_checksum_covers_every_byte`
  flips each byte of a float64 matrix and an int8 vector of 45 (blocks, tail, bytes). Stray
  drafting notes after the checksum test removed. Running total: 40 defects (2 in dead code),
  9 holes, each closed with a test.
- **R1 9(c), batch 7: the Python layer** (no compile). The bool pickle without its bit count:
  caught. The int32 bound taking 2**31: survived. The container restarted during the run (the
  defect then applied, the size bound `n > 2**63`, was restored by hand from git; the
  four shard logs the killed run left in /tmp deleted); the size bound and `0, 2**63` refused
  as uint64 were run only after `test_python_integers_and_sizes_at_their_exact_edges` was
  written (all three caught by it). Running total: 44 defects (2 in dead code), 10 holes,
  each closed with a test.
- **R1 9(c), batch 8: comparisons.** The integer scalar's in-range test: caught. A bool
  matrix's complemented words (B == False) leaving the last word's padding set: survived (bits
  @ bits then counts it; `test_a_bit_compare_keeps_its_padding_clear` catches it). The closure
  word kernel's guard against an int64 scalar past 2^53: survives and is equivalent. NumPy
  compares a float64 array with an int64 scalar in float64, which is what the closure kernel
  does without the guard, and an integer closure's values (-2..2) are never near such a
  scalar. With the guard removed, `test_a_closure_compared_with_an_integer_past_two_to_the_53_is_numpys`
  (added) passes through the closure route. The guard only sends those scalars to the general
  kernel (kept; a candidate for removal). Running total: 47 defects (2 in dead code, 1
  equivalent), 11 holes, each closed with a test.
- **R1 9(c), batch 9: bit padding** (two holes above were padding). New
  `test_every_bit_result_keeps_its_padding_clear`: 35 routes that make a 70-wide bool matrix
  (bitwise, comparisons with matrices, scalars, rows and columns, views, casts, copies,
  slices, fills), each checked for values, count and bits @ bits; all agree on the current
  build. Defects: `~`'s last-word mask and its trailing words: caught. The triangle-to-bits
  conversion's mask and the unit-vector compare's bool fill mask: equivalent. Built
  together, every consumer tried (the closure compares, C == True, C | C.T, unit-vector
  compares' values, sums, ~, all, dot, matmul, bits @ bits) still agreed; their consumers
  mask again. Both masks are kept: they keep the invariant bits @ bits relies on. Running
  total: 51 defects (2 in dead code, 3 equivalent), 11 holes, each closed with a test.
- **R1 9(c), batches 10-11: Cholesky / QR / LU-solve wrappers, a scaled complex read.**
  Caught: Cholesky's upper part left unzeroed, QR's reflector copy one column short, the
  complex-result scalar kernel's integer factor dropped (atlas only), the solve's first row
  interchange skipped, trtri's +0.0 pass one column short. Two holes, each closed with a test
  that fails with the defect: a zero pivot at the triangle's first diagonal position was not
  refused (the singular test had its zero in the middle;
  `test_a_zero_on_any_diagonal_position_of_a_triangle_is_a_singular_solve` sweeps every
  position on a triangle, its transpose and a diagonal), and lstsq's cutoff eps * min(m, n)
  instead of NumPy's eps * max(m, n) passed (`test_lstsq_drops_singular_values_below_numpys_cutoff`:
  100 x 2, singular values 1 and 1e-14). Running total: 58 defects (2 in dead code, 3
  equivalent), 13 holes, each closed with a test. Queued for the next run: ScalarKernels'
  structural non-finite rule, inv's identity / diagonal zero checks, the exact symmetry test's
  superdiagonal, the antisymmetry test's diagonal; by ctest, the cgroup reader's tightest-level
  choice and its v1 inactive-file key (each cgroup test has one limited level only). The
  explicit-read route (RangeReader) is `_WIN32` code: not testable here.
- **Morning: Windows handoff.** A scan of the night's C++ against CLAUDE.md's Windows rules:
  no `__int128`, no lambda nested in a generic lambda (each visitor calls a function
  template), BlasGuard's pthread code behind `#ifndef _WIN32` (Blas.hpp's guard too). One
  break: a new local `small` in Reductions.cpp (a Windows SDK macro); renamed `few`, and the
  older `small` in the same file `least` (it compiled only because the unit does not include
  windows.h). NEXT.md rewritten as the takeover note for today's Windows session.

## Session 21 (2026-12-07, Windows machine): session 20 on Windows, the block solver's speed, 247
- **Session 20's 37 commits on Windows**: fast-forwarded locally (main had not moved). VS 2022
  (14.44) and VS 18 (14.51) compiled everything the first time, no change needed. Gates on the
  MSVC build: engine + blockmatrix, PYCAUSET_LAZY=0, atlas (48), ruff (tracked files: ~48
  untracked old benchmark scripts in the maintainer's tree fail it), stub, mkdocs: all pass.
- **247 fixed on Windows**: `set_temporary` removes the name with a POSIX-semantics delete
  (`FileDispositionInfoEx`, NTFS) on a DELETE handle from `ReOpenFile`; the regression test runs
  on Windows (TerminateProcess) and failed there before the change. At n = 10^6 the 62.5 GB
  matrix was live (C: free 368 -> 312 GB) with the backing directory empty.
- **Compile cost (MSVC)**: CpuIterative.cpp was the build's longest unit, 79 s of a 91 s build
  (the block solver joined Spectra's Arnoldi there); the solver moved, unchanged, to
  CpuBlockKrylov.cpp. MSVC total ~1,400 CPU-s; next: Conversions 43 s, LinearAlgebra, the two
  binding units and CompareScalar ~39-40 s each.
- **The block solver's speed on Windows** (BLOCK_EIGENSOLVER.md §6, Windows): MSVC's SSE2
  w-wide rows made an 8-wide pass cost 3.5-3.7 single passes in RAM (2.2 on the Linux VM); the
  rows now run on AVX lanes chosen at run time (MSVC intrinsics; GCC / Clang the same body with
  `target("avx2")`), 2.7-2.8, and with tiles of 2,048 values 2.6-2.7. Bit-identical to single
  products in RAM and at n = 10^6 out of core. n = 10^6 with 1 GiB of scatter buffers: single
  pass 18-19 s, 4-wide 21 s (2 waves), 8-wide 33 s (3 waves); top 10 width 4 411.7 s (17 passes
  + a 16-wide check), width 8 495.6 s (13 + check), against 623 s for Spectra's 31 products.
  Each wave ends with the disk idle: with the budget a quarter of the available memory (1-4
  GiB), one wave: 4-wide 19 s (a single pass's time), 8-wide 26-27 s.
- **Default block width 4** (was 8): with one wave, n = 10^6 top 10 in **380.1 s** at width 4
  (17 passes of ~19 s + a 16-wide check of 55 s), the same five mu as width 8 and the earlier
  runs; width 8 ~430 s projected (13 x 28 s + the check). A run before it took 458.9 s: two
  of its passes took 58-59 s, then the passes were back to 19 s (the third disk-heavy run in
  45 minutes: the drive throttling, most likely; no temperature log, LibreHardwareMonitor not
  running). The Pauli-Jordan test now checks width 4 (20 passes at n = 33,000) and width 8
  (the same values to 1e-9 of the largest).
- **247 at scale**: the confirmation run's predecessor, killed (Stop-Process) mid-solve: C:
  free 310.6 -> 368.9 GB within seconds, the backing directory empty.
- **Noted, not R1**: every loop of a long call prints its own progress bar, so a solve prints one
  per pass (and per wave): one bar for the whole solve would need nested progress scopes.
- **R1 9(c), batch 12 (Windows): the queued defects.** Each applied alone, built, the engine +
  block-matrix suites and the atlas run (2.5 minutes a defect here), restored with `git checkout`.
  Caught: the exact symmetry test from the second superdiagonal (`test_interop.py`'s small dense
  case), ScalarKernels' structural non-finite rule never applied (14 tests). Holes, each closed
  with a test that fails with the defect: inv's zero check on an identity's factor removed
  (`inv(0 * I)` returned an identity of factor inf, nan for complex) and the diagonal's zero
  check skipped at position 0 (one test for both:
  `test_inverting_a_singular_identity_or_diagonal_raises_at_every_position`); the antisymmetry
  test's diagonal check removed (a dense antisymmetric matrix with one diagonal element went to
  the block solver, which did not converge and raised: the residual check held, the choice was
  wrong; `test_a_matrix_one_element_off_symmetric_or_antisymmetric_takes_the_general_solver`,
  also the first and last superdiagonal). RangeReader (Windows only): the prefetch match without
  its length and the resident test as `pos <= resident` are equivalent today (every caller gets
  exactly the range it prefetched with the same `end_of`; a range across the resident boundary
  read through the mapping gives the same bytes); the step loop for pieces above 64 MB with
  `lead = 0` gave wrong products on the explicit route and no test read such a piece (pieces are
  >= 128 rows, so rows above 512 KB: 2.1-4.2 million elements, or a wide dense bool matrix):
  `test_a_piece_above_64_mb_is_read_in_steps_that_join_exactly` (30 x 40M bits, two ranges,
  the second's 75 MB piece mid-sector; 150 MB, ~3 s). Running total: 66 defects (2 in dead code,
  5 equivalent), 17 holes, each closed with a test. Left for a Linux session (ctest): the cgroup
  reader's tightest-level choice and its v1 inactive-file key.
- **The width-4 top 10 at n = 10^6 again, temperatures logged** (LibreHardwareMonitor running):
  388.3 s (380.1 s this morning), the same five mu, every pass 19 s; the NVMe rose from 51 C to
  78 C during the sprinkle and stayed there for the solve, the CPU package up to 86 C. 78 C did
  not slow the drive, so the morning's two 58-59 s passes stay unexplained (that run was the
  third disk-heavy one in 45 minutes; the drive may have been hotter).
- **Round 19 (focused): two Agent testers with the user docs only** (the machine rebooted
  between a first start and this run). Tester E, `eigvals_arnoldi`: 11 findings, VERIFY
  248-258; the session reproduced 1-5 before acting. One wrong result in a core cell: below about
  1e-158 the block solver's Gram matrices and residual norms underflowed (random directions,
  then every value passed its check: 3.16, 1.89 for 4.73, 3.0 at 1e-200). Fixed with exact
  power-of-two rescaling of sums of squares outside [2^-800, 2^800] (the normal range unchanged
  bit for bit); 1e153 and above had overflowed the same sums. Spectra's SimpleRandom gave seeds 0
  and 1 the same vector, so every 4-wide start block had 3 directions, and nearby seeds
  near-dependent directions after an invariant subspace: SplitMix64 now (n = 33,000: 17 block
  passes, was 19; n = 10^6 top 10: 15 passes + the check, **343.9 s**, was 380-388, the same mu,
  the NVMe up to 79 C). Where the block basis would reach n the dense solver answers (n = 600,
  k = 300: 0.12 s, was 67 s; also k = n - 1 of small matrices); its antisymmetric values are
  exact pairs, +i mu first. float32 with tol below its eps: ValueError at once. Arnoldi at 1e-200
  / 1e160: its products rescaled by a power of two. Docs: thread-count independence holds for
  closures and packed classes only (dense: BLAS), the Pauli-Jordan guide's 8-vector numbers, the
  default m, near-repeated eigenvalues. Below about 1e-280 the products are subnormal: no
  convergence, raises (documented). Tester F, out of core: **no wrong value, crash or hang in the
  explicit-read path** (bit-identical to the mapped route everywhere, NumPy or a coordinate
  reference); four findings open, VERIFY 259-262: a killed `C + C` leaves its result file (its
  name stays while it is computed), the sweep deletes files of live pids, `del` of a written
  12.8 GB temporary takes 7-12 s writing ~8.5 GB, Ctrl-C in `C @ C` takes 2-3 s.
- **Round 19, tester F's four (VERIFY 259-262).** F1: a new temporary was named from
  `CreateFileW` until `set_temporary` after the mapping: 5 ms per 200 MB result, up to 0.45 s
  with the disk busy writing the previous result (the loop `R = C + C`). On Windows the name now
  goes right after `CreateFileW` (`posix_delete`; tried first with ctypes: sizing, mapping,
  flushing and an overlapped unbuffered reopen all work on the deleted file's handle); the test
  fails 3 of 3 on the old code. F2: the sweep never checked a pid on Windows ("a file in use
  cannot be deleted": no longer so, the files share delete): OpenProcess + the exit code now;
  the two-process test runs on Windows. F3: closing the mapping of a deleted file writes its
  modified pages synchronously on Windows (ctypes, 6 GiB: 3.2-5.6 s in CloseHandle of the
  section, with or without `FILE_ATTRIBUTE_TEMPORARY`; `MEM_RESET` and `DiscardVirtualMemory`
  fail with 1224 on file-backed views): docs corrected, the fix (closing on a background thread)
  is the maintainer's call. F4: Ctrl-C latency is ParallelFor's grain (range / (threads x 16): a
  piece is ~1/16 of the call; 4,096 kernel chunks for 256 measured the same 1.9-3.2 s): docs
  corrected, a finer grain for long loops after R1.
- **Round 20 (full, three docs-only Agent testers, ~60-80 min each; VERIFY 263-281).** Random
  programs (G, ~600k checks): 5 wrong values; one core cell fixed at once (263: a dense window
  times a triangular / antisymmetric matrix read the structural zeros as stored: the non-finite
  rule passed over every windowed operand, now only over windows of structured classes), 264
  (a scaled Hermitian with -inf on the diagonal, by route), 266 (a scaled float32 identity in a
  double product, unrounded factor) and 272 (`v.T` as a vector to `norm`) open, 265 complex
  infinities deferred (not R1). A physicist (H): no wrong value; `eigvals_arnoldi` with k a
  sizeable part of n took minutes (the Ritz values after every product: now every c^3 / n^2
  expansions where that exceeds a pass, n = 1000, k = 300 118 s -> 4.3 s; out-of-core cases
  unchanged), the real closure times a complex vector built the dense matrix (now two real
  passes, 2-4 s and 3.2 GB -> 0.008 s at n = 10,000). Large sizes (I): one wrong value, fixed
  (278: det(f A) derived from a cached det(A) that underflowed); two speed rows open. **Round
  20 is not clean** (wrong values in core cells): the count stays 0 of 2.
- **Pushed** (maintainer: "just put the code up there"): 47 commits, sessions 20-21, fast-forward
  of origin/main. **261 in R1** (maintainer): nameless temporaries of 64 MB or more close on a
  thread of their own (`Closer`, at most 4 waiting; a new file short of space waits for them):
  `del` of 1.9 / 6.7 GiB written temporaries 0.000 s (was ~1.5 / ~5 s), the space back ~2 / ~6 s
  later.
- **Round 20's three open wrong values fixed**: 264 (H / s stores a Hermitian whose complex
  arithmetic put nan in the diagonal's structural part: replaced by 0), 266 (the product's
  identity rule now multiplies by the identity's element as it reads, rounded to its dtype;
  the float16 identity test's expected value was the unrounded factor, now NumPy's on the
  exports), 272 (a transposed vector, shape (1, n), is NumPy's 1 x n matrix to `norm`, the
  linear algebra entries, `matrix_power` and `diagonal`: `_row_matrix` in the engine).
- **CI on the push (8fd455e)**: every Linux job failed one test,
  `test_the_interpreter_exits_while_daemon_threads_are_in_blas` (session 20's, never run on CI
  before): "terminate called without an active exception", exit -6. Python before 3.14 ends a
  daemon thread that takes the GIL back during finalization with pthread_exit, a forced unwind
  on glibc; through pybind11's `gil_scoped_release` destructor (noexcept) it is std::terminate.
  The bindings' GIL release is `GilRelease` now: such a thread (not the finalizing main thread)
  is parked instead, as Python 3.14 does; the interrupt poll and the progress line do not take
  the GIL then either. Not reproducible on Windows (its thread exit does not unwind): CI judges.
  UBSan: the antisymmetric mirror's `-v` of int32's minimum (VERIFY 22's wrapped value) is
  unsigned arithmetic now. The Windows wheel job failed a pip download (network).
- **CI, round 2-4 of today's pushes.** The GIL-release check alone left the Linux failure (a
  daemon thread already waiting for the GIL when finalization starts is exited inside
  PyEval_RestoreThread): `GilRelease`'s destructor is `noexcept(false)` now, so the forced unwind
  passes to pybind11's dispatcher, which rethrows it: **Linux green**. Under UBSan pybind11's
  `catch (abi::__forced_unwind&)` binds a null reference (a false positive): that test skips when
  libubsan is preloaded. Speed tests flaked on the shared runners by turns (bool count 5.6 vs
  5.1 ms, the 1 / inf norms under ASan, a save's fixed cost 21 vs 7 ms on Windows): the bool
  bound is 1.5x NumPy, the norms skip under ASan, and CI runs `-m "not timed"` (the marker says
  "run without other load"; the local gates run them alone). The R2 planning notes are
  `review/R2.md` (maintainer's decisions of 2026-12-07).
- **Round 21 (three docs-only testers; VERIFY 282-292).** Random programs (J, ~47,400
  programs): a **crash** (a scaled rectangular identity times another identity recursed until
  the stack ran out: the factor-moving rule bounced between the two; two identities now give
  the plain product times the composed factor), a dtype loss (the moved factor made int64
  float64, and float64 with float32 is float32: the plain identity takes the pair's result
  dtype), identities with an infinite factor converted with nan off the diagonal or inf + nan i
  (convert writes them out first), four open (a zero-sign, a bad write error, nan order in a
  transposed max, a v.T mask), one deferred (complex infinities). A physicist (K): **no wrong
  value**; `eigvals_arnoldi`'s dense hand-off used Eigen's solvers, 6-15x LAPACK's (n = 2000,
  k = 1000: 23 s -> 1.8 s, now eigvalsh / eigvals_skew's LAPACK). Round 21 is not clean (the
  crash, J2, J4, J5 in core cells): 0 of 2. Gates on these ran against a side copy of the
  package (the testers held `python/`): pytest's `-o pythonpath=X` does not replace pyproject's
  `python`; `PYTHONPATH=X -o pythonpath=` does (an earlier "side" gate had tested the installed
  build; the change it covered, the GIL release, was then judged by CI's Linux job).
- **The machine froze during round 21** (the maintainer: RAM and C: at 100%, browser and video
  open; Windows restarted at 21:59). The large-size tester's last call was `(2 * C) @ x` at
  n = 200,000 with int64 values near 2^40: past the 2^53 bound of the f64 route the product went
  to the general integer product, which writes the scaled causal matrix out as a dense integer
  matrix (traced at n = 5,000: `cpu.matmul.int_split_dgemm`, peak 818 MB for a 40 KB result;
  ~320 GB at 200,000). Fixed: `BitScaledMatrix` times an integer vector is k (C x) over the bits
  (both sides, transposes; n = 60,000 0.06-0.09 s, ~310 MB, exact). And the guard the maintainer
  asked for: `core/TempBudget.hpp`, a bound on the storage a matrix-vector product creates for
  itself (twice its operands' storage + 64 MB, or half the free memory, whichever is larger),
  MemoryError before allocating past it; a test-only fraction (0) shows the refusal at small sizes.
  Left (VERIFY 294): other integer matvec routes past 2^53 still write the matrix out (guarded).
  The tester's 15.6 GB saved file and empty scratch folders removed.
- **Round 22 (two testers, 40 minutes each, under an external watchdog) and the 2M attempt.**
  Random programs (~60,000 cases): no crash; VERIFY 296 (integer products in [2^63, 2^64)
  refused), 297 (folded factors skip the overflow the view shows). Large sizes: no wrong value;
  VERIFY 295 (int64 overflow found only after a dense temporary). The maintainer asked for the
  largest matrix possible (400 GB free): `benchmarks/out_of_core.py --n 2000000` (250 GB) was
  stopped three times during the sprinkle as the machine's available memory reached 2 GB (default
  reserve; 8 GiB reserve; 8 GiB without the resident part: unwritten 0.3-0.5 GB, available
  ~3.3 GB). **Maintainer: memory safety joins R1, first** (R1.md §8, item 11; design
  `features/MEMORY_SAFETY.md`): PyCauset itself must keep the machine usable, with an adaptive
  headroom from the OS's own pressure signal, not an external tool. VERIFY 298.

## Session 22 (2026-12-07/08, night, Linux cloud VM): memory safety (R1 item 11)

VM: 16 GB RAM (cgroup v1; the governor's total 14.3 GB from a parent limit), 4 cores, virtio
disk (~370-430 MB/s measured by the passes), kernel 6.18 with PSI. Build: GitHub archive
downloads are refused by this session's proxy, so pybind11 came from pip (`-Dpybind11_DIR`) and
Eigen, Spectra and GoogleTest from apt (`libeigen3-dev libspectra-dev libgtest-dev`); CMake
finds them without a change.

- **Measured first (b76ba7f, no change):** a 4D sprinkle at n = 620,000 (a 24 GB file, 1.5x the
  memory), then `C.sum()`, sampled every 200 ms (MemAvailable, Dirty, Writeback, PSI, the
  process's RssAnon / RssFile, and a 32 MB allocate-and-touch probe). Sprinkle 147 s, sum 36 s.
  MemAvailable never below 14.8 GB, Dirty at most 0.79 GB: by the old governor's figures nothing
  was wrong. But the process held **12.97 GB of mapped file pages**, free memory sat at the
  kernel's floor (~1.9 GB) from 84 s on, PSI memory "full" (every task waiting) reached 12% (avg10;
  8-12% through the scan), and the probe took up to **1.48 s** (median 58 ms; idle 23 ms; the
  median is the four busy cores, not memory). **Cause:** the write-behind released pages with
  `posix_madvise(POSIX_MADV_DONTNEED)`, which glibc ignores (Linux's MADV_DONTNEED discards
  private pages, POSIX's must not), so on Linux the passes released nothing, ever. MemAvailable
  counts mapped file pages as available; reclaiming them is what other programs waited for.
- **Built (MEMORY_SAFETY.md 3.1-3.6, Linux and Windows code; Windows compiled by CI):**
  `MemoryGovernor::read_pressure()` (none / rising / high from the OS: Linux PSI some / full
  stall shares from the totals' deltas, smoothed over ~1 s, the cgroup's memory.pressure where v2
  has one, MemAvailable, Dirty + Writeback; Windows `CreateMemoryResourceNotification`, the
  modified page list through PDH, `GetProcessMemoryInfo`; the reserve as the floor; a reserve
  above half the RAM never makes it high). The write-behind: a real release on Linux
  (`madvise(MADV_DONTNEED)` on shared views after `msync`; `MADV_COLD` for copy-on-write views,
  never discarded; under pressure `MADV_PAGEOUT` first so the page cache does not hold the
  written file either); a dirty-data budget (writers report bytes in 32 MB steps per thread and
  wait past it; ~2 s of the measured write speed, 256 MB to 1/16 of the RAM, 64 MB at high); the
  sprinkle reports each row; resident parts that give way (none given while rising, halved while
  rising, released at high, grown back a slice at a time); the pause without the 5 s cap (high
  and PyCauset grew; ends when the level falls, or 2 s after PyCauset gave back all it can);
  Ctrl-C ends a pause and a budget wait (the calling thread polls; a new
  `long_run_check_interrupt`); one-thread loops check the pause too (they never did);
  placement asks the pressure (rising: twice the margin; high: only <= 64 MB in RAM).
- **Same measurement after:** sprinkle 147 -> 114 s, sum 36 -> 18 s; RssFile 12.97 -> 0.24-2.1 GB;
  Dirty 0.79 -> 0.13 GB; PSI peak 12 -> 1.5%; probe max 1.48 -> 0.19 s. Budget 746-862 MB from
  a measured 373-431 MB/s; 330-406 passes; no pause needed.
- **The proof, `tests/scale/test_memory_safety.py`** (PYCAUSET_LONG=1; MEMORY_SAFETY.md §4). A
  worker process sprinkles a file of 1.5x the memory it may use, then `C.sum()` and `C @ ones`
  (the two scans must agree); a sampler reads the OS directly, not through PyCauset (psutil's
  available memory or the cgroup's room, PSI totals; the clock read after PSI), plus a 16 MB
  allocate-and-touch probe, every 100 ms. Asserted: completes (no OOM kill), PSI "full" >= 10%
  over a 1 s window for at most 5 s in a row, available below the reserve at most 5 s, unwritten
  bytes within the budget's ceiling, probe p99 < 1 s and max < 3 s. Cases: `machine`, `balloon`
  (a child process takes and touches 40% of the memory 8 s in and holds it), `cgroup` and
  `cgroup_balloon` (the worker joins a fresh v1 / v2 memory cgroup limited to min(3 GB, 1/3 RAM);
  skipped where none can be made). **Old engine (b76ba7f): all four fail** (machine: 27.2 s
  stalled, PSI full to 99%; balloon 36.6 s; cgroup 5.1 / 5.8 s with full to 73-82%). **New: all
  four pass**: machine n = 586,619 sprinkle 92 s, sum 17 s, matvec 23 s, 0.0 s stalled (max
  full 9%), max unwritten 160 MB, probe max 9 ms; cgroup 0.0 s stalled (max 10%), 128 MB
  unwritten; and faster (cgroup sprinkle 27 -> 20 s, sum 4 -> 2 s; machine sprinkle 138 -> 92 s).
  The pause never had to act on Linux here (the budget and the release were enough).
  Mechanism tests (tests/engine/test_memory_pressure.py, 8): the reading, a test-sized reserve
  never "high", the Linux release (fails on the old engine: 183 MB stayed), the sprinkle's budget
  (a 16 MB override, values equal), placement under "high", the pause entering and ending, the
  pause holding ~2 s while PyCauset gives back, Ctrl-C ending a pause. C++: PSI parsing, and the
  two 9(c) holes NEXT listed in `read_cgroup_memory` (two limited levels, the tighter wins either
  way; v1 discounts `total_inactive_file`, not the cgroup's own `inactive_file`).
- **VERIFY 294 / 295 fixed** (NEXT §3 item 2): `int_matvec_exact`, an exact integer matrix-vector
  product over the stored rows (int64 reads of the view's values, 128-bit checked sums, the
  product rule's dtype, OverflowError from the checked sums): taken by integer products whose
  bound passes the float64 route's 2^53 and by bits times integers whose sums may pass int64.
  `(C + I) @ x` near 2^40 and `C @ v` overflowing are exact / raise with no temporary of the
  matrix's size (both regression tests fail on the old engine with the guard's MemoryError).
  The guard test moved to a route still dense: `C @ v` with a complex64 vector writes C out as
  complex64 (new VERIFY 299, open). VERIFY 300: the glibc no-op above.
- Windows code written, not compiled here (CI compiles it): `CreateMemoryResourceNotification`,
  PDH's `\Memory\Modified Page List Bytes` (pdh.lib through `#pragma comment`),
  `GetProcessMemoryInfo` (psapi.lib). The Windows machine must run the scale test with the
  balloon, then the 2M run (VERIFY 298 stays open for that).
- **Round 22's open rows fixed: 296, 297, and 299.**
  - **296**: an integer product whose dtype rule gives uint64 now takes `int_matmul_exact` when an operand is negative. That is `int64 [[-2^33]] @ [-2^30]`, which is 2^63. The kernel reads int64 rows and sums them with 128-bit checks; it gave a "does not fit" error before.
  - **297**: a factor applied to a view whose values leave the normal range (`view_leaves_range`) now writes the view out first.
    - Before, `(M * 1e200) * 1e-200` of 1e200 gave 1e200, while the view itself reads inf.
    - Lazy Evaluation documented the old fold, `(A * 1e10) * 1e-20` of 1e300 giving 1e290. It changed with the fix: a chain folds only while every step stays in range. The old test's assertion now checks NumPy's inf, and that a fold staying in range still folds.
    - This makes a view's value independent of whether it was written out: `X * k == X.copy() * k`.
  - **299**: a bit matrix or a structured integer matrix times a complex64 vector now reads its rows in complex128 through the device and rounds once (`cpu.matvec.bit_complex64`). Before, C was written out as dense complex64.
  - Each regression test fails on the old engine.
- **Wheel tests**: `tools/test_wheel.py` now runs `-m "not timed"`. The Wheels failure on b0bfd22 was the fancy-indexing speed ratio on the shared Windows runner.
- **More of round 22's open rows fixed: 267, 268, 273, 279, 287, 289, 292.**
  - **267**: R1's uint64 rule. A product with uint64 values of 2^63 or more and a signed operand raises `OverflowError`; it was the dtype rule's `ValueError`.
  - **268**: a (1, 1) row times a (1, m) row gives the (1, m) matrix.
  - **273**: float sums are NumPy's pairwise sum: blocks of 128 in eight accumulators, and the chunk sums combined as a tree. 10,000 x 0.1 now gives 999.9999999999999, as NumPy; it was 999.9999999999603.
  - **279**: a vector's `fill` is the matrix's typed fill over its row. `pc.ones(10**7, "int8")` takes 0.013 s; it took 0.30 s.
  - **287**: the fold before a write reads a Hermitian diagonal by the view rule, so `2 * H` with inf on its diagonal can be written into. The old test that expected those writes to be refused now checks the written values.
  - **289**: a transposed bool vector is a (1, n) mask.
  - **292**: the file keeps a percolation set's seed.
- **CI on 78c4583**:
  - The Windows job (compile and tests) is green: the memory-safety code compiles under MSVC.
  - The Linux test job and the sanitizer job failed `test_new_objects_go_to_files_while_memory_is_short`. A forced pressure level applied only from the next fresh reading, and the 50 ms cached reading still gave the machine's level. Setting a level now drops the cached reading (VERIFY 310).
- **Round 23, tester A (random programs, ~15,000 seeds): 9 findings** (VERIFY 301-309).
  - **302 was this session's own regression** (unpushed): the 299 route took dense bool matrices, which the device refuses.
  - **Fixed:**
    - 301, 309: scaled identities. The factor was applied in a narrower operand's precision, and a rectangular one gave the wrong dtype.
    - 303: a float16 vector holding inf summed its finite terms in float16.
    - 304: int64 axis sums came out as uint64.
    - 307: out-of-range casts of the negated-pair and Hermitian classes.
    - 308 and 306: docs only.
  - **Open:** 305, float16 times a complex scalar gives complex32 where NumPy gives complex64 (a dtype-rule question).
  - **Wrong values in core cells:** 301 (a scaled identity) and 303. **So round 23 is not clean**: still 0 of 2.
- **Round 23, tester B (a physicist's workflows): no wrong value, no crash, nothing more than 10x slower than NumPy.**
  - Checked: sprinkle statistics against theory (relations, links, Myrheim-Meyer), the Pauli-Jordan spectrum and the Sorkin-Johnston W, `eigvals_arnoldi` at n = 20,000-40,000, propagators, save/load, and every code block of the physics guides.
  - Two low findings:
    - 311, open: `matrix_power` dtypes by route.
    - 312, fixed: a write into `c.C` left the seed and coordinates standing.
- **288 fixed**: complex max / min of a transpose holding a nan now returns NumPy's first nan, in row-major order.
- **280 partly fixed**: integer column sums use a column-block kernel. int8 at 8000^2 takes 0.017 s; it took 0.087 s, and NumPy takes 0.033 s. Integer `x @ A` is still open.

### Round 23, tester C (large sizes): fixes
- Tester C ran n = 20k-500k (15.6 GB, about RAM) sprinkles, products, element-wise ops,
  save/load and Ctrl-C, with a sampler of PSI and MemAvailable: no wrong value; the machine
  stayed responsive (worst 16 MB alloc + touch 87 ms, MemAvailable never below 6 GB).
- VERIFY 313: an over-sized backing file filled the whole disk for ~0.4 s before failing
  (`fallocate` reserves blocks as it goes). The free space is now checked first on Linux too.
- VERIFY 315/316: `bit_split_product`: a causal matrix or a real view of its bits times a
  float32 / complex vector is two float64 bit-kernel passes (real, imaginary), rounded once.
  n = 20,000: complex `C @ v` 2-3 s -> 0.01 s; float32 `(2 * C) @ v` 5 s -> 0.012 s;
  complex64 `(C + C.T) @ v` refused at 50k -> runs. Replaces `real_closure_complex_matvec`.
- VERIFY 317: bits times int64 values whose bound passes int64 read C's rows as int64 for
  128-bit sums. Now x = hi 2^32 + lo, two passes of the int64 bit kernel, joined in 128 bits and
  checked: n = 6,000 18 ms -> 1 ms; n = 20,000 0.03 s whether it overflows or not.
- Plain `C @ float32 v` keeps its own float32 bit kernel (the split route excludes it).
- Open: 314 (int64 / complex128 cast views).
- VERIFY 276: `matrix_power` of a non-negative matrix past int64 is uint64 on both routes
  (the capped route raised "does not fit int64" where squaring gave uint64).
- Docs: 269 (`v + w.T` shape), 270 (`qr` signs of rank-deficient input), 271 (with 58).
- 314 (int64 / complex128 cast views `2**31 * C`, `1j * C`) deferred: new view classes at ~36
  kernel sites; the physics forms (`0.5j * (C - C.T)`, real k * C) are views already.

### Round 24, tester A (random programs, seeds 2400-2499): 5 findings, 3 wrong values, all fixed
- 318 fold range in the view's own dtype; 319 a carried factor through a matvec; 320 / 321
  scaled rectangular identity times a vector (dtype; integer route); 322 float16 weak scalar.
- So round 24 is not clean either (0 of 2). Wrong values were in float32 / float16 views and
  scaled identities, the same areas as round 23: the next round should push there again.

### Round 24, tester B (speed / file-backed): the write-behind regression, two speed rows
- VERIFY 324: a 1.15 GB file-backed dgemm took 236 s (17 s before tonight). With ~1.1 GB of
  the machine's own dirty data, the pressure level read "rising"; each write-behind pass
  then released and paged out the views dgemm was reading, and the refaults kept the level up.
  The write-behind now releases pages only when memory is short *now* (the mapped data plus
  the reserve past available, available below twice the reserve, or the OS's low signal),
  and passes on "rising" only within three reserves of the floor. Back to 17-19 s (16.7 s with
  the level forced to 0). The long memory-safety test, `machine` and `balloon`, passes on it
  (stalled 0.0 s; min available 13.5 / 8.2 GB). The container restarted during its cgroup
  case (not the test's doing): run again alone, `cgroup` and `cgroup_balloon` pass (min
  available 2.78 / 1.55 GB inside the limit, stalled 0.0 s). Test: `test_a_rising_level_with_room_to_spare_leaves_mapped_pages_in_place`
  (196042e released 149 MB -> 21 MB of mapped pages within 2 s at a forced 'rising').
- 330 / 331 (speed, values right): complex128 `iD` with complex64 / float32 vectors converts
  the matrix each call (8x at n = 4,000: 46 ms against 6); `iD @ X` with thin X goes through
  the general product. Open.
- B#4 docs: `CausalSet.seed` of a synthetic order is kept by `save` / `load`.

### Round 25 (random programs): 5 wrong values, all fixed
- 325 a window's fold (no stored magnitudes: now read in blocks); 326 a factor carried by an
  integer product's float operand, or by the vector; 327 float64 @ scaled float16 vector
  computed in float16 (a regression from tonight: the pre-session engine was right);
  328 scaled int16 identity @ uint64 raised; 329 a subnormal Python float with float16 was
  not rounded to half. Each has a test failing on the round-25 build (196042e).
- Round 25 is not clean: 0 of 2. Same areas again (scaled views, half precision, factor
  carrying). The next round: scaled windows, mixed int/float products, uint64.

### Round 26, tester A (random programs, seeds 2600-2699): 1 crash, 2 wrong values, 1 doc
- 332 a segfault: bool identity / diagonal @ int64 with |x| >= 2^62 (tonight's halves route,
  317, took a matrix with no bit kernel and read its null pass). 333 a scaled rectangular
  integer identity in a matrix product wrapped (the scaled operand narrowed back). 334 a scaled
  rectangular float16 / float32 / complex32 identity multiplied by the unrounded factor.
  335 DType System §7 named the wrong exception.
- 332 and 333 were regressions: the pre-session engine had them right. Two of the round's
  three code findings came from this session's own new routes: the routes added for speed
  need the same class coverage as the old (every structure the dispatcher can hand them).
- Round 26 is not clean: 0 of 2.
- CI on 8c601e2: Windows failed one test (`os.statvfs`, missing there): `shutil.disk_usage`.
- `test_a_reserve_above_half_the_ram_never_makes_memory_short` failed in the gates while a
  tester wrote files (2 GB of the machine's dirty data: a legitimate high level). It now
  accepts that signal too.
- A sweep of every atlas structure x dtype x view (plain, T, factors, window, conj * 2j) times
  extreme vectors and matrices (int64 / uint64 near 2^62-2^64, float32 near 3e38, float16
  near 65504 and subnormal, complex64, float64 1e308) against NumPy on the exports found
  nothing past 332-334 and the documented rules (structural zeros under inf, a single
  result's double operand rounded first, complex infinities, partial sums overflowing).

### Round 26, tester B (linear algebra and reductions, seeds 2700-2799): no wrong value
- ~30k cross-checks over every class, dtype and view (det ... svd, norms, cond, rank, pinv,
  matrix_power, reductions, Krylov and skew solvers, causal-set functions, the derived-value
  cache): no wrong value, dtype or crash. Findings: 339 (the trace page promised O(n^2) for
  every product; docs), 336-338 (an unchecked float32 tol on small input; misleading errors).
- So round 26: tester A found one crash and two wrong values (332-334), tester B none.

### Round 27, tester A (random programs, seeds 2800-2899): 2 findings, both regressions
- 340 an integer identity's dtype dropped from products (my 333 fix kept any integer dtype the
  scaled operand had, not only a wider one); 341 a float16 / complex64 identity written out by
  a fold came back dense, nan off the diagonal. Both checked against the round 27 build.
- ~5,500 random chains plus 1,500 targeted big-integer products found nothing else: the
  2**62-2**64 class that crashed in round 26 is clean.

### Round 27 tester B (mutation, I/O, speed): no wrong values; slice writes (VERIFY 342-345)
- 1,600 random mutation and I/O programs against NumPy found no wrong value and no crash.
- Speed: `v[0:n] = array` built a position list per element (60x NumPy), bool vectors and
  bool blocks packed bit by bit (300-500x). A unit-step column run into an untransposed dense
  target now goes a row run at a time, words for bits: within 1.5-4x NumPy. Checked with
  4,000 random writes (dtypes, offsets, scalars, arrays, broadcasting) against NumPy: no mismatch.
- Tried, and dropped: lending a vector's storage to its 1 x n row for the write. It changed no
  timing (the cost was the position lists), and while it was lent a value's `__float__` could
  have read the vector with no storage.
- Block writes into the packed structured classes (345) went element by element
  through Python objects (150-370x NumPy): now typed, through `set_many` (checks all, one
  copy-on-write check, then writes), ~10x faster, ~18x NumPy left.

### Round 28, tester A (random programs, seeds 3000-3099): 5 findings, 2 regressions (346-350)
- Ran on 179de9d, ~110,000 targeted cases plus random chains. Findings: a uint64 identity with a
  bool operand and scaled signed identities with unsigned operands raised ValueError (346, 347:
  my 340 fix asked the dtype rule, which has no integer type for those pairs; now the value
  bounds decide); uint64 @ a rectangular identity raised for a value the identity drops (348:
  only the kept part is read now); a complex32 identity folded dense with nan off the diagonal
  (349: 341's diagonal rule skipped complex32); uint64 - uint64 raised for a result that fits
  uint64 (350: a range that fits no 64-bit type lets the elements choose).
- All five reproduced, checked against 83338d7 and the pre-session engine (346, 347, 349 new
  this session; 348, 350 older), fixed, each with a test failing on the round 28 build.
- Round 28 is not clean. Writes into the structured classes, half / single ranges, all 225
  dtype pairs for `@` and the high-integer sweeps found nothing else.

### Round 28, tester B (causal-set API and bit operations, seeds 3100-3199): no wrong values (351-353)
- Sprinkling (d = 2..12) against coordinate oracles, every CausalSet query, the synthetic
  orders, save / load (7,371 corrupted files rejected cleanly, the rest identical), every bit
  operation over word boundaries, products and powers against Python big integers: no wrong
  value, dtype or crash.
- Fixed: an element or small window of a lazy integer product reads only A's rows and B's
  columns (351: 0.75 s -> 0.8 ms at n = 8000, the product stays lazy); huge sprinkles raise the
  documented MemoryError (352); two error messages (353).
- Round 28 overall: not clean (tester A's 346-350); B's half found no wrong value.

### Own integer sweep after round 28 (VERIFY 354)
- Every integer dtype pair (bool, int8..int64, uint8..uint64) with identities (square,
  rectangular, factors up to 2**62) and extreme operand values, matrix and vector, both sides:
  23,000 products against exact Python integers (scratchpad `isweep/sweep.py`). No wrong value,
  no dtype narrower than NumPy's. Found: a dropped row or column still decided the dtype or
  raised for every integer pair but uint64 / signed (354); fixed for all.
- Tried and dropped: an element pre-pass for scalar operations (their range is the operand's
  exact extremes, so it never differs) and a vector-side kept-part reduction (the vector path
  already multiplies by the plain identity first).

### Round 29, tester B (threads, file-backed storage, lifetimes, seeds 3300-3399): clean (355)
- 2-8 Python threads with the thread count flipped mid-work, memory thresholds 0..1 GiB,
  settings changed while others compute, the derived-value cache under threads, del / close
  with lazy results and views alive, concurrent save / load, fork during a call: no wrong
  value, race, crash, hang or leaked file. One docs sentence overstated thread-count
  determinism (355: symmetric matrix products go to BLAS); corrected.
- Round 29 tester A (fuzzer seeds 3200-3299): six findings, all also in the pre-session
  engine; one (finding 3) was already fixed by 354. Fixed 356-360: integer identity factor
  products past 2**53 (exact integer scalar steps instead of a double), a rectangular identity
  at 1e20 `.T @` itself (nan -> 0 as NumPy), the rounded float16 / float32 identity factor,
  `sum(axis)` of int64 whose sums are non-negative past int64 (uint64, as documented; the
  exact fallback reads each row once, only after the product's range rule refuses), and
  float -> uint8 / uint16 through int32 on every path (a vector's astype wrapped from int64).
  Round 29 is not clean (0 of 2).
- Round 30 tester A (fuzzer seeds 3400-3499, 12d6160): no wrong integer or identity value in
  ~100,000 cases of its focus list; one wrong-value bucket (361: NumPy float64 / complex128
  scalars taken as weak Python scalars in comparisons, rounded to half / single precision)
  and one speed bucket (362: real-dtype astype through the per-element complex path, up to
  200x NumPy). Both fixed. Round 30 is not clean (0 of 2). Also: sum(axis)'s exact fallback
  reads blocks of lines (8x faster, 5dae4b8).
- Round 30 tester B (linear algebra and decompositions, seeds 3500-3599, 12d6160): no wrong
  value or dtype on normal input in ~25 sweeps. Fixed 363 (diagonal / identity factorizations
  now answered from the diagonal, with LAPACK's values and orders, as the docs promised: svd at
  n = 3000 17.7 s -> 0.15 s, solve of a 100,000 diagonal 80 GB -> 7 ms), 364 (qr through
  NumPy's own ?geqrf route: signs of zero pivots), 365 (cond raising on inf: kept, the
  maintainer's session 11 decision, now on its page), 366 (docs). The 363 rule matches the dense route bit for bit for eig / eigh / lu / qr /
  cholesky; solve gives NumPy's b / d (PyCauset's dense route multiplied by 1 / d); svd gives
  exact zeros where LAPACK's divide and conquer leaves ~3e-16. Round 30: not clean (0 of 2).
- Round 31 tester A (fuzzer seeds 3600-3699, df34a53): one wrong result (367: a scaled
  identity with uint64 from 2**63 and a signed operand raised, though the product is the
  element-wise `*` the docs promise), fixed; one documented rule written down for NumPy
  scalars (368). Everything else in its list (scalars of every kind both sides, integer
  reductions near 2**64, lazy C @ C reads, astype, writes, save / load of 455 views) clean.
  Round 31 is not clean (0 of 2).
- Round 31 tester B (speed, seeds 3700-3799, df34a53): no wrong value. Confirmed on a quiet
  machine: integer arithmetic on windows 35-60x NumPy (fixed: 369 window extremes and casts
  by stored rows, 370 wider strided pieces and storage-tier operands converted while read;
  int8 `W + W` 68 -> 5.6 ms, the float16 window export 51 -> 2.4 ms with it); then 371
  (complex vector sum 0.8 -> 0.1 ms, complex norm1 / norminf 2x faster, same bits) and 372
  (bool symmetric slice 10 -> 0.6 ms, bool vector reversal 46 -> 4.4 ms, a vector's index
  arrays and masks through the row gather: bool v[idx] 32 -> 6.4 ms). Left: float16
  transpose export 2.3x NumPy, complex norm1 3x (hypot), uint8 arithmetic 2-4x (the int16
  intermediate of the storage tier), causal any() (not the same work as NumPy's).
- Round 32 tester A (fuzzer seeds 3800-3899, ce5c7ed): two wrong-value buckets, both fixed:
  377 (a NumPy scalar written into a block of a symmetric, antisymmetric or triangular matrix
  wrapped silently: int8 `S[0, 1:3] = np.int64(300)` stored 44) and 380 (a 0-d array was not
  cast as NumPy casts it in block writes or for nan). 378: `uint64 2**63 @ int64 zeros`
  raised, now uint64. 379: a structured matrix times an integer past int64 was written out
  dense (`identity(6000, int8) * 2**63` 550 MB, now a diagonal in 0.2 ms; all structured
  classes keep their class, values checked against Python ints over 13 classes x 9 factors x
  both sides). Round 32 is not clean (0 of 2).
- Round 32 tester B (writes and conversions, seeds 3900-3999, ce5c7ed): 373 (complex_float16
  writes and list constructors rounded twice through complex64: wrong neighbour), 374 (bool
  block writes: `M[:, :] = P` 15 -> 0.22 ms, strided 14 -> 2.3 ms), 375 (an empty vector
  skipped the value's conversion), 376 (datetime64 / timedelta64 written as their counts;
  now refused as the constructors refuse them). All fixed with tests that fail on ce5c7ed.
- Round 33 tester A (fuzzer seeds 4000-4099, 3f22a5f): **no wrong value, dtype or crash** in
  ~40,000 cases over its whole focus list (writes of every scalar kind into every class and key,
  structured classes times integers near 2^53..2^64, uint64 with signed operands, reductions
  near the 64-bit limits, astype, half-precision midpoints, bool strides, lazy reads, save /
  load). One divergence documented (382: index-array writes of an out-of-range NumPy scalar
  raise; NumPy wraps there), its message fixed.
- Round 33 tester B (lazy evaluation, the derived-value cache, mixed-class element-wise; seeds
  4100-4199, 3f22a5f): one wrong value (383: a negated integer symmetric divisor read its
  stored zeros as -0.0, so `S1 / -S2` gave -inf; fixed), the cache and lazy writes clean.
  Speed: element and principal-window reads of `C @ C` through views computed the product
  (384), integer views with a broadcast operand 10-40x (385), dense + small-integer symmetric
  13-24x (386); classes: signed with uint64 operands and a transposed triangle compared with a
  scalar went dense (387, 388). Round 33 is not clean (0 of 2).
- Found while timing: every slice write into a vector copied the whole vector (381: 10^7
  float64 11.6 ms -> 0.001 ms).
  All of 384, 385, 387, 388 fixed (386 measured 4-9x on a quiet machine, open). Lazy
  Evaluation.md: the 65,536-element threshold applies to `A @ B` too.
- Round 34 tester A (mixed dtypes and integer bounds; seeds 4200-4299, f32312f): no wrong
  value. Classes: the exact 64-bit element-wise loop gave dense results for structured
  operands (389, fixed: packed into the class of the structure rules); DType System §5.1 was
  stale (390, fixed).
- Round 34 tester B (reductions, norms, statistics, vector operations; seeds 4300-4396,
  f32312f): no wrong value or dtype. Errors: empty signed x uint64 products raised (391,
  fixed), string norm orders (392, fixed), dot's overflow wording (393, docs and message).
  Speed rows 394-397 open. Round 34 is clean in values (1 of 2).
- Speed rows from round 34 tester B: 394 (unsigned comparisons through transposed and scaled
  views converted the operand slowly: 13 ms -> 0.8), 395 (integer / bool diagonal matrix-vector
  products and complex diagonal axis sums read n^2: identity(8000).any(axis=0) 79 ms -> 0.35),
  396 (vector p-norms on one thread: 19 ms -> 5) fixed, each checked equal to the old build over
  every dtype and view (3344 and 2622 cases). 397 (bool any / all not stopping early, under
  1 ms) open.
- Round 35 tester A (fuzzer, seeds 4400-4499, c15afbd): one wrong dtype (398: a uint64 identity
  times a narrower signed matrix kept int8; fixed), a class (399: a lower triangle times a
  diagonal past int64 dense; fixed) and an error (400: integer / Python int past 64 bits raised;
  fixed). Empty products, norms, lazy products, broadcasts and writes clean. Round 35 is not
  clean (0 of 2).
- Round 35 tester B (indexing, NumPy interop, persistence, conversions; seeds 4500-4599,
  c15afbd): a crash (401: a crafted file with a shape whose size wraps in 64 bits loaded and
  segfaulted on read; fixed) and a wrong result (402: ndarray @ v.T dropped the transpose;
  fixed); speed 403, 404 fixed, 410-412 open.
- Round 36 tester A (fuzzer, seeds 4600-4699, ab7c46d): a wrong (narrower) dtype (405: a scaled
  causal matrix times an unsigned vector; fixed), identity product dtypes (406), diagonal norms
  O(n^2) (407, half an hour at 10^6), eigvalsh docs (408); all fixed; 409 open. Round 36 is
  not clean (0 of 2). Its tester B was not started (the build moved under it); round 37 next.
- Atlas gate after 401-408: the new diagonal norm and dense export read each diagonal element
  through the accessor (the atlas counts that as the generic path); both now read the diagonal
  with the typed reader (read_diagonal). Committed and pushed 6afb6ea.
- 413 (found measuring 409): astype of a complex diagonal to a real dtype went n x n dense and
  packed again (10^5: an 80 GB file). New route: the diagonal's values as a 1 x n row with the
  view's factor / conjugation, the one dense conversion, stored back. A first version
  materialized the view first and recursed without end for unsigned views (the unsigned detour
  through int16 came back to it); caught by the sweep, the row now carries the view instead.
- Round 37 tester B (linear algebra, causal sets, block matrices; seeds 4900-4999, 6afb6ea):
  a wrong value (414: deepcopy / pickle of a CausalSet lost the seed; fixed), interval speed
  (415; fixed), a block-grid docs sentence (416; fixed). ~6900 product pairs, every
  decomposition, causal-set generators against brute force and 40 block grids clean. Round 37
  is not clean (0 of 2).
- Round 37 tester A (fuzzer, seeds 4800-4899, 6afb6ea): norms of scaled single / half
  diagonals and identities O(n^2) in time and memory (417: +1.1 GB at n = 12000), int64 skew
  check through float64 (418, a wrong acceptance), saved derived values after a shape edit (419),
  a RuntimeError for a short dense bool file (420), matmul docs (421); all fixed; 422 open
  (negated float16 exports). Exports, structure checks, 1200 damaged files (no crash), ndarray @,
  scaled causal products, identity / diagonal products clean. Round 37 is not clean (0 of 2).
- test_ctrl_c_ends_a_pause failed twice in the timed-alone step while another heavy PyCauset
  process ran beside it (the pause did not start within 10 x 0.6 s); passes alone and in the
  timed step on a quiet machine (6 runs). Watch it.
- 409 (part): the diagonal matrix-vector kernel copied x twice (wide, then W) and read d through
  get(i, i); now x once into pooled scratch and d by pointer. 4032 D @ x / x @ D cases equal to
  the old build; complex128 n = 10^6 16 -> 3.8 ms (NumPy 2.5).
- 423 (found measuring 409): `bool_diagonal == 1` at n = 10^6 raised MemoryError (a 125 GB bit
  matrix): the scalar-diagonal compare refused bool and half dtypes, so the dense path wrote the
  pattern out and packed it. Now the diagonal case reads any dtype; 32760 cases equal.
- 409 (more): an integer diagonal times a vector checked each product's range through
  bounded_int_dtype; now the bound of all products once (the operands' ranges), then a plain
  store. 7776 integer cases (every dtype pair, values at the limits, sum(axis)) equal; int32
  n = 10^6 37 -> 7.8 ms.
- Handoff gates: two timed tests (bool + bool, complex vector sums) failed while round 38's
  testers loaded the machine (load average 6.6); they fail on the previous build under the same
  load and pass alone. NEXT.md rewritten; round 38 was still running at handoff.
- Round 38 tester B (lazy evaluation, reductions, broadcasting; seeds 5100-5199, 72bffbc): **no
  wrong value, dtype or crash** (~4,500 lazy expressions with reads before / after writes and
  laziness off, every reduction over 10 classes x 15 dtypes x 7 views, ~79,000 broadcast
  checks). Speed 424, 425 and messages 426, 427 open (re-run by the session: they reproduce).
  Note: PYCAUSET_LAZY=0 is read by tests/conftest.py only, not by the engine. Tester A of round
  38 had not reported at handoff.

## Session 23 (Windows, the maintainer's PC, 2026-12-08)
- Took over from the Linux cloud session at 7ca3edd. VS 2022 and VS 18 builds clean. The gates
  failed on this machine in one test: test_sprinkle_into_a_file_keeps_unwritten_data_within_the_budget
  (no budget waits on 20 threads). Cause (428): writers reported their bytes in 32 MB steps a
  thread, so 20 threads writing 8 MB each never reported; the step is now a quarter of the
  budget shared by the threads (1-32 MB).
- Memory-safety proof on Windows (`PYCAUSET_LONG=1 tests/scale/test_memory_safety.py`, under a
  last-resort net that never fired): **machine case passed**: n = 906,012 (a 48 GB file on a
  32 GB machine in use), sprinkle 296 s, sum 19 s, matvec 16 s; never below the floor, no stall,
  max unwritten 434 MB, no pause needed, a 16 MB allocation p99 13 ms (max 23), min available
  6.56 GB. The **balloon case did not run to the end**: my net's disk cap (70 GB) stopped it at
  its start because the machine case's deleted 48 GB file had not been released yet (Windows
  frees a deleted, just-unmapped file's space lazily; minutes later the disk was back to its
  starting 409 GB free). Re-running the balloon case alone was refused by the session's
  permission classifier (a second process taking 40% of RAM on the maintainer's PC): left for
  the maintainer to run or allow. VERIFY 298 stays open.
- Round 38 tester A (fuzzer, seeds 5000-5099, re-run on 7ca3edd): wrong values 429 (astype
  uint64 past its range on Windows), 430 (-A of int64 -2^63 raised), 431 (real structured x
  complex vector with inf: nan in every row); O(n^2) memory / time on O(n) classes 432, 433,
  434; crafted metadata 435; norm edge 436. All re-run by the session, all fixed with tests
  that fail on the old build (an old-engine worktree, ../pc_old). 437 found checking 431 (a
  uint64 diagonal past 2^63 times 0.5 was dense). Old-vs-new sweeps: 58,162 cases over 15 dtypes
  x 6 classes x 6 views of the touched ops (the only differences: rows that were nan by 431's
  bug, and 429's values) and 704 uint64 scalar cases (equal values). Clean areas: ~90,000
  diagonal astype, 54,000 norms, 24,000 scalar comparisons, 15,000 D @ x at the integer
  limits, 466 save / load round trips, 6,984 damaged files (no crash), 16,000 chained steps.
  **Round 38 is not clean (0 of 2).**
- 426 (vector broadcast messages) and 427 (trace of a vector) fixed. Measured 424 on this
  machine: bool D * col / D + row 2-4 ms against NumPy 0.8-3.6 (not 11-31x here); a float64
  D * column 28 ms against 8 (3.5x) is the slow cell.
- 438 (found when the budget test still failed in the sharded gates after 428): reported bytes
  of a file freed before a pass stayed counted forever (the process's earlier tests left 141 MB);
  besides the waits, a pause's "PyCauset gave back everything" condition could never hold. Now
  per file: each mapping keeps its reported count (State::ranges, its own lock so writers never
  wait for a pass), a pass takes off what it wrote, unmapping takes off the rest. Then a third
  cause: a thread's held-back bytes (below a step) of a freed file were added to the next file
  mapped at the same addresses; mappings carry an id now. (A first version read the views after
  remove_if, moved-from: an access violation in test_out_of_core, caught before any commit.)
- After pushing d726e56: the leftover O(n^2) diagonal cases of round 38's finding 6 measured on
  the new build: float16 D @ float16 x 47 -> 0.9 ms and float16 D.sum(axis) 50 -> 1.2 (the same
  O(n) route through the half branch); (D * -1).sum(axis=0) and (D == D).sum() not reproduced
  here (0.14 and 4 ms, both builds). 432 closed.
- Open speed rows on Windows (NumPy here is slower than on the 4-core VM): 424 bool D * col /
  D + row at NumPy's speed, float64 D * col 3.5x; 425 int8 / bool / float64 symmetric + row or
  ndarray 0.5-1.6x; 411 bool symmetric + row 5.7x, * row 7x, S @ dense 4.7x the dense product;
  422 negated / scaled float16 exports 3.7x (complex32 ~8x). All under the 10x bar here.
- 410 fixed: a mask selecting at least an eighth of a non-dense matrix writes it out once (if
  the copy takes at most half the free memory) and gathers dense: 204 -> 62 ms (NumPy 18); 2,980
  mask reads equal to the old build.
- CI and the sanitizer run on d726e56 failed in test_sprinkle_into_a_file_keeps_unwritten_data_within_the_budget
  on Linux (4 threads): with 1 MB report steps the passes kept the unwritten data under the 16 MB
  budget, so no writer waited, and the test required a wait whenever there was more than one
  thread. It now asserts what matters: the writes were reported (the old build's 32 MB steps
  reported none on 20 threads) and a writer waited whenever the budget was passed.
- Round 39 tester A (fuzzer, seeds 5200-5299, d726e56): a data loss I introduced with 435 (439:
  a loaded identity / unit vector re-saved into a file load refuses: save copied the source
  file's metadata block in as a payload; fixed in save), O(n^2) bool diagonal ops (440) and
  scaled half diagonal products (441), crafted-metadata types (442; fixed), complex structural
  zeros on matrix routes (443: docs, the maintainer's 228 allows either), float32 overflow by
  route (444: docs), two messages (445, 446: open). 266,518 random operations, 105,000 diagonal
  comparisons, 221,520 structured comparisons, 96,000 vector norms, 45,000 astype and 4,812
  negations clean. **Round 39 is not clean (439 is a wrong result in save / load): 0 of 2.**
- 446 fixed (a uint64 row's sum past its dtype gives the matrices' message).
- VERIFY 324's check on Windows: a 1.15 GB file-backed dgemm (n = 12,000, both operands and the
  result in files) 11.5 s at the natural pressure level, 11.7 s forced to level 0, 11.5 s again:
  the write-behind costs nothing there.
- Round 39 tester B (threads and storage, seeds 5300-5399, d726e56): **no wrong value, dtype or
  crash** (thread counts 1-64 bitwise equal for integers and sprinkles; 27,000 calls from 8
  Python threads with the thread count toggled; 8,512 RAM-vs-file comparisons; 532 save / load
  cases; out of core at n = 250,000 and 300,000 with 40 sampled rows checked against the
  coordinates; available memory never below 16.5 GB of 21.3, a 16 MB allocation at most
  12.6 ms). Findings: 447 (a deleted sprinkled file's space comes back 15-50 s later; docs
  fixed, open), 448 (causal chains computed when formed; docs fixed). Round 39 stays not clean
  because of tester A's 439.
- CI on 3212c7a: the Linux engine job hung 4 minutes at about test 3,540 of the collection (around
  test_fancy_indexing's concurrency tests: the stack dump showed a second Python thread inside a
  NumPy comparison, then the process crashed while dumping). Not seen before; those tests pass
  5 times in a row on Windows, and the dense path they take is unchanged. The next push re-ran
  CI: see its result before trusting this.
- The maintainer (away from home) asked the session to run the remaining Windows memory-safety
  runs itself, gently. The **balloon case passed**: n = 906,012 (48 GB file), a second process
  holding 40% of the RAM from 8 s in; sprinkle 205 s, sum 22 s, matvec 18 s; stalled 0.0 s,
  never below the floor (2 GiB), min available 3.85 GB, max unwritten 485 MB, no pause needed, a
  16 MB allocation p99 12 ms (max 19). The last-resort net (free RAM below 1 GB) never fired.
  Both Windows cases of tests/scale/test_memory_safety.py now pass.
- **The 2,000,000-element run completed** (`benchmarks/out_of_core.py --n 2000000 --ops sprinkle
  relations future chain layers topk`, the maintainer away: 10 of 20 threads, a guard that
  suspended the run while CPU >= 85 C or NVMe >= 78 C, and killed it only below 1 GB free RAM or
  100 GB free disk, which never happened). A 233 GB causal matrix; sprinkle 1,592 s, relation
  fraction 101 s (Myrheim-Meyer 4.002), future sizes 130 s, longest chain 107 s (81), layers
  106 s, top-10 Pauli-Jordan 1,935 s (largest |eigenvalue| 158,084.6; peak private 8.1 GB). 33
  pauses, 594 s in all; max CPU 86 C, NVMe 78 C; min available 3.65 GB (floor 2 GiB); a 16 MB
  allocation at most 11 ms. Files gone at the end. VERIFY 298 closed. Odd: the top-k row printed
  "products (passes over C) 0" (1M printed 31): the counter, not the result; check it.
- The maintainer pushed review/LINUX_TEST_NOTES.md (their own use on a 4-core laptop, PyCauset
  0.6.2.dev79: an old install) and put all seven items into R1 (R1.md §8, queue item 12). Done the
  same afternoon (VERIFY 449-454): printing values as NumPy (str and repr, a few elements read,
  lazy products not computed); the bit-counting warning removed; eigensolver LAPACK calls on a
  watched thread with a progress line, a self-calibrating estimate and an immediate Ctrl-C notice
  (core::long_call; measured: eigvalsh n = 6000 estimated 30 s, took 29.7); iD into the top-k
  solvers by structure; `pc.pauli_jordan` / `c.pauli_jordan()`; docs search splitting on dots and
  boosting function pages. Left of the seven: a memory refusal before a LAPACK call that would not
  fit, the same watching for svd and the other decompositions, and the one `pc.eig(M, k=...)`
  for any matrix (after R1, the maintainer's "later" part).
- The maintainer then asked for Ctrl-C and the progress line on **any** long call, named, with
  time spent and left, on by default and toggled, and printing for every object (VERIFY 456,
  457). Every call over 2^18 operand elements now runs on a worker thread that the calling thread
  watches (core::run_watched); loops, products, LU, inverses and triangular solves stop within
  ~1 s (panelled BLAS, a stop flag the loop workers read); a single LAPACK routine stops when it
  ends, announced at once with a learned estimate (compute/cpu/WorkEstimate). Names come from
  `_internal/operation_names.py` (every public function and heavy method) and the bindings. The
  wrapper frame broke two things, both fixed: warnings' fixed stacklevels (now one helper that
  finds the user's frame) and the stub's signatures (`__signature__` on the wrapper). Printing:
  1,865 objects swept, all NumPy's values; CausalSet and BlockMatrix print values too.

## Session 24 (2026-12-11, Windows machine): the plan after the maintainer's break

- Pulled 29b0cf1 (the maintainer's notes of 2026-12-10 in review/LINUX_TEST_NOTES.md). CI green
  on 9c27bac (the long-call commit, first VS 18 / GCC build of it) and on 29b0cf1.
- **Decision (maintainer):** no more polishing of dtype x structure x view combinations ("a
  wild goose chase"; R2 rewrites that layer); only critical bugs until R1 ships; finish R1 fast
  (R1.md §8). The notes placed: five small user-facing items into R1 (queue item 13), the rest
  into R2.md §1a. NEXT.md rewritten to the new order; about twenty open VERIFY rows moved to
  "after R1".
- **Queue item 13 done** (VERIFY 458): bools print 1 / 0; `pc.causet(C)` from a causal matrix,
  array or list (the maintainer: the strict relation is the convention, set diagonal entries
  dropped with a warning; non-natural labellings refused); `pc.plot(c)`, a set without
  coordinates drawn in layers; plotly required; the Causal Sets guide (the convention, a set
  without a spacetime, a 12-point worked example with results and a Hasse picture,
  tools/make_gallery.py). Gates: engine, lazy 0, atlas, ruff, stub, mkdocs.
- `pc.set_bool_print("blocks")` (VERIFY 459): bool objects print as a grid of block cells, a
  heat map in the terminal (the maintainer's request); a `.venv` made for the maintainer's own
  use in VS Code (the repo's python/ on its path, numpy 2.5.5; the engine suite passes in it).
- **Top-k eigenvectors** (the maintainer pulled them into R1, VERIFY 460; the session flagged the
  scope addition): `pc.eigh / eig / eigvalsh / eigvals` with `k`, out of core, one engine path
  with eigvals_arnoldi (CpuSolver::eig_topk). The block solver already had the vectors (its
  fresh residual check multiplies them); returning them costs nothing (n = 300,000, k = 10: 75 s
  -> 78 s). The progress bar of iterative solves fixed (core::OwnProgress). Literature check
  for the maintainer: full spectra are used at small n (spectral geometry, the iD spectrum's
  knee); at large n the field truncates to the largest eigenmodes (Sorkin-Yazdi entanglement
  entropy), whose count grows like sqrt(N) in 2D: k in the thousands at N = 10^6 needs the
  basis out of RAM (R2). Gates, VS 18 compile.
- **Top-k eigenpairs tested hard** (the maintainer: "Are you sure? Please do more tests"; then
  dtypes and speed): a sweep against NumPy (about 3,600 checks over 15 dtypes, every kind, views,
  n 1-400, k 1-n), edge cases (scales 1e-300..1e300, zero and rank-deficient, k = n, tol / m
  extremes, windows, file-backed), threads (bit-identical at 1 / 4 / 20), Ctrl-C, n = 380,000 (9 GB
  of bits in a file, k = 20: residuals <= 4.4e-7, the values equal to an 8x larger subspace's to
  1.2e-14), and an independent docs-only tester. Found and fixed: VERIFY 461, 462. Measured
  against SciPy / NumPy: 462. The temperature guard is a session script for unattended runs
  only, not part of the module (the maintainer, at home: off).
- **The maintainer's Windows notes** (review/WINDOWS_TEST_NOTES.md, their own use today): a
  load regression of the afternoon's (VERIFY 464a, 67 s -> 1 s), Ctrl-C in the path-count product
  (464b), the progress line's stages / monotone share / estimates (464c). Their R1 / R2 split and
  the checksum default were put to them (open).
- **Documentation pass** (VERIFY 465): five reviewers, about 140 findings, applied by the same
  agents per area. The top-k gaps the maintainer asked about (VERIFY 463: 4D at 36,000, k = 200 at
  100,000, the stored iD) passed; a second independent tester round on the final build is running.
- **The last R1 items** (the maintainer: "Last R1 things ... finish them"; VERIFY 466-467):
  whole-number floats as sizes and counts, `c.L`, the 2D density refusal, a dense LAPACK call
  that cannot fit in RAM refused up front (MemoryError with the sizes; for the eigen functions
  pointing to `k`), NumPy's broadcast message for comparisons and bitwise ops (446), the
  values-only dense threshold (measured crossovers) and the tester's docstring corrections.
  The Ctrl-C sweep across long operations found solve / inv at 3.2x NumPy at n = 9,000: the
  Ctrl-C panels of the triangular solves starved OpenBLAS; block substitution with ?gemm
  updates makes them 0.8x NumPy with Ctrl-C within about half a second. Re-timed on a quiet
  machine: sprinkle 0.63 s (n = 100,000), C @ C 28 s (n = 40,000), a lazy C @ C saved at
  n = 45,000 in 45 s. A sprinkle of 10^6 elements reserves its 62 GB file at once (the
  session's watchdog stopped the check at the 10 GB rule; nothing was left on disk).

## Session 25 (2026-12-11, Windows, the maintainer's PC): the repo-health code review

Brief: `review/HANDOFF_CODE_REVIEW.md`; report: `review/CODE_REVIEW.md` (findings in
`review/codereview/findings.json`, inventory in `review/codereview/`). The maintainer, before the
start: the two clean testing rounds are dropped; the review's removals land on main as R1 work;
the tracker question is a judgement on the way of working, a tool optional (R1.md §8).
- Inventory by script; nine Sonnet reviewers (one per area) each followed by an independent
  refuter: 171 findings (75 confirmed, 52 in part, 1 refuted, the rest notes). One research agent
  on trackers and hand-over mechanisms (Part A of the report).
- Nine fixers on disjoint files, no builds; the session applied the cross-area edits, built once
  (MSVC 2022, clean), placed the regression tests (each fails on the old build), regenerated the
  stub, and a docs agent fixed the pages the changes made false. 103 findings applied; the large
  splits proposed for R2's start (R2 rewrites that layer).
- The PC froze 18:20-18:30 with the disk at 100% while test suites ran four processes at once
  (WINDOWS_TEST_NOTES.md, written by another session). The gates of this session ran one process
  at a time.
