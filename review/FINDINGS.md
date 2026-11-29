# Findings Log

Every concrete issue found during the review. One entry per issue, with a stable
ID (`F-NNN`, never reused), a severity, evidence or a repro, and a status.

**Severity**
- **S1 critical**: silent wrong results, data loss, crash or hang in normal use.
- **S2 major**: a documented or NumPy-expected feature fails loudly, or UB that
  happens to work today.
- **S3 minor**: inconsistency, poor UX, perf gap, stale artifact.
- **S4 hygiene**: dead code, naming, lint, docs typos.

**Status**: `open` → `in-progress (who)` → `fixed (commit)` / `wontfix (why)`.

When you fix one: add a regression test, set the status to the commit hash, and keep
the entry (the history is useful). New findings go at the bottom with the next free ID.

---

## S1 — critical

### F-001 Integer matrix × scalar silently returns the unscaled matrix
- **Status:** fixed (`fix(F-001,F-002,F-003)`): new `src/math/ScalarOps.cpp`. Scope was wider
  than first recorded: every integer AND bit dtype (incl. the causal matrix) gave wrong
  results for non-trivial scalars. Tests: `tests/engine/test_scalar_ops.py` (566 cases vs
  NumPy, values + dtype), `test_regressions.py::test_F001_*`.
- **Where:** `DenseMatrix<T>::multiply_scalar` (`include/pycauset/matrix/DenseMatrix.hpp:229`)
  makes an O(1) view with `scalar_ *= factor`. For `IntegerMatrix` (int32) the
  readers don't apply `scalar_`: `__getitem__`, NumPy export and matmul ignore it,
  while `pc.sum` honours it.
- **Repro:**
  ```python
  A = pc.matrix(np.array([[1, 2], [3, 4]], dtype=np.int32))
  B = A * 3          # also A*3.0, A*0, A/2 -> all "unchanged"
  B[0, 1]            # 2   (expected 6)
  pc.to_numpy(B)     # [[1,2],[3,4]]
  pc.sum(B)          # 30  (correct: sum applies the scalar)
  B.scalar           # (3+0j)
  ```
- **Why tests missed it:** the suite never compares int32 scalar-multiply results
  element by element. Found by `review/probes/dtype_matrix_probe.py`.
- **Root cause (session 1):** every integer dtype scales via `DenseMatrix<T>::multiply_scalar`,
  which only sets the lazy `scalar_` field (`allow_lazy_scalar` is false for ints, so the
  binding takes the "eager" branch, which isn't eager). Some integer classes' readers
  apply `scalar_` (int8/16/64 export) and others don't (int32 `__getitem__`, export, matmul).
- **Decided design (tech lead, session 1):** a lazy `scalar_` cannot express NumPy's result
  dtypes for integers (int32×3 → int32, int32×3.0 → float64, int32/2 → float64), so
  **integer and bit matrices never carry a lazy scalar**. Scalar ops on them compute the
  result for real, with NumPy result dtypes:
  - int dtype × Python int → same dtype, wrapping multiply (`scalar::WrapMultiplies`, F-006);
  - int dtype × Python float, and int / anything → float64;
  - int × complex → complex128;
  - bit × int → integer counting dtype (F-013), bit × float → float64.
  Implement it as a typed C++ kernel (no round-trip through `double`, which loses
  int64 precision above 2^53) that honours transposed/triangular/bit views, inside the
  single C++ operator table (PLAN 4.3) or just before it. `set_scalar()` on integer
  classes must raise. Float and complex matrices keep the O(1) lazy scalar.
- **Tests waiting:** `tests/engine/test_regressions.py::test_F001_*` (strict xfail).

### F-004 Nested `ParallelFor` deadlocks
- **Status:** fixed (`fix(F-004,F-005)`): nested calls run inline on pool workers;
  gtests `NestedParallelism`, `NestedParallelismManyLevels` (verified to hang on old code)
- **Where:** `include/pycauset/core/ParallelUtils.hpp`. Outer tasks occupy every
  pool worker and block in `fut.get()` on inner tasks queued behind them.
- **Repro:** `tests/test_parallel_utils.cpp::NestedParallelism` hangs forever. That
  test is not wired into CMake, so nobody saw it.
- **Impact:** any kernel that calls a `ParallelFor`-using helper from inside a
  `ParallelFor` body hangs. No such nesting is confirmed in production yet; that
  check is on the plan.
- **Fix direction:** run inline when already on a pool thread (a thread_local flag),
  or let the caller participate in the work. Wire the test into CMake.

### F-024 `eig` / `eig_skew` results all share one file `./_vals`; a second call corrupts the first
- **Status:** fixed (`fix(F-024)`); regression tests `tests/engine/test_regressions.py::test_F024_*`
- **Where:** `src/math/LinearAlgebra.cpp:1074-1115` builds backing names as
  `result_file + "_vals"` / `"_vecs"`. With the default `result_file = ""` that is
  the literal file `_vals` (and `_vecs`) **in the current working directory**,
  not an auto-named temp file. Every eig result is mmapped onto the same file.
- **Repro (default settings):**
  ```python
  w1, _ = pc.eig(pc.matrix(A)); a = pc.to_numpy(w1, allow_huge=True).copy()
  w2, _ = pc.eig(pc.matrix(B))
  np.allclose(a, pc.to_numpy(w1, allow_huge=True))   # False: w1 now holds B's data
  w1.get_backing_file()                               # '_vals'
  ```
- Also: even 6×6 eig results are disk-backed, so `np.asarray(w)` hits the export
  guard (F-016). Two processes in the same directory would corrupt each other too.
- **Patchwork marker:** `.gitignore` lines 128–129 ignore `/_vals` and `/_vecs`.
  The symptom (stray files after the test run) was hidden instead of fixed.
- The neighbouring `lu`/`qr`/`svd` (lines 950–996) already use
  `result_file.empty() ? "" : result_file + "_u"`. The same bug was fixed there and
  missed in the eig family.
- **Fix direction:** pass `""` through so ObjectFactory picks a unique temp name;
  audit every other `result_file + "<suffix>"` concatenation; remove the
  `.gitignore` lines. Regression test: two live eig results stay distinct.

## S2 — major

### F-002 Scalar/operator coverage is inconsistent across dtypes
- **Status:** fixed (`fix(F-001,F-002,F-003)`). Root cause: pybind tries overloads in
  registration order, and catch-all `py::object` overloads registered *before* the typed
  ones returned NotImplemented for plain Python numbers (`A - 1`, `3 * A`). Also: the
  `int64_t` caster accepted NumPy ints via `__index__`, discarding their strong dtype.
  `__neg__`/`__pos__` added. The uint64 error was actually F-033 (export).
- `-A` (`__neg__`) is not defined for **any** matrix type: `TypeError: bad operand type for unary -`.
- `3 * A` (int on the left) raises `TypeError` for int8/16/32/64 and float32/64,
  while `2.0 * A` works.
- `A - 1` raises `TypeError` for int32, yet `1 - A` works.
- `A / 2` on int32 returns the matrix unchanged (part of F-001) instead of true
  division to float like NumPy.
- uint64 `A - B` raises `OverflowError: Python int too large to convert to C long`.
- **Repro:** `review/probes/dtype_matrix_probe.py --verbose`, plus the snippets above.
- **Root cause (likely):** operator semantics are split across about 8 pybind
  overloads per operator *and* two layers of Python wrappers (ARCHITECTURE §4.2).

### F-003 `pc.cond` uses the Frobenius norm; NumPy's default is the 2-norm
- **Status:** fixed (`fix(F-001,F-002,F-003)`): NumPy definition for all `p`; singular → inf.
  An old test asserted the wrong (Frobenius) value and was corrected.
- `pc.cond([[4,1],[2,3]])` = 3.0, `np.linalg.cond` = 2.618. Any `p=` raises
  NotImplementedError. This violates the "speaks NumPy" contract silently.
- **Where:** `python/pycauset/_internal/ops.py:852`.

### F-005 `ParallelFor` exception path can use-after-free
- **Status:** fixed (`fix(F-004,F-005)`): waits for all tasks, then rethrows the first
  error; stops handing out chunks after a failure; `global_num_threads` is atomic.
  gtest `ExceptionWaitsForAllWorkers` (verified to fail on old code)
- When one chunk throws, `fut.get()` rethrows in the caller while other workers keep
  running `func`, which usually captures the caller's stack by reference. The caller
  unwinds and those references dangle. Fix: wait for all futures, then rethrow the
  first exception.
- Also: `ThreadPool::global_num_threads` is a non-atomic static read across threads.

### F-006 Signed-integer-overflow UB in int32 elementwise add
- **Status:** fixed (`fix(F-006,F-025)`): `scalar::WrapPlus/WrapMinus/WrapMultiplies`
  (ScalarUtils.hpp) do integer math in the unsigned type; used by all 42 functor sites and
  the scalar fallbacks in CpuSolver. UBSan run: 0 reports. Tests `test_F006_*`.
- **Where:** `src/compute/cpu/CpuSolver.cpp:165` (`scalar_add<int>`), reached from
  `test_edge_cases_core.py::TestIntegerOverflowPolicy::test_elementwise_int32_add_wraps`.
- The project's policy is NumPy-style wrapping, but it relies on signed overflow,
  which is undefined behaviour. It works today only by compiler accident. The other
  integer kernels (sub, mul, scalar ops, all int widths) most likely share this.
- Full sanitized run (2026-11-24) also hits int32 multiply overflow (`46341*46341`, via
  `std::multiplies` in `stl_function.h:287`), from `test_elementwise_int32_mul_wraps`.
- **Fix:** do the arithmetic in `std::make_unsigned_t<T>` and cast back.
- Found by UBSan (`build/asan`, see BASELINE.md).

### F-007 `.pyi` stub is badly stale (type checkers and IDEs see a broken API)
- **Status:** fixed (session 9): the 42 missing public names are declared (generated from the signatures), `MatrixMixin` removed; `test_stub_declares_every_public_name` keeps it complete.
- `python/pycauset/__init__.pyi` declares 86 names. **71 public names in `__all__` are
  missing**, including `CausalSet`, `field`, `spacetime`, `matrix_rank`, `qr`, `trace`,
  `plot_embedding` and `precision_mode`. It also declares a `MatrixMixin` that does not
  exist. Because a `.pyi` overrides the module for type checkers, mypy and Pylance
  users get "not a known attribute" errors on correct code.
- **Fix direction:** generate the stub (stubgen plus a hand-checked overlay) in CI,
  or delete it until it can be maintained.

### F-008 About 20 documentation examples are broken
- **Status:** fixed (session 9): every documentation page's code runs in `test_doc_snippets.py`.
- Evidence: `review/probes/run_doc_snippets.py` (107 pages OK, 69 fail; about 50 of
  the failures are signature-only blocks that should be fenced as text, not python).
  Real breakage:
  - `pc.MinkowskiDiamond` (top-level alias removed in 9da2970) is still used in
    `docs/classes/field/*` (3 pages), `docs/functions/pycauset.field.md` and
    `docs/classes/spacetime/pycauset.CausalSet.md`.
  - `pc.Matrix` does not exist: `guides/Performance Guide.md` and
    `docs/functions/pycauset.cuda.force_backend.md`.
  - `guides/Numpy Integration.md`: a NumPy ufunc on FloatMatrix fails
    (`__array_ufunc__=None`), contradicting the guide.
  - `docs/classes/SymmetricMatrix.md` and `AntiSymmetricMatrix.md` document item
    assignment that is unsupported.
  - `guides/Storage and Memory.md`: `IdentityMatrix` has no `.properties`.
  - `guides/Matrix Guide.md` block 4: assertion fails.
  - `guides/Examples.md`: uses `AntiDeSitter`, which raises NotImplementedError.
  - `guides/Analyzing a Causal Set.md`: a field on 3D Minkowski raises (no coefficients).
  - `guides/Tutorials.md`: hits the export guard.
  - `guides/Causal Sets.md` block 4: a "1 million element" example allocates about
    125 GB on disk. Running it filled this machine's disk. It must not be a
    copy-paste example.
  - Pages for symbols that don't exist: `pycauset.PersistentObject`,
    `pycauset.CausalSpacetime`, `pycauset.pinning_budget`.

### F-009 Stale test skips hide passing coverage
- **Status:** closed (session 9): the old suite and its skips are retired (TESTS.md section 4); the only skips left are 12 deliberate ones in test_int_scale_views (unsigned negation, covered elsewhere).
- `test_factorizations.py::test_solve` ("Crashing"),
  `test_lazy_evaluation.py::test_aliasing_safety` ("Segfault investigation") and
  `test_r1_safety_comprehensive.py::test_threaded_io_stress` (Windows-only) all
  **pass** on Linux, 3/3 runs each, with the skip removed. Remove the skips. Run the
  threaded test under ASan/TSan before trusting it.

### F-010 Three C++ test files are orphaned (never built)
- **Status:** fixed: all wired (ctest 9/9) and run in CI (`ci.yml` job `cpp-tests`).
- `tests/test_cpu_worker_contract.cpp`, `tests/test_op_registry.cpp` and
  `tests/test_parallel_utils.cpp` are not in CMakeLists. The first two pass when
  built by hand; the third reveals F-004. CI builds **no** C++ tests at all.

## S3 — minor

### F-011 Several "native" linalg ops always route through `numpy.linalg`
- **Status:** fixed (N.3: every factorization and eigen problem is native LAPACK). The
  out-of-core half: they copy the matrix into a LAPACK buffer and need it in RAM; documented
  as a size limit (Linear Algebra Operations guide, session 9); eigvals_arnoldi is the
  out-of-core eigen tool. Out-of-core factorizations are not planned for R1.
- `eigh`, `eigvalsh`, `svdvals` and `matrix_rank` call `numpy.linalg` (full in-RAM
  copy) even though `CpuSolver` implements `eigh`/`eigvalsh`/`svd`. They cannot run
  out-of-core. See `review/probes/numpy_fallback_probe.py`.

### F-012 Most core ops are well below NumPy speed (README claims ≥ 0.90×)
- **Status:** largely fixed (session 6). Root causes: RAM allocation zero-filled every page
  (F-057), views read per element (F-043), matvec had no BLAS path. 3000² float64, 4 vCPU
  (pycauset vs NumPy): A+B 5.7 vs 16.4 ms, A*B 6.8 vs 20.4, 2A+3B 13.6 vs 41.3, A.T+B 11.2 vs
  23.7, A+1.5 5.8 vs 10.7, A@B 168 vs 179, A@v 1.6 vs 1.0–6.5 ms (gemv).
- Session 7 (`benchmarks/r2_parity.py`, N=1024, best of 9, ±10% machine noise): matmul 0.87–0.92,
  solve 0.91–0.93, invert 0.7–1.1, dot 1.0–1.8, add 0.9, multiply 0.8, **determinant 0.68**
  (open), eigh 0.89–0.98, export 0.9–1.0. Three causes fixed:
  * **Thread-pool spinning** (the dominant one): OpenMP, our OpenBLAS and NumPy's bundled
    OpenBLAS share the cores and each spins after a call (OpenBLAS ~2^28 cycles ≈ 0.1 s). The
    pool that runs next is starved: pycauset matmul 24 ms right after a NumPy call vs 8 ms
    alone; NumPy's own matmul 1.7× slower next to us; a 1M dot 1–4 ms vs 0.1. `import pycauset`
    now sets `OMP_WAIT_POLICY=PASSIVE` and `OPENBLAS_THREAD_TIMEOUT=4` defaults (user values
    win) before any BLAS loads; NumPy's OpenBLAS is covered only when pycauset is imported
    first (or the user sets the variable). Documented in the performance guide.
  * Export: `np.asarray` 250 ms → 0.56 ms for 1024² (`export_generic`, one copy, F-048 family).
  * dot: BLAS `ddot`/`dsdot` instead of an OpenMP reduction.
  The benchmark used to time a NumPy export inside every op (now its own "export" row) and
  imported NumPy first.
- Original measurement:
- Quiet-machine measurement, `benchmarks/r2_parity.py`, N=1024, 4 vCPU, pip Release
  build: matmul **0.32×**, invert 0.72×, determinant 0.60×, add 0.24×, multiply 0.32×,
  **dot 0.01×** (≈100× slower: 11 ms vs 0.1 ms for a 1M-element dot), solve 1.00×,
  eigh 0.95×. Only 2/8 at parity. `BENCHMARKS.md` claims **8/8** ("R2.2 parity gate"),
  probably measured on the maintainer's machine. Re-measure there before editing the
  claim (PLAN 5.4); a 4-vCPU Linux container may not be representative for BLAS ops,
  but dot at 0.01× cannot be explained by hardware.
- The first session-1 measurement (1.01× matmul, 3× invert) was taken under build load
  and is invalid (BASELINE.md).
- Suspects: the Python wrapper stack (ARCHITECTURE §4.2), per-call allocation and
  temp-file registration, OpenBLAS thread juggling in `CpuSolver::matmul`, and for `dot` a
  non-BLAS path. Profile before changing anything.

### F-013 bool dtype semantics diverge from NumPy without documentation
- **Status:** decided and documented (DType System section 6: bit is special). bool `A + B` and `A @ B` count (int32); bool `A * 3` is now an int32 multiply ([3, 0]), no longer wrong.
  `A + B` adds into integers; matmul counts paths. Document it as a deliberate NumPy
  divergence. With value bounds (features/VALUE_BOUNDS.md) the result is the smallest
  int that fits (bit + bit → int8).
- bool `A + B` → int32 (NumPy: bool OR). bool `A @ B` → int32 (NumPy: bool).
  bool `A * 3` → bool with values unchanged (NumPy: int64 ×3). The last one is wrong
  under any policy.

### F-014 Four thread pools in one process
- **Status:** the race fixed (session 10, PLAN 6.2): OpenBLAS's thread count is the budget for
  every call, set at load and by `set_num_threads` only (GEMMs no longer raise it around each
  call, LAPACK no longer defaults to 8). `test_6_2_blas_thread_count_is_set_once` (on a 4-core
  machine the old code also stayed at 4: the test pins the rule; the race needed > 8 cores).
  OpenMP is gone (session 10): our code had no `omp parallel`; Eigen's internal parallelism is off
  (`EIGEN_DONT_PARALLELIZE`), no OpenMP runtime is linked (no libgomp / libomp: also one fewer
  macOS wheel dependency), `OMP_WAIT_POLICY` is no longer set. `test_6_2_no_openmp_runtime`.
  Pools now: PyCauset's ThreadPool, its OpenBLAS (scipy-openblas64, PLAN 6.0), NumPy's OpenBLAS.
- pycauset `ThreadPool` + OpenMP + pycauset's OpenBLAS + NumPy's bundled OpenBLAS.
  There's no coordination beyond the per-GEMM `openblas_set_num_threads` bump, which
  is itself a process-global race if two Python threads matmul concurrently.

### F-015 Float-scalar ops return `LazyMatrix`; integer ops return concrete matrices
- **Status:** fixed (earlier sessions): `A * 2.0` is a scaled `DenseMatrix` view, assignable; `LazyMatrix` no longer exists.
- `A * 2.0` gives `LazyMatrix`, which doesn't support item assignment. Type and
  behaviour depend on whether the scalar is a Python float or int.

### F-016 The export guard blocks even tiny disk-backed matrices
- **Status:** fixed (session 9), as decided: **guard by size only** (RESTRUCTURE §3.1 item 7).
  Without a ceiling an export raises only if it would not fit in free RAM; with
  `set_export_max_bytes` above the ceiling; RAM and file backing alike, in the engine guard
  and the Python one. `test_F016_export_guard_is_by_size_only`.
- `np.asarray(M)` raises for any file-backed object, regardless of size. A 300×300
  matrix spilled by the governor can't be printed or converted without
  `pc.to_numpy(M, allow_huge=True)`. The spill decision is automatic, so the user
  can't predict when this will happen.

### F-017 Default spill directory is `./.pycauset` in the current working directory
- **Status:** wontfix (maintainer, 2026-11-24): `.pycauset` stays, for full control of
  file lifetime. Document it prominently instead.
- Running a script from a repo or home directory creates spill files there.

## S4 — hygiene

### F-018 Dead code
- **Status:** partly fixed (Tier-A batch 1, session 1; see DEADCODE.md §4 ticks). Remaining:
  tests/manual, tests/stability, debug_load.py, phase3_4_verification.py, mockups/
- `include/pycauset/compute/WorkloadPartitioner.hpp`, `src/compute/WorkloadPartitioner.cpp`
  (unreferenced, not compiled).
- `src/main.cpp` (prints "pycauset Initialized", not compiled).
- `python/pycauset/_internal/lazy_ufunc.py` (never imported), `interop.patch_interop`
  (never called), `ops._streaming_eigh` (unused), unreachable code after `return` at
  `ops.py:1121`, `_storage.StorageRegistry` and `tracked_temp_files` (unused).
- `tests/python/debug_load.py` (Windows CUDA DLL loader script) and
  `tests/python/phase3_4_verification.py` (writes `tmp_verification_phase3_4/` into
  the cwd). Neither is a real test.
- `tests/manual/*` (4 ad-hoc scripts), `mockups/spacetime_studio_mockup.html`.
- CMakeLists: commented-out `causal_tests` and `benchmark_native` targets that point
  at missing files; `CMAKE_UNITY_BUILD OFF` set twice; a "# Touch 2" comment;
  OpenBLAS "Debugging Start" status spam.

### F-019 Debug leftovers in the build
- **Status:** fixed (`#pragma message` removed; `_GNU_SOURCE` guarded; CMake debug spam removed)
- `#pragma message("Spacetime.hpp included")` prints on every compile.
- `_GNU_SOURCE` is redefined in `src/core/MemoryMapper.cpp:1`.

### F-020 Compiler warnings under `-Wall -Wextra`
- **Status:** fixed for `src/` (0 warnings under -Wall -Wextra -Wno-unused-parameter);
  test files still have 3 (they go with the old suite). One was zombie code: a "Send
  Memory Hints" block computed sizes but never sent the hint.
- 18 unique: unused variables in `CpuSolver.cpp` (cpuInfo ×2, out_c, out_d,
  total_bytes, stride_bytes, block_bytes, src ×2), one sign-compare, and
  `-Wclass-memaccess` memcpy into `float16_t` in `bind_matrix.cpp` (×3). The default
  build uses no warning flags, so none of these show up in normal builds.

### F-021 Python lint baseline
- **Status:** open
- `ruff check python/`: 289 findings (149 E501, 95 UP006, 15 UP045, 14 E402, ...).
  Pyflakes on tests, benchmarks, tools, scripts and demos: 87 (62 unused imports,
  21 unused variables).
- 257 broad `except` clauses in the package, 126 of them `except ...: pass`.
- `pyproject` targets py3.8 (`requires-python`, ruff, mypy), but the code uses 3.10+
  idioms and CI only tests 3.12.

### F-022 Doc/plan drift and naming archaeology
- **Status:** fixed (session 9): the R2 QA audit and both Restructure Plan pages are deleted, milestone names are out of code and docs (PLAN 4.6b), CMake no longer declares a version (setuptools_scm is the one source). Merging TODO.md and the R2 roadmap waits for the maintainer (PLAN 5.3).
- `R2 QA` audit references `guides/R2 Feature Menu.md`, which does not exist.
- `TODO.md` says the ThreadPool singleton is leaked; it isn't.
- Code, tests and docs carry milestone names (`R1_*`, `R2_*`, `phase3_4`,
  `phase_b..h`, "Phase 3" comments) instead of describing *what* they are.
- `documentation/internals/Restructure Plan.md` and
  `documentation/internals/plans/archive/Restructure Plan.md` both exist.
- Version: `CMakeLists.txt` has `project(pycauset VERSION 0.1.0)` while the
  CHANGELOG is at 0.6.1.

### F-023 The test harness depends on copying binaries into the source tree
- **Status:** partly fixed: no test inserts paths any more (one conftest, pyproject `pythonpath`); CI still copies the built extension into python/pycauset/ so that pythonpath finds it. Testing the installed package directly is open.
- Tests do `sys.path.insert(0, "<repo>/python")` (15 files), so the installed wheel
  is shadowed by the source tree. CI copies `_pycauset.so` and `libpycauset_core.so`
  into `python/pycauset/`. Fix: no path hacks. Test the installed package (or an
  editable install), with one `conftest.py`.

### F-025 `memcpy` from a null pointer when copying an empty object's storage
- **Status:** fixed (`fix(F-006,F-025)`); test `test_F025_save_and_load_empty_matrix`
- `src/core/PersistentObject.cpp:352`: `std::memcpy(dst, src, size)` with
  `src == nullptr` when `size == 0`. UBSan flags it during the persistence tests.
  Guard with `if (size)`.

### F-026 The C++ out-of-core engine (StreamingManager) never runs
- **Status:** resolved (session 3): **live, now tested.** It runs only when an operation
  exceeds the governor's RAM budget (real free RAM minus a safety margin); the
  user-facing `set_memory_threshold` doesn't affect that decision, so tests never reached
  it. Internal helpers `_get/_set_ram_safety_margin` plus a `streaming.*` kernel trace
  now let `tests/engine/test_streaming.py` force and verify it (54 cases). Findings from
  that: F-040.
- `src/compute/StreamingManager.cpp` and `CpuComputeWorker` have **0% line coverage**
  under the full pytest suite plus all demos (DEADCODE.md §3). "Work with matrices
  bigger than your RAM" is PyCauset's headline claim. Either out-of-core works purely
  through mmap paging (and this engine is dead weight to delete), or the tiled path
  is never triggered and untested. Phase 3.5 must answer this with a real
  larger-than-RAM run (cgroup/ulimit-constrained) and decide keep vs delete.

### F-027 pytest output capture swallows sanitizer (UBSan) reports
- **Status:** fixed in CI (`asan.yml`: UBSan with `-fno-sanitize-recover=undefined`, plus `-s`)
- Non-fatal UBSan reports go to fd 2, which pytest captures. Without `-s` a
  sanitized run looks clean even when UB occurs (verified 2026-11-24). `asan.yml`
  passes `-s`, but it runs ASan only (no UBSan) and only on `main`. The new CI
  sanitizer job must use `-s` or `-fno-sanitize-recover=undefined`.

### F-028 Guesswork in the engine (sampled overflow preflight)
- **Status:** resolved by policy clarification (no code change in the end).
- **Policy (maintainer, 2026-11-24, clarified):** *guesses may inform, never decide.*
  Sampling and heuristics may produce warnings, advice and diagnostics, or power
  explicitly statistical operations. They may never change a result's values, dtype or
  success/failure.
- History: the sampled int32 matmul preflight (`maybe_warn_integer_matmul_overflow_risk_preflight`,
  `bind_matrix.cpp`) was removed under the first, stricter reading, then **restored**
  once clarified, because it only warns. It's useful: an early warning before a long
  computation that would end in `OverflowError`. Now labelled advisory in code and
  message; the garbled "≈" in the message was fixed.
- Audit result: this is the only sampling heuristic in the engine. Byte and threshold
  estimates are deterministic arithmetic on shapes. The `AutoSolver` CPU/GPU timing
  benchmark picks a device, not a result (GPU-only; it leaves with CUDA).
- Verified: float reductions are bit-identical across runs; overflow detection is exact
  whether or not the advisory fires (`test_F028_*`).
- Related inconsistency: int32 **matmul raises** on overflow, while int32 **elementwise
  ops wrap** (F-006). One overflow policy is needed; it arrives with value bounds.

### F-029 The old test suite imports an arbitrary copy of pycauset
- **Status:** fixed (pyproject `pythonpath = ["python"]`)
- pytest puts the repo root on `sys.path` (because `tests/python/__init__.py` exists), and
  only some test files insert `python/`. The **first file to import pycauset decides**
  which copy every test uses. In practice that was the pip-installed copy in
  site-packages, so local runs silently tested a **stale build**, not the source tree.
  Found when a fixed bug (F-024) still reproduced in the old suite. CI was unaffected
  (it installs and copies the same build).
- Fix: `[tool.pytest.ini_options] pythonpath = ["python"]`. The per-file `sys.path` hacks
  are now redundant and go away with the old suite (TESTS.md §4).

### F-030 `pc.eigvals_arnoldi` never uses the C++ Arnoldi solver; the solver is unrestarted
- **Status:** fixed (`fix(F-030)`, session 3): `CpuSolver::eigvals_arnoldi` now uses
  **Spectra** (header-only, MPL-2.0; system `libspectra-dev` or fetched v1.0.1): implicitly
  restarted Lanczos for symmetric input (float64 output), Arnoldi otherwise (complex128),
  matvecs through `CpuSolver::matrix_vector_multiply` (any structure, disk-backed), raises
  on non-convergence, deterministic start vector, dense fallback for tiny problems. Public
  `pc.eigvals_arnoldi` routes to it; the NumPy fallback, the stale crash comment and the
  Python "streaming" variant (which materialized the matrix) are deleted. Accuracy vs NumPy
  now ~1e-14 (was ~1e-3). Tests: `tests/engine/test_eigensolvers.py` (also covers
  `eigvals_skew`/`eig_skew` on causal-derived matrices).
- Original diagnosis, kept for history:
- The public function computes **all** eigenvalues densely with NumPy (exact, but in RAM
  and O(n³)) because a code comment says the native solver "crashes with an access
  violation". **The crash no longer reproduces** (n = 50/200/500; likely fixed with F-004/F-005).
- **Real problem:** `CpuSolver::eigvals_arnoldi` is a *single* Arnoldi pass of `m` steps
  with **no restarts and no convergence check**. `tol` is only a breakdown threshold, so
  it silently returns unconverged Ritz values: relative error 3e-5 … 2.5e-3 vs NumPy with
  `tol=1e-10` on random symmetric matrices. Routing users to it now would violate
  "guesses may inform, never decide".
- **Fix plan (tech lead):** implement a restarted method with residual-based convergence
  (`‖A x − θ x‖ ≤ tol·|θ|` per wanted Ritz pair) that **raises** on non-convergence (like
  SciPy's ArpackNoConvergence). Options: (a) vendor **Spectra** (header-only, MPL-2.0,
  ARPACK-style implicit restarts on Eigen, which we already use); preferred, but GitHub
  archive downloads are blocked in the review sandbox, so do it where the network
  allows; (b) hand-written Krylov–Schur (general) plus thick-restart Lanczos (symmetric).
  Then route `pc.eigvals_arnoldi` to native, delete the stale crash comment, and test
  against NumPy on symmetric, non-symmetric and skew-symmetric inputs, including clustered
  spectra.

### F-031 `tests/test_symmetric_matrix.cpp` asserts nothing in release builds
- **Status:** closed (session 9): the file did not compile any more and was deleted; its one uncovered check is `test_antisymmetric_storage_writes`.
- It uses plain `assert()` (no gtest macros). CMake builds the tests as RelWithDebInfo,
  which defines NDEBUG, so every check is compiled out and the test always "passes".
  Convert it to gtest `EXPECT_*` (or fold it into the new suite).

### F-032 Unregistered template instantiations reach Python as bare `MatrixBase`
- **Status:** fixed by construction (session 4): one Python class per structure; a pybind11
  polymorphic type hook (`src/bindings/bindings_common.hpp`) maps every instantiation to its
  structure class. ScalarOps' int32/float64-only triangular restriction can now be lifted (4.1d).
- The C++ factory creates `TriangularMatrix<T>`, `DiagonalMatrix<T>`, `IdentityMatrix<T>`
  for ~10 dtypes each, but Python classes exist only for Triangular{bit,int32,float64},
  Diagonal{float64} and Identity{float64}. Any op that yields another instantiation
  (e.g. `C * np.int64(3)` before the ScalarOps guard) returns a bare `MatrixBase` with
  almost no methods (no `get_data_type`, no export).
- Interim: ScalarOps produces triangular results only for int32/float64. Fix: register
  every instantiation the factory can create (generated binding table), or narrow the
  factory to the registered set. Add an invariant test: every result's Python type is a
  concrete registered class.

### F-033 NumPy export: only 3 of 13 dense dtypes had a native path; 64-bit ints lost precision
- **Status:** fixed (`fix(F-001,F-002,F-003)` batch)
- `_to_numpy_fast` handled only float64/int32/complex128. All other dense dtypes fell back
  to a per-element Python loop that read values through `get_element_as_double`, so
  int64/uint64 values above 2^53 lost precision, and uint64 values near 2^64 raised
  "Python int too large to convert to C long" (the "uint64 a-b" error in the first probe).
- Fix: one generic native exporter for every dense dtype (`export_dense_any` in
  bind_matrix.cpp, replacing ~150 duplicated lines); the Python fallback reads integers
  through the exact typed `get`. Also asserts the F-001 invariant (no lazy scalar on ints).

### F-034 int ⊕ float under-promoted across kinds: silent overflow / precision loss
- **Status:** fixed (`fix(F-034)`)
- `int32(100000) + float16(0)` returned **inf**, no warning: the resolver used the float
  operand's dtype even when it can't hold the integer's values. Integer division also
  returned float32 for int32/int64 (lossy above 2^24), while the code comment said float64.
- The documented policy already said under-promotion applies *within* a kind, not
  across kinds; the code didn't follow it. Fix (`PromotionResolver.cpp`): the cross-kind
  result float must hold the integer dtype (bit/int8/uint8 → float16, 16-bit → float32,
  32/64-bit → float64); integer division → max(float32, that). Within-float
  under-promotion (float32 ⊕ float64 → float32) is unchanged. Value bounds (F1) will later
  allow narrower floats when the values provably fit.
- Found by the dtype-pair survey (980 combinations). Same survey, still open: mixed-dtype
  matmul with float16/complex operands has no kernel (64 combos raise); signed int ⊕
  uint64 raises (NumPy gives float64; 32 combos). See F-035.

### F-035 Mixed-dtype gaps found by the dtype-pair survey
- **Status:** (a) fixed (`fix(F-035a)`): `dispatch_matmul` promotes mixed float16/complex
  operands to the resolved dtype via `pycauset::cast_to` (72 grid cases now pass; an old
  self-skipping block-matrix test now runs). (b) fixed with value bounds (session 10, PLAN
  F1.4): + - * and scalar ops compute exactly per element in int64 / uint64 by the values;
  products when both operands fit the chosen type (otherwise still the error). The 32
  conformance xfails pass.
- (a) `A @ B` where one operand is float16 or complex and the dtypes differ raises
  "CpuSolver::matmul currently only supports DenseMatrix<double> result for generic inputs"
  (64 combinations, e.g. int32 @ complex64, float32 @ complex128, int8 @ float16).
  Fix: promote (cast) operands to the resolved result dtype, then use the same-dtype kernel.
- (b) Any signed int ⊕ uint64 raises "unsupported signed/unsigned mix" (32 combinations).
  NumPy gives float64, which silently loses precision above 2^53. **Decision (tech lead,
  session 2): keep raising** (loud beats silently approximate, README rule 12). Resolve
  with value bounds (F1): when the uint64 operand's bounds fit int64, the exact result is int64.

### F-036 Identity-matmul shortcut bypassed dtype rules (and F-001's invariant)
- **Status:** fixed (`fix(F-035a)`)
- `dispatch_matmul`'s "Identity × A → A * scalar" shortcut called the class's
  `multiply_scalar` directly: for integer A it created a lazy-scalar view (the F-001 bug
  class) and the result dtype ignored the resolver (float64 identity @ int32 stayed int32).
  Now routed through `scalar_op` + `cast_to` with the resolver's dtype.
- Knock-on: `matrix_power` seeded its loop with a float64 identity, so causal powers became
  float once dtypes were respected. The loop no longer uses an identity seed (which also
  saves one matmul); `matrix_power(C, k)` stays `TriangularIntegerMatrix`.

### F-037 save → load silently un-transposed matrices (data corruption)
- **Status:** fixed (`fix(F-037)`)
- `pc.save(A.T, p); pc.load(p)` returned **A** (wrong shape, wrong data), with no error.
  Save records the logical shape plus `is_transposed`; load passed that shape to
  `_from_storage`, which expects the *storage* shape and applies the transpose again.
- Fix in `persistence.load`: derive the storage shape (swap for transposed views) for the 16
  rectangular constructors. Fixing it on load means already-saved files load correctly too.
- Found by `tests/engine/test_invariants.py` (save/load round-trip over the object catalog).
  Regression: `test_regressions.py::test_F037_*`.

### F-038 `LazyMatrix` is a second-class object
- **Status:** fixed for users (`fix(F-038,F-039)`, session 3): operators evaluate eagerly. Measured
  first: lazy `(A+B)*2-A` on 2000² was 100.8 ms vs 91.9 ms eager (NumPy 7.1 ms), so laziness
  bought nothing, and it was float-only. Tech-lead decision: remove lazy evaluation from R1
  operators; the expression engine itself is deleted in a follow-up commit. Any future fused
  kernels get designed in the performance phase.
- For float matrices most element-wise ops return a lazy expression (`A + B`, `A - B`,
  `A / B`, every scalar op, `(A + B) * 2.0`), but `A * B` returns a concrete matrix.
  `LazyMatrix` is not a `MatrixBase`: `pc.sum` rejects it, it has no `.T`/conj/properties,
  and `pc.save` fails ("missing copy_storage"). Users hit this constantly with ordinary
  arithmetic. (Concrete form of F-015.)
- Fix direction (tech lead): keep lazy fusion (valuable out-of-core), but make the lazy
  object a full citizen: every API that needs a concrete matrix materializes it
  automatically (one C++ `materialize()` used by the operator table, `sum`, save, views),
  and `A * B` follows the same rule as its siblings. Decide with the operator-table
  consolidation (PLAN 4.3). Tests waiting: invariants marked `F-038`.

### F-039 Triangular + transposed triangular silently dropped half the matrix
- **Status:** fixed (`fix(F-038,F-039)`)
- `C + C.T` (the comparability matrix, a staple of causal-set analysis) and `C - C.T`
  returned a **TriangularIntegerMatrix with the lower half lost**, silently. `C * C.T` raised.
  Pre-existing: integer/bit ops never used the lazy path.
- Root cause: two structure resolvers with different rule sets (`MatrixTypeResolver.hpp`,
  eager; `StructureResolver.hpp`, lazy only), and neither knew orientation: a transposed
  triangle is a *lower* triangle.
- Fix: one op-, orientation- and strictness-aware resolver
  (`structure::resolve_result_structure`, `src/core/StructureResolver.cpp`) used by the eager
  add/subtract/elementwise_multiply; it only picks structured classes that exist for the
  result dtype (F-032), else dense. `MatrixTypeResolver.hpp` deleted. Diagonal/identity/
  symmetric structure propagation (previously lazy-only) now works on the eager path.
- Tests: `test_regressions.py::test_F039_*` (causal and float triangles, + − *).

### F-040 Out-of-core streaming ignored view metadata (silent wrong results)
- **Status:** fixed (`fix(F-026,F-040)`)
- `StreamingManager` copies tiles straight from raw row-major storage, ignoring
  transpose, slice offsets, conjugation and the lazy float scalar. Under real memory
  pressure, `A.T @ B` returned completely wrong values (100% mismatch in the forced test)
  and `(A * 2.5) @ B` would have dropped the 2.5. Complex and mixed-dtype operands threw
  mid-operation ("only supports Float32/Float64").
- Fix (`CpuDevice.cpp`): stream only plain dense same-dtype operands of supported dtypes
  (matmul: float32/64; element-wise: also int32/64); everything else takes the direct
  kernels, which honour views and still work out of core via mmap paging.
- Open follow-ups: (a) teach the tiler to read views (transposed/offset tiles) so views
  stream too; (b) streaming for complex/other dtypes; (c) `pc.matrix(ndarray)` raises
  "Import rejected by MemoryGovernor" when the array exceeds the RAM budget, rather than
  writing straight to disk; (d) the streaming decision ignores `set_memory_threshold`.
  Decide (d) as part of the storage review (PLAN 3.1/3.5).

### F-041 Python-side second-class objects and dtype guessing
- **Status:** (a) fixed; (b) fixed (session 6, maintainer decision 2026-11-25): float64 default
  like NumPy, documented, `dtype=` overrides; `_internal/lazy_allocation.py` deleted.
- (a) `pc.TriangularMatrix(n)` built a pure-Python, list-of-lists toy matrix (no `@`, outside
  the engine), contradicting its own docs ("abstract base class"). It's now abstract:
  `isinstance(native_triangular, pc.TriangularMatrix)` still works; constructing it raises
  a TypeError pointing to the real constructors. ~60 never-executed lines deleted from
  `_internal/matrix_api.py`.
- (b) `pc.zeros/ones/empty(shape)` without `dtype` return a dtype-deferred wrapper
  (`_internal/lazy_allocation.py`, 200 lines) that decides its dtype later: int32 by default,
  or from the first value written. That's a second-class object (like LazyMatrix) and a
  guessed dtype, and NumPy's default is float64. It was a deliberate R1 feature
  (CHANGELOG 0.6.1), so it's the maintainer's call. **Tech-lead recommendation:** default
  to float64 like NumPy and delete the wrapper.

### F-042 Scalar factor views exist only for float dtypes (wanted feature, R1)
- **Status:** in progress. **Done (session 5):** dense and triangular integer matrices — `k*A`
  and `-A` are O(1) shared-storage views with an exact folded integer factor (|k| <= 2^53,
  folded mod 2^64, NumPy wrapping on read). 3000² int32 `5*(3*(2*A))`: 85 ms -> 0.21 ms.
  Every consumer verified by `tests/engine/test_int_scale_views.py` (7 dtypes x 4 factors x
  17 consumers + triangular + mixed). Symmetric/antisymmetric integer views added (same tests).
  **Remaining:** bit matrices (`2*C` needs a cast view: logical dtype != storage dtype).
  Not planned: vector and diagonal views (O(n) copies; not worth the reader surface, LAZY.md).
- `k * M` is meant to be O(1): the result shares `M`'s storage and records `k` in the view
  metadata (`scalar_`), and chains such as `2 * 3 * 5 * M` fold into one factor. Measured on
  3000×3000, three chained multiplies: float64 0.2 ms (view, `scalar = 30`); int32 85 ms and
  int64 139 ms (three full copies).
- History: before F-001 the integer path also made a view, but most readers (`__getitem__`,
  NumPy export, matmul) ignored `scalar_` for integer and bit matrices, so `A * 3` returned
  `A` unchanged. The F-001 fix made integer and bit scaling eager and exact, which is correct
  but lost the O(1) path.
- Not the same thing as the expression engine removed in `d564c7f` (fused `A + B + C` trees,
  float-only, measured no faster). The view mechanism (`scalar_`, `is_transposed_`,
  `is_conjugated_`) stays and is the right place for this.
- Plan:
  1. Store the factor exactly: an int64 factor for integer/bit views beside the complex one
     for floats. Wrapping multiplication is a ring homomorphism mod 2^k, so
     `(x·a)·b ≡ x·(a·b) (mod 2^k)`: folding int factors gives bit-identical results to eager
     NumPy, overflow included.
  2. Every reader honours the factor (element get, export, sum, matmul via BLAS `alpha`,
     element-wise kernels, streaming, persistence save/load), enforced by a conformance
     test that runs each op on `k * M` and compares it with NumPy (the gap that hid F-001).
  3. Bit matrices: `2 * C` is an int view over bit storage (dtype from the promotion rules);
     an int32 view costs 1/32 of the memory of the eager result.
  4. Cases that can't be a view stay eager: int × float scalar (truncation per element),
     dtype-changing scalars.

### F-043 Reading a scaled view costs 2× (views aren't free when consumed)
- **Status:** fixed for element-wise ops (session 5): a strided row reader applies transpose,
  offsets, broadcasting, factor and conjugation in the kernel's inner loop (CpuSolver.cpp
  `StridedReader`). 3000² float64: `2A+3B` 64 → 37 ms (A+B 31 ms), `A.T+B` 75 → 36 ms
  (NumPy 27 ms). Matmul already absorbed the factor via BLAS alpha.
- 3000² float64, 4 cores: `A + B` 32 ms, `(2*A) + (3*B)` 62 ms. The scaled operands leave the
  fast kernel path. A view must be free on read (the factor belongs in the kernel's inner
  loop or in BLAS `alpha`), otherwise laziness trades a copy now for a slowdown later.

### F-044 `.T` copies Diagonal and Symmetric matrices
- **Status:** fixed (session 5). Symmetric/antisymmetric `.T` already shared storage (the probe's
  "copy" flag was a false reading); Diagonal `.T` copied (27 ms for 5M) and is now an O(1) shared
  clone.
- Both are their own transpose; `.T` should return the same storage in O(1). Today it
  allocates and copies (probe: `review/probes/view_semantics_probe.py`).

### F-045 `.get()` and writes ignored view metadata (scale factor, conjugation)
- **Status:** fixed (structure-class commit). Tests: old suite + engine suite.
- `B = A * 2.5; B.get(0, 1)` returned the unscaled value (2.0) while `B[0, 1]` gave 5.0; on a
  conjugated complex view `.get` returned the unconjugated value. Writes were wrong too:
  `B[0, 0] = 1.0` read back as 2.5, and writes into a conjugated view read back conjugated.
  Silent wrong data. Cause: the per-class bindings bound the raw typed `get`/`set`, which apply
  the transpose but not the factor or conjugation.
- Fix: reads go through the view-aware readers (floats/complex) or exact typed reads (ints/bits);
  writes first fold a scale/conjugation view into private storage (dense). Structured matrices
  carrying a float factor raise on write instead of storing a wrong value; lazy phase L1
  (features/LAZY.md) replaces this with ViewSpec-aware writes.

### F-046 `pycauset.matrix(n)` silently used float32 for n >= 10,000; list input inferred structure
- **Status:** fixed (structure-class commit).
- A size heuristic changed the result dtype ("Enforcing Float32 precision for storage efficiency"),
  violating "guesses may inform, never decide". A nested list whose values happened to be strictly
  upper triangular became a triangular class, while the same data as a NumPy array became dense.
  Now: dtype from `dtype=` or the data (NumPy rules, Python ints -> int32); lists take the array path.
- Also fixed on the way: persistence recorded every diagonal/symmetric/antisymmetric/identity
  matrix as float64 whatever its dtype (wrong dtype after load); files now store structure + dtype.

### F-047 Eigen-decompositions don't follow under-promotion (float32 in -> float64 out)
- **Status:** fixed (session 6). eig/eigvals/eigh/eigvalsh compute in double and return
  float32/complex64 for float32/complex64 input (NumPy); other inputs (float16, ints, bits) are
  converted to double first, which also fixed `A.eigh()` raising "not implemented" for float32.
- `pc.eigvalsh(A)` / `A.eigvalsh()` on a float32 matrix return float64 eigenvalues (NumPy returns
  float32). The removed per-class float32 method returned float32, so behaviour differed by entry
  point. Decide in the operator consolidation (4.3): result dtype = input float dtype.

### F-048 Tests and the doc runner imported a stale installed pycauset
- **Status:** fixed. A subprocess-based test and `review/probes/run_doc_snippets.py` imported the
  site-packages copy (from an earlier `pip install`), so they tested old code (same class as
  F-029). Both now put the source tree on PYTHONPATH; the stale install was removed from the
  dev container. Rule (TESTS.md): never rely on an installed pycauset in tests or probes.

### F-049 Element-wise ops on integer views went through double (int64 precision loss)
- **Status:** fixed (with F-043). Any view operand (transpose, slice) took a per-element path that
  read integers via `get_element_as_double`: `A.T + B` on int64 values near 2^62 was off by 1.
  Now read exactly in the operand's own type. Test: `tests/engine/test_views.py` (int64/uint64
  values beyond 2^53, every view kind).

### F-050 Conjugation and transposition lost in several view paths (silent wrong results)
- **Status:** fixed (session 5). Found by the new view × structure × scalar-op grid
  (`test_views.py`, 326 cases vs NumPy):
  - the element-wise fast path and the scalar-op fast path didn't check `is_conjugated`:
    `Z.conj() + Z` returned `2·Z` instead of `2·Re Z`;
  - `DenseMatrix::add_scalar` ignored conjugation and re-applied the transpose flag to an
    already-transposed result: float `A.T + 1.5` returned the untransposed matrix (wrong shape);
  - `SymmetricMatrix`/`AntiSymmetricMatrix::clone` dropped the view metadata, so for an
    antisymmetric A: `A.T * 3 == 3A`, `-A.T == -A`, `A.T.T == -A`;
  - `SymmetricMatrix + s` was unimplemented (raised); now symmetric, and antisymmetric + s dense.
- Complex products differ from NumPy by <= 1 ulp (multiplication formula, not views): noted, tested
  with a 1-ulp tolerance.

### F-051 Integer matvec / vecmat / dot / sum went through double (int64 precision, UB on overflow)
- **Status: fixed** (sessions 5 and 7).
- Also fixed (session 5): element-wise ops with a non-dense integer operand (symmetric, triangular,
  diagonal) or a structured integer result read through double; now exact (`exact_int_reader`).
- **Status:** matvec and vecmat fixed (session 5: exact integer path, wrapping 64-bit accumulation,
  `cpu.matvec.int_exact` / `cpu.vecmat.int_exact`). Integer dot fixed (session 7): `pc.dot` and
  `v @ u` share `vector_dot` (`bind_vector.cpp`): integer/bit operands give an exact Python `int`
  (128-bit accumulation, integer view factors applied, `OverflowError` past 127 bits; bit·bit
  keeps the popcount kernel). Before, `pc.dot` returned a float and `v @ u` for int32/int16
  **ignored the vector's factor** (55 instead of 165 for a factor-3 view). `pc.sum` fixed
  (session 7, `math/Reductions.cpp`): NumPy result kinds (was always `complex`), exact integer
  sums, deterministic float sums (row order, not OpenMP reduction order), popcount for bit
  matrices (|C| at n = 20,000 in 2 ms; was ~4e8 virtual calls) and O(1) for C ± Cᵀ closures.
  Cached integer sums are dropped (not rescaled) when a factor changes: elements wrap.
- Was: `M @ v` with int64 entries near 2**62 off by ~57; out-of-range double->int conversion in
  the fallback is undefined behaviour. Test: `tests/engine/test_int_scale_views.py` (matvec, vecmat).

### F-052 Eager scalar ops on symmetric integer matrices returned dense (lazy/eager class mismatch)
- **Status:** fixed (session 5), found by the new `PYCAUSET_LAZY=0` oracle run of the engine suite:
  `3 * S` (int symmetric) was a SymmetricMatrix lazily but a DenseMatrix eagerly. The exact scalar
  kernel now keeps symmetric structure (any op) and antisymmetric structure (zero-preserving ops).
  CI runs the engine suite in both modes.

### F-053 `CausalSet.links()` reported false links (uint8 path counts wrapped)
- **Status:** fixed (session 5). `links()` computed C² as a NumPy uint8 product: 256 paths wrapped to
  0, so pairs with 256 intermediate elements counted as links (a 300-chain had 342 "links", not 299).
  Now a native transitive reduction on the bits (`_transitive_reduction`, valid because a CausalSet's
  matrix is validated transitive): n = 20,000 in 0.05 s, no n² integer product. The NumPy export of
  the result dominates `links()` time for mid n (non-dense export is slow; F-012 family).

### F-054 Bit `&`/`|`/`^` lost their word-level fast path (175× slower)
- **Status:** fixed (session 6). The structure-class rewrite replaced the per-class bit operators
  with a per-element loop: n = 2000 `A ^ B` 71 ms; restored word-level path: 0.4 ms.

### F-055 Integer matmul has no fast path (int16 matmul 54× slower than float64 BLAS)
- **Status:** fixed (session 6) without waiting for value bounds: the bound k·max|A|·max|B| < 2^53 is
  MEASURED on the operands (O(n²) next to the O(n³) product) and the product runs exactly through
  float64 dgemm (`cpu.matmul.int_via_dgemm`); otherwise the exact integer kernels. n = 2000 int16:
  5.9 s -> 0.12 s. Overflow of the output dtype still raises. Value bounds (F1) will skip the scan. n = 2000: int16 @ int16 5.9 s, float64 0.11 s,
  bit @ bit 0.05 s. Fix: when value bounds prove every partial sum < 2^53, run integer matmul
  exactly through float64 BLAS (and narrow back). See features/BIT_PLANES.md.

### F-056 `pycauset.vector(float32 array)` silently became float64; complex 1-D import missing
- **Status:** fixed (session 6). A helper promoted float32 vectors to float64 (float16 and every
  other dtype were kept), so float32 eigenvalues came back as float64 through the NumPy path
  (part of F-047). Complex 1-D arrays are now imported natively.

### F-057 RAM allocation zero-filled and pre-faulted every page; "discard" zeroed RAM data
- **Status:** fixed (session 6). Linux RAM storage was a memfd mapped MAP_SHARED|MAP_POPULATE:
  allocating a 3000² float64 result took 23 ms (NumPy ~8 ms) and dominated element-wise ops
  (F-012). Now private anonymous memory (as malloc / the Windows VirtualAlloc path) with
  transparent huge pages: `A + B` 35 ms -> 5.7 ms (NumPy 16.4 ms, single-threaded here).
- The switch exposed a latent data-loss bug: the I/O "discard" hint (`madvise(MADV_DONTNEED)`,
  Windows `OfferVirtualMemory`) on RAM-backed storage frees the pages, so data reads back as
  zeros (block matrices lost their blocks). Discard is now a no-op for RAM storage on all
  platforms; on Windows this was already reachable before this change.

### F-058 Vector arithmetic was a second, weaker implementation; matrices lacked `s / M`
- **Status:** fixed (session 7).
- Vectors had no `/`, `v - s`, `s - v`, unary `-`, element-wise `*` or `/` (TypeError), and
  their scalar ops turned int8/int64/uint* vectors into float64 through `double` (int64 values
  beyond 2^53 lost precision). Matrices had no scalar `__rtruediv__` (`2 / A` TypeError for
  every dtype; found by the vector oracle test).
- Fix: a dense vector is a 1 x n matrix over the same storage (bit vectors now padded to 64
  bytes like a bit-matrix row), so vector arithmetic runs through the matrix machinery
  (`math/VectorOps.hpp`) with the matrix dtype rules. Matrix operators collapsed from ~45
  pybind overloads to one `matrix_arith` path (PLAN 4.3). Deleted: `add_vectors`,
  `subtract_vectors`, `scalar_multiply_vector`, `scalar_add_vector` and their device/solver
  kernels (~1,200 lines), `VectorBase::multiply_scalar/add_scalar`.
- Speed (1M elements): scalar kernels now read contiguous storage directly and run in parallel
  for vector-shaped results (`2*v` 6.4 -> 1.2 ms, NumPy ~0.8; int `3*v` 4.9 -> 0.8 ms).
- Test: `tests/engine/test_vector_ops.py` (vector op == row-matrix op == NumPy values).


### F-059 Complex trace/determinant dropped the imaginary part; triangular det was 0 for most dtypes
- **Status:** fixed (session 7): `determinant` returns complex through the device chain
  (no tolerance), triangular uses `TriangularMatrixBase::has_diagonal()`, LAPACK called
  column-major (no transpose copy); `trace` in `math/Reductions.cpp` (exact int / float /
  complex); the Python wrappers no longer swallow native errors into a NumPy fallback.
- `pc.trace` and `pc.determinant` returned `double` all the way down (device interface), so a
  complex matrix gave only the real part: det([[1+2j, 3], [0, 2]]) = 2.0 (NumPy 2+4j); every
  complex trace lost its imaginary part. The complex-vs-real choice also used a tolerance on
  the scalar's imaginary part (`> 1e-14`): guesswork deciding a result.
- Triangular matrices with a diagonal: `determinant` looked up `has_diagonal()` only on the
  float64 and int32 classes, so float32/int16/int64/uint8/... gave det = 0 (should be the
  diagonal product).
- Integer trace went through double (int64 precision).
- Plan: trace into `math/Reductions.cpp` (exact int / float / complex); determinant returns
  complex for complex dtypes; `TriangularMatrixBase::has_diagonal()`; LAPACK called
  column-major on the row-major buffer (det(Aᵀ) = det(A)) to skip LAPACKE's transpose copy.

### F-060 `A[1:4, 1:4] @ B` raised ("views with offsets not supported")
- **Status:** fixed (session 7): `dispatch_matmul` writes windows out first. NumPy supports it; slices should be written out (or read
  strided) by matmul itself. `inverse`, `qr`, `lu` accept slices.

### F-061 Matmul ignored conjugation: `A.H @ B`, `A.conj() @ B` were wrong for complex matrices
- **Status:** fixed (session 7; found by a linear-algebra × view probe vs NumPy).
- The complex matmul kernels read raw storage (transposition and the scalar factor are
  handled; the conjugation flag is not). `A.H @ B` (the Hermitian product used for
  Pauli-Jordan / Wightman constructions) computed `A.T @ B`. Also wrong through it:
  `matrix_power` and `pinv` of conjugated views.
- Fix: `dispatch_matmul` writes conjugated (and windowed, F-060) operands out before the
  kernels; an O(n^2) copy in front of O(n^3) work.

### F-062 Linear-algebra kernels ignored view factors and windows (`eigvals(2*A)`, slices)
- **Status:** fixed (session 7). Test: `tests/engine/test_linalg_views.py` (10 ops × 7 view
  kinds × 4 dtypes vs NumPy). `eigvals(2 * A)` for float64 returned A's eigenvalues (the
  O(1) scale view's factor was dropped). Zero-offset slices (`A[0:3, 0:3]`) were read as the
  first 9 storage elements in `np.asarray`, `solve`, `svdvals`, `inv` (int path), ...:
  `has_view_offset()` is false for a window that starts at (0, 0) but is narrower than its
  storage, and ~25 call sites used it as "plain storage" (two had local patches).
- Fix: `MatrixBase::is_subview()` (offset OR logical dims != storage dims) replaces
  `has_view_offset()` everywhere; linear-algebra entry points (eig*, svd, solve, det, inverse,
  qr, lu, cholesky) write any view (factor, conjugation, transpose, window) out before the
  kernel, so kernels only ever see plain storage.

### F-063 Smaller linear-algebra defects found by the same probe
- `pc.invert` of a complex matrix returned float64 with the imaginary part dropped (the
  Python inverse wrapper cast NumPy's fallback result to float64). **Fixed** (session 7).
- `pinv` used Aᵀ instead of Aᴴ: wrong for rectangular complex matrices. **Fixed.**
- Diagonal inverse: entries with |x| < 1e-12 became 0 instead of 1/x (a tolerance deciding a
  result; an exact 0 should raise). **Fixed** (exact 0 raises).

### F-064 `conj()` / `.H` of a triangular matrix with a diagonal read shifted values
- **Status:** fixed (session 8). Found by the operation atlas on its first run (Phase C).
  `TriangularMatrix(has_diagonal=True).conj()` exported the strict upper triangle shifted
  by one and lost the diagonal (`[[1,3],[0,4]]` became `[[0,1],[0,0]]`); every operation on
  the conjugated view (add, export, inv, ...) was wrong, silently, for every dtype.
- Cause: `TriangularMatrix<T>` had no `clone()`; the generic `MatrixBase::clone` rebuilds
  through `ObjectFactory`, which does not know `has_diagonal`, so the packed row offsets
  were computed for a strict triangle. Fix: a `clone()` override that keeps it (as
  `SymmetricMatrix` already had). Test: the atlas cells `*/triangular/conj|H`.

### F-065 Antisymmetric matrices with unsigned or bool dtype gave contradictory values
- **Status:** fixed (session 8, atlas). `AntiSymmetricMatrix(dtype="uint8")` stored
  `A[1,0] = 254` for `A[0,1] = 2` (wrapped), while `A * 2.5` gave `-5.0` and bool `B + B`
  gave `-2` where the export said `True`. There is no consistent meaning for A(j,i) = -A(i,j)
  in unsigned or bit storage. Decision: antisymmetric requires a signed dtype; the
  constructor raises `ValueError` for unsigned and bool (pre-alpha: no compatibility path).

### F-066 Triangular matmul: diagonal dropped (int32), transposed operand ignored (all)
- **Status:** fixed (session 8, atlas). `T @ T` for an int32 `TriangularMatrix` with a
  diagonal gave only the strict part (`cpu.matmul.tri_i32` summed k in (i, j) and allocated
  a strict result). `T @ T.T` (upper x lower, not triangular) was computed as `T @ T` into a
  triangular result for float64, and `C @ C.T` for a causal matrix likewise: the triangular
  kernels read upper storage and ignore the transpose flag.
- Fix: `dispatch_matmul` writes a transposed triangular operand out (dense) before the
  structured paths, so the kernels only see upper storage; the int32 kernel sums k in [i, j]
  and its result keeps a diagonal iff both operands have one.
- Performance part resolved by F-080: one templated triangular kernel reads packed storage
  for every real dtype (`cpu.matmul.tri_i32`, which used the virtual accessors, is gone).

### F-067 `matrix_power(2*I, n)` returned `2*I`
- **Status:** fixed. The Python `matrix_power` returned an identity operand unchanged
  (ignoring its scale factor, for every n including negative). The shortcut is removed:
  identity x identity is O(1) in the engine anyway.

### F-068 `solve`: vectors always went to NumPy; structured operands wrong; `solve_triangular` broken
- **Status:** fixed (session 8, atlas).
  * The native `solve` took matrices only, so `solve(A, vector)` (the common call) raised
    inside and the Python wrapper silently retried in NumPy, for every input.
  * The native kernel handled dense float32/float64 only (int, complex, structured raised →
    NumPy), and the Python wrapper's own shortcuts were wrong: an identity operand returned
    `b` unscaled; diagonal/triangular operands went to `solve_triangular`, whose diagonal
    path dropped imaginary parts and broadcast a vector `b` (n,) against (n, 1) into an
    n x n "solution".
- Fix: one engine path. `solve(a, b)` resolves NumPy's result dtype (ints → float64,
  float16/32 → float32, complex kept), writes any structure/view/dtype out to dense, and runs
  LAPACK `?gesv` for float32/float64/complex64/complex128; a vector `b` is solved as a column
  over its storage and returned as a vector. The Python wrapper has no shortcut and no
  fallback; `solve_triangular` checks the triangular claim and calls `solve`.

### F-069 `lstsq` used the normal equations with Aᵀ
- **Status:** fixed. (AᵀA)⁻¹Aᵀb squares the condition number and is wrong for complex A
  (needs Aᴴ). Now `pinv(a) @ b` through the SVD: NumPy's minimum-norm answer.

### F-070 `slogdet` overflowed and failed for complex matrices
- **Status:** fixed. It computed `float(det)`: inf/0 for large n (log of an overflowed
  determinant), TypeError for complex. The device's `determinant` is replaced by `lu_pivots`
  (U's diagonal + permutation parity); `determinant` multiplies them, the new native
  `slogdet` sums their logs (NumPy's (sign, logabsdet), complex unit sign for complex input).

### F-071 A complex factor on a conjugated view was conjugated too: `A.conj() * 1j`
- **Status:** fixed. Views read conj(raw x factor); multiplying a conjugated view by c must
  store conj(c) in the factor. `A.conj() * 1j` gave conj(A * 1j) = -1j * conj(A), likewise
  `A.H * 1j`. Both `multiply_scalar(complex)` overrides fixed.

### F-072 Saving a window saved the whole matrix
- **Status:** fixed. `save(A[1:4, 1:4])` wrote A's full storage (the view record has no
  offsets); `load` returned a 3x3 view of the wrong elements. Windows are written out first.

### F-073 Python `matmul` converted structured operands to float64
- **Status:** fixed (dead code removed). The Python wrapper (used by `pc.matmul`,
  `matrix_power`, `lstsq`) turned symmetric/antisymmetric operands into dense float64
  (int32 symmetric @ x came back float64) and had float64-only diagonal/triangular
  conversions plus a NumPy/per-element generic fallback. The engine dispatches every
  structure; the wrapper now calls `a @ b` (array-likes are imported first, no fallback).

### F-074 `~C` of a causal matrix complemented only the stored triangle
- **Status:** fixed. `~` on a structured integer/bit matrix kept the structure (NumPy
  complements every element: the lower triangle and diagonal become True). Structured and
  viewed operands are written out before the bitwise kernel.

### F-075 Structured int16/int32 operands were multiplied as zeros
- **Status:** fixed (session 8). `TriangularMatrix(int32) @ DenseMatrix(int32)` (and
  symmetric/diagonal int16/int32 operands) took `cpu.matmul.mixed_int_fallback_i32`, chosen
  by dtype, which reads dense storage through `DenseMatrix` casts; a structured operand
  failed the cast and contributed zeros. The kernel now requires dense operands; others take
  the generic integer path (correct; slow, atlas ○).
- Root cause class (see the session 8 LOG): kernels selected by one property (dtype) that
  silently assume others (dense, plain). Planned cure: normalise at the boundary (PLAN).

### F-076 Save/load lost `has_diagonal`: a triangular matrix with a diagonal reloaded shifted
- **Status:** fixed (session 8, atlas rerun). Same class as F-064: the file metadata had no
  `has_diagonal`, and `_open_storage` built every typed triangle as strict, so the packed
  rows were read with the wrong offsets. Now saved in the metadata and passed to the load
  constructor (bit triangles are always strict).

### F-077 `UnitVector.conj()` / `.T` moved the 1 to index 0
- **Status:** fixed. Same class as F-064: the generic `VectorBase::clone` rebuilt through the
  factory, whose mapper constructor read the active index from the seed before the seed was
  set. `UnitVector` now has its own `clone()`.

### F-078 The diagonal of `A.T` for antisymmetric A was -0.0 (`2 / A.T` gave -inf)
- **Status:** fixed. `A.T` is stored as the factor -1 (A.T = -A), which negated the zero
  diagonal; NumPy gives +0.0 there. The antisymmetric accessors return +0.0 on the diagonal.

### F-079 `pinv` by the normal equations; `svd`/`svdvals` and complex SVD went through NumPy
- **Status:** fixed (session 8, atlas). `pinv` computed (AᴴA)⁻¹Aᴴ: the condition number
  squared, wrong for ill-conditioned input (atlas: bool windows, float32 antisymmetric), with
  a NumPy SVD fallback behind it. `svdvals` and `svd(full_matrices=True)` (NumPy's default)
  always ran NumPy; the native SVD was real-only.
- Fix: the native SVD takes any dtype/structure/view (normalised to a dense LAPACK dtype) and
  runs one templated `?gesdd` for float32/float64/complex64/complex128, reduced or full
  (NumPy shapes). `svd`, `svdvals` and `pinv` (V S⁺ Uᴴ with NumPy's cutoff) use it.

### F-080 Matmul: 25 dispatch branches and 9 per-element device fallbacks (Phase N.1)
- **Status:** fixed (session 8). Matmul was the clearest case of the Phase N root cause:
  `dispatch_matmul` chose among ~25 branches by `dynamic_cast` to one class pair at a time
  (float64 diagonal, float64 triangular, int32 triangular, int16/int32 mixes, bit x four
  dtypes, ...), and the device added a hand-written loop for each pair it had no kernel for
  (`float16_fallback`, `mixed_float_fallback_f32`, `cf16_fallback`, `mixed_int_fallback_i32`,
  `generic_fallback_{f32,int,f64}`, `tri_i32`). Every new dtype or structure needed a new
  branch; the loops read through the virtual accessors (atlas: 519 of 847 correct matmul cells
  generic). `diag_x_dense_f64` / `dense_x_diag_f64` indexed raw storage and ignored a
  transposed dense operand (unreachable only because the front never sent one). Four member
  `multiply` functions (dense, triangular, bit-dense, identity) were parallel entry points.
- Fix: kernels with declared contracts (`CpuSolver::matmul`): dense `T x T -> T` for every
  float, complex and integer T (complex now through `cgemm`/`zgemm`, it was a scalar triple
  loop); upper triangular `T x T -> T` for every real T (one template); bit-packed x dense
  float64/float32/int32/int16 (one template); bit x bit popcount. Anything else throws. One
  normaliser in `dispatch_matmul` resolves the dtype and applies five rules (identity,
  bit-packed, triangular, diagonal, dense); the dense rule converts each operand once to the
  kernel dtype (float16 computes in float32, complex float16 in complex64). Triangular and
  diagonal results now keep their structure for every dtype with a class (was float64/int32
  only). Net -930 lines.
- Atlas: matmul 837 of 847 correct cells fast (was 328), 10 generic (was 519), after the N.2
  typed converter (F-084) replaced the virtual-accessor operand conversions.
  An interim classifier rule that counted up to 4n² accessor calls as "normalisation" was
  reverted after the timing pass measured such a conversion (F-083).
- Semantics (documented in the code): structured rules skip structural zeros, so they differ
  from NumPy only where a skipped 0·inf or 0·nan would give nan. Integer matmul raises on
  overflow (F-055 policy) where NumPy wraps: unchanged, listed for the maintainer.
- Tests: `tests/engine/test_matmul_rules.py` (result structure per rule, overflow guards).

### F-081 Cached results went stale on mutation; trace/det answered from user flags
- **Status:** fixed (session 8, found by the timing pass). The Python properties layer cached
  `sum`, `trace`, `determinant`, `norm`, `rank`, eigenvalues/eigenvectors and the inverse on the
  object, propagated them through `*`, `+`, `-`, `.T`, `.conj()` without computing, and persisted
  them in save files (plus "big-blob" sibling files for inverses and eigenvectors). Invalidation
  hooked `.set()` only, so after `M[0, 0] = 100` `pc.sum(M)` and `pc.determinant(M)` returned
  the old values (66 instead of 156). The `trace()` / `determinant()` wrappers also answered
  from user-set flags (`is_zero` → det 0, `is_identity` → trace n, `diagonal_value` →
  det dv**n) without computing: properties changing results, against the approved rule.
  `m.invert()` on a file-backed float64 matrix was forced through NumPy (a stale comment
  claimed the native inverse was wrong there; the atlas file-storage cells show it is right),
  and any native inverse error fell back to NumPy silently.
- Fix: all derived-value caching removed (properties.py cached keys, propagation and the
  trace/determinant wrappers; `linalg_cache.py`, `big_blob_cache.py`; the `cached` metadata
  namespace; eigen cache reads/writes in ops.py; the norm/sum caches in `__init__`). Results
  are computed on every call. User properties remain as metadata (their removal is N.3).
  Old tests that asserted caching (including two named `..._prefers_properties_even_if_wrong`)
  deleted; docs (storage guide, container format, API contract, Adding Operations protocol)
  rewritten. Regression: `test_F081_*` (results follow `M[i,j] = v` and `.set`; flags never
  change trace/det/sum).

### F-082 `pc.symmetric` / `pc.antisymmetric` / `pc.diagonal` predate the structure classes
- **Status:** fixed (session 8, F-092/pack_as): `pc.symmetric` / `antisymmetric` / `diagonal` return the structure class in the input's dtype.
  `SymmetricMatrix`), fill floats with per-element Python loops, and their docstrings
  describe the pre-F-032 classes ("SymmetricMatrix is float64"). To be rebuilt on the
  structure classes with a native fill, or removed (the classes' constructors cover them).

### F-083 "fast" was a path label, not a speed; per-call overhead 30-50 µs
- **Status:** measured (session 8, timing pass `tests/atlas/timing.py`, `review/atlas/TIMING.md`).
  The atlas's `fast` only meant "no per-element virtual calls". Measured against NumPy on the
  same data: see TIMING.md for the per-operation medians. Causes found so far: (a) per-call
  overhead of the Python/binding layers, 30-50 µs per `+` or `@` vs NumPy's 0.3-0.6 µs; (b)
  operand conversion through the virtual accessor (~100 ns/element; float32 antisymmetric @ X
  at n = 384: 17.5 ms vs 0.28 ms); (c) `bool @ bool.T` took the per-element branch of the
  popcount kernel (104 ms vs 1.4 ms).
- Policy (ATLAS.md §5): an `ok` cell must reach ≥ 0.9× NumPy at the reference size, or carry a
  finding that explains why.

### F-084 View semantics defined per class, differently; conversions read per element (N.2)
- **Status:** fixed for conversions (session 8). Each class implemented a different subset of
  the view rules: `DenseMatrix::get` honours windows and transposition, `DenseMatrix<bool>::get`
  and `ComplexFloat16Matrix::get` ignore windows, symmetric/diagonal `get` ignore windows,
  factors and conjugation lived only in each class's virtual `element_as_*` (each written
  slightly differently; the antisymmetric +0.0 diagonal only there). Every conversion of a
  non-dense or viewed operand (`to_dense`, `cast_to`, scalar ops) therefore read through the
  virtual accessor (~100 ns per element).
- Fix: one definition of view semantics (`include/pycauset/math/ViewRead.hpp`:
  `conj?(raw · factor)`, integer factors wrap, real storage × real factor in real arithmetic,
  antisymmetric diagonal +0.0) and typed readers for every class (`src/math/ViewRead.cpp`,
  own translation unit: one instantiation per class × {int64, float64, complex128}).
  `run_generic` (behind `to_dense`, `cast_to`, `write_out`, scalar ops) uses them; half-
  precision targets go through float64/complex128 and round once. The virtual reader remains
  only for windows of structured classes and lazy closures.
- Found on the way, by the atlas: a factor stored as (-1, -0) (A.T of an antisymmetric A)
  times real storage must be real arithmetic (0.0 × -1 = -0.0); a complex product gives +0.0
  and `2 / A.T` flipped -inf to +inf. Now part of the written definition.
- Atlas: total generic 8,598 → 4,986 (6,478 after the classifier fix below); solve 242 → 6, svdvals 247 → 6, scalar ops ~550 → 6,
  matmul 290 → 10. Operations with private element readers (norm, element-wise + − * /,
  det/slogdet, matvec/vecmat, sum, export) are unchanged: N.1b.
- Atlas harness fix on the way: the access/kernel window included exporting the result to
  NumPy, so an op returning a scaled view was charged the export's per-element reads (a
  float64 matmul with a scaled result counted 256 accesses). The window now covers the op and
  the evaluation of lazy closures (`_debug_is_closure`); export is the `export` op's cost.

- Atlas classifier fix (same session): the `generic` threshold was a fixed 64 accessor calls,
  so per-element paths on 16-element vectors (32 calls) were classified `fast`; the timing
  pass exposed it (a complex float16 vector add at 1M elements took seconds, single-threaded
  through the virtual accessor). The threshold is now N (one call per element of a row):
  generic 4,986 → 6,478, the difference being vector per-element paths.

### F-085 `norm` read every element through the virtual accessor, for every class and dtype
- **Status:** fixed (session 8, N.1b first reduction). `frobenius_norm` and `l2_norm` had no
  typed path at all (plain float64 dense included) and the vector norm parallelised over rows
  (one row: single-threaded).
- Fix: one implementation for matrices and vectors (the 1 x n bridge), built on the view rule:
  the norm is |factor| x the norm of the raw values (transposition and conjugation do not
  change it), except integer storage with an integer factor (NumPy wraps each element first).
  One `visit_matrix` dispatch, typed reads, deterministic block sums parallel for any shape;
  plain float32/float64 storage uses BLAS dot per fixed block (NumPy's `sqrt(dot(x, x))`).
- Atlas: norm 791 of 802 correct cells fast (was 0 typed); the 11 left are lazy closures.


### F-086 Element-wise ops conjugated before scaling: `m.conj() * 2j + 0` was wrong
- **Status:** fixed (session 8, found while moving the element-wise ops onto the shared
  reader). A conj view with a complex factor stores factor -2j and the conjugation flag; its
  value is conj(raw · (-2j)). `StridedReader` (element-wise `+ − * /`, integer matmul through
  BLAS) computed conj(raw) · (-2j): `m.conj() * 2j + 0` gave -4-2j where NumPy gives 4+2j.
  Export, matmul, `sum` and scalar ops were right: each had its own copy of the view rule,
  and this one differed. The atlas missed it because its views tested conjugation and a
  complex factor separately.
- Fix: the rule lives once in `include/pycauset/math/ViewValue.hpp` (`view_value`), used by
  the converter and by `StridedReader`. The atlas has a combined view `conj_cscale`
  (`m.conj() * 2j`) for every operation, so this combination class is now enumerated.
- Follow-up in the same session: the new `conj_cscale` view found the same wrong order in a
  fourth copy, `DenseMatrix::add_scalar` (`m.conj() * 2j + 3`, `3 + v`, `3 - v`: 6 atlas
  cells). Instead of fixing that copy, the route to it is gone: scalar `+`/`-` go through
  `run_exact` (the shared typed reader) like every other scalar op, half-precision results
  compute in float64/complex128 and round once, and every per-class `add_scalar` (10
  classes, 24 functions) and both `__iadd__` bindings (`+=` now means `x = x + y`, one path)
  were deleted.


### F-087 Five hand-kept tables decided which (structure, dtype) pairs exist
- **Status:** fixed (session 8, N.5.1). `ObjectFactory::create_matrix`, `clone_matrix` (which
  also dropped `has_diagonal`), `visit_matrix`, `open_storage` (load) and the result-structure
  resolver's `can_make` each listed the pairs by hand (~150 switch cases); the gaps the
  maintainer called "a big hole" (no float16/float32/complex diagonal or identity, no complex
  triangular or symmetric) lived there.
- Fix: one catalogue in `DTypeDispatch.hpp` (`offered<S, T>`, `ClassOf<S, T>`, builders
  `make_matrix` / `open_matrix` / `adopt_matrix` with `MatrixOptions`); everything consults it.
  ObjectFactory 420 → 157 lines. New pairs: diagonal and identity in float16, float32,
  complex64/128; triangular, symmetric, antisymmetric in complex64/128; new structures
  `HERMITIAN` and `SKEW_HERMITIAN` (`HermitianMatrix`, `SkewHermitianMatrix`, complex dtypes;
  maintainer: a complex symmetric matrix is not Hermitian, both are supported). Errors say why
  a pair does not exist. Protocol: `documentation/project/protocols/Adding Types.md`.
- The new pairs exposed existing bugs, fixed at the root (atlas 45 ✗ → 0):
  - `multiply_scalar` of Triangular, Diagonal, Identity built new objects without the
    conjugation flag (`A.conj() * 0.5`): one `MatrixBase::scaled_clone` replaces the copies;
  - the accessors of Diagonal (no complex accessor), Triangular (ignored conjugation) and
    Identity (ignored integer wrapping) were three more copies of the view rule: all use
    `view_value` now;
  - `A.H` set the conjugation flag from the original matrix, discarding the transpose's own
    (wrong for Hermitian A, where A.T = conj(A));
  - identity shortcuts in matvec, vecmat, identity @ identity, identity @ X and the
    determinant used the factor without the conjugation flag: `view_value(1, s, conj)`;
  - complex division used `std::complex` division, which differs from NumPy for a signed-zero
    denominator (`x / (-0+0j)`): NumPy's algorithm, once, in `scalar::true_divide`.
- Atlas 77,372 cells (was 64,395), 0 ✗; ok cells 27,436 → 33,034.
- Tests: `tests/engine/test_catalogue.py` (every pair constructs or raises with a reason, saves
  and loads as itself; Hermitian/skew-Hermitian rules and views).
- N.5.5 (same session): structured complex_float16 through an interleaved `complex_half`
  element type (two float16, 4 bytes; `core/Float16.hpp`); the catalogue maps the dtype to it
  for every structured class (dense keeps its split planes). Atlas 0 ✗, ok 33,034 → 35,282.
- Noted for a later fix: `float16_t(double)` rounds twice (double → float → half); NumPy
  rounds float64 → float16 once, so rare ties differ.

### F-088 Bit triangle with a diagonal; UnitVector in every dtype; native inverse
- **Status:** fixed (session 8, N.5.6, N.5.7, N.3 inv).
- N.5.6: `TriangularMatrix(n, dtype="bool", has_diagonal=True)` (packed rows of n - i bits,
  e.g. the reflexive closure C + I). Every function of the bit class is written against
  `first_col(i)` / `row_bits(i)`; the strict-only kernels (path-count matmul, the C ± Cᵀ
  closure, bit matvec, compute_k, transitive reduction) decline a diagonal in their contract
  and the normaliser routes it to the general path; popcount `sum` handles both layouts. The
  generic `MatrixBase::clone` now passes `has_diagonal` (the F-064 class: a conj view of the
  new type read with the strict layout). Deleted as dead: the bit class's `bitwise_not`,
  `elementwise_multiply`, `inverse`, and `UnitVector::add`.
- N.5.7: `UnitVector(n, k, dtype=...)` for every dtype; the active value is
  `view_value(1, s, conj)` in the dtype; the 1 x n bridge builds the row in the dtype.
- inverse (N.3): one entry `pycauset::inverse` = solve(A, I) (NumPy's algorithm) in the LAPACK
  dtype, with structure rules (identity O(1), diagonal O(n), strict triangle singular, upper
  triangle stays triangular). Replaced: per-class `inverse()` methods (dense float32/float64
  only; the triangular one called every triangle singular, also invertible ones with a
  diagonal; the bit-dense one was declared and never defined) and the silent
  `np.linalg.inv` fallback in `ops.invert`. Atlas: inv 0 NumPy cells (was all non-float).
- Build-procedure trap found on the way: editing a source while its compile runs leaves an
  object newer than the source but with the old code (make keeps it); noted in CLAUDE.md.
- Atlas 77,372 cells, 0 ✗, ok 37,806 (35,282 before N.5.6/7); NumPy round trips 4,906 → 4,209.

### F-089 Bitwise & | ^ existed for dense bool matrices only
- **Status:** fixed (session 8; first operation family built with the Adding Operations
  protocol from scratch). `&`, `|`, `^` were bound on the DenseMatrix class only and accepted
  only DenseMatrix<bool>: every integer dtype and every structured matrix raised (~1,300 of
  the atlas's 1,420 unsupported cells). `pc.bitwise_and/or/xor` swallowed that error, fell
  back to NumPy and cast to bool ("always returns a bit structure", contradicting NumPy on
  integers). `~` dispatched to per-class `bitwise_not` methods.
- Fix: `math/Bitwise.cpp` (own translation unit): `bitwise(a, b, op)` and `bitwise_not(a)`.
  Result dtype: NumPy's (bool op bool is bool; integers promote; signed with uint64 and
  float/complex operands raise TypeError, as NumPy). Normaliser: plain packed bits for bool
  results (word-level kernel, 64 elements per operation), the shared typed `to_dense` for
  integer results; one flat loop per integer type. Bound on MatrixBase and VectorBase (1 x n
  bridge); the Python wrappers are thin; nand/nor/xnor are ~(a op b). Deleted: the dense-only
  `bit_binary`, `DenseMatrix<T>::bitwise_not`, `TriangularMatrix<T>::bitwise_not`, the NumPy
  fallbacks.
- Atlas: unsupported 1,420 → 103; the 103 are exactly the two recorded decisions (integer
  matmul overflow raises, F-055: 79; signed ⊕ uint64 raises, F-035b: 24). ok cells 39,123.
- Also: the hand-maintained support matrix (`support_matrix.py`, its checker and test) and the
  three probes the atlas superseded are deleted (PLAN C.4).

### F-090 Linear algebra fell back to NumPy for most dtypes; three wrong shortcuts
- **Status:** fixed (session 8, PLAN N.3). eig/eigvals worked natively for float64 dense only
  (everything else: `np.linalg` behind the call); eigh/eigvalsh always ran in NumPy ("native
  crashes", 2026-08-24, no longer true); cholesky and qr: float32/float64 dense, else NumPy
  (qr's 'complete'/'r'/'raw' modes always NumPy); lu: float32/float64 only (908 atlas cells
  raised); pinv was assembled in Python; outer, cross, vecdot, norm(ord), matrix_rank and
  cond were NumPy outright. Single-precision input was computed in double and narrowed.
- Fix: `compute/cpu/CpuLinalg.cpp` holds one LAPACK kernel template per family for float32,
  float64, complex64, complex128 (?syevd/?heevd, ?geev, ?potrf, ?geqrf+?orgqr/?ungqr,
  ?getrf); contract: plain dense in the LAPACK dtype. The entries normalise with `to_dense`
  to NumPy's LAPACK dtype (`solve_dtype`) and compute single precision natively. New engine
  entries: `pinv` (SVD + matmul, NumPy's cutoff), `qr(a, complete)`, `matrix_norm`,
  `vector_norm`, `matrix_rank`, typed `outer` (any lengths, NumPy's multiply dtype, packed
  bits for bool) and `cross` (NumPy's dtype; the old engine `cross_product` always returned
  float64 and was never bound). Deleted: the old per-dtype kernels (~700 lines in
  CpuSolver.cpp), `as_double_precision`/`narrow_*`, the `outer_product`/`cross_product`
  device chain (interface, CPU, AutoSolver, CUDA stub), `BinaryOp::OuterProduct`, every NumPy
  call in `_internal/ops.py` (eig, eigh, eigvalsh incl. a per-element streaming path,
  eigvals, eig_skew, eigvals_skew, cholesky, qr, outer, cross, vecdot, norm, matrix_rank,
  cond, trace/det on array-likes).
- Wrong results found on the way:
  - `matrix_rank` of a triangular matrix counted its non-zero diagonal (a strictly
    triangular matrix of ones, rank n - 1, gave 0; every causal matrix gave 0).
  - `eigvalsh` raised when the `is_hermitian` property was False, `solve` raised when
    `is_zero` was set, `norm` returned 0 / sqrt(n) from the zero / identity properties:
    properties changed results (forbidden, 4.3).
- Deliberate differences from NumPy: eig/eigvals are always complex (NumPy returns a real
  array when every eigenvalue happens to be real: a value-dependent dtype); `qr(mode='raw')`
  is not offered; `cholesky` of a non-positive-definite matrix raises ValueError (NumPy's
  LinAlgError is one).
- Atlas: 79,781 cells (new ops eig, eigh), 0 ✗; NumPy round trips 4,209 → 0; ok 39,123 →
  41,570; unsupported 103 (the two recorded decisions).

### F-091 File-backed operands made matmul and invert run in Python through NumPy
- **Status:** fixed (session 8). The IO observer routes any file-backed operand (or one
  above the streaming threshold) to "streaming"; `ops.matmul` and `ops.invert` then took a
  Python path that read every element with `get(i, j)` into NumPy tiles (matmul: a float
  result for every dtype, so a saved int matrix squared came back float; invert:
  `np.linalg.inv`). Both paths are deleted; the route is still recorded and the trace says
  `impl = native`.

### F-092 Property flags duplicated the structured classes; F-082 helpers fixed
- **Status:** fixed (session 8; maintainer decision: "the old and outdated categories can
  go"). `obj.properties` held 17 unchecked boolean claims (`is_upper_triangular`,
  `is_hermitian`, `is_zero`, ...) with consistency rules, propagation through `.T`/`.conj()`/
  `.H` and invalidation on `set`/`fill` (Python wrappers installed on every class at import:
  `.T` cost ~10 µs, `set` ~2.8 µs, every wrapper swallowed its own errors), a C++ bitmask copy
  on every object read only by the dormant GPU dispatcher, matmul tagging of results, and a
  `solve_triangular` that accepted any matrix flagged triangular but not a TriangularMatrix.
  Since N.5 every structure is a class that enforces it, so the flags could only disagree
  with it.
- Fix (maintainer: "obj.properties can go ... plug out the old system completely"):
  `obj.properties` and `_internal/properties.py` (938 lines) deleted, with the `properties`
  metadata namespace in saved files (not written, not read). Deleted with it: flag rules, the three wrapper
  installers, `PropertyFlags.hpp`, `MatrixPropertyTraits.hpp`, the PersistentObject bitmask and
  its bindings, `prefers_cpu_for_properties` (10 call sites), matmul result tagging,
  `_effective_structure_for`. `solve_triangular` takes the class (TriangularMatrix and its
  views, DiagonalMatrix, IdentityMatrix).
- F-082 (`pc.symmetric` / `pc.antisymmetric` / `pc.diagonal` returned a dense matrix plus a
  flag for integer input, rejected complex input, and filled float64 classes element by
  element from Python): they return the structured class in the input's exact dtype through a
  new engine helper `pack_as(a, structure)` (the stored region copied with typed reads and
  writes). New `pc.hermitian`. Unsigned/bool antisymmetric raises (no negation).

### F-093 Writing to a loaded matrix overwrote the saved file
- **Status:** fixed (session 8). The container contract (R1_STORAGE_PLAN, Storage Semantics):
  "`.pycauset` files are immutable snapshots ... mutations use copy-on-write working copies".
  Views already are copy-on-write (every typed `set`/`fill` calls `ensure_unique()`, which
  copies storage shared with another object), but a loaded object is the only owner of its
  mapping, so the copy never happened: `w = pc.load(p); w[0, 0] = 99` changed `p` on disk
  (checked from a second process).
- Fix: storage opened from an existing file is marked a snapshot; `ensure_unique()` copies a
  snapshot on the first write (to RAM or a temp file, as for shared storage). Reads stay
  memory-mapped (zero copy). `pc.save(w, p)` writes the changes.

### F-094 Typed readers for every class (N.7, part 1): det, sum, trace, bit write-out, export, element-wise
- **Status:** fixed (session 8). The atlas's 10,152 generic cells came from per-element
  virtual reads (`get_element_as_double/complex` in a loop) in: det/slogdet (every input
  copied into a float64/complex128 buffer that way, so float32 was also computed in double),
  `write_out` of bool matrices (every bool op that needs packed bits), sum/trace for float16,
  complex and complex-factor views, NumPy export of every non-dense class (three exporters:
  a dense-only typed one, a per-element generic one, and `__array__`, which exported any
  class it did not list as float64), and element-wise ops with structured or mixed operands.
- Fix: one typed row reader, `read_rows(a, i0, i1, out)` / `read_diagonal(a, out)`
  (ViewRead.hpp; int64 / double / complex128 buffers, O(rows) memory; `read_wide` is now the
  full-range case). det/slogdet: structure rules (identity s^n, diagonal/triangular from the
  typed diagonal) then one `?getrf` template in the LAPACK dtype (CpuLinalg.cpp); the old
  `lu_pivots` and its virtual buffer readers deleted. sum/trace: the readers. `write_out`
  (bool): packed bits from the reader. Export: one `export_numpy` (to_dense / write_out, then
  one copy) for `_to_numpy_fast` and `__array__`. Element-wise: `rows_binary` reads operands a
  block of rows at a time in the result type (int64 is lossless for every integer type) for
  dense and structured results; `exact_int_reader` deleted. The virtual accessor remains
  only for what the reader cannot read (lazy closures, windows of structured classes).

### F-095 matvec / vecmat were ~900 lines of their own kernels beside matmul
- **Status:** fixed (session 8, N.7). `M @ v` and `v @ M` had hand-written per-dtype kernels
  (BLAS gemv for real dense, bit x int32/int16/float64/bit popcount kernels, triangular-bit
  kernels, an exact-integer path, identity shortcuts, and complex and structured paths that
  read every element through the virtual accessor: the atlas's 1,743 generic matvec/vecmat
  cells), a hand-written result-dtype switch, and a device interface entry each.
- Fix: one path with matmul. The vector is an n x 1 column (M @ v) or a 1 x n row (v @ M)
  over its own storage (`as_row_matrix`, view kept), and `dispatch_matmul` applies every
  structure rule and kernel (identity, bit-packed, triangular, diagonal, dense; integer
  overflow raises as for matmul, F-055). Structure rule kept: a lazy closure C +- C^T over
  causal bits keeps its two-pass bit kernel (no materialisation) for float64 results. The
  Arnoldi operator (eigvals_arnoldi) calls the entry. Deleted: `CpuSolver::
  vector_matrix_multiply`, everything but the closure kernel in `CpuSolver::
  matrix_vector_multiply`, `vector_matrix_multiply` in the device interface (CPU, AutoSolver,
  CUDA stub).

### F-096 Per-call overhead (N.6, first pass): debug strings, trace deep-copies, pool wake-ups
- **Status:** partly fixed (session 8). Measured on 4 x 4 operands: `a + b` 29 µs, `a @ b`
  49 µs, `pc.matmul` 136 µs, `pc.sum` 51 µs (NumPy `a + b`: 0.27 µs). Causes found:
  - every result allocation formatted a debug line (`_matrix_desc`, ~28 µs) whether or not
    `debug_mode` was on; `_debug_time` built a class per call; the `@` debug wrapper always
    ran its formatting. Now built only when `debug_mode` is on.
  - the IO observer recorded every `pc.*` call with `dataclasses.asdict` (a recursive deep
    copy, ~40 µs) and a `Path`/`stat` per anonymous-RAM operand. Now a shallow dict and no
    path work for RAM operands.
  - `ParallelFor` handed any loop of at least `num_threads` items to the pool (a future and a
    mutex per worker, ~10-20 µs): a 4-row matrix ran its 4 rows on 4 threads. Now loops below
    32 items run inline; the typed readers block rows coarser (2^18 elements per block) so
    large matrices still run in parallel.
  - the MemoryGovernor re-read `/proc/meminfo` (an ifstream parse) on every allocation and
    every kernel's direct-path check, several times per operation (found by sampling stacks
    with gdb): now at most every 20 ms.
  - every RAM object was an anonymous mmap; objects up to 256 KiB now come from the heap.
  - anonymous storage of 2 MB and more was marked `MADV_HUGEPAGE`; with the common kernel
    setting `defrag = madvise` that means synchronous compaction on fault and khugepaged
    collapsing the region later: a freshly imported 1024 x 1024 float64 matrix read 50x
    slower for its first several calls (norm 32 ms, then 3 ms, then 0.6 ms), which is what
    the timing pass measured for most O(n^2) cells. The hint is gone.
    (Session 10, PLAN 6.6: an A/B with PyCauset imported first did not reproduce this, and the
    same norm figure is the NumPy-first spinning case below, so the two were likely confounded.
    The hint is back for RAM objects of 32 MiB and more, which are fresh mappings: 2x faster
    import and element-wise results at 2048^2; smaller reused blocks stay without it.)
  - with NumPy imported before PyCauset, NumPy's OpenBLAS (a second OpenBLAS in the process)
    keeps spinning after each call and PyCauset's BLAS work beside it ran up to 50x slower
    (norm 1024^2: 32 ms vs 0.7 ms). The thread-timeout PyCauset sets comes too late for an
    already loaded NumPy; PyCauset now warns in that case, the docs say so, and the atlas,
    timing harness and test conftest import pycauset first. A build against NumPy's own
    OpenBLAS (one pool in the process) is the full fix: PLAN 6.x.
  - the timing harness took the best of 3 runs; on a shared machine sub-millisecond
    operations swung by 100x between passes. It now samples each side until 0.05 s and
    alternates NumPy and PyCauset rounds. Its operand cache was unbounded (14 GB, OOM-killed
    the pass) and is now a 6-entry LRU.
  - RAM storage is now the C heap (calloc), reused after a free instead of a fresh mapping
    page-faulting on every result; fully written dense results (`UninitializedStorage` scope)
    skip zeroing; complex products use NumPy's formula instead of `std::complex`'s
    `__muldc3` call per element.
- Result, 1024 x 1024 float64 (pycauset imported first): `m + m` 3.0x NumPy, `m * m` 2.9x,
  `m / m` 2.2x, `m + 1.0` 1.8x, complex `c * c` 0.88x (was 0.11-0.81x).
- Result (4 x 4 operands): `a + b` 29 -> 1.9 µs, `a @ b` 49 -> 2.8 µs, `pc.matmul` 136 ->
  18.6 µs, `pc.sum` 51 -> 0.7 µs, `a @ v` 5.1 µs.
- Remaining: `pc.matmul`'s Python layer (BlockMatrix import, IO trace: PLAN 4.7), the
  operator wrappers in `patching.py` and the WeakSet tracking of every result.

### F-097 Views of non-square or windowed matrices: wrong values (atlas blind spot)
- **Status:** fixed (session 8; found while moving matvec onto matmul, `I @ v` gave
  `[1, 0, 0]`). Per-class hand-built view copies:
  - `DenseMatrix<T>::multiply_scalar` passed the transposed (logical) shape as the storage
    shape: `(B.T * 2)` was wrong for every non-square B, and an n x 1 column came back 1 x n.
  - `DenseMatrix<T>::transpose` swapped the window offsets: `A[1:4, 2:6].T` read the wrong
    elements.
  - `DenseMatrix<bool>`, `TriangularMatrix<T>`, `TriangularMatrix<bool>` and
    `ComplexFloat16Matrix` rebuilt transpose / scale copies from the full storage (windows
    dropped); `IdentityMatrix::transpose` allocated new storage and dropped the conjugation
    flag; `ComplexFloat16Matrix::multiply_scalar` copied the whole payload for an O(1) view.
- Fix: two shared O(1) views, `MatrixBase::scaled_clone(f)` and `transposed_clone()` (a clone
  keeps the whole view state: window, offsets, flags, factor, temporary flag); every class's
  `transpose` / `multiply_scalar` is one line over them.
- Why the atlas missed it: every operand was square and no view combined a window with a
  transposition. New atlas views `rect_T` (a rectangular window, transposed) and
  `rect_T_scaled` (then scaled); regression `test_F097_*`.

### F-098 Export fell back silently to a Python per-element loop; last generic paths typed
- **Status:** fixed (session 8). `export_to_numpy` wrapped the native exporter in
  `try/except: pass`, then read element by element in Python (every vector took this path:
  vectors had no native exporter call). Now one native call for matrices and vectors
  (`_to_numpy_fast`), no fallback; `dtype` converts afterwards.
- Typed as well: `dot` (BLAS / popcount for plain operands, the row reader otherwise), the
  matmul diagonal rule (now every dtype, complex included; integer products exact and range
  checked), the inverse's diagonal and triangular rules (`read_diagonal`, `pack_as`), complex32
  element-wise ops. Atlas: generic 1,556 -> 239 (the remainder: lazy closures and windows of
  structured classes, read virtually by design, and integer matmul_power rules).

### F-099 Structured element-wise ops ran at 0.06–0.14× NumPy
- **Status:** partly fixed (session 9). `sym ± sym`, `diag ± diag` and the products of two
  plain operands of the same structured class went through the per-element row reader
  (8–10 ms at n = 1024 against NumPy's 1 ms).
- Fix: a structure rule in `binary_op_impl` (`cpu.elementwise.packed`). When both operands and
  the result belong to the same plain structured class with the same packed size, it runs one
  flat loop over the packed storage. Measured at n = 1024: sym+sym 1.5× NumPy, diag+diag 21×.
- **Fixed (session 9):** `resolve_result_structure` returns `{structure, has_diagonal}` and
  `ObjectFactory::create_matrix` takes `MatrixOptions`. Upper (+ - *) upper keeps the class
  with the right diagonal; upper ± diagonal is upper with a diagonal (new rule). tri+tri at
  n = 1024: 0.53 ms vs NumPy 0.83 ms (was 8.1 ms). Tests `test_F099_*`; class page table.
- Also seen: `add` has a hand-written identity + identity branch for float64 and int32 only
  (a per-dtype copy, forbidden by the protocol §5); to go in the same cleanup.

- **Session 9, later:** transposed diagonal / symmetric operands use the packed kernel; the
  Hermitian family keeps its class (H ± H, H * H, S ± S); A.T op B.T computes contiguously and
  returns a transposed result; scalar ops on symmetric inputs run over the packed storage;
  char-type aliasing fixed in the element-wise and bitwise kernels (ParallelForRange). Left:
  bool structured operands into int32 results (mixed element types), complex32 everywhere.
### F-100 The IO trace reports a Python guess, not what the engine did
- **Status:** fixed (session 9, PLAN 4.7). The trace now holds operand facts and the engine's
  kernel log (`streamed` = a `streaming.*` kernel ran); kernel logs nest. Deleted:
  `streaming_manager.py`, the planner in `io_observability.py`, `set/get_io_streaming_threshold`
  and four tests that pinned the guess. One of them,
  `test_outofcore_elementwise.py`, claimed to "force the tiled route" with the threshold and
  never streamed at all; `tests/engine/test_streaming.py` tests the real path.
- Follow-ups: `CpuDevice` repeats one streaming check five times and estimates every dtype
  at 8 bytes per element (with `CpuDevice` cleanup, 4.2); block matrices keep their own
  prefetch/discard copies (block-matrix review).
- `pc.last_io_trace()` comes from `_internal/streaming_manager.py` + `io_observability.py`
  (~620 lines). They plan a "route" (direct / streaming), tile shape and queue depth in Python
  from operand sizes and `set_io_streaming_threshold`. The engine never reads that plan:
  whether an op runs out of core is decided in C++ (`CpuDevice` → `StreamingManager.cpp`, from
  the MemoryGovernor). `set_io_streaming_threshold` therefore changes only what the trace
  *says*. A trace that reads `route=streaming` for an op that ran in RAM (or the reverse) is a
  wrong answer about the program itself.
- The two layers are also where most silent `except Exception: pass` sites in `ops.py` live
  (10 of them guard trace bookkeeping).
- Fix: one StreamingManager (C++). The engine records what it did (kernel label, already in
  `debug_trace`; tiled or not, tile size) and the Python trace reports that plus factual operand
  snapshots (shape, dtype, storage). Delete the Python planner, its descriptors, and
  `set/get_io_streaming_threshold` (it controls nothing), with their docs and tests.

### F-101 Silent-exception sweep (Python, first pass): one wrong dtype, two fallback ladders
- **Status:** fixed (session 9, PLAN 4.8). Broad silent handlers in the package: ~70 -> ~20
  (the rest are exit-time cleanup and DLL discovery, best-effort by design).
- Found by removing them:
  - `matrix_power(a, 0)` returned a float64 identity for every dtype (the dtype-aware
    constructor's error was swallowed, then a NumPy `eye` built it). Now `a`'s dtype, as NumPy;
    `test_F101_*`.
  - Block-matrix leaves: matmul tried the engine, then `a @ b` on any error, then the engine
    again; element-wise ops tried private `_elementwise_*` bindings (a second entry point for
    `+ - * /`, against F-086) and swallowed failures. Now chosen by operand type.
  - `__setitem__` tried the element setter and retried the native `__setitem__` on any error
    (hid real errors, double work). Now chosen by key: non-negative integers -> setter.
  - Loading a saved transposed / conjugated matrix ignored a failing `set_transposed` /
    `set_conjugated` (a wrong view, silently). Now raises.
  - The Python export guard repeated the native guard for native objects (plus dead code after
    a raise); it now runs only for objects without a native exporter.
  - `normalize_dtype`: 9 `try/except: pass` around `np.dtype` comparisons -> one name table.
- Shared `_safe_rows_cols` (copied in four modules) -> `coercion.safe_rows_cols`.
- (session 9, F-099 follow-up) identity (+ - *) identity is one rule for every dtype (was
  float64/int32 copies that ignored conjugation); the private `_elementwise_*` bindings (a
  second entry point for `+ - * /`) are gone. Seen on the way: an integer scalar times an
  identity writes out a dense matrix instead of a scaled view (open, with the scalar-op rules).

### F-102 matrix (+ - * /) PyCauset vector raises; NumPy broadcasts
- **Status:** fixed (session 9): `matrix_arith` takes a vector as its 1 x n row
  (`as_row_matrix`); tests in `tests/engine/test_interop.py`. Found while retiring old tests. `m + np.arange(n)` broadcasts
  like NumPy (the 1-D array is imported as a 1 x n row), but `m + pc.vector(...)` raises
  `TypeError`: the matrix binding has no overload for a VectorBase operand. NumPy treats a
  1-D operand as a row and broadcasts it. Fix: the element-wise entry takes a vector as its
  1 x n row matrix (`as_row_matrix`, the same bridge matmul uses), then the existing
  broadcast rules apply.

### F-103 Python integers default to int32; NumPy (and PyCauset's own NumPy import) use int64
- **Status:** decided (maintainer, session 9): keep int32 as a deliberate under-promotion
  default (option c), documented in DType System §3.2 and the matrix/vector pages; typed
  input keeps its dtype; automatic narrowing belongs to value bounds (F1), not to the
  constructor. Pinned by `test_F103_*`. `pc.vector([1, 2])`, `pc.matrix([[1, 2]])`,
  `dtype=int` and `dtype="int"` give int32; `np.array([1, 2])` is int64, and so is
  `pc.matrix(np.array([[1, 2]]))`: the same data gives two dtypes depending on whether it went
  through NumPy first. The rule is not documented (DType System, matrix/vector pages).
- Options: (a) int64, as NumPy (one rule, NumPy is the oracle); (b) keep int32 as a deliberate
  under-promotion default, document it, and apply it to NumPy int64 input too (no: that
  silently narrows user data); (c) keep int32 for Python literals only and document the split.
  Tech-lead recommendation: (a).

### F-104 Indexing and reflected matmul gaps against NumPy
- **Status:** fixed (session 9). Cause of `m[...]`: the subscript parser expanded an Ellipsis
  into `py::slice()`, which in pybind11 is a null handle, not `slice(None)`, so every `...`
  branch raised. Lists and NumPy integer scalars are now indices; `__rmatmul__` takes NumPy
  operands (a 1-D left operand gives a 1-D result). While there: the five matmul bindings
  (`@` x3, `.matmul`, `_native.matmul`) are one helper, and the undocumented `.multiply`
  alias (a second entry point for `@`) is gone.
  - `m[...]` raises TypeError (NumPy: the whole array).
  - `m[[0, 2], :]` (a Python list as an index) raises; `m[np.array([0, 2]), cols]` works.
  - `ndarray @ m` raises TypeError: `__array_ufunc__ = None` makes NumPy defer, but there is
    no `__rmatmul__`.

### F-105 MinkowskiDiamond(d > 2) is not Minkowski space, silently
- **Status:** fixed (session 9). One native implementation for every d: uniform rejection
  sampling of the diamond |x| < min(t, 1 - t) in (t, x) coordinates, causality by the
  Minkowski interval, exact volume. The Python class only describes it. Tests check the
  causal matrix against an independent NumPy statement of the interval for d = 2..5 and the
  Myrheim-Meyer estimate (within 0.25 of d = 2, 3, 4 at n = 2000). For d > 2 both implementations (Python
  `spacetime.MinkowskiDiamond` and native `causet/Spacetime.hpp`) sample the cube [0,1]^d
  and order points coordinate-wise (a random d-dimensional order), documented in the
  docstring as a placeholder ("tracked under R2_MINK"). Causality in (d-1)+1 Minkowski space
  is not coordinate-wise for d > 2, so anything computed on such a sprinkling (Myrheim-Meyer
  dimension, interval abundances, fields) describes a different causal set, with no warning.
  The two implementations agree (`tests/physics/test_minkowski_paths_agree.py`).
- Options: raise NotImplementedError for d > 2 until the true sampler exists; or warn on
  construction; or implement the sampler (uniform in the interval I+(p) ∩ I-(q): rejection
  sampling from the bounding box, causality by the Minkowski interval).

### F-106 OpRegistry: a capability table nothing read, with false entries
- **Status:** fixed (session 9, by removal). `OpRegistry` / `OpContract` registered flags per
  op (`supports_streaming`, `supports_block_matrix`, `requires_square`) at static init. No
  engine code read them (only their own tests and one doc section), and several were false:
  "inverse: block-recursive, streams" (that path was dead and is deleted), "cholesky: tiled".
  A declarative store beside the code drifts from it (the same failure as the old property
  flags, F-092). Removed with its binding, gtest, three Python test files and the doc section;
  also the never-collected script `tests/python/phase3_4_verification.py`.

### F-107 Causal-set validation passed intransitive orders (uint8 path counts wrapped)
- **Status:** fixed (session 9). `validate_causal_matrix` checked transitivity with a NumPy
  `uint8` product: 256 two-step paths wrapped to 0, so an order missing `0 < 257` with 256
  paths between them validated (the same wrap as F-053). Now the engine's exact product
  (bit matrices multiply in int32). `test_F107_*`.

### F-108 Row-major LAPACKE calls cost half of solve / invert / det / eigh
- **Status:** fixed (session 9). Two causes, both fixed; the numbers are in BENCHMARKS.md
  (solve / invert / det 1.6-1.8x NumPy, cholesky 2.4x, svd / pinv 1.2-1.3x, eigh / qr / eig
  at parity; lstsq 0.65x remains, it goes through pinv).
  1. LAPACK is called column-major on the row-major buffers (the transpose A^T): getrf for
     det / slogdet; getrf + two right-sided trsm + reversed row interchanges for solve and
     invert; potrf('U') for cholesky (L lands in place); syevd / heevd 'U' for eigh (one
     transpose-conjugate of V); gesdd with U / Vh swapped for svd, plus job 'N' when only
     the values are wanted (svdvals, rank, cond, norm 2 / nuc computed U and V before);
     gelqf + orglq for qr (identical to NumPy's geqrf + orgqr, signs included). lu and geev
     stay row-major (lu must factor A itself; geev's transposes are small next to it, and
     factoring A^T would change the eigenvalue order).
  2. `import pycauset` set OPENBLAS_THREAD_TIMEOUT=4 (F-096): threads slept after every BLAS
     call, and a factorization is many small calls, so qr / eigh / svd / eig ran 2x slower.
     Measured 4..28: 16-22 keep factorizations at full speed with no cost when NumPy and
     PyCauset calls alternate; 28 (OpenBLAS's default) brings the cross-pool starvation
     back (matmul after a NumPy call 8 -> 28 ms). Default now 18 (~0.1 ms). Found in the docs pass: `benchmarks/r2_parity.py`
  (N = 1024 float64, 4 vCPU) gives solve 0.50-0.56x NumPy, invert 0.61-0.66x, determinant
  0.65-0.69x, eigh 0.52-0.63x, while the Performance Guide said "at parity" (measured when
  solve and eigh still ran NumPy, before N.3).
- **Cause:** every LAPACK call is `LAPACKE_?xxx(LAPACK_ROW_MAJOR, ...)`. Reference LAPACKE
  then transposes every input into a column-major copy and every output back, with naive
  single-threaded loops. Measured with the same system OpenBLAS: `dgesv` 1024x1024 with 1024
  right-hand sides takes 0.024 s column-major and 0.058 s row-major; NumPy takes 0.052 s.
- **Fix (no copies where the algebra allows):** a row-major buffer is the column-major
  transpose. `det(A^T) = det(A)` and `inv(A^T) = inv(A)^T`, so `getrf` / inverse run
  column-major on the buffer as is. `solve`: `getrf` on `A^T` (= P L U), then two row-major
  `cblas_?trsm` (U^T lower, L^T upper unit) and the row interchanges in reverse. `eigh`: a
  real symmetric buffer is its own transpose (Hermitian: the conjugate, same eigenvalues,
  conjugated vectors); only V needs one (blocked, parallel) transpose. Check `svd`, `qr`,
  `cholesky`, `lu` and `eig` the same way.
- Also measured: importing a non-contiguous (sliced) float64 NumPy array runs at 0.59x
  (`benchmarks/benchmark_numpy_parity.py`).

### F-109 The engine printed to stdout / stderr, and a header check mapped a header as data
- **Status:** fixed (session 9). Every streamed matmul printed its block size to stdout;
  every file-backed allocation above 100 MB and every spill printed a line; a failed spill
  printed to stderr and was swallowed (the data stayed in RAM, the error was lost). A file
  with a `PYCAUSET` v1 header whose reserved bytes were non-zero, opened without a payload
  offset, printed "Debug: Simple header check failed" and mapped from byte 0, header bytes
  included (POSIX; on Windows the same case was silent). Now: no prints (information is the
  IO trace or `pc.debug_mode`), a failed spill raises its error, the header case raises.
  `test_the_engine_never_prints` scans `src/` and `include/` (the parked CUDA hooks in
  AutoSolver / ComputeContext excepted).

### F-110 Internal native helpers were public names
- **Status:** fixed (session 9). `__all__` lists every native name without an underscore,
  so `pc.sprinkle`, `pc.make_coordinates`, `pc.CausalSpacetime`, the native
  `pc.MinkowskiDiamond` (not the `pc.spacetime` class), `pc.matrix_norm` and
  `pc.vector_norm` were public and undocumented; `pc.seed` was a module global nothing read
  (its page described a `causal_matrix.random` that does not exist). The helpers are
  `_`-prefixed, `pc.seed` is gone, `pc.materialize` and `pc.debug_mode` got pages, and
  `test_every_public_name_has_a_doc_page` keeps it so (it replaces
  `tools/audit_public_surface.py`).

### F-111 Docs said slices write through to their source; views are copy-on-write
- **Status:** docs fixed (session 9); **maintainer question** below. The Matrix Guide said
  "`M[:, 1:]` returns a view; mutations reflect in the source" with an example asserting it;
  in fact every view (window, `.T`, `.conj()`, scaled) shares storage only until the first
  write, then the written object copies (`ensure_unique`). `sub[0,0] = 20` leaves `M`
  unchanged, and `M[0,1] = 77` leaves an existing `sub` unchanged. NumPy writes through for
  basic slices and `.T`. Found by running every API page and guide's code (Phase 5.1).
- The copy-on-write rule is what keeps loaded snapshot files (F-093) and lazy results
  correct, and it is consistent across view kinds, so the docs now state it as a deliberate
  difference (Matrix Guide, User Guide).
- **Question:** keep value semantics (today), or make windows and `.T` write through as in
  NumPy (a write into a view of a snapshot or lazy result would then have to raise)?
- **Decided (maintainer delegated, session 9): keep value semantics.** Making and reading a
  view costs the same either way (O(1), shared storage). The two differ only when you write
  into a view: copy-on-write copies once, write-through does not. In return, value semantics
  is what makes the cheap lazy forms safe (scale and transpose as metadata, `C + C.T`
  closures, loaded snapshots, the planned derived-value cache): with write-through, any of
  them could change under a reader. Writing into part of a matrix stays in place through the
  source: `M[a:b, c:d] = X`.

### F-112 Integer and paired-array indices kept two axes (NumPy gives 1-D)
- **Status:** fixed (session 9). `M[0, :]` was a 1 x n matrix and `M[:, 0]` n x 1, also with an
  index array on the other axis; `M[[0, 1], [2, 1]]` (paired arrays) was 1 x 2. NumPy drops an
  integer-indexed axis and returns picked elements as 1-D. Dense `__getitem__` now returns a
  `DenseVector` in those cases (every dtype). Found running the Matrix Guide (its comment
  documented the 1 x 2 shape). `test_F112_*`.

### F-113 Writing out a complex view multiplied by 1 + 0j (inf became nan)
- **Status:** fixed (session 9). `to_dense` and the dtype conversions are "scalar multiply by
  1" (run_exact), and the complex product (inf + 0j)(1 + 0j) = inf + nan j. So exporting any
  non-plain complex matrix (`m.T`, a window, a structured class) turned an infinity into
  inf + nan j, and a scaled view was multiplied twice: `pc.matrix(a) * 2` exported nan + nan j
  where NumPy gives inf + nan j. Found when the new transposed-pair rule (below, LOG) routed
  `A.T / B.T` through an export of a transposed result and the atlas reported WRONG cells.
  `x * 1` now returns x in the scalar kernel. `test_F113_*`.

### F-114 Importing a large NumPy array was refused although it would be file-backed
- **Status:** fixed (session 9). `numpy_import` raised "Import rejected by MemoryGovernor:
  Matrix too large for available RAM" when the array's bytes did not fit in free RAM (minus
  the safety margin). Storage allocation already puts anything above the memory threshold,
  or anything that does not fit in RAM, into a file, so the check only refused arrays that
  would have been file-backed: a 3 GB array on a 4 GB machine could not become a
  PyCauset matrix at all. The check is gone with `should_use_direct_path`, the duplicate of
  `can_fit_in_ram` it called.

### F-115 Whole-matrix reads of structured and transposed operands went element by element
- **Status:** fixed (session 9). Every kernel that needs a structured or transposed operand
  as plain rows (to_dense for & | ^ ~ and the integer-result ops, the element-wise row loader
  for / and mixed dtypes, sums, the typed row reader `read_rows`) read it through the class's
  `get(i, j)`: a bounds check, the triangle or mirror branch and an offset lookup per
  element, then the view rule. Structured & | ^ ~ / ran at 0.1-0.2x NumPy, sums at 0.1-0.5x.
  Three things compounded it: (1) the per-element `get`; (2) a run-time operator switch in
  every scalar-op loop except the dense fast path's; (3) row tiles too coarse for
  ParallelFor's 32-item minimum, so the typed reader ran single-threaded for blocks of 256
  rows. Also: transposed reads went down a column one row at a time (a 4 KB stride: every
  store into one cache set).
- Fix: `include/pycauset/math/RawRows.hpp`, one bulk reader of stored values per storage
  layout (dense with windows and transposes, triangular, symmetric family, diagonal; columns
  gathered 16 at a time). `ViewRead`, ScalarOps' write-out loop, the element-wise row loader
  and `sum` read through it; the view rule is still `view_value` per element. ScalarOps'
  loops share `apply_span` (operator fixed at compile time). The values are those of `get`,
  so results do not change: full atlas 0 wrong of 88,361; test
  `test_bulk_reader_windows_and_transposes_match_numpy`. Numbers: LOG, session 9.
- Later the same session: bit storage (dense and triangular, with transposes) unpacks in bulk
  too, and the Frobenius norm reads through the bulk tiles (`cpu.norm.bulk`).
- Later still: complex_float16 (its two float16 planes) and the bit closures (`C +- C.T`) got
  bulk readers too; the atlas's generic per-element cells are 0 (190 before, all closures).
  Identity has no storage to read; windows of structured classes read per element.

### F-116 GPU routing prints and falls back silently (dormant until CUDA returns)
- **Status:** open, dormant. `AutoSolver` wraps each GPU call in
  `try { gpu } catch { std::cerr << "GPU Error ... Falling back to CPU"; gpu_device_.reset(); cpu }`
  (11 sites), and `ComputeContext` prints when it loads the CUDA plugin. Both break the rules
  the CPU engine follows (no output from the engine, F-109; no silent fallbacks). Nothing
  runs today: CUDA lives in `experimental/` and is not built, so `gpu_device_` is null.
- When the accelerator comes back: a GPU failure raises (or warns through the binding
  warning path, `PyCausetWarning`), it does not print, and disabling the GPU is the caller's
  decision. Also, `AutoSolver` duplicates every device entry point only to route; with one
  device it is a pass-through.
- Removed meanwhile (session 9): `batch_gemv` from the device interface, AutoSolver,
  CpuDevice and CpuSolver (a per-element loop no core code called; the experimental
  ArnoldiDriver calls `CudaDevice::batch_gemv` directly, which stays).

### F-117 A written closure answered from the shared derived-value cache
- **Status:** fixed (session 9; found by the area 3.2 review, C-1). Writing into `C + C.T`
  materializes the closure but keeps C's bit storage as its mapper, which C's other closures
  share, and the write never passes `ensure_unique`. The derived-value cache (keyed on that
  storage and the view) then returned the pre-write `sum` / `det`, and a fresh `C + C.T` got
  the written closure's. Fix: no cache entries for materialized closures (`DerivedCache.hpp`).
  `test_F117_*`.

### F-118 `DenseVector<bool>::set` skipped copy-on-write
- **Status:** fixed (session 9; area 3.2 review, C-2). `w = v.T; w[0] = False` changed `v`
  (they share storage until a write), and `pc.sum(v)` stayed stale. `ensure_unique()` added.
  `test_F118_*`.

### F-119 Indexing copies dropped the view (factor, conjugation)
- **Status:** fixed (session 9; area 3.2 review, C-3, plus the F-112 vector path). Step
  slices, index arrays and the 1-D rows / columns that F-112 introduced copied stored values
  into a new object with factor 1 and no conjugation: for `B = A * 2`, `B[0, :]` was `A[0, :]`
  and `B[[0, 1], [2, 3]]` was A's elements; `A.conj()[...]` lost the conjugation. The copies
  keep the source's factor and conjugation now. `test_F119_*` (float, transposed, integer
  view, conj, scaled conjugate transpose).

### F-120 The memory governor spilled live operands to disk mid-operation
- **Status:** fixed (session 9; area 3.1 review, C-2). When a RAM request did not fit, the
  governor moved the oldest registered RAM objects to `.tmp` files (`evict_until_fits` →
  `PersistentObject::spill_to_disk`), which replaced their storage. Kernels hold raw pointers
  into their operands' and results' storage for the whole operation, so a result allocated
  mid-operation (or on another thread) could free the bytes a kernel was reading: a crash or
  wrong values, under memory pressure only. Views of one storage each spilled their own full
  copy and counted it as freed (C-6). `touch()` had no callers, so "least recently used" was
  "oldest".
- Fix: no eviction. An object's placement (RAM or file) is decided when it is made:
  `request_ram` answers whether the request fits and the caller uses a file when it does not.
  Removed `evict_until_fits`, `touch`, both `spill_to_disk` (the `MatrixBase` one was a dead
  second copy), and their gtests. Big temporaries were file-backed by the memory threshold
  already; the RAM cost is that objects made while RAM was free stay in RAM.
  `test_F120_no_object_moves_to_disk_after_creation`.

### F-121 Processes sharing a storage directory overwrote and deleted each other's files
- **Status:** fixed (session 9; area 3.1 review, C-1). Temp names were `<prefix>_<n>.tmp`
  with a per-process counter, created without O_EXCL: two processes (two notebooks, a
  `multiprocessing` pool) using one backing directory gave their first matrices the same
  file, the second truncating the first's data. And each process's exit sweep deleted every
  `.tmp` in the directory, including the live files of the others.
- Fix: names carry the pid (`<prefix>_<pid>_<n>.tmp`), and the sweep skips files whose pid
  is a live other process (POSIX; on Windows open files cannot be deleted anyway).
  `test_F121_*`.

### F-122 msync and madvise never ran: flushes, saves and hints did nothing
- **Status:** fixed (session 9; area 3.1 review, C-5). The data pointer is 64 bytes
  past the start of the mapping (the header), not page-aligned, so every `msync` failed with
  EINVAL and the result was ignored: `pc.save` and file-backed objects were not synced. The
  range is aligned down to the page now and a failure raises; heap (RAM) storage skips the
  flush. IOAccelerator's `madvise` hints were no-ops for the same reason: prefetch covers
  the range now and discard drops only whole pages inside it, never a copy-on-write snapshot's
  (its writes exist only in memory). `MADV_HUGEPAGE` removed. Helper: `PageRange.hpp`.
  Correction (area 3.9 review): `pc.save`'s *container* was still never fsynced (only the
  staging copy, through msync); fixed in F-129.
  `test_F122_*`.

### F-123 Temp files of dead objects stayed until exit; one fd per object; leaked mappings
- **Status:** fixed (session 9; area 3.1 review, C-3, C-4, C-6, C-8, C-9, C-10, C-13, C-14).
  - **C-3:** a temporary file was deleted only by `close()`, which ran at exit: a loop
    over file-backed results filled the disk. The storage (`MemoryMapper`) owns its file
    now and deletes it when its last owner goes; views share it, so they keep it. A named
    file and a loaded snapshot are never deleted. Temp-ness is the storage's
    (`is_temporary` / `set_temporary` forward to it), so the per-object flag, its
    constructor parameter and its five copy sites are gone. `pc.keep_temp_files` is
    removed: it could only keep files of objects alive at exit.
  - **C-4:** each file-backed object kept its fd open (no O_CLOEXEC): about 1,020 objects
    exhausted the default limit (256 on macOS). POSIX closes the fd once mapped.
  - **C-8 / C-9:** `TriangularMatrix<bool>::fill_random` mapped 64 MB windows and never
    unmapped them on POSIX; on Windows the remap was wrong. It writes through the plain
    mapping now (same RNG sequence: seeded outputs are unchanged). The region API
    (`unmap`, `map_all`, `map_region`, `unmap_region`), `pin_region` / `unpin_region`,
    `is_pinned_` and the unreachable Windows VirtualAlloc branch are removed.
  - **C-6:** the governor's registry of RAM objects (each view registered the full
    storage) is gone; nothing read it (the OS's available RAM already counts PyCauset's
    memory). `request_ram` merged into `can_fit_in_ram`.
  - **C-10:** a new file is sized once (fallocate, ftruncate as fallback) and pre-faulted
    only if it fits in RAM.
  - **C-13 / C-14:** a copy-on-write copy is placed like a new object (threshold, then
    RAM), not in a never-deleted file because the source was a snapshot; `memcpy` of
    empty storage is skipped.
  - `test_F123_*`.

### F-124 The RAM budget ignored cgroup limits (containers, Kubernetes, Slurm)
- **Status:** fixed (session 9; area 3.1 review, C-11). The governor read only
  `/proc/meminfo`, which shows the host. Under a container or batch-job memory limit it
  put objects in RAM that the limit did not have, and the job was OOM-killed instead of
  going to files. It now also reads the process's cgroup (v2 `memory.max` /
  `memory.current`, v1 `memory.limit_in_bytes` / `memory.usage_in_bytes`, at its own level
  and each level above), counts usage minus inactive page cache (the working set, as docker
  and the kubelet do), and takes the tightest. gtests `CgroupMemory.*` (fake cgroup trees;
  this container has no limit).

### F-125 Two latent storage hazards: a stale cached value, a dangling accelerator
- **Status:** fixed (session 9; area 3.1 review, C-15, C-16).
  - C-15: a derived value computed before a write could survive the write when the
    computation's `cache_put` and the writer's `bump_version` interleaved (unreachable
    while the GIL is held throughout; reachable once kernels release it). Entries carry
    the version they were computed at and are served only while it is current.
  - C-16: `m.get_accelerator()` handed Python a raw pointer that the next storage swap
    (copy-on-write) freed. Replaced by `m._io_prefetch()` / `m._io_discard()`, which look
    the accelerator up per call; the `IOAccelerator` Python class is gone.

### F-126 Object-model view bugs: structure kept wrongly, views ignored or dropped
- **Status:** fixed (session 9; area 3.2 review, C-4 to C-9, C-11 to C-13). C-10 decided (session
  10): documented as the one NumPy difference (signed zero), not changed. Was open: C-10
  (antisymmetric `-A` diagonal is +0.0, NumPy -0.0) and C-14 (`A / s` computed as
  `A * (1/s)`, an ulp off; an eager path would make `H / 3` dense, since complex results
  lose their structure class there).
  - C-4: `H * 1j` (and any non-real factor) kept the Hermitian / skew-Hermitian class with
    values that are neither. The scalar entry computes those eagerly into a dense result;
    the class's view factor stays real.
  - C-5: `fill` wrote raw values under the view (`(A * 2).fill(1)` read 2, conj views read
    the conjugate); it clears the view now. `set_identity` on a window looped over the
    storage's rows and threw after zeroing.
  - C-6: `Symmetric/AntiSymmetric/Hermitian.from_triangular(T)` copied the stored triangle
    and ignored `T * 2`, `T.conj()`; it reads through the view, and a lower (transposed)
    source raises.
  - C-7 / C-13: the write fold had no Hermitian cases (a write into `H * 2` or `H.T`
    dropped the view), read complex elements as doubles (complex structured views could
    not be written), and raised for conj views of int / bool objects. One fold now: every
    stored element through `view_value`, then the view is cleared; conj of real values is
    a flag that is just cleared.
  - C-8: triangular `get` returned 0 for out-of-range rows; it raises IndexError.
  - C-9: `DenseMatrix`, `ComplexFloat16Matrix` / `Vector` and the bit classes re-derived the
    view rule in their element accessors (`inf * 2` read `inf + nan j`, `False * -1.0` read
    +0.0); they call `view_value`.
  - C-11: random bit matrices took any `p` (1.5 gave all ones, NaN all zeros), treated
    `|p - 0.5| < 1e-4` as 0.5, and the triangle did not record its seed.
  - C-12: writing zero outside a float triangle raised (the bit triangle and DiagonalMatrix
    accept it); accepted now.
  - `test_F126_*`.

### F-127 `np.asarray(BlockMatrix)` always failed, hidden by catch-alls
- **Status:** fixed (session 9; silent-exception sweep). `BlockMatrix.__array__` called the
  export guard, which called `np.asarray(self)`, which called `__array__` again: infinite
  recursion, which a catch-all turned into "BlockMatrix cannot be converted to a NumPy
  array". The only test of it wrapped the conversion in `except Exception: pass`, and
  `pc.eigh(bm)` was "rejected" only by the same recursion. Now `__array__` assembles the
  blocks under the export size guard, the test is strict, and linear algebra on a
  BlockMatrix raises a TypeError that says how to convert explicitly.
- The rest of the sweep: Python `except Exception` in setup, debug and cleanup paths
  narrowed to the errors that occur (`OSError`, `ImportError`, `ValueError`), or removed
  where nothing can be raised (`close()`). C++: only the dormant GPU fallbacks (F-116)
  catch and continue; `persistence.py` is left to the area 3.9 review.

### F-128 Bitwise ops do not broadcast; comparisons are missing
- **Status:** fixed (session 9). Comparisons: `compare(a, b, op)` (math/Compare.cpp), the six
  operators on matrices and vectors (matrix, ndarray and scalar operands, NumPy broadcasting,
  exact integer comparison, complex lexicographic), `__bool__` as NumPy's, matrices unhashable
  as ndarrays; three atlas ops (`eq`, `lt`, `ge_scalar`, 0 wrong); `tests/engine/test_compare.py`.
  Bitwise `& | ^` broadcast too (the operand with a length-1 axis is repeated in the engine,
  then the equal-shape kernels run; `test_F128_bitwise_broadcasts`). Fixed. (Found in session
  9, checking the NxM guide.) `A & B` raises
  "bitwise ops need equal shapes" for `(2, 3) & (1, 3)`, which NumPy broadcasts, while `+ - * /`
  broadcast. `A < B` (and the other comparisons) are not defined at all (`TypeError`); NumPy
  returns a bool array. Both belong to the element-wise family: one broadcast rule
  (`CpuElementwise`), comparisons as element-wise ops with a bool result.

### F-129 Saves: shared staging names, no fsync of the container, untrusted cached values
- **Status:** fixed (session 9; area 3.9 review C-1 to C-5, C-7, C-8, C-10).
  - C-1: the staging files had fixed names (`<stem>.raw_tmp`, `<name>.part`), so `r.pycauset`
    and `r.bak` saved at once swapped payloads (4 of 5 runs), two saves of one path raised,
    and `pc.save(m, "x.raw_tmp")` deleted its own result. They are unique (`mkstemp`) now, and
    a save deletes only files it created.
  - C-2: the container is fsynced before the rename and the directory after it (only the
    staging copy was synced). The engine writes the payload straight into the container
    (`_write_payload`; it was copied into a populated staging file, then again in Python: 2x
    disk, the payload added to RSS). 488 MiB: 1.2-1.5 s -> 0.6-0.8 s; `np.save` takes 0.15 s
    without an fsync. The `copy_storage` Python binding is gone with it.
  - C-8: the storage version is read before the derived values are exported and after the
    payload is written; if it moved (another thread wrote), the derived values are dropped.
  - C-3: saved derived values carry an engine stamp (version, native module size and mtime)
    and are only imported by the same build, and only for the payload they were computed
    from: a 64-bit `payload_checksum` is saved with them and checked at load (a payload edited
    by another tool drops them, with a `PyCausetStorageWarning`).
  - C-4: ThunkBlock (block-matrix lazy products) pinned a `version` attribute native matrices
    do not have, so a write to a leaf went unnoticed and the stale product was served and
    saved. It pins the storage version now, and storage versions come from one process-wide
    counter (a copy-on-write copy never reuses its source's number).
  - C-7: load requires the payload length in the file to equal the storage the metadata
    describes (`_storage_bytes`); a 9 x 9 label over an 8 x 8 payload loaded, reading the
    metadata block as values.
  - C-5: view blocks are saved as engine slices (3.10 C-9); block saves are generational (a
    fresh `<name>.blocks.<token>/` named in the manifest, the parent replaced atomically, then
    the old tree deleted), so an interrupted overwrite keeps the old snapshot.
  - C-10: snapshots are opened with `FILE_SHARE_DELETE` on Windows (to check on the Windows run).
  - `test_F129_*`, `test_3_9_C3_*`, `test_blockmatrix_overwrite_*`.

### F-130 Area 3.3 (factory and promotion): wrong values from structure rules, identity matmul, list input
- **Status:** C-1, C-2, C-4, C-5, C-9 (Python parser, F-133), C-10 fixed (session 9); C-14 in
  part, C-6 for the matrix operators. Open in `review/areas/3.3-factory-promotion.md`: C-3 (two
  promotion tables; three questions for the maintainer), C-6 for vectors and scalars, C-7
  (the complex rule is undocumented), C-8, C-11..C-13.
  - C-4: `np.float64` / `np.complex128` (subclasses of Python float / complex) were taken as
    weak Python scalars; NumPy scalars are recognised first now.
  - C-10: the signed / uint64 error names both dtypes and what to do.
  - C-3 (decided, session 9; the maintainer leaves technical calls to the reviewer): one
    promotion rule. A scalar is an operand of one dtype (a NumPy scalar its own, a Python
    scalar the matrix's within its kind) and `promotion::resolve` decides, as for two
    matrices. So strong NumPy scalars under-promote within float (a scalar never widens a
    matrix: float16 M + np.float32(1) is float16; warned), signed with np.uint64 raises
    (F-035b), and int8 M / 1 is float32. ScalarOps' own table (`promote_ints`,
    `float_for_int`, `max_float`) is gone. DType System §9; `test_scalar_ops` checks every
    dtype against the rule and the values against NumPy.
  - C-6: the dtype warning fires for every float / complex result narrower than an operand
    (float16 and complex mixes were silent), with both dtypes in the message; the Warnings
    page lists exactly what warns.
  - C-1: element-wise structure rules checked that each operand is square, not that the
    shapes are equal: `Diagonal(3) + Diagonal(1)` (a 1x1 operand broadcasts) came back
    diagonal without the off-diagonal values.
  - C-2: `I @ X` multiplied X by a Python float 1.0, which promotes int64 / uint64 to float64
    before the cast back: 2**60 + 1 came back off by one, 2**64 - 1 as 0.
  - C-5: lists with NumPy scalars were inferred from Python types only (`np.complex64(1j)`
    lost its imaginary part, `np.int64` values were rounded); one inference function now
    (`dtypes.infer_sequence_dtype`), NumPy's answer when a NumPy scalar is present.
    `test_F130_*`.
  - C-14 (in part): `tests/engine/test_dtype_rules.py` checks every dtype pair (real and
    complex) of `+ - * / @` against NumPy with the documented differences as data (1,125
    cells, all pass), not against the resolver. The scalar forms wait for C-3.
  - C-8: structured element-wise products keep structural zeros where the other operand
    holds inf / nan (NumPy: nan); documented on the class pages and in the User Guide, as it
    was for matmul.
  - C-7: the complex rule is documented (DType System §4.3: the real rules on the
    precision) and in that test.

### F-131 Export guard gaps (area 3.9 C-6)
- **Status:** fixed in part (session 9). `to_numpy(x, dtype=...)` counted only the export, not
  the converted array (900 bytes checked, 14,400 returned); both count now. `copy=False`
  returned a writable copy silently (and NumPy's error with `dtype=`); it raises `ValueError`,
  as `np.asarray(x, copy=False)` does, and the page no longer promises a read-only view.
  `SubmatrixView` and `ThunkBlock` exported as 0-d object arrays; they have `__array__` now.
  A BlockMatrix is estimated as the sum of its leaves and checked once (it was checked leaf
  by leaf, ignoring `allow_huge`). `test_F131_*`.

### F-132 Block saves fell back silently; `.npy` import read the file into RAM (area 3.9 C-10, C-12)
- **Status:** fixed (session 9). `_save_blockmatrix`'s directory commit fell back to deleting
  the old tree and a non-atomic move when a rename failed, swallowing the error; it renames
  or raises now. Its container used the fixed name `<name>.tmp` (same race as F-129) and was
  not fsynced; both as `save` now. `load_npy` / `convert_file(.npy -> ...)` memory-map the
  array (`mmap_mode="r"`) instead of reading all of it first (RSS 2x the file). Open (C-10,
  Windows): snapshots are opened without `FILE_SHARE_DELETE`, so saving over a loaded file
  fails there.

### F-133 Dtype tokens contradicted NumPy's type codes
- **Status:** fixed for the Python parser (session 9; found while acting on area 3.3 C-9).
  `normalize_dtype` had its own short forms: `"i8"` gave int8 and `"u8"` uint8 (NumPy: int64,
  uint64, the item size in bytes), `"f16"` float16 (NumPy: a 16-byte float), while NumPy codes
  like `"f4"` / `"i4"` raised; `np.longdouble` was narrowed to float64 silently. PyCauset's
  names and aliases are listed in one table now; everything else goes to `np.dtype`, and
  types PyCauset does not store raise. The native class constructors (`pc.DenseMatrix(2,
  dtype="bit")` raised) call the same parser now (`dtype_arg`). `test_F133_*`.

### F-134 Persistence docs described an update path that does not exist (area 3.9 C-9)
- **Status:** fixed (session 9). Container Format and Storage Semantics described appending
  metadata and flipping header slots in place, listed metadata keys load never reads
  (`matrix_type`, `data_type`, `provenance`) and omitted the ones it does (`structure`,
  `dtype`, `has_diagonal`, causal-set and block keys); DERIVED_CACHE.md described a
  pre-F-093 in-place design; `load.md` said a saved CausalSet loads as its causal matrix (it
  loads as a CausalSet); npz "first key" is the alphabetically first; two docstrings said
  file-backed exports always fail. All rewritten to the code.

### F-135 The out-of-core StreamingManager hurt where it was meant to help (area 3.5)
- **Status:** fixed by removal (session 9; area 3.5 review C-1, C-2, C-3, C-6, C-9).
  Out of core was always the mapping: every kernel runs on mapped storage and the OS pages.
  The tiled StreamingManager (dense same-dtype matmul and `+ - * /`, when operands and result
  did not fit the RAM budget) was slower than the direct kernel on the same mapped data in
  every case measured (2.2x for float64 4000² matmul, 4.8x for `a + b`, 15x for `v @ A`,
  144x for an n x 4 product), allocated three tiles at 80% of free RAM plus three unused
  zero-filled buffers (about 1.6x the free RAM: an OOM kill where paging would succeed), and
  raised for broadcasting ops. Removed: `StreamingManager`, `ComputeWorker`,
  `CpuComputeWorker`, `CpuSolver::gemm`, the `streaming.*` kernel labels and the trace's
  `streamed` field, the CpuWorker gtest; `test_streaming.py` became `test_out_of_core.py`
  (no RAM left: every result file-backed, values against NumPy, broadcasting included). The
  RAM check in matmul's direct path, which chose between two identical dgemm calls, is gone.
  Not done (needs an enforced cgroup limit, not available here): a timed run on data 2-3x RAM.
- C-9 (Windows, from reading): `SetFileValidData` let new files show stale disk contents
  instead of zeros in elevated processes (pc.zeros and partly written results read them,
  and other files' deleted data leaked). Removed.
- Open from 3.5: C-4 (LAPACK operations copy the whole operand into heap memory with no RAM
  check; documented in Out of Core), C-7 (no read-ahead hints from kernels; documented).

### F-136 Area 3.6 (math entry): silent integer wrap, NaN rejected by LAPACK, identity product
- **Status:** C-1 to C-4, C-6, C-10, C-11, C-13, C-15 fixed, C-5 partly (session 9), C-16 fixed
  (session 10: one normaliser `convert`, the closure on the view rule, no ignored `result_file`); the rest
  open in `review/areas/3.6-math-entry.md` (C-5's float32 last-ulp and fold-overflow cases,
  documented; C-7 fixed (broadcasting gaps, `M == M2` with F-128); C-8 fixed (`v @ M` is 1-D); C-9 fixed (one dot, matmul's rule); was: three dot
  implementations; C-12, C-14, C-17).
  - C-6: integer `.conj()` / `.H` sums and traces are exact (conj of an integer is a no-op).
  - C-10: `eigvals_skew` / `eig_skew` check their input exactly (non-skew: `ValueError`;
    complex, also for `eigvals_arnoldi`: `TypeError`); 0 x 0 gives empty results. A symmetric
    input returned imaginary eigenvalues.
  - C-11: `materialize` keeps signed zeros. C-13: a bool scalar is a bool operand
    (`B * True` is bool). C-15: stale docs (matrix_power, matmul, DType System, the skew and
    Arnoldi pages, which still promised a NumPy fallback).
  - Errors: `pycauset::dtype_error` (TypeError) and `pycauset::linalg_error` (NumPy's own
    `np.linalg.LinAlgError`, a ValueError) in `core/Errors.hpp`, translated once in
    `bindings.cpp`. Singular `inv` / `solve` raised `RuntimeError`; `cross` of bools raised
    `ValueError` (NumPy: TypeError).
  - C-4: real view factors compose in real arithmetic (`compose_factors`, ViewValue.hpp):
    `A * inf` had factor `inf + nan j`, so `sum` turned complex and `det` raised. `A / s`
    whose reciprocal is not finite (a subnormal `s`) computes eagerly as a division.
  - C-5 (part): `sum` of a scaled float view applies the factor to each element, as NumPy
    sums the scaled values (`sum([1e308, -1e308] * 10)` was 0, NumPy nan). The float32
    one-ulp differences and overflow hidden by folding chained factors stay; the Lazy
    Evaluation guide says so and points to `pc.materialize`.
  - C-1: integer matmul multiplied in unchecked int64 (`[[2**31]] @ [[2**32]]` gave -2**63;
    C++ undefined behaviour), read uint64 values >= 2**63 as negative (raised although the
    result fits), and the diagonal rule range-checked through double. The dense, triangular
    and bit x dense kernels accumulate in 128 bits with checked adds now, and the diagonal rule
    compares exactly.
  - C-2: LAPACKE's NaN check rejected every factorisation of NaN input as an "illegal
    argument" (det, slogdet, inv, solve, qr, cholesky, eigh, svd, pinv, rank) and LAPACK printed
    to stderr; it is off now (NumPy computes and returns NaN). 0 x 0 input passed `lda = 0`
    (cholesky, eigh, eigvalsh, svd, pinv raised); `lda >= 1` now. `slogdet`'s sign follows
    NumPy's rule (a NaN pivot keeps the sign).
  - C-3: `IdentityMatrix(3, 2) @ IdentityMatrix(2, 3)` returned the full 3 x 3 identity (the
    identity rule had no shape condition).
  - `test_F136_*`.
  - Note for Windows: the exact paths use `__int128` (as Reductions already does); MSVC has
    none, so a Windows build needs clang-cl or a fallback.

### F-137 Area 3.4 (dispatch and CPU kernels): bit dot counts padding, fork hang, thread limits
- **Status:** reviewed (session 9), 19 findings in `review/areas/3.4-dispatch-kernels.md`
  (1 S1, 5 S2, 9 S3, 4 S4). C-1 to C-4, C-6 to C-14, C-18, C-19 fixed (C-8 decided and
  documented, C-14 RUNPATH), C-15 and C-17 partly; C-5 fixed (the products and LAPACK entries
  release the GIL, operands pinned; session 10: element-wise / scalar / sum too, on large
  operands); C-16 and C-18 finished (session 10); open: C-15 rest (AVX2 copies, traits), include blocks.
  - C-1 (S1, fixed): the bit-vector dot counted the padding bits of the last word
    (`pc.dot(~u, ~u)` = 64 for n = 5); the last word is masked now.
  - C-2 (fixed): after `fork()` the first parallel kernel in the child hung (ThreadPool,
    libgomp). The pool is rebuilt per pid; the engine has no OpenMP team.
  - C-3 (fixed): `eig_skew` used `?geev`: eigenvectors of repeated eigenvalues were not
    orthonormal, so the Sorkin-Johnston W was off by up to 0.08. `?heevd` on `-iA` now, one
    order for both skew functions.
  - C-4 (fixed): `compute_k(C.T)` ignored the transpose; `a = 0` returned inf / nan.
  - C-5: no kernel releases the GIL.
  - C-6 (fixed): thread limits were overridden around every dgemm; one budget now
    (`set_num_threads` reaches OpenBLAS, the default follows the environment and affinity).
  - S3 / S4: norm factor after the sum (overflow; fixed), float32 dot in double, NaN in eig /
    svd / lstsq (fixed: NumPy's LinAlgError, nothing printed), empty SVD (fixed), dot / norm
    depending on the BLAS thread count (fixed: fixed blocks), int-cast BLAS lengths (dot
    fixed), forwarding layers (AutoSolver, CpuDevice), per-dtype if-ladders, dead integer divide
    kernels, RUNPATHs into `build/cpp`.

### F-138 Area 3.8 (Python facade): the temp sweep deleted users' files, double-scaled printing
- **Status:** reviewed (session 9), 23 findings in `review/areas/3.8-python-facade.md`
  (1 S1, 6 S2, 12 S3, 4 S4). C-1 to C-17, C-19 to C-21, C-23 fixed (C-4 and C-9 completed in session 10: engine-side
  structured constructors; the stub's classes generated from the bindings, stubtest + mypy in the
  tests), C-22 partly; the rest open. C-10 (fixed): one array-like rule (`ops._import_operand`) for the
  public functions; `sum`, `norm`, `materialize`, `slogdet`, `compute_k` raised for ndarrays.
  - C-1 (S1, fixed): the storage sweep deleted every `*.tmp` / `*.raw_tmp` file below the
    backing directory, recursively, whoever made it (at import, `set_backing_dir` and exit).
    Temp files are named `<prefix>_<pid>_<n>.pycauset-tmp` now and the sweep deletes only
    that exact form, directly in the root (`test_3_8_C1_the_sweep_leaves_other_files_alone`).
  - C-2 (fixed): `print(A * 2)` applied the factor twice, as complex numbers.
  - C-3 (fixed): `vector` / `zeros` / `ones` / `empty` ignored a bad dtype and unknown
    keywords; one construction path for `matrix` and `vector` now (`matrix_api.allocate` /
    `from_array`).
  - C-4 (fixed): NumPy computed behind `pc.divide` / `pc.bitwise_*` (ndarray input): the
    function forms import their operands now, and `add` / `subtract` / `multiply` exist.
    Fixed (session 10): the structured constructors and `causal_matrix(data)` exported PyCauset
    input to NumPy for validation; the engine checks (`has_structure`, `causal_input_check`) and
    packs whole rows (`pack_as`) now, `diagonal(1-D)` writes the vector onto the diagonal
    (`diagonal_from_vector`; 4000 entries 92 -> 0.06 ms), `causal_matrix(1500^2)` 154 -> 7.5 ms.
  - C-5 (fixed): per-call `storage="disk"` changed the process-wide threshold; it is a
    per-thread override in the engine now.
  - C-6 (fixed): import created `./.pycauset` in the working directory (and failed where it
    is not writable); after `os.chdir` Python and the engine used different roots.
  - C-7 (fixed): `pc.invert` was the matrix inverse, NumPy's `invert` is bitwise NOT. `pc.inv`
    is the inverse now and `pc.invert` NumPy's.

### F-139 Area 3.10 (block matrices): block results cannot be reused, mismatched partitions fail
- **Status:** reviewed (session 9), 12 findings in `review/areas/3.10-block-matrices.md`
  (0 S1, 4 S2, 6 S3, 2 S4). C-1, C-2, C-4 to C-10, C-12 fixed, C-3 mostly; C-11 in part. 3.9 C-4 (stale thunk cache) is
  fixed: engine leaves are pinned by storage version.
  - C-1 (fixed): a block result (`ThunkBlock`) had no operators: `(L @ R) @ R` raised.
  - C-2 (fixed): element-wise ops on grids with different partitions failed in 7 of 8 cases.
  - C-3 (mostly fixed): refined matmul round-tripped each cut tile through NumPy and raised for
    cut structured leaves; cut tiles are engine windows now.
  - C-4 (fixed): mixed-dtype grids promoted per tile (an int8 tile wrapped where NumPy gives
    200). Decided: a grid has one dtype (the engine's promotion over its leaves) and operations
    compute in it.
  - C-7 (fixed): `ndarray @ bm` computed in NumPy (no `__array_ufunc__ = None`).
  - C-6 (fixed): block exports go through the one export guard (`allow_huge`, `copy=False`,
    thunk tiles counted).
  - C-8 (fixed): scalars, negation, transposes, sub-grid slicing, NumPy indices.
  - C-10, C-12 (fixed): the docs; dead code (`DensePythonMatrix`) and the four copies.
  - C-5 (fixed): nested grids and cut tiles pin their leaves (flat and nested agree);
    `pycauset.StaleThunkError` is public.
  - C-9 (fixed): every grid saves (views of nested grids and thunks, ndarray leaves).
  - Open: C-11 rest (tile-sized prefetch, in-place accumulation); structured cut tiles save dense.

### F-140 Area 3.7 (bindings): export after close segfaults, list keys read as (row, col), byte order ignored
- **Status:** reviewed (session 9), 18 findings in `review/areas/3.7-bindings.md` (3 S1, 4 S2,
  7 S3, 4 S4). C-1 to C-3 and C-6 to C-18 fixed (C-6 but MemoryError), C-4 and C-5 in part; the rest open. `ndim` added (it
  was missing).
  - C-1 (S1, fixed): `np.asarray` / `pc.to_numpy` of a closed matrix or vector segfaulted; a
    closed object raises `ValueError` now.
  - C-2 (S1, fixed): `A[[0, 2]]` was the element `A[0, 2]` (NumPy: rows 0 and 2); `A[True, 0]`
    read `A[1, 0]`; float index arrays truncated.
  - C-3 (S1, fixed): NumPy import ignored byte order and strides (big-endian float16 swapped, a
    stride-9 struct field read wrong); one normalisation at every importer now.
  - C-4: storage freed by another thread while the GIL is released (export, save).
  - C-5: slice assignment differs from NumPy (broadcasting, list right-hand sides, partial
    writes on failure). C-6: RuntimeError where NumPy raises TypeError / ValueError / IndexError.
  - C-7: element access of a scaled integer view's row fails.
  - C-8 (fixed): the view-flag, seed and temporary setters are gone; `scalar` and `seed` are
    read-only.
  - C-13 (fixed): `A[0]`, masks (`A[A > 5]`), vector slices and structured slices work as in
    NumPy; a fold into a structured complex_float16 view lost its imaginary parts.
  - C-9 (fixed): `& | ^` take scalars, ndarrays and reflected operands; `v + 2-D` broadcasts;
    float64 `M + 2**64` computes.
  - C-10 (fixed): one under-promotion warning for every operand kind and order.
  - C-11 (fixed): the first write into a scale view folds in place (it held 4x the matrix).
  - C-12 (fixed): one NumPy importer and one dtype table (the bool operand import was 100x slower
    than `pc.asarray`).
  - C-14 (fixed): internal and duplicate names off the surface; every signature names its
    arguments and Python types; the stub declares only what exists.

### F-141 Areas 3.12 / 3.15 (visualization, benchmarks, demos, tools): invented coordinates, full exports behind subsampled plots, misleading benchmarks
- **Status:** reviewed (session 9), 20 findings in `review/areas/3.12-3.15-vis-benchmarks.md`
  (0 S1, 2 S2, 11 S3, 6 S4, 1 decision). Fixed (session 9): all 20 (the benchmark gaps they
  exposed are PLAN 6.5 / 6.6).
  - C-1 (S2): a causet built from a matrix is plotted at coordinates regenerated from a random
    seed and the default diamond; half of the related pairs are spacelike there.
  - C-2 (S2): every subsampled plot exports the whole causal matrix first (the heatmap as
    int64: 22 GB at n = 50,000 for a 2000² image).
  - C-3, C-4, C-6: `force=True` raises above 100k elements; a subsampled Hasse diagram draws the
    sub-order's links unannounced; titles, warning locations, the global `random` stream.
  - C-5, C-7: plot docs wrong; plot tests vacuous under a mock, and `test_show` opens a browser.
  - C-8 to C-15: benchmarks that import NumPy first (NumPy's timings off by 10-100x), time
    their setup, compare unlike things (a "Write 3x PASS"), crash at small n; demo 06's
    claims; `bench_ram.py` asserts instead of measuring.
  - C-16, C-17: `build.ps1 -Clean` deletes `build/` and `.pycauset/` in the current
    directory; `release.ps1` claims a release it does not trigger.
  - C-18 to C-20: stale benchmark docs (the README was gitignored); dead code; five
    redundant harnesses.

### F-142 Importing a complex64 ndarray as complex_float16 takes 0.8 s per 10^6 elements
- **Status:** fixed (session 10): imported as complex64, then one engine conversion (`_cast`):
  1024^2 850 -> 5.5 ms, same values. `test_F142_complex_float16_import_is_one_engine_conversion`.
  (Found during the PLAN 4.1e timing; it was the same before and after 4.1e.)
- `pc.matrix(a, dtype="complex_float16")` with `a` a 1024 x 1024 complex64 array: 750-850 ms;
  `pc._native._cast(pc.matrix(a), "complex_float16")` (import as complex64, then the engine's
  conversion) is ~5 ms. The dtype-converting import path is per element somewhere (probably the
  Python-side NumPy conversion for a dtype NumPy lacks). Fix: import in the source dtype, then
  `convert` in the engine.

### F-143 Complex infinities: the norm, the view product, and no warning for float32 quotients
- **Status:** fixed (session 10). Found by a random sweep of vector expressions against NumPy.
- The Frobenius / vector norm of a complex matrix with an infinite element was nan (BLAS
  `zdotc` computes conj(z) z and mixes inf - inf into the sum); NumPy gives inf. It is the dot of
  the interleaved real and imaginary parts now (NumPy's re . re + im . im), in two BLAS calls per
  block (one thread each).
- A complex view's factor was applied with std::complex's `*=` (C99 Annex G infinity recovery):
  `2 * (inf + inf j)` gave inf + inf j, NumPy nan + nan j, and `-(inf + 0j)` gave -inf + nan j,
  NumPy -inf - 0j. `view_value` (the one definition) now negates componentwise for the factor -1
  (negation and antisymmetric transposes) and uses NumPy's plain product for every other factor;
  an explicit `A * -1` of an infinite element is a negation (documented, Lazy Evaluation). The
  norm of a view recomputes from its elements when |f| ||A|| is not finite.
- 8 / 16-bit integer division gives float32 (DType System 2.5, NumPy float64) without the warning
  DType System 9 promises for every result narrower than NumPy's: one notice now, for matrices,
  vectors and scalars.
- Tests: `test_complex_infinities_through_views_and_norms`, `test_integer_division_to_float32_warns`,
  `test_vector_compositions_match_numpy`.

### F-144 Linear algebra of matrices with infinite elements differs from NumPy in places
- **Status:** open, low priority (found by the session 10 special-value sweep; finite inputs
  agree). Fixed in the same sweep: the SVD family took inf as NumPy (`test_svd_family_takes_infinities_as_numpy`),
  `cond`'s nan -> inf rule, `lstsq` with a non-finite b, and `eigh` non-convergence as
  LinAlgError (`test_eigh_non_convergence_is_linalg_error`).
- Left: `inv` / `solve` of a real matrix with an infinite off-diagonal element give finite values
  (the limit) where NumPy's getrf / getrs give nan: a different pivot order (the row-major
  LAPACKE path factors A^T; 3.4 C-16 keeps it). Complex `det` / `slogdet` of a matrix with an
  infinite element combine the pivots' product differently (-inf + 0j where NumPy has -inf + nan j;
  inf where NumPy has nan), complex `cholesky` puts nan in the imaginary part where NumPy has 0j,
  and `qr` of a matrix with an element near 1e308 overflows in a different place.
- Fix direction, if wanted: factor A itself (a column-major copy, as NumPy) in inv / solve, and
  combine complex pivots with NumPy's product formula.

### F-145 Pickling a lower triangular matrix lost every value
- **Status:** fixed (session 10), found while checking that the new lazy views pickle.
- `pickle` / `copy.deepcopy` / `copy.copy` of a transposed `TriangularMatrix` (`T.T`, `C.T`,
  `C.T * 2`) exported its logical (lower) values and rebuilt them with `_pack_as(.., "triangular")`,
  which keeps the upper triangle: the copy was all zeros. `__reduce__` now pickles the upper
  storage and transposes back, as it did for vectors. `test_pickling_a_lower_triangular_matrix_keeps_its_values`.
- Same check: a pickled complex_float16 matrix or vector came back complex_float32 (the export is
  complex64); the pickle carries the dtype name. `test_pickling_keeps_complex_float16`.

### F-146 An integer identity times a scalar was a dense n x n matrix
- **Status:** fixed (session 10), found while timing the bitwise operations on identities.
- `pc.identity(n, dtype="int32") * 2` (and `* -3`, `-I`, `* 0.5`, `/ 2`) built a dense n x n
  result; a float or complex identity is a factor view (no storage). At n = 100,000 that is 40 GB
  for an int32 `2 * I`. Now an integer factor is the identity's factor view with lazy evaluation
  on or off (as the float classes' `multiply_scalar`), and other zero-preserving scalar ops give
  the diagonal of n values (`run_for_result` reads an identity as the diagonal it is).
  `test_integer_identity_scalar_ops_keep_the_structure`.
