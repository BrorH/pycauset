# Dead-Code Program

**Why (maintainer, 2026-11-24):** in an agent-written codebase, dead code costs
twice: it burns context window and it misleads the next agent into extending or
"fixing" code that doesn't matter. Removing it is a first-class goal of this
overhaul, not an afterthought.

**Definition used here.** Code is dead if removing it changes nothing a user can
observe. That covers four kinds:
1. **Unreferenced**: nothing calls it (e.g. `WorkloadPartitioner`, `lazy_ufunc.py`).
2. **Referenced but never executed**: called only from branches that never fire
   (e.g. the pure-Python fallback matrix in `matrix_api.Matrix`, reached from
   `pc.matrix` branches that never trigger).
3. **Superseded**: a newer path does the same job and the old one survives as a
   fallback, shim or alias (e.g. two StreamingManagers, Minkowski in Python *and*
   C++, NumPy fallbacks next to native kernels).
4. **Unwanted surface**: public features nobody needs for the release. Only the
   maintainer can call these, so tools surface them as questions (§5).

---

## 1. Tools evaluated (2026-11-24)

| Tool | Language | Kind | Verdict on this repo |
|---|---|---|---|
| **coverage.py** (`--cov-context=test`) | Python | runtime: never executed | **Best signal.** Finds kind 2. Per-test contexts also measure test redundancy |
| **gcov + gcovr** (`--coverage` build) | C++ | runtime: never executed | **Best signal for C++.** Template copies merged per source function by `review/scripts/cpp_unexecuted.py` |
| **Skylos** 4.x | Python | static | Good: 13 findings, almost all real, low noise. Recommended static gate |
| **Vulture** 2.16 | Python | static | Noisy: ~60 findings at 60% confidence, mostly public API false positives. Skylos supersedes it |
| **deadcode** | Python | static | Installed, not yet compared. Optional |
| **cppcheck** `unusedFunction` | C++ | static | Medium: 47 findings, several false positives (templates, function pointers). Useful **intersected** with coverage |
| ruff `F401/F841` | Python | static | Unused imports and variables; cheap, run in CI |
| `-Wunused-*` (GCC) | C++ | static | Unused variables (F-020) |

Industry practice (Microsoft, GitHub's gh-aw dead-code agent, Uber's AutoClean, the
DCE-LLM paper) converges on the same pattern: deterministic detectors propose, an
agent removes, and **build + tests verify every removal**, with a human deciding the
judgment calls. No off-the-shelf "LLM dead-code product" beats that loop.

## 2. Pipeline (re-run after each cleanup batch)
```bash
# Python, static
skylos python/pycauset --json > skylos.json
# Python, runtime (also gives test redundancy)
python -m pytest tests --ignore=tests/atlas --cov=python/pycauset --cov-context=test --cov-report=
python review/scripts/coverage_analysis.py .coverage functions   # never-executed functions
python review/scripts/coverage_analysis.py .coverage tests       # unique lines per test file
# C++, static
cppcheck --enable=unusedFunction --std=c++20 --language=c++ -Iinclude --quiet \
  src/core src/matrix src/vector src/compute src/math src/causet src/bindings src/bindings.cpp include
# C++, runtime: coverage build (Debug, --coverage, ~15 min, needs ~9 GB RAM for the big TUs),
# then run the Python suite AND demos AND gtests against it (see BASELINE.md), then:
gcovr -r . build/cov --filter src/ --filter include/ --exclude src/accelerators/ --json cppcov.json
python review/scripts/cpp_unexecuted.py cppcov.json
```
"Usage" means: the test suite, the demos, the doc snippets and the gtests. A
function none of those execute is a candidate. Before removing it, also check that
it isn't a public API someone would reasonably call (§5).

Snapshots of every report are in `review/deadcode/` (taken 2026-11-24 at `046c5ab`,
Python suite + demos, **without** gtests).

## 3. Headline numbers (2026-11-24)
- **Python:** 76% line coverage. **87 functions (~464 lines) never execute.**
  Two modules are 0% (`lazy_ufunc.py`, `interop.py`). Skylos: 13 static findings.
- **C++:** 35% line / 45% function coverage (template-inflated). **489 of 1,562
  source functions never execute.** 24 are also statically unreferenced (cppcheck ∩
  coverage).
- **`src/compute/StreamingManager.cpp`: 0% executed.** The C++ out-of-core tiling
  engine never runs in tests or demos. Either out-of-core works purely through mmap
  paging and this engine is dead weight, or the headline feature is untested.
  Resolving this is a Phase 3.5 priority.
- Structured types barely run: IdentityMatrix 3%, DiagonalMatrix 5%,
  SymmetricMatrix 7%, TriangularMatrix (non-bit) 11%, AutoSolver 22%.

### Runtime pass, session 9 (coverage build, whole new suite incl. atlas; gtests not included)
118 of 1,189 C++ source functions never executed. Triage:
- **Removed (dead):** native `__array__` on MatrixBase and VectorBase (shadowed by the Python
  export hook: a second export path), `_native.matmul` and `_native._get_numpy_export_max_bytes`
  (no callers), `get_storage_root` binding, the bool branch of `CpuSolver::elementwise_multiply`
  (the entry function's bitwise rule owns bool * bool; it was a per-element accessor loop).
- **Untested, now tested:** `+m`, `DenseMatrix.set_identity`, `DenseMatrix.random` (bool),
  `v.conjugate()`, writes into scaled vectors, typed accessors.
- **Kept, by design:** AutoSolver GPU routing and MemoryGovernor pinning (dormant CUDA hooks;
  pinning has gtests), Windows-only branches (IOAccelerator `#ifdef _WIN32`), generic
  fallbacks for operands `read_rows` cannot read (documented in Adding Operations §4),
  file-backed `discard` (RAM storage returns early by design; test gap, not dead).
- Command: `review/scripts/cpp_unexecuted.py` on a gcovr JSON from `build/cov` (run pytest
  with `-o pythonpath=<cov package>`).

## 4. Candidate tiers

### Tier A: remove now (unreferenced AND never executed, or clearly obsolete)
**Batch 1 done (session 1, 2026-11-24)** ✅: everything below except where marked.
Lessons: (1) a candidate flagged by tools can still have a live reader in the same
file (`g_constructing`, kept); (2) code used only by its own unit test is dead
(`load_matrix`, `load_vector`, `flush_async`, `promote_to_ram` removed with their tests);
(3) never use blind text substitution for removals (a duplicated line broke 47 tests
until reverted); use the AST/brace-matching helpers.

Python: `_internal/lazy_ufunc.py`; `_internal/interop.py` (`patch_interop`,
`_array_ufunc`); `ops._streaming_eigh`; unreachable code after `return` in
`ops.eigvals`; `_storage.StorageRegistry`, `tracked_temp_files`;
`streaming_manager.default_manager`; `io_observability.default_instance`;
`support_matrix.summarize`; unused vars from `skylos_python.txt`.
C++ (cppcheck ∩ coverage, 24): `WorkloadPartitioner.{hpp,cpp}`, `src/main.cpp`,
`AutoSolver::select_device{,_for_matrix}`, `CpuSolver::matmul_dense`,
`IOAccelerator::flush_async`, `ComputeContext compute_context_is_constructing`,
`SystemUtils get_available_ram/get_total_ram`, `LinearAlgebra is_triangular`,
`binding_warnings warn_with_category/warn_once`, `ObjectFactory::load_matrix/load_vector`
(check the persistence path first), `PersistentObject::promote_to_ram`.
**Not yet done:** `MemoryGovernor`'s pinning API is GPU infrastructure; it moves with
CUDA to `experimental/` rather than being deleted. `set_temporary_file` (never executed,
but wired into Runtime) is Tier B.

### Python runtime pass, session 9 (whole suite, coverage.py)
84% line coverage (76% at the start of the review); 27 functions never execute (87 before).
Removed: the NumPy-optional branches (NumPy is a dependency), causal_matrix's nested-list
coercion (now `np.asarray`), `ops._as_pycauset_vector`. Left, with a reason:
- `_internal/submatrix_view.py` + `_internal/dense_python.py`: BlockMatrix's sub-block views
  are a Python per-element matrix ("correctness-first, intentionally not optimized"). Native
  matrices have windows now (`m[r0:r1, c0:c1]` shares storage), so SubmatrixView over a
  native source could be a native window and `DensePythonMatrix` would go. Candidate for the
  BlockMatrix cleanup (a Python backend behind PyCauset calls, against the R1 rule).
- Dunder methods (`__repr__`, `__len__`, BlockMatrix `__add__`...) and `runtime._finalize`
  (atexit) are API or shutdown paths, not dead: test gaps.

### Tier B: referenced but never executed (decide: test it or delete it)
- `matrix_api.Matrix` pure-Python matrix implementation (~60 lines, reached from
  `pc.matrix`/`pc.zeros` fallback branches at `__init__.py:1319,1376,1532` that
  never fire) and the empty `pc.TriangularMatrix` shim.
- `lazy_allocation` dtype-less `zeros()` wrapper: 18 operator methods never run.
- `pc.divide`: public, never called by any test.
- `CpuSolver`: `gemm` (80 lines), `multiply_scalar` (36), several `matmul`
  type-combination branches, `batch_gemv`. (`eigvals_arnoldi` was rewritten on
  Spectra in session 3 and is now live and tested.)
- `StreamingManager.cpp` + `CpuComputeWorker` (see §3).
- All of `review/deadcode/cpp_never_executed.txt` and `py_never_executed.txt`,
  reviewed file by file during PLAN Phase 3. Each reviewer records keep/test/delete.

### Tier C: superseded paths (consolidate, then delete the loser)
- Two StreamingManagers (C++ vs `_internal/streaming_manager.py`).
- Operator semantics in pybind overloads *and* Python wrapper layers.
- Properties in C++ flags *and* `properties.py`.
- NumPy-fallback branches in `ops.py` next to native kernels (F-011).
- `ComputeWorker` / `ComputeWorkerExtensionTemplate.hpp` "how to add an op"
  scaffolding, if StreamingManager goes.

### Tier D: unwanted surface (maintainer decides; see §5)

## 5. Questions for the creative director (surface decisions)
These are the biggest levers: every dtype or structure we drop deletes template
code across ~40 C++ classes and their bindings.
1. **Dtypes for R1.** Today 16 dtypes: bit/bool, int8/16/32/64, uint8/16/32/64,
   float16/32/64, complex16/32/64 (complex16 is hand-written). Which does causal-set
   work actually need?
2. **Structures for R1.** Dense, triangular, bit, symmetric/antisymmetric,
   diagonal, identity, unit vector, block matrices, lazy expressions.
3. **Rarely used features:** `precision_mode`, memory hints (`AccessPattern`,
   `MemoryHint`), IO traces (`last_io_trace`, `clear_io_traces`, streaming
   thresholds), `compute_k`/`compute_k_matrix`, `eigvals_skew`/`eig_skew`,
   `eigvals_arnoldi`, `convert_file`, the npz/npy helpers, all six `bitwise_*`.

Record answers here with a date. Anything cut is removed completely (code, tests,
docs, plans).

**Answers (maintainer, 2026-11-24):** keep **all 16 dtypes** (under-promotion is the
point; int64 is the ceiling). Keep `eigvals_skew`, `eig_skew` and `eigvals_arnoldi`;
their never-executed C++ code moves from "candidate" to **"must be tested"**. Defer
and remove `precision_mode` (+ set/get). Structures: judged one by one in Phase 3.
Other rarely used features: tech lead proposes per feature in Phase 3.

## 6. Removal procedure (for agents)
1. Pick one tier and one area. Small batches; one commit per logical removal.
2. Grep for the symbol across `src include python tests benchmarks tools demos
   documentation` (including docs and plans).
3. Delete the code **and** its tests, docs pages, `__all__` entries, `.pyi` lines and
   plan references.
4. Build, then run the suite (`pytest -q`) and the gtests. Any failure means it
   wasn't dead: revert, record why in the candidate list.
5. Note the removal in LOG.md; tick it in this file.
6. Re-run the §2 pipeline after each area to refresh the snapshots.

## Session 9 removals (scripts, tools, public surface)
- [x] benchmarks/bench_coverage.py, bench_structures.py (superseded by the atlas / timing)
- [x] tools/stress_100gb_matrix.py, macos_hang_diagnose.py, check_native_exports.py,
      audit_public_surface.py (now `test_every_public_name_has_a_doc_page`)
- [x] tests/stability/ (FloatMatrix; `test_stress.py` covers it), empty tests/physics/
- [x] `pc.seed` (nothing read it), the `_debug_resolve_promotion` Python wrapper
- [x] vis `to_embedding` hook (no R1 spacetime defines it)
- [x] C++: every stdout / stderr print outside the parked CUDA hooks, the
      `PYCAUSET_DEBUG_PERSISTENT_CLOSE` switch, commented-out debug blocks (F-109)
- [x] `DenseMatrix` member functions `submatrix`, `qr`, `lu`, `eigh`, `eigvalsh`, `eig`, `eigvals`
      (float64-only predecessors of the engine operations; no caller left), ~180 lines
- [x] `MemoryGovernor::should_use_direct_path` (was `can_fit_in_ram` under another name);
      its third caller, a RAM check on NumPy import, refused arrays that would have been
      file-backed anyway (F-114).
- [x] Memory eviction (F-120): `MemoryGovernor::evict_until_fits` and `touch`,
      `PersistentObject::spill_to_disk` and `touch`, `MatrixBase::spill_to_disk(filename)`,
      the EvictionLogic / ManualSpill gtests.
- [x] Storage ownership (F-123): `MemoryMapper::unmap/map_all/map_region/unmap_region`,
      `pin_region/unpin_region`, `is_pinned_`, the Windows VirtualAlloc/VirtualFree branches;
      `MemoryGovernor::register_object/unregister_object/update_size/request_ram/
      get_tracked_ram_usage` and the LRU structures; `PersistentObject::ensure_own_mapping`,
      `StorageState`, `is_temporary_` and the constructor parameter; `copy_storage`'s
      filesystem branch; `pc.keep_temp_files` and its doc page.

## C++ coverage, session 9 (late)
Full pytest suite + demos against a `--coverage -O0` build (`review/deadcode/cpp_never_executed.txt`,
regenerated): **194 of 1,234 source functions never execute** (489 of 1,562 at the start of the
review); StreamingManager is no longer in the list. What is left, by kind:
- Dormant GPU (F-116): AutoSolver (27), ComputeContext (11), the pinned-memory budget in
  MemoryGovernor (9), ComputeDevice's GPU hooks. Goes with the CUDA decision.
- Reachable fallbacks a test does not hit: the scalar (non-AVX2) element-wise kernels, the
  generic per-element scalar path (`run_virtual`, the atlas's "generic" class, 0 cells), the
  integer true-divide instantiations of `binary_op_impl` (integer division promotes first).
- Interface members (virtual `multiply_scalar(int64_t)` / `set_element_double` overrides) and
  Python-reachable bindings no test calls (`inverse`, `matmul`, `eigvalsh` methods, vector
  `__radd__` / `__rmul__` / `__or__`): test gaps, not dead code.
- complex_float16 classes and Float16 conversions: partly untested paths of a supported dtype.
No new removals from this pass; the clearly dead code went in earlier passes (Tier A, F-120, F-123).
- [x] StreamingManager, ComputeWorker, CpuComputeWorker, `CpuSolver::gemm`, the
      CpuWorkerContract gtest, `streaming.*` labels and the trace's `streamed` (F-135); Windows
      `EnablePrivilege` / `SetFileValidData`; matmul's no-op RAM check.

## Session 11 coverage pass (PLAN 4.1, Tiers B–D closed)
Python (coverage.py, whole suite): 14 public functions never ran. `block_add` / `block_sub` /
`block_mul` / `block_div` duplicated the BlockMatrix operators: removed. The rest are tested
(`test_phase_4_1_public_methods_the_coverage_run_found_unexecuted`,
`test_block_matrix_transpose_and_thunk_indexing`).

C++ (`--coverage -O0`, whole suite incl. atlas + demos, no gtests): **91 of 1,412 source
functions never execute** (194 of 1,234 in session 9); merged over template instantiations,
90% of executable lines and 94% of functions run (`review/deadcode/cpp_coverage_by_file.txt`;
the 35% / 45% of §3 counted every instantiation's lines). Triage of the 91:
- **Removed (no caller anywhere):** `PersistentObject::copy_storage` (its binding went with
  F-129), `MemoryMapper::flush` (both overloads) and `msync_range` (saves fsync the container
  from Python; nothing synced through the mapping any more), `SystemUtils` (its one function,
  `get_home_directory`, served the GPU code that moved to experimental/cuda). The storage guide
  claimed save() msyncs: corrected.
- **Untested, now tested** (`test_phase_4_1_engine_paths_the_cpp_coverage_run_found_unexecuted`):
  uint64 scalars (a Python int past int64), `is_temporary`, `hint` / `MemoryHint` (+ strided),
  `m[...]`, vector `set` / `transpose`, `DiagonalMatrix.get_diagonal`, `_physical_cores`, an
  integer structured matrix times a complex vector (the zgemv row-block path), float32 and
  complex64 `lstsq` (sgelsd / cgelsd).
- **Kept, by design:** the plain loops beside AVX2 copies (element-wise kernels, `minmax_span`,
  `row_axpy`: they run on CPUs without AVX2 and under MSVC); MemoryGovernor's pinning budget
  (used by experimental/cuda; gtested); `IOAccelerator::process_hint` (gtested; now also from
  Python); overflow checks that a test would need 2^63 counts to reach
  (`checked_add_int64`); kernel-contract `throw`s; the generic accessor fallbacks for operands
  `read_rows` cannot read (`run_virtual`, CpuIterative's dense copy).
- **Interface members:** the virtual `set_element_double` / `multiply_scalar(double|int64)` /
  `transpose` overrides of bool / double classes the typed paths no longer call. They are the
  MatrixBase interface; deleting them belongs to an interface slimming, not to dead code.
Snapshot: `review/deadcode/cpp_never_executed.txt` (taken before the removals above).
