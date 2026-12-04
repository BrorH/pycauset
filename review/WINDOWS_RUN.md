# Windows run (session 11, Windows agent)

Machine: Windows 11 Home (10.0.26300), Intel i9-10850K (10 cores / 20 threads, AVX2, no
AVX-512), 32 GB, NTFS. Python 3.12.10, NumPy 2.4.0, CMake + Ninja.
Compilers: MSVC 19.44 (VS 2022 Build Tools 17.14) and clang-cl 22.1.3 (VS 2026 Build Tools 18.9).
Branch: `windows-testing` (from `ccr-feb64628-umkvcy`; `9215f539` merged in).

## 0. Status: done

- **MSVC builds**, no errors, no warnings (section 1: a portable `int128` replaced `__int128`).
  clang-cl builds too, with no flags or extra libraries.
- Tests on the **MSVC build**, `pytest tests/engine tests/blockmatrix` one process per file:
  **6,845 passed, 7 skipped, 0 failed**; `PYCAUSET_LAZY=0 pytest tests/engine`: **6,743 passed,
  37 skipped, 0 failed**. ctest `Int128Tests` passes on MSVC and clang-cl. (At the start: no
  MSVC build at all; on a clang-cl stand-in 31 failures and segfaults.)
- `benchmarks/parity.py` on MSVC, three runs: **11 of 12 at parity**; `save` 0.82-0.97x
  (section 5). At the start (clang-cl): 9 of 12, `solve` 0.72x, `import` 0.73x, `save` 0.48-0.67x.
- The Windows wheel repair step exists and was tested (section 6).

## 1. `__int128` and the other compile errors

- `include/pycauset/core/Int128.hpp`: `pycauset::int128` / `uint128` and `add_overflow` /
  `mul_overflow`. GCC / Clang on Linux / macOS: `__int128` and the builtins, unchanged. MSVC and
  clang-cl: a two-word two's-complement type with the operators the engine uses (constexpr;
  `_umul128` / `_udiv128` at run time), 8-byte aligned. Every `__int128` site and
  `__builtin_*_overflow` call (ValueBounds, Reductions, LinearAlgebra, ScalarOps, CpuMatmul,
  bind_core, element_conversion, the two headers) uses it.
- Why clang-cl does not use its own `__int128`: the MSVC STL headers are under
  `#pragma pack(_CRT_PACKING)` (8), so an `__int128` inside an STL type is 8-aligned while Clang
  loads it with 16-byte aligned moves (`alignof(std::optional<IntRange>) == 8`): access violations
  in every integer op through value bounds.
- Checked: 2,000,000 random and edge-case operations against native `__int128` (clang-cl) and on
  MSVC's intrinsic paths, no mismatch; `tests/test_int128.cpp` keeps 300,000 of them in ctest
  (against `__int128` where the compiler has it: the Linux CI).
- `ScalarOps.cpp` `pack_as`: Clang (clang-cl; Apple Clang likely too) checked the bool-only
  branches for every dtype (inside nested generic lambdas they named only the outer lambda's
  type). `dependent_on(st, src)` defers them.

## 2. Windows-only bugs fixed

| What | Where | Symptom |
|---|---|---|
| Per-DLL copies of process-wide state: `lazy_enabled()`, `derived_cache::hits/stores/enabled()` (statics of inline header functions) | `core/ProcessState.cpp` (new), `ScalarUtils.hpp`, `DerivedCache.hpp` | `_set_lazy(False)` and the derived-cache switch reached the bindings' copy only. ELF merges them, Windows does not. |
| The same for `MemoryMapper::next_version()` | `MemoryMapper.hpp/.cpp` | Versions bumped in the bindings could repeat the core's (the derived cache's invariant). |
| `access_counter::g_enabled / g_count`: DLL data without `dllimport` | `AccessCounter.hpp` | The extension did not link. |
| `is_std_complex_v` specializations without `inline` | `CpuKernelsCommon.hpp` | Duplicate symbols (an ODR violation GCC tolerates). |
| The bindings call OpenBLAS but did not link it; BLAS declared without `dllimport` | `CMakeLists.txt`, `Blas.hpp` | Link errors; `_blas_info()['path']` named the .pyd (a thunk's address). |
| Saving over a file a loaded object maps | `_internal/fs.py` (new), `persistence.py` | `PermissionError [WinError 5]`: FILE_SHARE_DELETE allows delete / rename of a mapped file, not replacing one. POSIX-semantics rename (`FileRenameInfoEx`) as the fallback, still atomic. Test: `tests/engine/test_file_replace.py`. |
| DLL search path | `_internal/native.py` | scipy-openblas64's directory added. |
| clang-cl flags | `CMakeLists.txt` | `-fopenmp-simd` ignored (now `/clang:`), `/MP` warned per file. googletest 1.14 vs Clang 21+ `-Wcharacter-conversion` under `-Werror`. |
| Windows wheels | `publish.yml`, `tools/repair_windows_wheel.py` (new) | No repair step: no `libscipy_openblas64_.dll` in the wheel. |
| Lambdas nested in generic lambdas, typed by their aliases (session 11, found by CI) | `CompareKernels.hpp`, `ScalarOps.cpp` (`widened_dense_kernel`), `CpuSolver.cpp` | MSVC resolved the outer lambda's `T` / `using R = ...` from another instantiation: a compile error (C2664) in the scalar comparisons, and wrong values (int8 * 70000 into int32 computed through 16 bits) in the widened scalar ops. Rule (CLAUDE.md): `auto` parameters, or a function template. |
| A tile loop inside the dtype and operator lambdas of `compare_kernels` (found by CI) | `CompareKernels.hpp` (`compare_same_tiles`) | The VS 18 compilers (MSVC 14.51 locally, 14.52 on CI's runner) crashed on it (C1001, `msc1.cpp`); VS 2022's 19.44 compiled it. The loop is a function template with the dtype as its parameter. A second build directory with the VS 18 toolset (`build/win_msvc18`) reproduces CI's compiler. |
| A variable named `small` (session 11, found by CI) | `Float16.hpp` (`float_to_half_bits`), `LinearAlgebra.cpp` | The Windows SDK's rpcndr.h defines `small` as `char` (and `near` / `far` as nothing): C2628 in every unit that includes it after Float16.hpp. Rule (CLAUDE.md): not as identifiers. |
| Tests / docs | test_doc_snippets, test_regressions, test_derived_cache, test_typing, two docs pages | cp1252 reads; `np.longdouble` is float64 under MSVC; `resource` is POSIX-only; truncating a mapped file; `/dev/null`; a `D:\` example path. |

## 3. Not Windows-only, fixed here too

- **`gen_stub.py`**: Python 3.13 dedents docstrings when it compiles them, 3.12 does not; the
  stub check failed on 3.12 (the CI's version). The generator now produces 3.13's form on every
  version (the committed stub regenerates unchanged on 3.12).
- **NumPy export held the GIL for its copy**; it is released now (and the copy is parallel).

## 4. Speed changes (measured on this machine)

- **OpenBLAS threads = physical cores** (`blas_threads()`, ParallelUtils): the engine's own pool
  keeps every logical CPU, OpenBLAS gets the physical cores unless the user sets a count
  (`set_num_threads`, `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`: then that count for both). Set
  once at import and by `set_num_threads` only (PLAN 6.2's rule kept: no per-call changes;
  scipy-openblas64 does not export `openblas_set_num_threads_local`). Scaling measured, time
  relative to each op's best count:

  | op | 6 threads | 10 | 20 (old default) |
  |---|---|---|---|
  | matmul 1024 / 2048 / 4096 | 1.28 / 1.13 / 1.11 | 1.02 / 1.09 / 1.07 | 1.23 / 1.13 / 1.17 |
  | solve 512 / 1024 / 2048 | 1.37 / 1.00 / 1.00 | 2.43 / 1.53 / 1.07 | 6.08 / 3.18 / 1.71 |
  | det 1024, inv 1024, eigh 1024 | 1.00, 1.00, 1.00 | 1.36, 1.07, 1.08 | 3.07, 1.85, 1.52 |
  | engine: C @ C 3000, sum int32 | 1.99, 1.59 | 1.20, 1.04 | 1.00, 1.04 |

  Small LAPACK problems would gain from fewer threads still (solve 512 is best at 2), which needs
  a per-call count: not possible safely without OpenBLAS's thread-local setter.
- **MSVC AVX2 path counts**: MSVC has no per-function `target`, so `add_bits_avx2` was compiled
  out; now written with intrinsics for MSVC. `C @ C` n = 3000: 89.7 -> 17.6 ms (clang-cl 15.0).
  The other `target("avx2")` loops (element-wise, triangular axpy) measured no gain over MSVC's
  SSE2 code (memory-bound), so they stay compiled out there:

  | op (2048^2) | MSVC ms | clang-cl ms | NumPy ms |
  |---|---|---|---|
  | add int32 / float64 | 3.65 / 5.81 | 4.88 / 5.59 | 5.08 / 8.31 |
  | mul int8 | 9.50 | 9.65 | 2.29 |
  | triangular int32 @ (1500) | 28.97 | 31.03 | |

  (`mul int8` is slower than NumPy on both: value bounds widen int8 * int8 to int16, NumPy wraps
  in int8. Not Windows-specific.)
- **ParallelCopy** (memory-bound copies on ~1 worker per 2 MiB): export and import of float64

  | MiB | 2 | 8 | 16 | 32 | 128 |
  |---|---|---|---|---|---|
  | export vs NumPy copy | 0.97x | 1.57x | 1.87x | 1.57x | 1.50x |
  | import vs NumPy copy | 0.98x | 1.55x | 1.84x | 1.58x | 1.53x |

  All 20 workers on an 8 MiB copy were 1.8x slower than 4 (first-touch page faults contend).
- **pc.save opens its staging file once** (the engine writes the payload through Python's handle,
  positioned writes): four opens cost half the save. vs `np.save` + fsync: 2 MiB 0.71x, 8 MiB
  0.90x, 32 MiB 0.95x. The rest is the atomic rename.

## 5. `benchmarks/parity.py` (MSVC build, three runs)

| op | runs | at the start (clang-cl) |
|---|---|---|
| matmul | 1.05x 1.03x 1.02x | 1.04-1.07x |
| solve | 1.62x 1.70x 1.62x | 0.70-0.76x |
| inv | 1.89x 1.85x 1.78x | 0.97-0.99x |
| dot | 1.82x 1.50x 1.98x | 1.63-2.51x |
| add | 1.10x 1.27x 1.00x | 0.97-1.11x |
| multiply | 1.19x 1.23x 1.17x | 1.05-1.17x |
| determinant | 2.64x 2.48x 2.74x | 1.07-1.10x |
| eigh | 1.48x 1.49x 1.48x | 1.06-1.07x |
| export | 1.35x 1.53x 1.50x | 0.96-0.99x |
| import | 1.71x 1.49x 1.47x | 0.72-0.74x |
| save | 0.85x 0.97x 0.82x | 0.48-0.67x |
| load+sum | 1.13x 1.13x 1.14x | 1.05-1.10x |

## 6. The three Windows installs (each in a fresh venv, MSVC, the full suite against it)

| Install | Was | Now |
|---|---|---|
| `pip install ".[test]"` (the CI test job's step), tests with `-o pythonpath=` | **import failed**: `DLL load failed while importing _pycauset` (scipy-openblas64 is a build requirement only; nothing shipped its DLL) | CMake installs the DLL into `pycauset/libs`: 6,845 passed after the two test fixes below |
| wheel (`pip wheel .` + `tools/repair_windows_wheel.py`, publish.yml's path) | worked, but would carry OpenBLAS twice (21 MB) once the install above ships it | the repair drops the unmangled copy; delvewheel vendors `pycauset.libs/libscipy_openblas64_-<hash>.dll` + `msvcp140-<hash>.dll`; the CI smoke test and 6,842 tests pass |
| editable (`pip install -e .`, `tools/build.ps1`'s default) | **import failed** (the Python files run from the source tree, the DLLs sit in site-packages: off the DLL search path) | `native.py` also adds the directory the extension is loaded from: 6,842 passed |

Found by running CI's steps (not Windows-only):
- `tests/engine/test_typing.py` put the checkout's `python/` first on the subprocesses' path; in
  CI (installed package, no extension in `python/`) their import failed on every OS. They use
  the pycauset the test run imported now.
- **NumPy 2.5 changed SVD on infinities**: `np.linalg.svd / matrix_rank / pinv / norm(2)` of a
  matrix with an inf raise `LinAlgError("SVD did not converge")` (2.4: nan values, rank 0). CI
  installs the newest NumPy, so `test_svd_family_takes_infinities_as_numpy` failed there; it now
  compares with NumPy only where NumPy does not raise. **Open (maintainer):** follow 2.5 and
  raise, or keep the nan results.

**For Linux / macOS (not checked here, likely the same):** the Linux RUNPATH holds `$ORIGIN` and
scipy-openblas64's directory *in the build environment*; pip's isolated build environment is
deleted after the build, so a `pip install .` (the CI test job, an sdist install) probably cannot
find `libscipy_openblas64_.so` at run time either. The same fix: install the library beside the
core (`$ORIGIN`), and on macOS check the install name.

## 7. Checked, nothing to change

- scipy-openblas64's Windows layout (`lib/libscipy_openblas64_.lib` + `.dll`, as CMake assumes);
  ILP64 (`USE64BITINT`); `int64_t` vs `blasint` (`long long`).
- MSVC and `#pragma omp simd` without `/openmp`: no warning.
- Generational block saves: overwrite with and without the old snapshot loaded; the old tree is
  deleted while mapped (POSIX delete semantics); test added.
- GIL release: matmul, path counts, element-wise, scalar, sum, import, inv, det, solve, save.
- Not testable here: AVX-512 VPOPCNTDQ (no AVX-512 on this CPU).
