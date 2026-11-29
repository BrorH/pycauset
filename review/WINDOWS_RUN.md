# Windows run (session 11, Windows agent)

Machine: Windows 11 Home (10.0.26300), Intel i9-10850K (10 cores / 20 threads, AVX2, no
AVX-512), 32 GB, NTFS. Python 3.12.10, NumPy 2.4.0, CMake + Ninja.
Compilers: MSVC 19.44 (VS 2022 Build Tools 17.14) and clang-cl 22.1.3 (VS 2026 Build Tools 18.9).
Branch: `windows-testing`, based on `ccr-feb64628-umkvcy` at `48d9bce7`.

## 0. Summary

- **MSVC does not build** (`__int128`, section 1; reported, not rewritten). Everything below ran
  on a **clang-cl** build (`/clang:-fmax-type-align=8`, see 1b) plus one local, uncommitted
  workaround in `ScalarOps.cpp` (section 2).
- Tests, `pytest tests/engine tests/blockmatrix`, one process per file: **6,842 passed, 7
  skipped, 2 failed** (both `test_typing`: the stub is Python-version dependent, section 4).
  `PYCAUSET_LAZY=0 pytest tests/engine`: 6,740 passed, 37 skipped, the same 2 failed.
  Before this branch's fixes: 31 failures (same build); without the align flag, integer ops
  through value bounds segfault (1b).
- Fixed on this branch (Windows-only, section 3): four DLL-boundary bugs (state duplicated per
  DLL, data symbols, BLAS imports, the bindings' BLAS link), saving over a loaded file
  (FILE_SHARE_DELETE was not enough), an ODR bug in a header, clang-cl build flags, the Windows
  wheel repair step, and Windows assumptions in tests and docs.
- Checked and fine: the generational block saves, the GIL release (except the NumPy export copy,
  section 5), scipy-openblas64's Windows layout and DLL search path, MSVC and `#pragma omp simd`.
- `benchmarks/parity.py`: 9 of 12 at parity; `solve`, `import`, `save` below (section 6).

## 1. MSVC does not compile: `__int128` (reported, not rewritten)

MSVC has no `__int128` (C4235) and no `__builtin_add_overflow` / `__builtin_mul_overflow`.
These files are still being changed on the main line, so this branch leaves them alone; the list
is for one portable replacement across the codebase.

8 of 43 objects fail; every other error in them follows from these lines (the C2039 `lo`/`hi`/`i`
"not a member" errors are the struct fields declared with `__int128`). `bind_matrix.cpp` and
`bind_vector.cpp` fail only through the headers.

Failed objects: `bind_core.cpp`, `bind_matrix.cpp`, `bind_vector.cpp`, `CpuMatmul.cpp`,
`LinearAlgebra.cpp`, `Reductions.cpp`, `ScalarOps.cpp`, `ValueBounds.cpp`.

`__int128` / `unsigned __int128` sites (grep, so it includes lines past MSVC's 100-error cap):

| File | Lines |
|---|---|
| `include/pycauset/math/Reductions.hpp` | 23 (`ReductionValue::i`) |
| `include/pycauset/math/ValueBounds.hpp` | 23 (`IntRange::lo, hi`) |
| `src/bindings/element_conversion.hpp` | 100-106 (`int128_to_py`) |
| `src/bindings/bind_core.cpp` | 60-72 (`int128_digits`, `int128_parse`: save/load) |
| `src/compute/cpu/CpuMatmul.cpp` | 90-97, 315-341, 616, 647, 665 |
| `src/math/LinearAlgebra.cpp` | 293-306, 851, 946, 1021-1028, 1080-1098 |
| `src/math/Reductions.cpp` | 32-95, 172, 258-321, 383-388, 555-557, 577, 605, 628 |
| `src/math/ScalarOps.cpp` | 801-816 |
| `src/math/ValueBounds.cpp` | 20-38, 71, 82-92 |

GCC builtins on `__int128` (also missing on MSVC):
- `__builtin_add_overflow`: `CpuMatmul.cpp:92`, `CpuMatmul.cpp:333`, `Reductions.cpp:34`
- `__builtin_mul_overflow`: `ValueBounds.cpp:84`

Warnings that come from the same thing (C4508, "function should return a value"):
`bind_core.cpp:73`, `ValueBounds.cpp:36-38` (the `constexpr __int128` helpers).

Operations the replacement needs: construction from int64 / uint64, `+ - *` (64x64 -> 128
exact), unary `-`, `/` (Reductions.cpp:274, `n*(n+1)/2`), `<<` (ValueBounds.cpp:20, 36-38),
comparisons, `std::clamp`, checked add / mul, conversion to int64 / uint64 / double, decimal
digits to / from string (save/load), and `std::vector<int128>`. clang-cl has `__int128` and
needs `clang_rt.builtins-x86_64.lib` for 128-bit division.

Full MSVC log: not committed (one `cmake --build build/win_msvc -- -k 0`).

### 1b. clang-cl is not a stop-gap for `__int128` (miscompiles with the MSVC STL)

clang-cl compiles `__int128`, but the MSVC STL headers are under `#pragma pack(_CRT_PACKING)` (8),
so an `__int128` inside an STL type is laid out 8-aligned while Clang's code still loads it with
16-byte aligned SSE moves. Measured with clang-cl 22.1.3: `alignof(IntRange) == 16`, but
`alignof(std::optional<IntRange>) == 8` (size 40). The result is an access violation (`movaps`
from an 8-aligned stack slot) in `dispatch_matmul` -> `int_range` / `range_mul` for every integer
matmul / matvec that goes through value bounds (`(C + C.T) @ int32 vector`, block matmul of
integer leaves). `/clang:-fmax-type-align=8` works around it, which is how this branch's test
run was built; MSVC itself has no `__int128` at all. A portable replacement built from two
`uint64_t` (8-aligned) avoids both.

## 2. Not `__int128`, also for the main line: Clang rejects `pack_as` (`ScalarOps.cpp:1298`)

Clang (clang-cl here; Apple Clang on macOS will most likely do the same) fails in `pack_as`:
`cannot initialize a variable of type 'const uint64_t *' with an rvalue of type 'const float *'`
and `no member named 'stride_bytes' in DenseMatrix<int>`, lines 1298-1299, 1317-1318, 1329.
The branches are `if constexpr (S == TRIANGULAR && std::is_same_v<T, bool>)` inside the inner
generic lambda (`visit_structure`), but `src` depends only on the outer lambda's `T`: once the
outer lambda is instantiated, `src.data()` is not dependent and Clang checks it for every `T`
(GCC defers). Fix: make `src` depend on `st` in the inner lambda, or move the branches into a
function template of `<S, T>`. The test build used this local, uncommitted patch:

```cpp
// at the top of the inner lambda, then srcd instead of src in the three packed branches
const auto& srcd = *static_cast<std::conditional_t<sizeof(st) != 0,
    const std::remove_reference_t<decltype(src)>*, void>>(&src);
```

## 3. Fixed on this branch

| What | Where | Symptom on Windows |
|---|---|---|
| Per-DLL copies of process-wide state: `lazy_enabled()`, `derived_cache::hits/stores/enabled()` (function-local statics of inline header functions) | `core/ProcessState.cpp` (new), `ScalarUtils.hpp`, `DerivedCache.hpp` | `_set_lazy(False)` and `_set_derived_cache` reached the bindings' copy only: lazy stayed on, cache counters read 0 (12 test failures). ELF merges them, Windows does not. |
| The same for `MemoryMapper::next_version()` | `MemoryMapper.hpp/.cpp` | Versions bumped in the bindings would repeat the core's (the "a version never repeats across storages" invariant of the derived cache). |
| `access_counter::g_enabled / g_count`: data exported from the DLL without `dllimport` | `AccessCounter.hpp` (`PYCAUSET_CORE_DATA`) | `_pycauset.pyd` did not link (WINDOWS_EXPORT_ALL_SYMBOLS exports functions, not data). |
| `is_std_complex_v` explicit specializations without `inline` | `CpuKernelsCommon.hpp` | Duplicate symbols at link (an ODR violation GCC tolerates through weak symbols). |
| The bindings call OpenBLAS (`_blas_info`) but did not link it | `CMakeLists.txt` | Unresolved `scipy_openblas_get_config64_` at link. |
| BLAS declared without `dllimport` | `Blas.hpp` | `&scipy_openblas_get_config64_` was a jump thunk inside `_pycauset.pyd`: `_blas_info()['path']` named the .pyd, and the three BLAS-thread tests loaded the wrong DLL. Calls also skip a jump now. |
| Saving over a file a loaded object maps | `_internal/fs.py` (new), `persistence.py` | `PermissionError [WinError 5]` from `os.replace`: FILE_SHARE_DELETE lets the mapped file be deleted or renamed, not replaced. Fallback: a POSIX-semantics rename (`FileRenameInfoEx`, REPLACE_IF_EXISTS + POSIX_SEMANTICS; Windows 10 1709+, NTFS), atomic; the loaded object keeps its snapshot. Test: `tests/engine/test_file_replace.py`. |
| DLL search path for a development build | `_internal/native.py` | (scipy_openblas64 adds its directory on import too; now explicit.) |
| clang-cl flags | `CMakeLists.txt` | `-fopenmp-simd` was ignored by clang-cl (now `/clang:-fopenmp-simd`); `/MP` warned on every file (now cl only). |
| Windows wheel repair | `publish.yml`, `tools/repair_windows_wheel.py` (new) | There was none: a Windows wheel would ship without `libscipy_openblas64_.dll`. delvewheel now vendors it (section 7). |
| Tests / docs | `test_doc_snippets.py`, `test_regressions.py`, `test_derived_cache.py`, two docs pages | Docs read as cp1252; `np.longdouble` is float64 under MSVC (a stored dtype, so "must reject" cases are skipped there); `resource` is POSIX-only (psutil's peak working set); a test truncated a mapped file (`write_bytes`; now patched in place); docs set the backing dir to `D:\pycauset_tmp`. |

## 4. Open, not Windows-specific

- **`test_typing` (2 failures) depends on the Python version.** The committed `__init__.pyi` was
  generated on Python 3.13+, which dedents docstrings at compile time; on 3.12 (this machine, and
  the CI matrix's version) docstrings of Python functions attached to native classes keep their
  indentation and `gen_stub.py --check` reports the stub out of date (40 lines, indentation of
  docstring continuation lines only). Fix in `tools/gen_stub.py`: `inspect.cleandoc` every
  docstring in the stub's AST before `ast.unparse`.
- **NumPy export holds the GIL for its copy** (`bind_matrix.cpp:175`, the plain dense path's
  `memcpy`; also the complex_float16 loop): 9 ms for a 2500^2 float64, 45 ms for 5000^2, with
  every other Python thread stopped. The bool path already releases it.
- MemoryMapper.cpp's FILE_SHARE_DELETE comment says it fixed `os.replace`: it fixed delete and
  rename of a mapped file, not rename onto one (section 3).

## 5. Checks of the to-do list

- **scipy-openblas64 on Windows** (ONE_OPENBLAS item 1): the wheel's `lib/` holds
  `libscipy_openblas64_.lib` and `libscipy_openblas64_.dll`, as CMake assumes. `int64_t` vs
  `blasint` (`long long`): same size, fine. Loaded library: `OpenBLAS 0.3.34.481.3 USE64BITINT
  DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24`.
- **MSVC and `#pragma omp simd`** without `/openmp`: no C4068 warning in the MSVC build (the
  objects that compiled). The only MSVC warnings are C4508 from the `__int128` helpers.
- **FILE_SHARE_DELETE**: deleting and renaming a mapped file works; replacing one did not (fixed).
- **Generational block saves**: an overwrite with nothing loaded and an overwrite while the old
  snapshot is loaded both work; the loaded object keeps reading the old values (its files are
  deleted under POSIX delete semantics) and the old tree is gone afterwards. Test added.
- **GIL release** (a main-thread counter running while the op runs in another thread): released
  for matmul, `C @ C` path counts, element-wise, scalar ops, `sum`, import of a matrix and of a
  20M vector, `inv`, `det`, `solve`, `save`. Held: the NumPy export copy (section 4).
- **AVX2 loops**: under MSVC the `target("avx2")` copies are compiled out (`avx2_binary` is the
  plain loop at the SSE2 baseline; `row_axpy_avx2` and `add_bits_avx2` do not exist), so an
  MSVC wheel runs those loops at SSE2 speed (no 32-bit lane multiply, no 4-wide FMA). clang-cl
  defines `__clang__` and keeps the AVX2 copies, chosen at run time (`cpu_has_avx2` has an MSVC
  CPUID branch, `os_saves_xstate` included). The AVX2 path passes the suite here (clang-cl on an
  AVX2 CPU); the MSVC plain-loop path could not run (no MSVC build).
  For MSVC: the AVX2 variants need their own source file compiled with `/arch:AVX2` (MSVC has no
  per-function target), or the wheels built with clang-cl. AVX-512 VPOPCNTDQ: not testable here.
- **`require_blas_dims`** (ONE_OPENBLAS item 4): ILP64 confirmed on Windows (`USE64BITINT`).

## 6. `benchmarks/parity.py` (clang-cl build, three runs)

| op | run 1 | run 2 | run 3 | Linux (session 10) |
|---|---|---|---|---|
| matmul | 1.07x | 1.05x | 1.04x | 0.84-1.2x |
| solve | **0.72x** | **0.70x** | **0.76x** | (1.7x, older log) |
| inv | 0.99x | 0.99x | 0.97x | |
| dot | 2.51x | 2.45x | 1.63x | 0.40x |
| add | 1.11x | 0.99x | 0.97x | |
| multiply | 1.17x | 1.07x | 1.05x | |
| determinant | 1.10x | 1.07x | 1.07x | |
| eigh | 1.06x | 1.07x | 1.06x | |
| export | 0.96x | 0.99x | 0.98x | |
| import | **0.74x** | **0.73x** | **0.72x** | 2.2x |
| save | **0.67x** | **0.61x** | **0.48x** | 0.67-0.81x |
| load+sum | 1.10x | 1.05x | 1.06x | |

- **solve**: the thread count. `getrf` at n = 1024 on this 10-core / 20-thread CPU: 16.7 ms at 1
  thread, 8.6 ms at 4, 9.4 at 8, 11.0 at 10, 23.5 at 20 (the default: the budget is the logical
  CPU count, NumPy's OpenBLAS default too; NumPy's solve 18 ms). Not a Windows bug; a budget of
  physical cores, or fewer threads for LAPACK at this size, would make it ~2x NumPy here. The
  single-count policy (PLAN 6.2, no per-call changes) is the maintainer's call.
- **import**: 1.55 ms against NumPy's 1.27 ms copy (1024^2 float64). Linux's 2.2x relies on
  transparent huge pages, which Windows lacks (large pages need a privilege).
- **save**: the crash-safe write; `FlushFileBuffers` is slower than Linux's fsync and varies.

## 7. Windows wheel (tested locally with clang-cl; CI uses MSVC, so it waits for section 1)

`pip wheel .` gives `pycauset/_pycauset.pyd` + `pycauset/libs/pycauset_core.dll` and no BLAS.
`python tools/repair_windows_wheel.py <wheel> <dest>` (what `CIBW_REPAIR_WHEEL_COMMAND_WINDOWS`
now runs) adds `pycauset.libs/libscipy_openblas64_-<hash>.dll` and `msvcp140-<hash>.dll` and
patches `__init__.py`. In a fresh venv without scipy-openblas64, from a directory outside the
repository, the CI smoke test (`CIBW_TEST_COMMAND`) passes and `_blas_info()['path']` is the
vendored DLL.

## 8. How the test build was made

```
vcvars64 (VS 2026 Build Tools) ; PATH += VC\Tools\Llvm\x64\bin
cmake -S . -B build/win_clangcl_a8 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=clang-cl -DCMAKE_C_COMPILER=clang-cl \
  "-DCMAKE_CXX_FLAGS=/DWIN32 /D_WINDOWS /EHsc /clang:-fmax-type-align=8" \
  -DCMAKE_SHARED_LINKER_FLAGS="/LIBPATH:<Llvm>\lib\clang\22\lib\windows clang_rt.builtins-x86_64.lib" (same for MODULE)
cp build/win_clangcl_a8/{_pycauset.pyd,pycauset_core.dll} python/pycauset/
```
plus the section 2 patch to `ScalarOps.cpp` (not committed).
