# The engine's BLAS: scipy-openblas64 (PLAN 6.0)

Status: implemented and tested on Linux (session 10); Windows and macOS to verify (end of file).

## Decision (session 10)
- The maintainer first chose "the same core as NumPy" (share NumPy's own OpenBLAS at run time),
  then asked the technical lead for the most stable option rather than the most convenient.
- Options weighed:
  - (A) Borrow NumPy's copy at run time. One thread pool, but it depends on NumPy's private
    packaging (file names in `numpy.libs`, symbol naming; NumPy 2.0 already changed it once),
    fails on macOS arm64 (NumPy uses Accelerate there), conda (MKL) and distribution NumPy, and a
    NumPy upgrade could break `import pycauset`. Not stable. (It was built and then dropped.)
  - (B) Build our own OpenBLAS from source in CMake (the state before). Works everywhere, but the
    build is slow and fragile (FetchContent from GitHub; it failed in a container without GitHub
    downloads) and every platform needs its own recipe.
  - (C) **Chosen:** the official prebuilt OpenBLAS that NumPy and SciPy are built from, the
    public, versioned `scipy-openblas64` package, pinned, linked at build time and copied into
    the wheel by the repair step, as SciPy does. Wheels exist for Linux (x86-64, aarch64, ppc64le,
    s390x, riscv64, musl), macOS (x86-64, arm64), Windows (x86-64, arm64).
- Gains of (C): no OpenBLAS build at all; the same OpenBLAS version and kernels as NumPy (same
  results); ILP64 (no 2^31 dimension limits); every symbol renamed `scipy_<name>64_`, so it never
  clashes with another OpenBLAS in the process.
- Cost of (C): two OpenBLAS copies in a process (ours and NumPy's), as with SciPy and NumPy. The
  thread-spinning conflict (F-096): `OPENBLAS_THREAD_TIMEOUT=18` set at import, and given to an
  OpenBLAS already loaded (NumPy's) when the engine loads (BlasSpin.cpp, R2 1e): no import order.

## What was built
- `include/pycauset/compute/cpu/BlasFunctions.def`: the 51 functions the engine calls, with their
  ILP64 signatures (one list; adding a function is one line).
- `include/pycauset/compute/cpu/Blas.hpp`: `lapack_int` = `int64_t`, the CBLAS enumerations, C
  declarations of the renamed symbols and same-named inline wrappers (`cblas_dgemm`,
  `LAPACKE_dgetrf`, ...). The kernel call sites did not change, only their includes; no engine
  file includes `<cblas.h>` / `<lapacke.h>`.
- CMake: asks the build's Python for `scipy_openblas64.get_lib_dir()` and links that library; the
  OpenBLAS find / download / source-build logic (~210 lines) and the LAPACKE pkg-config step are
  gone. RUNPATH: `$ORIGIN` and the package's directory (a development build; the wheel's repair
  step vendors the library and rewrites it).
- `pyproject.toml`: `scipy-openblas64==0.3.34.481.3` in `[build-system] requires`.
- `pc._native._blas_info()`: the library's path, `openblas_get_config()` and version.
- Thread policy unchanged (the pool is ours): `init_thread_budget` (LAPACK at most 8 threads unless
  the user limited threads), GEMM up to 20, `set_num_threads` sets both.
- Tests: `test_6_0_blas_is_the_pinned_scipy_openblas64`, `test_3_4_C6_blas_threads_follow_the_budget`.

## To do on Windows and macOS (written down at the maintainer's request)
1. **Windows:**
   - The `scipy-openblas64` Windows wheel's layout: CMake assumes `lib/<name>.lib` (import
     library) and `lib/<name>.dll`; check the real file names and fix `PyCausetBLAS` in
     CMakeLists.txt if needed.
   - A development build must find the DLL at import: add the package's DLL directory in
     `_windows_dll_search_paths` (context.py) (`scipy_openblas64.get_lib_dir()`, or its `dll` helper).
   - Wheels: `cibuildwheel` on Windows needs `delvewheel repair` (CIBW_REPAIR_WHEEL_COMMAND_WINDOWS)
     to copy the DLL into the wheel; the old step copied `libopenblas.dll` from the removed
     download into `pycauset/libs`.
   - MSVC: `Blas.hpp` declares `extern "C"` functions inside namespace `pycauset` (standard C++);
     `int64_t` must match the library's `blasint` (`long long` on Windows: same size).
2. **macOS (x86-64 and arm64):** the wheel ships `lib/libscipy_openblas64_.dylib`; check its
   install name (`@rpath/...`), that `delocate` vendors it into the wheel, and add the package
   directory to the build RPATH like Linux if a development build cannot find it.
3. **CI and release workflows** (`ci.yml`, `asan.yml`, `publish.yml`): drop the `apt-get install
   libopenblas-dev liblapacke-dev gfortran`, `brew install openblas libomp` and `yum install
   openblas-devel lapack-devel` steps (no longer used: PLAN 6.0 and 6.2 removed OpenBLAS and
   OpenMP from the build) and run the 3-OS matrix and one wheel build. MSVC: `#pragma omp simd`
   without `/openmp` is ignored (warning C4068): check the build stays warning-clean or guard it.
4. `require_blas_dims` (the LP64 2^31 guard, review 3.4 C-12) is unnecessary with ILP64: remove it
   once the ILP64 path is confirmed on every platform.
