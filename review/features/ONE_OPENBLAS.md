# One OpenBLAS per process (PLAN 6.0): design

Status: designed (session 10), not implemented. Technical lead's design; nothing in it is a
product question.

## Why
PyCauset links its own OpenBLAS (a source build, or the system one). NumPy ships another
(`numpy.libs/libscipy_openblas64_-*.so` on Linux, a DLL on Windows). Two OpenBLAS thread pools
in one process compete for the cores: when NumPy is imported first its threads spin after every
call and PyCauset's BLAS calls next to them ran up to 50x slower (F-096). Today PyCauset sets
`OPENBLAS_THREAD_TIMEOUT` before its own load and documents the import order; that cannot
change an OpenBLAS that is already loaded. PLAN 6.2 (one thread budget) waits on this.

## Facts (measured in session 10, Linux, NumPy 2.5.3)
- NumPy's wheel: `libscipy_openblas64_` (OpenBLAS 0.3.34, `USE64BITINT DYNAMIC_ARCH`), ILP64,
  every symbol renamed `scipy_<name>64_`: `scipy_cblas_dgemm64_`, `scipy_LAPACKE_dgetrf64_`,
  `scipy_openblas_set_num_threads64_` (2,613 LAPACKE symbols: LAPACKE is included).
- `ctypes.CDLL(<that path>)` returns NumPy's already-loaded handle; setting its thread count
  from outside works (4 -> 1).
- PyCauset calls 51 distinct BLAS / LAPACKE / OpenBLAS functions at 70 call sites in 4 files
  (CpuSolver.cpp, CpuLinalg.cpp, CpuMatmul.cpp, CpuIterative.cpp). Eigen and Spectra do not
  use BLAS.
- NumPy's macOS arm64 wheels use Accelerate (no OpenBLAS to share); other builds (conda with
  MKL, distro NumPy on the system OpenBLAS) differ again.

## Design
1. One table of function pointers, `pycauset::blas()` (new `include/pycauset/compute/cpu/Blas.hpp`
   and `src/compute/cpu/Blas.cpp`), with ILP64 signatures (`int64_t` dimensions and
   `lapack_int`): `dgemm`, `zgemm`, ..., `dgetrf`, ..., `set_num_threads`, `get_num_threads`.
   Our own CBLAS enums (row/col major, trans, uplo, side, diag) instead of `cblas.h`.
2. Resolution once, at import, by the Python side handing the engine a library and a naming
   rule (`_native._use_blas(path, prefix, suffix)`):
   - NumPy's scipy-openblas when it is there (found from `numpy.show_config()`'s `blas` entry
     or the `numpy.libs` / `numpy/.libs` directory): `dlopen` / `LoadLibrary` of that file,
     `dlsym` of `prefix + name + suffix` for every entry. One pool for the process.
   - Otherwise the OpenBLAS PyCauset ships, with the same table (LP64 symbols wrapped: an
     `int64_t` argument above INT_MAX raises `std::length_error`, which `require_blas_dims`
     does today).
   - Not silent: `pc._blas_info()` names the library, its version and the interface, and the
     atlas report and parity.py print it. Values do not depend on the choice beyond BLAS's own
     rounding (both are OpenBLAS; a test compares the two on the atlas's matmul / solve cells).
3. Call sites: `cblas_dgemm(...)` -> `blas().dgemm(...)`, mechanical; the `static_cast<int>`
   dimension casts and `require_blas_dims` go for the ILP64 path (2^31 limits disappear).
4. Thread budget: `init_thread_budget` sets the one pool's threads; `OPENBLAS_THREAD_TIMEOUT`
   handling stays for the own-OpenBLAS case. The import-order rule (F-096) is no longer needed
   for correctness of timings on the shared path; keep the lint rule, drop the docs warning.
5. Build: the extension no longer needs OpenBLAS at link time on platforms where NumPy's is
   used; it keeps linking its own for the fallback. (A later step may drop the own OpenBLAS
   from Linux / Windows wheels: smaller wheels, one less source build.)

## Tests
- `pc._blas_info()` reports NumPy's library on Linux CI; a subprocess with NumPy imported first
  shows one OpenBLAS in `/proc/self/maps`.
- Timing regression (benchmarks, not tests): parity.py with NumPy imported first equals the
  pycauset-first run (it is 50x off on BLAS rows today).
- Both tables give the same results on the atlas's BLAS cells (matmul, solve, inv, det, eigh,
  svd, lstsq, qr, cholesky, lu, dot) within BLAS rounding.
- The ILP64 path takes a 1 x 2^31 vector dot without the LP64 guard (skipped below 16 GiB RAM).

## Risks / for the maintainer's Windows run
- Windows: `LoadLibrary` of NumPy's DLL from `numpy.libs` (its directory is on the DLL search
  path once NumPy is imported). MSVC: no `__int128` issue here.
- macOS arm64 keeps two pools (NumPy on Accelerate, PyCauset on OpenBLAS): the F-096 warning
  stays there.
- A NumPy upgrade changes the library under PyCauset: the table checks every symbol at
  resolution and falls back to the own OpenBLAS with `pc._blas_info()` saying why (an explicit
  choice, reported, not a silent value change).

## Implementation notes (session 10, after a first look)
- Call sites can stay textually as they are: `Blas.hpp` defines the CBLAS enums, `lapack_int`
  (int64_t) and inline `cblas_*` / `LAPACKE_*` functions in namespace `pycauset` that call the
  table; the four files include it instead of `cblas.h` / `lapacke.h`.
- The fallback decides the effort. Two options:
  (a) Build our own OpenBLAS ILP64 with `INTERFACE64=1 SYMBOLSUFFIX=64_` (source build on Linux /
      macOS; the `x64-64` binaries on Windows; Ubuntu also packages `libopenblas64`): one
      signature set, only the symbol prefix differs between NumPy's library and ours. Preferred.
  (b) Keep the LP64 library and write 51 int64 -> int32 adapters with range checks.
  Either way the build change has to be verified on Windows and macOS (CI or the maintainer's
  run): it is the reason this was not done in a Linux-only session.
