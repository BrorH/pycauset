#pragma once
// The engine's BLAS / LAPACKE (review PLAN 6.0, review/features/ONE_OPENBLAS.md): the official
// prebuilt OpenBLAS that NumPy and SciPy are built from, the `scipy-openblas64` package (pinned
// in pyproject.toml), linked at build time and shipped in the wheel. It has the ILP64 interface
// (64-bit integers: no 2^31 dimension limits) and every symbol renamed `scipy_<name>64_`, so it
// never clashes with another OpenBLAS in the process (NumPy's own copy).
//
// The kernels call the usual names (cblas_dgemm, LAPACKE_dgetrf, CblasRowMajor, lapack_int, ...):
// they are declared here, in namespace pycauset, as inline wrappers over the renamed symbols.
// Do not include <cblas.h> or <lapacke.h> anywhere in the engine.

#include <complex>
#include <cstdint>

namespace pycauset {

using blas_int = int64_t;
using lapack_int = int64_t;
using lapack_complex_float = std::complex<float>;
using lapack_complex_double = std::complex<double>;

// cblas.h's enumerations (the values are part of the CBLAS ABI).
enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
// (CblasConjNoTrans: OpenBLAS's extension, conj(A) without transposing.)
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113, CblasConjNoTrans = 114 };
enum CBLAS_UPLO { CblasUpper = 121, CblasLower = 122 };
enum CBLAS_DIAG { CblasNonUnit = 131, CblasUnit = 132 };
enum CBLAS_SIDE { CblasLeft = 141, CblasRight = 142 };
inline constexpr int LAPACK_ROW_MAJOR = 101;
inline constexpr int LAPACK_COL_MAJOR = 102;

// The library's symbols (C linkage; a function declared extern "C" in a namespace is the C
// function of that name).
#define PYCAUSET_BLAS_SYMBOL(name) scipy_##name##64_
// Windows: imported from the DLL. Without dllimport `&f` is a jump thunk inside the calling
// module (_blas_info reported _pycauset.pyd as the BLAS library) and every call takes one jump more.
#if defined(_WIN32)
#define PYCAUSET_BLAS_IMPORT __declspec(dllimport)
#else
#define PYCAUSET_BLAS_IMPORT
#endif
extern "C" {
#define PYCAUSET_BLAS_FN(ret, name, params, args) PYCAUSET_BLAS_IMPORT ret PYCAUSET_BLAS_SYMBOL(name) params;
#include "pycauset/compute/cpu/BlasFunctions.def"
#undef PYCAUSET_BLAS_FN
}
#undef PYCAUSET_BLAS_IMPORT

#define PYCAUSET_BLAS_FN(ret, name, params, args) \
    inline ret name params { return PYCAUSET_BLAS_SYMBOL(name) args; }
#include "pycauset/compute/cpu/BlasFunctions.def"
#undef PYCAUSET_BLAS_FN
#undef PYCAUSET_BLAS_SYMBOL

}  // namespace pycauset
