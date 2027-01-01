#pragma once
// The engine's BLAS / LAPACKE (documentation/dev/design/ONE_OPENBLAS.md): the official
// prebuilt OpenBLAS that NumPy and SciPy are built from, the `scipy-openblas64` package (pinned
// in pyproject.toml), linked at build time and shipped in the wheel. It has the ILP64 interface
// (64-bit integers: no 2^31 dimension limits) and every symbol renamed `scipy_<name>64_`, so it
// never clashes with another OpenBLAS in the process (NumPy's own copy).
//
// The kernels call the usual names (cblas_dgemm, LAPACKE_dgesdd, CblasRowMajor, lapack_int, ...):
// they are declared here, in namespace pycauset, as inline wrappers over the renamed symbols.
// A kernel templated on the element type calls the typed overloads instead (blas::gemm, ...,
// below): no `if constexpr` per BLAS type.
// Do not include <cblas.h> or <lapacke.h> anywhere in the engine.

#include <algorithm>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycauset/core/Ram.hpp"
#include "pycauset/core/WorkCount.hpp"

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

// Every call marks its thread busy for its duration, so a fork or the process's exit waits for
// it before OpenBLAS stops its worker threads (BlasGuard.cpp). Not on Windows.
#ifndef _WIN32
void blas_call_begin();
void blas_call_end();
struct BlasCall {
    BlasCall() { blas_call_begin(); }
    ~BlasCall() { blas_call_end(); }
    BlasCall(const BlasCall&) = delete;
    BlasCall& operator=(const BlasCall&) = delete;
};
#define PYCAUSET_BLAS_FN(ret, name, params, args) \
    inline ret name params { const BlasCall blas_call_guard; return PYCAUSET_BLAS_SYMBOL(name) args; }
#else
#define PYCAUSET_BLAS_FN(ret, name, params, args) \
    inline ret name params { return PYCAUSET_BLAS_SYMBOL(name) args; }
#endif
// The library's routines by their own names, for the typed routines below only: a kernel calls
// blas::gemm(...), whose call counts its work (core/WorkCount.hpp). An unqualified cblas_dgemm or
// LAPACKE_dgetrf in a kernel does not compile; `blas::raw::` is the door's own (the progress
// line's rate calibration, which is no operation's work).
namespace blas::raw {
#include "pycauset/compute/cpu/BlasFunctions.def"
}  // namespace blas::raw
// The library's own controls, which do no work: open to the engine.
using blas::raw::openblas_get_config;
using blas::raw::openblas_get_num_threads;
using blas::raw::openblas_set_num_threads;
#undef PYCAUSET_BLAS_FN
#undef PYCAUSET_BLAS_SYMBOL

// One name per routine for every BLAS type (float, double, complex<float>, complex<double>), so a
// kernel templated on T calls blas::gemm(...) and never branches on T: overloads over the
// wrappers above. Scalars are T (complex ones go to CBLAS by address); R is T's real type.
// Their arrays are core::Ram: memory of the call's own, a matrix held in memory, or a piece of the stored-rows source
// (core/Ram.hpp). A storage's bare pointer does not compile.
namespace blas {
using namespace raw;
using core::Ram;
// Each routine's work in multiply-adds (core/WorkCount.hpp), counted by the routine below as it is
// called and read by the progress line's estimate of a blocking call (WorkEstimate.hpp): one
// formula per routine. BLAS: exact. LAPACK: LAWN 41's leading terms (flops / 2); for the iterative
// drivers (eigenvalues, SVD, Schur) the usual model. A complex value's is 4 times a real one's.
namespace cost {
inline double d(int64_t x) { return static_cast<double>(x); }
inline double gemm(int64_t m, int64_t n, int64_t k) { return d(m) * d(n) * d(k); }
inline double gemv(int64_t m, int64_t n) { return d(m) * d(n); }
// ?trsm / ?trmm with A of order m on the left (or n on the right) of an m x n B.
inline double trsm(bool left, int64_t m, int64_t n) { return left ? d(m) * d(m) * d(n) / 2 : d(m) * d(n) * d(n) / 2; }
inline double syrk(int64_t n, int64_t k) { return d(n) * d(n) * d(k) / 2; }
inline double dot(int64_t n) { return d(n); }
inline double getrf(int64_t m, int64_t n) {
    const double a = d(std::max(m, n)), b = d(std::min(m, n));
    return (a * b * b - b * b * b / 3) / 2;
}
inline double potrf(int64_t n) { return d(n) * d(n) * d(n) / 6; }
inline double geqrf(int64_t m, int64_t n) {
    const double a = d(std::max(m, n)), b = d(std::min(m, n));
    return a * b * b - b * b * b / 3;
}
// Q's first n columns (m x n) from k reflectors.
inline double orgqr(int64_t m, int64_t n, int64_t k) { return d(m) * d(n) * d(k) - (d(m) + d(n)) * d(k) * d(k) / 2 + d(k) * d(k) * d(k) / 3; }
inline double trtri(int64_t n) { return d(n) * d(n) * d(n) / 6; }
inline double hetrf(int64_t n) { return d(n) * d(n) * d(n) / 6; }
inline double hetri(int64_t n) { return d(n) * d(n) * d(n) / 3; }
inline double gesdd(bool vectors, int64_t m, int64_t n) {
    const double a = d(std::max(m, n)), b = d(std::min(m, n));
    return vectors ? 2 * a * a * b + 4 * a * b * b + 4.5 * b * b * b : 2 * a * b * b - 2 * b * b * b / 3;
}
inline double gelsd(int64_t m, int64_t n, int64_t nrhs) { return gesdd(false, m, n) + d(std::max(m, n)) * d(std::min(m, n)) * d(nrhs); }
inline double geev(bool vectors, int64_t n) { return (vectors ? 13.0 : 5.0) * d(n) * d(n) * d(n); }
inline double heevd(bool vectors, int64_t n) { return (vectors ? 8.0 / 3 : 2.0 / 3) * d(n) * d(n) * d(n); }
inline double gees(int64_t n) { return 12.5 * d(n) * d(n) * d(n); }
inline double trsyl(int64_t m, int64_t n) { return (d(m) * d(m) * d(n) + d(m) * d(n) * d(n)) / 2; }
// A value type's factor: 4 for complex values (a complex multiply-add is four real ones).
template <typename T> inline constexpr double of = 1.0;
template <typename R> inline constexpr double of<std::complex<R>> = 4.0;
}  // namespace cost
// A routine on T's work: `real` multiply-adds of real values.
template <typename T>
inline double units(double real) { return real * cost::of<T>; }
// Counts it (core/WorkCount.hpp).
template <typename T>
inline void count(double real) { work::add(units<T>(real)); }

inline float arg(float x) { return x; }
inline double arg(double x) { return x; }
inline const void* arg(const std::complex<float>& x) { return &x; }
inline const void* arg(const std::complex<double>& x) { return &x; }

#define PYCAUSET_BLAS_TYPES(X) X(s, float, float) X(d, double, double) \
    X(c, std::complex<float>, float) X(z, std::complex<double>, double)
#define PYCAUSET_BLAS_TYPED(p, T, R) \
    inline void gemm(CBLAS_ORDER o, CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, blas_int m, blas_int n, blas_int k, const T& alpha, \
                     Ram<const T> a, blas_int lda, Ram<const T> b, blas_int ldb, const T& beta, Ram<T> c, blas_int ldc) { \
        count<T>(cost::gemm(m, n, k)); cblas_##p##gemm(o, ta, tb, m, n, k, arg(alpha), a.get(), lda, b.get(), ldb, arg(beta), c.get(), ldc); } \
    inline void syrk(CBLAS_ORDER o, CBLAS_UPLO u, CBLAS_TRANSPOSE t, blas_int n, blas_int k, const T& alpha, Ram<const T> a, \
                     blas_int lda, const T& beta, Ram<T> c, blas_int ldc) { \
        count<T>(cost::syrk(n, k)); cblas_##p##syrk(o, u, t, n, k, arg(alpha), a.get(), lda, arg(beta), c.get(), ldc); } \
    inline void gemv(CBLAS_ORDER o, CBLAS_TRANSPOSE t, blas_int m, blas_int n, const T& alpha, Ram<const T> a, blas_int lda, \
                     Ram<const T> x, blas_int incx, const T& beta, Ram<T> y, blas_int incy) { \
        count<T>(cost::gemv(m, n)); cblas_##p##gemv(o, t, m, n, arg(alpha), a.get(), lda, x.get(), incx, arg(beta), y.get(), incy); } \
    inline void trsm(CBLAS_ORDER o, CBLAS_SIDE s, CBLAS_UPLO u, CBLAS_TRANSPOSE t, CBLAS_DIAG d, blas_int m, blas_int n, \
                     const T& alpha, Ram<const T> a, blas_int lda, Ram<T> b, blas_int ldb) { \
        count<T>(cost::trsm(s == CblasLeft, m, n)); cblas_##p##trsm(o, s, u, t, d, m, n, arg(alpha), a.get(), lda, b.get(), ldb); } \
    inline void trmm(CBLAS_ORDER o, CBLAS_SIDE s, CBLAS_UPLO u, CBLAS_TRANSPOSE t, CBLAS_DIAG d, blas_int m, blas_int n, \
                     const T& alpha, Ram<const T> a, blas_int lda, Ram<T> b, blas_int ldb) { \
        count<T>(cost::trsm(s == CblasLeft, m, n)); cblas_##p##trmm(o, s, u, t, d, m, n, arg(alpha), a.get(), lda, b.get(), ldb); } \
    inline lapack_int trtri(int l, char uplo, char diag, lapack_int n, Ram<T> a, lapack_int lda) { \
        count<T>(cost::trtri(n)); return LAPACKE_##p##trtri(l, uplo, diag, n, a.get(), lda); } \
    inline lapack_int potrf(int l, char uplo, lapack_int n, Ram<T> a, lapack_int lda) { count<T>(cost::potrf(n)); return LAPACKE_##p##potrf(l, uplo, n, a.get(), lda); } \
    inline lapack_int sytrf(int l, char uplo, lapack_int n, Ram<T> a, lapack_int lda, Ram<lapack_int> ipiv) { \
        count<T>(cost::hetrf(n)); return LAPACKE_##p##sytrf(l, uplo, n, a.get(), lda, ipiv.get()); } \
    inline lapack_int sytri(int l, char uplo, lapack_int n, Ram<T> a, lapack_int lda, Ram<const lapack_int> ipiv) { \
        count<T>(cost::hetri(n)); return LAPACKE_##p##sytri(l, uplo, n, a.get(), lda, ipiv.get()); } \
    inline lapack_int getrf(int l, lapack_int m, lapack_int n, Ram<T> a, lapack_int lda, Ram<lapack_int> ipiv) { \
        count<T>(cost::getrf(m, n)); return LAPACKE_##p##getrf_work(l, m, n, a.get(), lda, ipiv.get()); } \
    inline lapack_int geqrf(int l, lapack_int m, lapack_int n, Ram<T> a, lapack_int lda, Ram<T> tau) { \
        count<T>(cost::geqrf(m, n)); return LAPACKE_##p##geqrf(l, m, n, a.get(), lda, tau.get()); } \
    inline lapack_int laswp(int l, lapack_int n, Ram<T> a, lapack_int lda, lapack_int k1, lapack_int k2, Ram<const lapack_int> ipiv, \
                            lapack_int incx) { return LAPACKE_##p##laswp_work(l, n, a.get(), lda, k1, k2, ipiv.get(), incx); } \
    inline lapack_int gelsd(int l, lapack_int m, lapack_int n, lapack_int nrhs, Ram<T> a, lapack_int lda, Ram<T> b, lapack_int ldb, \
                            Ram<R> s, R rcond, lapack_int* rank) { \
        count<T>(cost::gelsd(m, n, nrhs)); return LAPACKE_##p##gelsd(l, m, n, nrhs, a.get(), lda, b.get(), ldb, s.get(), rcond, rank); } \
    inline lapack_int gesdd(int l, char jobz, lapack_int m, lapack_int n, Ram<T> a, lapack_int lda, Ram<R> s, Ram<T> u, lapack_int ldu, \
                            Ram<T> vt, lapack_int ldvt) { count<T>(cost::gesdd(jobz != 'N', m, n)); return LAPACKE_##p##gesdd(l, jobz, m, n, a.get(), lda, s.get(), u.get(), ldu, vt.get(), ldvt); }
PYCAUSET_BLAS_TYPES(PYCAUSET_BLAS_TYPED)
#undef PYCAUSET_BLAS_TYPED
// C := alpha A A^H + beta C on one triangle of C (A A^T for a real T: ?syrk; ?herk for a complex
// one, whose alpha and beta are real). The Hermitian rank-k update, half a gemm's work.
inline void herk(CBLAS_ORDER o, CBLAS_UPLO u, CBLAS_TRANSPOSE t, blas_int n, blas_int k, double alpha, Ram<const float> a,
                 blas_int lda, double beta, Ram<float> c, blas_int ldc) {
    count<float>(cost::syrk(n, k));
    cblas_ssyrk(o, u, t, n, k, static_cast<float>(alpha), a.get(), lda, static_cast<float>(beta), c.get(), ldc);
}
inline void herk(CBLAS_ORDER o, CBLAS_UPLO u, CBLAS_TRANSPOSE t, blas_int n, blas_int k, double alpha, Ram<const double> a,
                 blas_int lda, double beta, Ram<double> c, blas_int ldc) {
    count<double>(cost::syrk(n, k));
    cblas_dsyrk(o, u, t, n, k, alpha, a.get(), lda, beta, c.get(), ldc);
}
inline void herk(CBLAS_ORDER o, CBLAS_UPLO u, CBLAS_TRANSPOSE t, blas_int n, blas_int k, double alpha,
                 Ram<const std::complex<float>> a, blas_int lda, double beta, Ram<std::complex<float>> c, blas_int ldc) {
    count<std::complex<float>>(cost::syrk(n, k));
    cblas_cherk(o, u, t, n, k, static_cast<float>(alpha), a.get(), lda, static_cast<float>(beta), c.get(), ldc);
}
inline void herk(CBLAS_ORDER o, CBLAS_UPLO u, CBLAS_TRANSPOSE t, blas_int n, blas_int k, double alpha,
                 Ram<const std::complex<double>> a, blas_int lda, double beta, Ram<std::complex<double>> c, blas_int ldc) {
    count<std::complex<double>>(cost::syrk(n, k));
    cblas_zherk(o, u, t, n, k, alpha, a.get(), lda, beta, c.get(), ldc);
}
// A LAPACK driver's workspace for one call: the arrays LAPACKE allocates around the routine,
// beside the caller's buffers, in elements (work of T, rwork of T's real type, iwork of
// lapack_int). From the routine's own query (lwork = -1: nothing is read or written; `T*` picks
// the type), with the arguments of the call it sizes; a complex routine's rwork, which LAPACK
// does not report, is the length LAPACKE allocates. A failed query is the caller's bug.
struct Workspace { double work = 0, rwork = 0, iwork = 0; };
// (`w` by reference: read after the query, which writes it.)
template <typename W>
double queried(lapack_int info, const W& w) {
    if (info != 0) throw std::logic_error("LAPACK workspace query: illegal argument");
    return static_cast<double>(std::real(w));
}
// ?gesdd on an m x n matrix (U m x m or m x k, V^H ldvt x n); iwork 8 min(m, n).
#define PYCAUSET_GESDD_RWORK(jobz, m, n) \
    ((jobz) == 'N' ? 7.0 * std::min(m, n) \
                   : double(std::min(m, n)) * std::max(5.0 * std::min(m, n) + 7, 2.0 * std::max(m, n) + 2.0 * std::min(m, n) + 1))
inline Workspace gesdd_workspace(char jobz, lapack_int m, lapack_int n, lapack_int ldvt, float*) {
    float a = 0, s = 0, u = 0, vt = 0, w = 0; lapack_int iw = 0;
    return {queried(LAPACKE_sgesdd_work(LAPACK_COL_MAJOR, jobz, m, n, &a, m, &s, &u, m, &vt, ldvt, &w, -1, &iw), w), 0, 8.0 * std::min(m, n)};
}
inline Workspace gesdd_workspace(char jobz, lapack_int m, lapack_int n, lapack_int ldvt, double*) {
    double a = 0, s = 0, u = 0, vt = 0, w = 0; lapack_int iw = 0;
    return {queried(LAPACKE_dgesdd_work(LAPACK_COL_MAJOR, jobz, m, n, &a, m, &s, &u, m, &vt, ldvt, &w, -1, &iw), w), 0, 8.0 * std::min(m, n)};
}
inline Workspace gesdd_workspace(char jobz, lapack_int m, lapack_int n, lapack_int ldvt, std::complex<float>*) {
    std::complex<float> a, u, vt, w; float s = 0, rw = 0; lapack_int iw = 0;
    return {queried(LAPACKE_cgesdd_work(LAPACK_COL_MAJOR, jobz, m, n, &a, m, &s, &u, m, &vt, ldvt, &w, -1, &rw, &iw), w),
            PYCAUSET_GESDD_RWORK(jobz, m, n), 8.0 * std::min(m, n)};
}
inline Workspace gesdd_workspace(char jobz, lapack_int m, lapack_int n, lapack_int ldvt, std::complex<double>*) {
    std::complex<double> a, u, vt, w; double s = 0, rw = 0; lapack_int iw = 0;
    return {queried(LAPACKE_zgesdd_work(LAPACK_COL_MAJOR, jobz, m, n, &a, m, &s, &u, m, &vt, ldvt, &w, -1, &rw, &iw), w),
            PYCAUSET_GESDD_RWORK(jobz, m, n), 8.0 * std::min(m, n)};
}
#undef PYCAUSET_GESDD_RWORK
// ?geev (right vectors with jobvr 'V') on an n x n matrix; a complex one's rwork 2n.
inline Workspace geev_workspace(char jobvr, lapack_int n, float*) {
    float a = 0, wr = 0, wi = 0, v = 0, w = 0;
    return {queried(LAPACKE_sgeev_work(LAPACK_COL_MAJOR, 'N', jobvr, n, &a, std::max<lapack_int>(n, 1), &wr, &wi, &v, 1, &v, std::max<lapack_int>(n, 1), &w, -1), w)};
}
inline Workspace geev_workspace(char jobvr, lapack_int n, double*) {
    double a = 0, wr = 0, wi = 0, v = 0, w = 0;
    return {queried(LAPACKE_dgeev_work(LAPACK_COL_MAJOR, 'N', jobvr, n, &a, std::max<lapack_int>(n, 1), &wr, &wi, &v, 1, &v, std::max<lapack_int>(n, 1), &w, -1), w)};
}
inline Workspace geev_workspace(char jobvr, lapack_int n, std::complex<float>*) {
    std::complex<float> a, e, v, w; float rw = 0;
    return {queried(LAPACKE_cgeev_work(LAPACK_COL_MAJOR, 'N', jobvr, n, &a, std::max<lapack_int>(n, 1), &e, &v, 1, &v, std::max<lapack_int>(n, 1), &w, -1, &rw), w), 2.0 * n};
}
inline Workspace geev_workspace(char jobvr, lapack_int n, std::complex<double>*) {
    std::complex<double> a, e, v, w; double rw = 0;
    return {queried(LAPACKE_zgeev_work(LAPACK_COL_MAJOR, 'N', jobvr, n, &a, std::max<lapack_int>(n, 1), &e, &v, 1, &v, std::max<lapack_int>(n, 1), &w, -1, &rw), w), 2.0 * n};
}
// ?syevd / ?heevd (vectors with jobz 'V') on an n x n matrix: every array is queried.
inline Workspace heevd_workspace(char jobz, lapack_int n, float*) {
    float a = 0, e = 0, w = 0; lapack_int iw = 0;
    return {queried(LAPACKE_ssyevd_work(LAPACK_COL_MAJOR, jobz, 'L', n, &a, std::max<lapack_int>(n, 1), &e, &w, -1, &iw, -1), w), 0, double(iw)};
}
inline Workspace heevd_workspace(char jobz, lapack_int n, double*) {
    double a = 0, e = 0, w = 0; lapack_int iw = 0;
    return {queried(LAPACKE_dsyevd_work(LAPACK_COL_MAJOR, jobz, 'L', n, &a, std::max<lapack_int>(n, 1), &e, &w, -1, &iw, -1), w), 0, double(iw)};
}
inline Workspace heevd_workspace(char jobz, lapack_int n, std::complex<float>*) {
    std::complex<float> a, w; float e = 0, rw = 0; lapack_int iw = 0;
    return {queried(LAPACKE_cheevd_work(LAPACK_COL_MAJOR, jobz, 'L', n, &a, std::max<lapack_int>(n, 1), &e, &w, -1, &rw, -1, &iw, -1), w), rw, double(iw)};
}
inline Workspace heevd_workspace(char jobz, lapack_int n, std::complex<double>*) {
    std::complex<double> a, w; double e = 0, rw = 0; lapack_int iw = 0;
    return {queried(LAPACKE_zheevd_work(LAPACK_COL_MAJOR, jobz, 'L', n, &a, std::max<lapack_int>(n, 1), &e, &w, -1, &rw, -1, &iw, -1), w), rw, double(iw)};
}
// ?geqrf on an m x n matrix, then ?orgqr / ?ungqr forming qc columns of Q from its k reflectors:
// the larger of the two (LAPACKE frees the first before the second).
#define PYCAUSET_QR_WORKSPACE(T, Q, OR) \
    inline Workspace qr_workspace(lapack_int m, lapack_int n, lapack_int qc, T*) { \
        T a{}, tau{}, w1{}, w2{}; const lapack_int ld = std::max<lapack_int>(m, 1), k = std::min(m, n); \
        const double f = queried(LAPACKE_##Q##geqrf_work(LAPACK_COL_MAJOR, m, n, &a, ld, &tau, &w1, -1), w1); \
        if (qc == 0) return {f}; \
        return {std::max(f, queried(LAPACKE_##Q##OR##_work(LAPACK_COL_MAJOR, m, qc, k, &a, ld, &tau, &w2, -1), w2))}; }
PYCAUSET_QR_WORKSPACE(float, s, orgqr) PYCAUSET_QR_WORKSPACE(double, d, orgqr)
PYCAUSET_QR_WORKSPACE(std::complex<float>, c, ungqr) PYCAUSET_QR_WORKSPACE(std::complex<double>, z, ungqr)
#undef PYCAUSET_QR_WORKSPACE
#undef PYCAUSET_BLAS_TYPES
// ?hetrf / ?hetri: the Hermitian Bunch-Kaufman factorization and inverse (a real matrix: ?sytrf / ?sytri).
// (?sytri2, the blocked form, was about 3x slower than ?sytri in this OpenBLAS, measured at n = 4,000.)
inline lapack_int hetrf(int l, char u, lapack_int n, Ram<float> a, lapack_int lda, Ram<lapack_int> ipiv) { count<float>(cost::hetrf(n)); return LAPACKE_ssytrf(l, u, n, a.get(), lda, ipiv.get()); }
inline lapack_int hetrf(int l, char u, lapack_int n, Ram<double> a, lapack_int lda, Ram<lapack_int> ipiv) { count<double>(cost::hetrf(n)); return LAPACKE_dsytrf(l, u, n, a.get(), lda, ipiv.get()); }
inline lapack_int hetrf(int l, char u, lapack_int n, Ram<std::complex<float>> a, lapack_int lda, Ram<lapack_int> ipiv) { count<std::complex<float>>(cost::hetrf(n)); return LAPACKE_chetrf(l, u, n, a.get(), lda, ipiv.get()); }
inline lapack_int hetrf(int l, char u, lapack_int n, Ram<std::complex<double>> a, lapack_int lda, Ram<lapack_int> ipiv) { count<std::complex<double>>(cost::hetrf(n)); return LAPACKE_zhetrf(l, u, n, a.get(), lda, ipiv.get()); }
inline lapack_int hetri(int l, char u, lapack_int n, Ram<float> a, lapack_int lda, Ram<const lapack_int> ipiv) { count<float>(cost::hetri(n)); return LAPACKE_ssytri(l, u, n, a.get(), lda, ipiv.get()); }
inline lapack_int hetri(int l, char u, lapack_int n, Ram<double> a, lapack_int lda, Ram<const lapack_int> ipiv) { count<double>(cost::hetri(n)); return LAPACKE_dsytri(l, u, n, a.get(), lda, ipiv.get()); }
inline lapack_int hetri(int l, char u, lapack_int n, Ram<std::complex<float>> a, lapack_int lda, Ram<const lapack_int> ipiv) { count<std::complex<float>>(cost::hetri(n)); return LAPACKE_chetri(l, u, n, a.get(), lda, ipiv.get()); }
inline lapack_int hetri(int l, char u, lapack_int n, Ram<std::complex<double>> a, lapack_int lda, Ram<const lapack_int> ipiv) { count<std::complex<double>>(cost::hetri(n)); return LAPACKE_zhetri(l, u, n, a.get(), lda, ipiv.get()); }
// The routines whose names differ between real and complex values. geev's real form returns the
// eigenvalues as w (real parts) and wi (imaginary parts); the complex form fills w and ignores wi.
inline lapack_int heevd(int l, char jobz, char uplo, lapack_int n, Ram<float> a, lapack_int lda, Ram<float> w) { count<float>(cost::heevd(jobz != 'N', n)); return LAPACKE_ssyevd(l, jobz, uplo, n, a.get(), lda, w.get()); }
inline lapack_int heevd(int l, char jobz, char uplo, lapack_int n, Ram<double> a, lapack_int lda, Ram<double> w) { count<double>(cost::heevd(jobz != 'N', n)); return LAPACKE_dsyevd(l, jobz, uplo, n, a.get(), lda, w.get()); }
inline lapack_int heevd(int l, char jobz, char uplo, lapack_int n, Ram<std::complex<float>> a, lapack_int lda, Ram<float> w) { count<std::complex<float>>(cost::heevd(jobz != 'N', n)); return LAPACKE_cheevd(l, jobz, uplo, n, a.get(), lda, w.get()); }
inline lapack_int heevd(int l, char jobz, char uplo, lapack_int n, Ram<std::complex<double>> a, lapack_int lda, Ram<double> w) { count<std::complex<double>>(cost::heevd(jobz != 'N', n)); return LAPACKE_zheevd(l, jobz, uplo, n, a.get(), lda, w.get()); }
inline lapack_int orgqr(int l, lapack_int m, lapack_int n, lapack_int k, Ram<float> a, lapack_int lda, Ram<const float> tau) { count<float>(cost::orgqr(m, n, k)); return LAPACKE_sorgqr(l, m, n, k, a.get(), lda, tau.get()); }
inline lapack_int orgqr(int l, lapack_int m, lapack_int n, lapack_int k, Ram<double> a, lapack_int lda, Ram<const double> tau) { count<double>(cost::orgqr(m, n, k)); return LAPACKE_dorgqr(l, m, n, k, a.get(), lda, tau.get()); }
inline lapack_int orgqr(int l, lapack_int m, lapack_int n, lapack_int k, Ram<std::complex<float>> a, lapack_int lda, Ram<const std::complex<float>> tau) { count<std::complex<float>>(cost::orgqr(m, n, k)); return LAPACKE_cungqr(l, m, n, k, a.get(), lda, tau.get()); }
inline lapack_int orgqr(int l, lapack_int m, lapack_int n, lapack_int k, Ram<std::complex<double>> a, lapack_int lda, Ram<const std::complex<double>> tau) { count<std::complex<double>>(cost::orgqr(m, n, k)); return LAPACKE_zungqr(l, m, n, k, a.get(), lda, tau.get()); }
inline lapack_int geev(int l, char jvl, char jvr, lapack_int n, Ram<float> a, lapack_int lda, Ram<float> w, Ram<float> wi, Ram<float> vl, lapack_int ldvl, Ram<float> vr, lapack_int ldvr) { count<float>(cost::geev(jvr != 'N', n)); return LAPACKE_sgeev(l, jvl, jvr, n, a.get(), lda, w.get(), wi.get(), vl.get(), ldvl, vr.get(), ldvr); }
inline lapack_int geev(int l, char jvl, char jvr, lapack_int n, Ram<double> a, lapack_int lda, Ram<double> w, Ram<double> wi, Ram<double> vl, lapack_int ldvl, Ram<double> vr, lapack_int ldvr) { count<double>(cost::geev(jvr != 'N', n)); return LAPACKE_dgeev(l, jvl, jvr, n, a.get(), lda, w.get(), wi.get(), vl.get(), ldvl, vr.get(), ldvr); }
inline lapack_int geev(int l, char jvl, char jvr, lapack_int n, Ram<std::complex<float>> a, lapack_int lda, Ram<std::complex<float>> w, Ram<std::complex<float>>, Ram<std::complex<float>> vl, lapack_int ldvl, Ram<std::complex<float>> vr, lapack_int ldvr) { count<std::complex<float>>(cost::geev(jvr != 'N', n)); return LAPACKE_cgeev(l, jvl, jvr, n, a.get(), lda, w.get(), vl.get(), ldvl, vr.get(), ldvr); }
inline lapack_int geev(int l, char jvl, char jvr, lapack_int n, Ram<std::complex<double>> a, lapack_int lda, Ram<std::complex<double>> w, Ram<std::complex<double>>, Ram<std::complex<double>> vl, lapack_int ldvl, Ram<std::complex<double>> vr, lapack_int ldvr) { count<std::complex<double>>(cost::geev(jvr != 'N', n)); return LAPACKE_zgeev(l, jvl, jvr, n, a.get(), lda, w.get(), vl.get(), ldvl, vr.get(), ldvr); }
// ?gees (Schur form A = Z T Z^H, no ordering): the real form returns the eigenvalues as w (real
// parts) and wi (imaginary parts); the complex form fills w and ignores wi. ?trsyl3: op(A) X +
// isgn X op(B) = scale C. ?lacn2: one step of the 1-norm estimator (isgn: the real forms' only).
inline lapack_int gees(int l, lapack_int n, Ram<float> a, lapack_int lda, Ram<float> w, Ram<float> wi, Ram<float> vs, lapack_int ldvs) { count<float>(cost::gees(n)); lapack_int sdim = 0; return LAPACKE_sgees(l, 'V', 'N', nullptr, n, a.get(), lda, &sdim, w.get(), wi.get(), vs.get(), ldvs); }
inline lapack_int gees(int l, lapack_int n, Ram<double> a, lapack_int lda, Ram<double> w, Ram<double> wi, Ram<double> vs, lapack_int ldvs) { count<double>(cost::gees(n)); lapack_int sdim = 0; return LAPACKE_dgees(l, 'V', 'N', nullptr, n, a.get(), lda, &sdim, w.get(), wi.get(), vs.get(), ldvs); }
inline lapack_int gees(int l, lapack_int n, Ram<std::complex<float>> a, lapack_int lda, Ram<std::complex<float>> w, Ram<float>, Ram<std::complex<float>> vs, lapack_int ldvs) { count<std::complex<float>>(cost::gees(n)); lapack_int sdim = 0; return LAPACKE_cgees(l, 'V', 'N', nullptr, n, a.get(), lda, &sdim, w.get(), vs.get(), ldvs); }
inline lapack_int gees(int l, lapack_int n, Ram<std::complex<double>> a, lapack_int lda, Ram<std::complex<double>> w, Ram<double>, Ram<std::complex<double>> vs, lapack_int ldvs) { count<std::complex<double>>(cost::gees(n)); lapack_int sdim = 0; return LAPACKE_zgees(l, 'V', 'N', nullptr, n, a.get(), lda, &sdim, w.get(), vs.get(), ldvs); }
inline lapack_int trsyl3(int l, lapack_int isgn, lapack_int m, lapack_int n, Ram<const float> a, lapack_int lda, Ram<const float> b, lapack_int ldb, Ram<float> c, lapack_int ldc, float* scale) { count<float>(cost::trsyl(m, n)); return LAPACKE_strsyl3(l, 'N', 'N', isgn, m, n, a.get(), lda, b.get(), ldb, c.get(), ldc, scale); }
inline lapack_int trsyl3(int l, lapack_int isgn, lapack_int m, lapack_int n, Ram<const double> a, lapack_int lda, Ram<const double> b, lapack_int ldb, Ram<double> c, lapack_int ldc, double* scale) { count<double>(cost::trsyl(m, n)); return LAPACKE_dtrsyl3(l, 'N', 'N', isgn, m, n, a.get(), lda, b.get(), ldb, c.get(), ldc, scale); }
inline lapack_int trsyl3(int l, lapack_int isgn, lapack_int m, lapack_int n, Ram<const std::complex<float>> a, lapack_int lda, Ram<const std::complex<float>> b, lapack_int ldb, Ram<std::complex<float>> c, lapack_int ldc, float* scale) { count<std::complex<float>>(cost::trsyl(m, n)); return LAPACKE_ctrsyl3(l, 'N', 'N', isgn, m, n, a.get(), lda, b.get(), ldb, c.get(), ldc, scale); }
inline lapack_int trsyl3(int l, lapack_int isgn, lapack_int m, lapack_int n, Ram<const std::complex<double>> a, lapack_int lda, Ram<const std::complex<double>> b, lapack_int ldb, Ram<std::complex<double>> c, lapack_int ldc, double* scale) { count<std::complex<double>>(cost::trsyl(m, n)); return LAPACKE_ztrsyl3(l, 'N', 'N', isgn, m, n, a.get(), lda, b.get(), ldb, c.get(), ldc, scale); }
inline lapack_int lacn2(lapack_int n, Ram<float> v, Ram<float> x, Ram<lapack_int> isgn, float* est, lapack_int* kase, lapack_int* isave) { return LAPACKE_slacn2(n, v.get(), x.get(), isgn.get(), est, kase, isave); }
inline lapack_int lacn2(lapack_int n, Ram<double> v, Ram<double> x, Ram<lapack_int> isgn, double* est, lapack_int* kase, lapack_int* isave) { return LAPACKE_dlacn2(n, v.get(), x.get(), isgn.get(), est, kase, isave); }
inline lapack_int lacn2(lapack_int n, Ram<std::complex<float>> v, Ram<std::complex<float>> x, Ram<lapack_int>, float* est, lapack_int* kase, lapack_int* isave) { return LAPACKE_clacn2(n, v.get(), x.get(), est, kase, isave); }
inline lapack_int lacn2(lapack_int n, Ram<std::complex<double>> v, Ram<std::complex<double>> x, Ram<lapack_int>, double* est, lapack_int* kase, lapack_int* isave) { return LAPACKE_zlacn2(n, v.get(), x.get(), est, kase, isave); }
// op(x) . op(y) in T, op conjugating where cx / cy say (real types ignore them): ?dot, ?dotu, or
// ?dotc with the conjugated operand first; both conjugated is conj(x . y), exact part by part.
inline float dot(blas_int n, Ram<const float> x, blas_int incx, Ram<const float> y, blas_int incy, bool, bool) { count<float>(cost::dot(n)); return cblas_sdot(n, x.get(), incx, y.get(), incy); }
inline double dot(blas_int n, Ram<const double> x, blas_int incx, Ram<const double> y, blas_int incy, bool, bool) { count<double>(cost::dot(n)); return cblas_ddot(n, x.get(), incx, y.get(), incy); }
template <typename C, typename U, typename D>
C complex_dot(U dotu, D dotc, blas_int n, const C* x, blas_int incx, const C* y, blas_int incy, bool cx, bool cy) {
    C r;
    if (cx && !cy) dotc(n, x, incx, y, incy, &r);
    else if (cy && !cx) dotc(n, y, incy, x, incx, &r);
    else dotu(n, x, incx, y, incy, &r);
    return cx && cy ? std::conj(r) : r;
}
inline std::complex<float> dot(blas_int n, Ram<const std::complex<float>> x, blas_int incx, Ram<const std::complex<float>> y, blas_int incy, bool cx, bool cy) {
    count<std::complex<float>>(cost::dot(n));
    return complex_dot(cblas_cdotu_sub, cblas_cdotc_sub, n, x.get(), incx, y.get(), incy, cx, cy);
}
inline std::complex<double> dot(blas_int n, Ram<const std::complex<double>> x, blas_int incx, Ram<const std::complex<double>> y, blas_int incy, bool cx, bool cy) {
    count<std::complex<double>>(cost::dot(n));
    return complex_dot(cblas_zdotu_sub, cblas_zdotc_sub, n, x.get(), incx, y.get(), incy, cx, cy);
}
// x . y as a double: ddot, or dsdot for float input (OpenBLAS's dsdot forms the products in single
// precision: Reductions.cpp's real_squares widens first).
inline double dot_double(blas_int n, Ram<const double> x, blas_int incx, Ram<const double> y, blas_int incy) { count<double>(cost::dot(n)); return cblas_ddot(n, x.get(), incx, y.get(), incy); }
inline double dot_double(blas_int n, Ram<const float> x, blas_int incx, Ram<const float> y, blas_int incy) { count<float>(cost::dot(n)); return cblas_dsdot(n, x.get(), incx, y.get(), incy); }
}  // namespace blas

// Installs the fork and exit handlers of BlasGuard.cpp (once, when the extension loads).
void install_blas_guard();

// Every OpenBLAS already loaded in the process (NumPy's, when NumPy was imported first) gets
// the spin timeout OPENBLAS_THREAD_TIMEOUT names, as if it had loaded after it (BlasSpin.cpp).
// Called once, when the extension loads.
void limit_blas_spin();
// The OpenBLAS libraries it found: path and spin timeout in cycles (0: not found), for _blas_info.
std::vector<std::pair<std::string, unsigned>> blas_spin();

}  // namespace pycauset
