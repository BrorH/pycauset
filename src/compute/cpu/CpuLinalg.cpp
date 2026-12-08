// LAPACK kernels for eigen decompositions, Cholesky and QR, one template per
// family for float, double, complex<float>, complex<double>.
//
// Kernel contract: the input is a plain DenseMatrix<T> (the entry functions in
// math/LinearAlgebra.cpp normalise every dtype, structure and view with convert in NumPy's
// LAPACK dtype); outputs are DenseMatrix / DenseVector of the documented element types.
// Anything else is a contract violation and throws. Replaces per-dtype hand-written kernels
// (float64/float32 only; no complex eigh or Cholesky), behind which the Python layer fell back
// to NumPy for every other input.
#include <complex>
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/core/Errors.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"

#include "CpuKernelsCommon.hpp"
#include "LuFactor.hpp"

namespace pycauset {
namespace {

// NumPy calls LAPACK on NaN input and returns NaN results; LAPACKE checks every input for NaN
// first and rejected it as an "illegal argument" (det, solve, inv, qr, cholesky, svd, eigh,
// ... all raised, and LAPACK printed to stderr). One process-wide switch,
// set when the engine loads.
[[maybe_unused]] const bool kLapackeNanCheckOff = [] {
    LAPACKE_set_nancheck(0);
    return true;
}();

using cpu_detail::real_of_t;  // the kernels' element traits (CpuKernelsCommon.hpp)
template <typename T> constexpr bool is_complex_v = cpu_detail::is_std_complex_v<T>;

[[noreturn]] void contract(const char* op) {
    throw std::invalid_argument(std::string("CpuSolver::") + op +
                                ": kernel contract is a plain dense float32/float64/complex64/complex128 input");
}

// A plain dense input of element type T copied into a row-major buffer (LAPACK overwrites it).
template <typename T>
bool copy_input(const MatrixBase& in, std::vector<T>& buf) {
    auto* m = dynamic_cast<const DenseMatrix<T>*>(&in);
    if (m == nullptr) return false;
    if (!is_plain(in)) return false;  // the one definition (conj of real storage is plain)
    buf.assign(m->data(), m->data() + in.rows() * in.cols());
    return true;
}

template <typename T>
DenseMatrix<T>& out_matrix(MatrixBase& m, const char* op) {
    auto* d = dynamic_cast<DenseMatrix<T>*>(&m);
    if (d == nullptr) contract(op);
    d->set_scalar(1.0);
    return *d;
}

template <typename T>
DenseVector<T>& out_vector(VectorBase& v, const char* op) {
    auto* d = dynamic_cast<DenseVector<T>*>(&v);
    if (d == nullptr) contract(op);
    d->set_scalar(1.0);
    return *d;
}

// Every LAPACK call here is column-major on the row-major buffer, i.e. on A^T, so LAPACKE does
// not transpose operands in and out (that cost about half of each factorization).

// --- Hermitian / symmetric eigen decomposition (?syevd / ?heevd) reading A's lower triangle
// (NumPy's UPLO='L'), which is the upper triangle of the column-major A^T. A^T is A (real
// symmetric) or conj(A) (Hermitian): the same eigenvalues, and eigenvectors conj(v).
template <typename T>
lapack_int heevd(char jobz, lapack_int n, T* a, real_of_t<T>* w) {
    if constexpr (std::is_same_v<T, float>) return LAPACKE_ssyevd(LAPACK_COL_MAJOR, jobz, 'U', n, a, std::max<lapack_int>(1, n), w);
    else if constexpr (std::is_same_v<T, double>) return LAPACKE_dsyevd(LAPACK_COL_MAJOR, jobz, 'U', n, a, std::max<lapack_int>(1, n), w);
    else if constexpr (std::is_same_v<T, std::complex<float>>) return LAPACKE_cheevd(LAPACK_COL_MAJOR, jobz, 'U', n, a, std::max<lapack_int>(1, n), w);
    else return LAPACKE_zheevd(LAPACK_COL_MAJOR, jobz, 'U', n, a, std::max<lapack_int>(1, n), w);
}

// Seconds a cubic LAPACK routine is expected to take at size n on this machine: the routine
// timed once a process (per routine, dtype and job) on a matrix of a quarter of the size (500 to
// 2000: about 1/64 of the call's own time), scaled by n^3. A rough figure (500 x 500 used 20
// threads too poorly: 4x too long at n = 4000), for the progress line of long calls;
// sizes below 1500 are not estimated (0: long_call runs them inline). `time_small(n0)` runs the
// routine at n0 and returns its seconds.
template <typename TimeSmall>
double cubic_estimate(std::atomic<double>& per_n3, lapack_int n, TimeSmall time_small) {
    if (n < 1500) return 0.0;
    double c = per_n3.load(std::memory_order_relaxed);
    if (c <= 0.0) {
        const lapack_int n0 = std::clamp<lapack_int>(n / 4, 500, 2000);
        c = time_small(n0) / (static_cast<double>(n0) * n0 * n0);
        per_n3.store(c, std::memory_order_relaxed);
    }
    const double nd = static_cast<double>(n);
    return c * nd * nd * nd;
}

// A deterministic n0 x n0 test matrix (Hermitian when `hermitian`), for cubic_estimate.
template <typename T>
std::vector<T> sample_matrix(lapack_int n0, bool hermitian) {
    std::vector<T> a(static_cast<size_t>(n0) * n0);
    for (lapack_int i = 0; i < n0; ++i)
        for (lapack_int j = 0; j < n0; ++j) {
            const double x = std::sin(0.37 * (i + 1) * (j + 2) + (hermitian ? 0.11 * (i + j) : 0.0));
            if constexpr (is_complex_v<T>) a[static_cast<size_t>(i) * n0 + j] = T(x, hermitian ? 0.0 : 0.5 * x);
            else a[static_cast<size_t>(i) * n0 + j] = T(x);
        }
    return a;
}

// After a long call: its own time per n^3 replaces the estimate's (a call at its full size
// uses the machine as the next ones will).
inline void learn_cubic(std::atomic<double>& per_n3, lapack_int n, double seconds) {
    if (n >= 1500) {
        const double nd = static_cast<double>(n);
        per_n3.store(seconds / (nd * nd * nd), std::memory_order_relaxed);
    }
}

template <typename F>
double seconds_of(F f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// dst (row-major n x n) = src read column-major, conjugated for complex T: the eigenvectors
// of A from those of A^T. Blocked for cache use.
template <typename T>
void transpose_conj_into(const T* src, T* dst, size_t n) {
    constexpr size_t B = 64;
    ParallelFor(0, (n + B - 1) / B, [&](size_t bi) {
        const size_t i0 = bi * B, i1 = std::min(n, i0 + B);
        for (size_t j0 = 0; j0 < n; j0 += B) {
            const size_t j1 = std::min(n, j0 + B);
            for (size_t i = i0; i < i1; ++i)
                for (size_t j = j0; j < j1; ++j) {
                    if constexpr (is_complex_v<T>) dst[i * n + j] = std::conj(src[j * n + i]);
                    else dst[i * n + j] = src[j * n + i];
                }
        }
    });
}

template <typename T>
bool eigh_t(const MatrixBase& in, VectorBase& w, MatrixBase* v) {
    std::vector<T> a;
    if (!copy_input<T>(in, a)) return false;
    const lapack_int n = static_cast<lapack_int>(in.rows());
    auto& wv = out_vector<real_of_t<T>>(w, "eigh");
    debug_trace::set_last(v ? "cpu.eigh.heevd" : "cpu.eigvalsh.heevd");
    // One LAPACK call: minutes at n = 10^4 on a laptop. On a thread of its own, with a progress
    // line and Ctrl-C's notice (core::long_call).
    static std::atomic<double> per_n3[2];
    const char job = v ? 'V' : 'N';
    const double est = cubic_estimate(per_n3[v ? 1 : 0], n, [job](lapack_int n0) {
        auto s = sample_matrix<T>(n0, true);
        std::vector<real_of_t<T>> sw(static_cast<size_t>(n0));
        return seconds_of([&] { (void)heevd<T>(job, n0, s.data(), sw.data()); });
    });
    lapack_int info = 0;
    learn_cubic(per_n3[v ? 1 : 0], n, seconds_of([&] {
        core::long_call(v ? "eigh" : "eigvalsh", est, [&] { info = heevd<T>(job, n, a.data(), wv.data()); });
    }));
    // NumPy's LinAlgError and message (it was RuntimeError; a NaN or infinity can stop ?heevd
    // converging).
    if (info > 0) throw linalg_error("Eigenvalues did not converge");
    if (info < 0) throw std::runtime_error("eigh: illegal argument to ?heevd");
    if (v) {
        auto& vm = out_matrix<T>(*v, "eigh");
        transpose_conj_into<T>(a.data(), vm.data(), static_cast<size_t>(n));
    }
    return true;
}

// --- General eigen decomposition (?geev), right eigenvectors.
// One ?geev call, row-major: complex T fills w (wi unused); real T fills wr, wi.
template <typename T>
lapack_int geev_call(char jobvr, lapack_int n, T* a, T* w, T* wi, T* vr, lapack_int ldvr) {
    if constexpr (std::is_same_v<T, std::complex<float>>)
        return LAPACKE_cgeev(LAPACK_ROW_MAJOR, 'N', jobvr, n, a, n, w, nullptr, 1, vr, ldvr);
    else if constexpr (std::is_same_v<T, std::complex<double>>)
        return LAPACKE_zgeev(LAPACK_ROW_MAJOR, 'N', jobvr, n, a, n, w, nullptr, 1, vr, ldvr);
    else if constexpr (std::is_same_v<T, float>)
        return LAPACKE_sgeev(LAPACK_ROW_MAJOR, 'N', jobvr, n, a, n, w, wi, nullptr, 1, vr, ldvr);
    else
        return LAPACKE_dgeev(LAPACK_ROW_MAJOR, 'N', jobvr, n, a, n, w, wi, nullptr, 1, vr, ldvr);
}

template <typename T>
bool eig_t(const MatrixBase& in, VectorBase& w, MatrixBase* v) {
    using C = std::complex<real_of_t<T>>;
    std::vector<T> a;
    if (!copy_input<T>(in, a)) return false;
    const lapack_int n = static_cast<lapack_int>(in.rows());
    auto& wv = out_vector<C>(w, "eig");
    if (n == 0) return true;  // empty results, as NumPy (geev rejected ldvr = 0: RuntimeError)
    std::vector<T> vr(v ? static_cast<size_t>(n) * n : 1);
    const char jobvr = v ? 'V' : 'N';
    const lapack_int ldvr = v ? n : 1;
    lapack_int info = 0;
    require_finite(a.data(), a.size(), "Array must not contain infs or NaNs");  // NumPy's eig message
    debug_trace::set_last(v ? "cpu.eig.geev" : "cpu.eigvals.geev");
    static std::atomic<double> per_n3[2];
    const double est = cubic_estimate(per_n3[v ? 1 : 0], n, [jobvr](lapack_int n0) {
        auto s = sample_matrix<T>(n0, false);
        std::vector<T> svr(jobvr == 'V' ? static_cast<size_t>(n0) * n0 : 1);
        if constexpr (is_complex_v<T>) {
            std::vector<T> sw(static_cast<size_t>(n0));
            return seconds_of([&] { (void)geev_call<T>(jobvr, n0, s.data(), sw.data(), nullptr, svr.data(), jobvr == 'V' ? n0 : 1); });
        } else {
            std::vector<T> swr(static_cast<size_t>(n0)), swi(static_cast<size_t>(n0));
            return seconds_of([&] { (void)geev_call<T>(jobvr, n0, s.data(), swr.data(), swi.data(), svr.data(), jobvr == 'V' ? n0 : 1); });
        }
    });
    const char* what = v ? "eig" : "eigvals";
    if constexpr (is_complex_v<T>) {
        learn_cubic(per_n3[v ? 1 : 0], n, seconds_of([&] {
            core::long_call(what, est, [&] { info = geev_call<T>(jobvr, n, a.data(), wv.data(), nullptr, vr.data(), ldvr); });
        }));
        if (v) {
            auto& vm = out_matrix<C>(*v, "eig");
            std::copy(vr.begin(), vr.end(), vm.data());
        }
    } else {
        std::vector<T> wr(n), wi(n);
        learn_cubic(per_n3[v ? 1 : 0], n, seconds_of([&] {
            core::long_call(what, est, [&] { info = geev_call<T>(jobvr, n, a.data(), wr.data(), wi.data(), vr.data(), ldvr); });
        }));
        C* wp = wv.data();
        for (lapack_int i = 0; i < n; ++i) wp[i] = C(wr[i], wi[i]);
        if (v) {
            // A complex pair (j, j+1) stores v_j = vr[:, j] + i vr[:, j+1]; v_{j+1} = conj(v_j).
            auto& vm = out_matrix<C>(*v, "eig");
            C* dst = vm.data();
            for (lapack_int j = 0; j < n; ++j) {
                if (wi[j] != 0 && j + 1 < n) {
                    for (lapack_int r = 0; r < n; ++r) {
                        const C z(vr[r * n + j], vr[r * n + j + 1]);
                        dst[r * n + j] = z;
                        dst[r * n + j + 1] = std::conj(z);
                    }
                    ++j;
                } else {
                    for (lapack_int r = 0; r < n; ++r) dst[r * n + j] = C(vr[r * n + j], 0);
                }
            }
        }
    }
    if (info > 0) throw linalg_error("Eigenvalues did not converge");
    if (info < 0) throw std::runtime_error("eig: illegal argument to ?geev");
    return true;
}

// --- Cholesky (?potrf), lower: A = L L^H.
template <typename T>
bool cholesky_t(const MatrixBase& in, MatrixBase& out) {
    std::vector<T> a;
    if (!copy_input<T>(in, a)) return false;
    const lapack_int n = static_cast<lapack_int>(in.rows());
    lapack_int info = 0;
    debug_trace::set_last("cpu.cholesky.potrf");
    // ?potrf('U') on the column-major A^T (its upper triangle is A's lower one): A^T = U^H U,
    // so A = U^T conj(U) and L = U^T, which is the column-major U read row-major. L is in the
    // buffer's lower triangle as it stands, real or complex.
    if constexpr (std::is_same_v<T, float>) info = LAPACKE_spotrf(LAPACK_COL_MAJOR, 'U', n, a.data(), std::max<lapack_int>(1, n));
    else if constexpr (std::is_same_v<T, double>) info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', n, a.data(), std::max<lapack_int>(1, n));
    else if constexpr (std::is_same_v<T, std::complex<float>>) info = LAPACKE_cpotrf(LAPACK_COL_MAJOR, 'U', n, a.data(), std::max<lapack_int>(1, n));
    else info = LAPACKE_zpotrf(LAPACK_COL_MAJOR, 'U', n, a.data(), std::max<lapack_int>(1, n));
    if (info > 0) throw pycauset::linalg_error("cholesky: matrix is not positive definite");
    if (info < 0) throw std::runtime_error("cholesky: illegal argument to ?potrf");
    auto& o = out_matrix<T>(out, "cholesky");
    T* dst = o.data();
    for (lapack_int i = 0; i < n; ++i)
        for (lapack_int j = 0; j < n; ++j) dst[i * n + j] = j <= i ? a[i * n + j] : T(0);
    return true;
}

// --- QR, k = min(m, n) reflectors. Reduced: Q m x k, R k x n. Complete: Q m x m, R m x n (the
// shapes of the outputs say which). NumPy's routine on NumPy's layout: ?geqrf + ?orgqr / ?ungqr
// on a column-major copy. (The LQ of the row-major buffer, A^T, has the same reflectors in exact
// arithmetic, but a subcolumn whose leading entry is exactly 0 after the earlier reflectors
// came out +0 there and -0 in NumPy's route, and the reflector's sign follows it: a row of R and
// a column of Q of a full-rank matrix were -1 times NumPy's; VERIFY 364.)
template <typename T>
bool qr_t(const MatrixBase& in, MatrixBase& qm, MatrixBase& rm) {
    std::vector<T> a;
    if (!copy_input<T>(in, a)) return false;
    const lapack_int m = static_cast<lapack_int>(in.rows()), n = static_cast<lapack_int>(in.cols());
    const lapack_int k = std::min(m, n);
    const lapack_int qc = static_cast<lapack_int>(qm.cols()), rr = static_cast<lapack_int>(rm.rows());
    if (qm.rows() != in.rows() || (qc != k && qc != m) || rr != qc || rm.cols() != in.cols()) contract("qr");
    // The column-major m x max(n, qc) buffer: A's columns, then zeros for ?orgqr's extra columns.
    const lapack_int w = std::max(n, qc);
    std::vector<T> c(static_cast<size_t>(std::max<lapack_int>(m, 1)) * std::max<lapack_int>(w, 1), T(0));
    for (lapack_int i = 0; i < m; ++i)
        for (lapack_int j = 0; j < n; ++j) c[static_cast<size_t>(j) * m + i] = a[static_cast<size_t>(i) * n + j];
    std::vector<T> tau(std::max<lapack_int>(k, 1));
    lapack_int info = 0;
    debug_trace::set_last("cpu.qr.geqrf");
    const lapack_int ld = std::max<lapack_int>(m, 1);
    if (k > 0) {
        if constexpr (std::is_same_v<T, float>) info = LAPACKE_sgeqrf(LAPACK_COL_MAJOR, m, n, c.data(), ld, tau.data());
        else if constexpr (std::is_same_v<T, double>) info = LAPACKE_dgeqrf(LAPACK_COL_MAJOR, m, n, c.data(), ld, tau.data());
        else if constexpr (std::is_same_v<T, std::complex<float>>) info = LAPACKE_cgeqrf(LAPACK_COL_MAJOR, m, n, c.data(), ld, tau.data());
        else info = LAPACKE_zgeqrf(LAPACK_COL_MAJOR, m, n, c.data(), ld, tau.data());
        if (info != 0) throw std::runtime_error("qr: ?geqrf failed");
    }
    auto& r = out_matrix<T>(rm, "qr");
    T* rp = r.data();
    for (lapack_int i = 0; i < rr; ++i)
        for (lapack_int j = 0; j < n; ++j) rp[static_cast<size_t>(i) * n + j] = (i < k && j >= i) ? c[static_cast<size_t>(j) * m + i] : T(0);
    auto& qo = out_matrix<T>(qm, "qr");
    T* q = qo.data();
    if (qc > 0) {
        for (lapack_int j = n; j < qc; ++j) std::fill(c.begin() + static_cast<size_t>(j) * m, c.begin() + static_cast<size_t>(j + 1) * m, T(0));
        if constexpr (std::is_same_v<T, float>) info = LAPACKE_sorgqr(LAPACK_COL_MAJOR, m, qc, k, c.data(), ld, tau.data());
        else if constexpr (std::is_same_v<T, double>) info = LAPACKE_dorgqr(LAPACK_COL_MAJOR, m, qc, k, c.data(), ld, tau.data());
        else if constexpr (std::is_same_v<T, std::complex<float>>) info = LAPACKE_cungqr(LAPACK_COL_MAJOR, m, qc, k, c.data(), ld, tau.data());
        else info = LAPACKE_zungqr(LAPACK_COL_MAJOR, m, qc, k, c.data(), ld, tau.data());
        if (info != 0) throw std::runtime_error("qr: ?orgqr failed");
    }
    for (lapack_int i = 0; i < m; ++i)
        for (lapack_int j = 0; j < qc; ++j) q[static_cast<size_t>(i) * qc + j] = c[static_cast<size_t>(j) * m + i];
    return true;
}

// --- LU with partial pivoting (LuFactor.hpp, ?getrf's result): A = P L U, P m x m (real), L m x k unit lower, U k x n.
// A singular A still factors (U has a zero pivot), as SciPy's lu.
template <typename T>
bool lu_t(const MatrixBase& in, MatrixBase& pm, MatrixBase& lm, MatrixBase& um) {
    std::vector<T> a;
    if (!copy_input<T>(in, a)) return false;
    const lapack_int m = static_cast<lapack_int>(in.rows()), n = static_cast<lapack_int>(in.cols());
    const lapack_int k = std::min(m, n);
    std::vector<lapack_int> ipiv(std::max<lapack_int>(k, 1));
    lapack_int info = 0;
    debug_trace::set_last("cpu.lu");
    if (k > 0) {
        // The factorization works on columns: A's transpose in and out (as LAPACKE's row-major
        // interface did), O(mn) next to the O(mn min(m, n)) factorization.
        std::vector<T> c(a.size());
        for (lapack_int i = 0; i < m; ++i)
            for (lapack_int j = 0; j < n; ++j) c[static_cast<size_t>(j) * m + i] = a[static_cast<size_t>(i) * n + j];
        info = lu_factor<T>(m, n, c.data(), m, ipiv.data());
        for (lapack_int i = 0; i < m; ++i)
            for (lapack_int j = 0; j < n; ++j) a[static_cast<size_t>(i) * n + j] = c[static_cast<size_t>(j) * m + i];
    }
    (void)info;  // a zero pivot: A is singular and still factored
    T* u = out_matrix<T>(um, "lu").data();
    for (lapack_int i = 0; i < k; ++i)
        for (lapack_int j = 0; j < n; ++j) u[i * n + j] = j >= i ? a[i * n + j] : T(0);
    T* l = out_matrix<T>(lm, "lu").data();
    for (lapack_int i = 0; i < m; ++i)
        for (lapack_int j = 0; j < k; ++j) l[i * k + j] = j < i ? a[i * n + j] : (j == i ? T(1) : T(0));
    using R = real_of_t<T>;
    R* p = out_matrix<R>(pm, "lu").data();
    std::fill(p, p + static_cast<size_t>(m) * m, R(0));
    std::vector<lapack_int> perm(m);
    for (lapack_int i = 0; i < m; ++i) perm[i] = i;
    for (lapack_int i = 0; i < k; ++i) std::swap(perm[i], perm[ipiv[i] - 1]);
    for (lapack_int i = 0; i < m; ++i) p[perm[i] * m + i] = R(1);
    return true;
}

// --- LU pivots for det / slogdet (LuFactor.hpp): the diagonal of U and the permutation's parity.
template <typename T>
bool pivots_t(const MatrixBase& in, LuPivots& out) {
    std::vector<T> a;
    if (!copy_input<T>(in, a)) return false;
    const lapack_int n = static_cast<lapack_int>(in.rows());
    std::vector<lapack_int> ipiv(std::max<lapack_int>(n, 1));
    lapack_int info = 0;
    debug_trace::set_last("cpu.det.lu");
    if (n > 0) {
        // The LU of A itself, as NumPy's (the buffer transposed to column-major, O(n^2) next to the
        // O(n^3) factorization). The LU of A^T has the same determinant in exact arithmetic but
        // other roundings: an exactly singular integer matrix gave -5.3e-15 (NumPy 0.0; VERIFY 70).
        for (lapack_int i = 0; i < n; ++i)
            for (lapack_int j = i + 1; j < n; ++j)
                std::swap(a[static_cast<size_t>(i) * n + j], a[static_cast<size_t>(j) * n + i]);
        info = lu_factor<T>(n, n, a.data(), n, ipiv.data());
    }
    (void)info;  // > 0: an exact zero pivot, which the diagonal of U shows
    out.pivots.resize(n);
    out.odd_permutation = false;
    for (lapack_int i = 0; i < n; ++i) {
        out.pivots[i] = std::complex<double>(a[static_cast<size_t>(i) * n + i]);
        if (ipiv[i] != i + 1) out.odd_permutation = !out.odd_permutation;
    }
    return true;
}

}  // namespace

void CpuSolver::eigh(const MatrixBase& in, VectorBase& w, MatrixBase& v, char) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    if (eigh_t<float>(in, w, &v) || eigh_t<double>(in, w, &v) || eigh_t<std::complex<float>>(in, w, &v) ||
        eigh_t<std::complex<double>>(in, w, &v)) return;
    contract("eigh");
}

void CpuSolver::eigvalsh(const MatrixBase& in, VectorBase& w, char) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    if (eigh_t<float>(in, w, nullptr) || eigh_t<double>(in, w, nullptr) || eigh_t<std::complex<float>>(in, w, nullptr) ||
        eigh_t<std::complex<double>>(in, w, nullptr)) return;
    contract("eigvalsh");
}

void CpuSolver::eig(const MatrixBase& in, VectorBase& w, MatrixBase& v) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    if (eig_t<float>(in, w, &v) || eig_t<double>(in, w, &v) || eig_t<std::complex<float>>(in, w, &v) ||
        eig_t<std::complex<double>>(in, w, &v)) return;
    contract("eig");
}

void CpuSolver::eigvals(const MatrixBase& in, VectorBase& w) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    if (eig_t<float>(in, w, nullptr) || eig_t<double>(in, w, nullptr) || eig_t<std::complex<float>>(in, w, nullptr) ||
        eig_t<std::complex<double>>(in, w, nullptr)) return;
    contract("eigvals");
}

void CpuSolver::cholesky(const MatrixBase& in, MatrixBase& out) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    if (cholesky_t<float>(in, out) || cholesky_t<double>(in, out) || cholesky_t<std::complex<float>>(in, out) ||
        cholesky_t<std::complex<double>>(in, out)) return;
    contract("cholesky");
}

LuPivots CpuSolver::lu_pivots(const MatrixBase& in) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    LuPivots out;
    if (pivots_t<float>(in, out) || pivots_t<double>(in, out) || pivots_t<std::complex<float>>(in, out) ||
        pivots_t<std::complex<double>>(in, out)) return out;
    contract("lu_pivots");
}

void CpuSolver::lu(const MatrixBase& in, MatrixBase& p, MatrixBase& l, MatrixBase& u) {
    if (lu_t<float>(in, p, l, u) || lu_t<double>(in, p, l, u) || lu_t<std::complex<float>>(in, p, l, u) ||
        lu_t<std::complex<double>>(in, p, l, u)) return;
    contract("lu");
}

void CpuSolver::qr(const MatrixBase& in, MatrixBase& q, MatrixBase& r) {
    if (qr_t<float>(in, q, r) || qr_t<double>(in, q, r) || qr_t<std::complex<float>>(in, q, r) ||
        qr_t<std::complex<double>>(in, q, r)) return;
    contract("qr");
}

}  // namespace pycauset
