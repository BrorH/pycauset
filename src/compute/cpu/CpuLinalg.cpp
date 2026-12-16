// LAPACK kernels for eigen decompositions, Cholesky and QR, one template per
// family for float, double, complex<float>, complex<double>.
//
// Kernel contract: the input is a plain DenseMatrix<T> (the entry functions in
// math/LinearAlgebra.cpp normalise every dtype, structure and view with convert in NumPy's
// LAPACK dtype); outputs are DenseMatrix / DenseVector of the documented element types.
// Anything else is a contract violation and throws.
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include <complex>
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/core/Errors.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/compute/cpu/WorkEstimate.hpp"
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

// The kernels' input, a plain dense matrix of T (with_lapack_input checked it), copied into a
// row-major buffer (LAPACK overwrites it).
template <typename T>
void copy_input(const MatrixBase& in, std::vector<T>& buf, const char* op, double factor, bool eigen = false) {
    const auto& m = cls::expect<DenseMatrix<T>>(in);
    // `factor` copies of the operand: the copy itself and the routine's workspace in RAM.
    cpu_detail::require_ram(op, factor * static_cast<double>(in.rows()) * static_cast<double>(in.cols()) * sizeof(T), eigen);
    buf.assign(m.data(), m.data() + in.rows() * in.cols());
}

// The outputs the entry made for the input's type (cls::expect throws for another class).
template <typename T>
DenseMatrix<T>& out_matrix(MatrixBase& m) {
    auto& d = cls::expect<DenseMatrix<T>>(m);
    d.set_scalar(1.0);
    return d;
}

template <typename T>
DenseVector<T>& out_vector(VectorBase& v) {
    auto& d = cls::expect<DenseVector<T>>(v);
    d.set_scalar(1.0);
    return d;
}

// f(type_tag<T>{}) for the input's LAPACK type T. The kernels' contract is a plain dense
// float32 / float64 / complex64 / complex128 matrix (the conjugation of real storage is plain);
// anything else is the entry's bug (contract).
template <typename F>
void with_lapack_input(const MatrixBase& in, const char* op, F&& f) {
    if (in.get_structure() != Structure::DENSE || !is_plain(in) ||
        !visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(in.get_data_type(), f))
        contract(op);
}

}  // namespace

namespace cpu_detail {
void require_ram(const char* op, double bytes, bool eigen) {
    auto& g = core::MemoryGovernor::instance();
    const double avail = static_cast<double>(g.get_available_system_ram());
    const double reserve = static_cast<double>(g.get_safety_margin());
    const double room = avail > reserve ? avail - reserve : 0.0;
    if (avail <= 0.0 || bytes <= room) return;  // (no figure from the OS: no check)
    // The call's own name where there is one (inv runs solve's kernel: "inverse", not "solve").
    if (const char* name = core::operation_name()) op = name;
    auto human = [](double b, char* out, size_t size) {
        if (b >= 1e9) std::snprintf(out, size, "%.1f GB", b / 1e9);
        else std::snprintf(out, size, "%.0f MB", b / 1e6);
    };
    char need[32], free_[32];
    human(bytes, need, sizeof need);
    human(room, free_, sizeof free_);
    char msg[640];
    std::snprintf(msg, sizeof msg,
                  "%s: the dense solve needs about %s of RAM (LAPACK works on the whole matrix in memory, "
                  "with its workspace), and about %s are free above the memory reserve; refused rather than "
                  "swap the machine%s",
                  op, need, free_,
                  eigen ? ". With k (pc.eigh(a, k=...), pc.eigvalsh, pc.eig, pc.eigvals) the k eigenpairs of largest "
                          "magnitude are computed out of core"
                        : "");
    throw pycauset::storage_error(msg);
}
}  // namespace cpu_detail

namespace {

// Every LAPACK call here is column-major on the row-major buffer, i.e. on A^T, so LAPACKE does
// not transpose operands in and out (that cost about half of each factorization).

// --- Hermitian / symmetric eigen decomposition (?syevd / ?heevd) reading A's lower triangle
// (NumPy's UPLO='L'), which is the upper triangle of the column-major A^T. A^T is A (real
// symmetric) or conj(A) (Hermitian): the same eigenvalues, and eigenvectors conj(v).
template <typename T>
lapack_int heevd(char jobz, lapack_int n, T* a, real_of_t<T>* w) {
    return blas::heevd(LAPACK_COL_MAJOR, jobz, 'U', n, a, std::max<lapack_int>(1, n), w);
}

// n^3, 4x for complex values: a factorization's work for its estimate (WorkEstimate.hpp).
template <typename T>
double cube_work(double n) {
    return n * n * n * (is_complex_v<T> ? 4.0 : 1.0);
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
                    dst[i * n + j] = rules::Rules<T>::conj(src[j * n + i]);
                }
        }
    });
}

template <typename T>
void eigh_t(const MatrixBase& in, VectorBase& w, MatrixBase* v) {
    std::vector<T> a;
    // ?heevd with vectors: lwork n^2 complex and lrwork 2n^2 real besides the copy (measured peak
    // of eigvalsh about 2.1-2.3x the n^2 complex matrix, its input included).
    copy_input<T>(in, a, v ? "eigh" : "eigvalsh", v ? 3.0 : 1.1, true);
    const lapack_int n = static_cast<lapack_int>(in.rows());
    auto& wv = out_vector<real_of_t<T>>(w);
    debug_trace::set_last(v ? "cpu.eigh.heevd" : "cpu.eigvalsh.heevd");
    // One LAPACK call (minutes at n = 10^4 on a laptop): a blocking step of the operation, for
    // its progress line and the Ctrl-C notice (WorkEstimate.hpp).
    const char job = v ? 'V' : 'N';
    const lapack_int info = cpu::blocking(v ? cpu::Work::EighVectors : cpu::Work::EighValues, cube_work<T>(n),
                                          [&] { return heevd<T>(job, n, a.data(), wv.data()); });
    // NumPy's LinAlgError and message (a NaN or infinity can stop ?heevd converging).
    if (info > 0) throw linalg_error("Eigenvalues did not converge");
    if (info < 0) throw std::runtime_error("eigh: illegal argument to ?heevd");
    if (v) {
        auto& vm = out_matrix<T>(*v);
        transpose_conj_into<T>(a.data(), vm.data(), static_cast<size_t>(n));
    }
}

// --- General eigen decomposition (?geev), right eigenvectors.
// One ?geev call, row-major: complex T fills w (wi unused); real T fills wr, wi.
template <typename T>
lapack_int geev_call(char jobvr, lapack_int n, T* a, T* w, T* wi, T* vr, lapack_int ldvr) {
    return blas::geev(LAPACK_ROW_MAJOR, 'N', jobvr, n, a, n, w, wi, nullptr, 1, vr, ldvr);
}

template <typename T>
void eig_t(const MatrixBase& in, VectorBase& w, MatrixBase* v) {
    using C = std::complex<real_of_t<T>>;
    std::vector<T> a;
    copy_input<T>(in, a, v ? "eig" : "eigvals", v ? 2.2 : 1.1, true);
    const lapack_int n = static_cast<lapack_int>(in.rows());
    auto& wv = out_vector<C>(w);
    if (n == 0) return;  // empty results, as NumPy (geev rejected ldvr = 0: RuntimeError)
    std::vector<T> vr(v ? static_cast<size_t>(n) * n : 1);
    const char jobvr = v ? 'V' : 'N';
    const lapack_int ldvr = v ? n : 1;
    lapack_int info = 0;
    require_finite(a.data(), a.size(), "Array must not contain infs or NaNs");  // NumPy's eig message
    debug_trace::set_last(v ? "cpu.eig.geev" : "cpu.eigvals.geev");
    const cpu::Work kind = v ? cpu::Work::EigVectors : cpu::Work::EigValues;
    if constexpr (is_complex_v<T>) {
        info = cpu::blocking(kind, cube_work<T>(n), [&] { return geev_call<T>(jobvr, n, a.data(), wv.data(), nullptr, vr.data(), ldvr); });
        if (v) {
            auto& vm = out_matrix<C>(*v);
            std::copy(vr.begin(), vr.end(), vm.data());
        }
    } else {
        std::vector<T> wr(n), wi(n);
        info = cpu::blocking(kind, cube_work<T>(n), [&] { return geev_call<T>(jobvr, n, a.data(), wr.data(), wi.data(), vr.data(), ldvr); });
        C* wp = wv.data();
        for (lapack_int i = 0; i < n; ++i) wp[i] = C(wr[i], wi[i]);
        if (v) {
            // A complex pair (j, j+1) stores v_j = vr[:, j] + i vr[:, j+1]; v_{j+1} = conj(v_j).
            auto& vm = out_matrix<C>(*v);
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
}

// --- Cholesky (?potrf), lower: A = L L^H.
template <typename T>
void cholesky_t(const MatrixBase& in, MatrixBase& out) {
    std::vector<T> a;
    copy_input<T>(in, a, "cholesky", 1.1);
    const lapack_int n = static_cast<lapack_int>(in.rows());
    lapack_int info = 0;
    debug_trace::set_last("cpu.cholesky.potrf");
    // ?potrf('U') on the column-major A^T (its upper triangle is A's lower one): A^T = U^H U,
    // so A = U^T conj(U) and L = U^T, which is the column-major U read row-major. L is in the
    // buffer's lower triangle as it stands, real or complex.
    info = cpu::blocking(cpu::Work::Cholesky, cube_work<T>(n), [&] {
        return blas::potrf(LAPACK_COL_MAJOR, 'U', n, a.data(), std::max<lapack_int>(1, n));
    });
    if (info > 0) throw pycauset::linalg_error("cholesky: matrix is not positive definite");
    if (info < 0) throw std::runtime_error("cholesky: illegal argument to ?potrf");
    auto& o = out_matrix<T>(out);
    T* dst = o.data();
    for (lapack_int i = 0; i < n; ++i)
        for (lapack_int j = 0; j < n; ++j) dst[i * n + j] = j <= i ? a[i * n + j] : T(0);
}

// --- QR, k = min(m, n) reflectors. Reduced: Q m x k, R k x n. Complete: Q m x m, R m x n (the
// shapes of the outputs say which). NumPy's routine on NumPy's layout: ?geqrf + ?orgqr / ?ungqr
// on a column-major copy. (The LQ of the row-major buffer, A^T, has the same reflectors in exact
// arithmetic, but a subcolumn whose leading entry is exactly 0 after the earlier reflectors
// came out +0 there and -0 in NumPy's route, and the reflector's sign follows it: a row of R and
// a column of Q of a full-rank matrix are -1 times NumPy's.)
template <typename T>
void qr_t(const MatrixBase& in, MatrixBase& qm, MatrixBase& rm) {
    std::vector<T> a;
    copy_input<T>(in, a, "qr", 2.0);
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
        const double work = double(m) * n * k * (is_complex_v<T> ? 4.0 : 1.0);
        info = cpu::blocking(cpu::Work::Qr, work, [&] {
            return blas::geqrf(LAPACK_COL_MAJOR, m, n, c.data(), ld, tau.data());
        });
        if (info != 0) throw std::runtime_error("qr: ?geqrf failed");
    }
    auto& r = out_matrix<T>(rm);
    T* rp = r.data();
    for (lapack_int i = 0; i < rr; ++i)
        for (lapack_int j = 0; j < n; ++j) rp[static_cast<size_t>(i) * n + j] = (i < k && j >= i) ? c[static_cast<size_t>(j) * m + i] : T(0);
    auto& qo = out_matrix<T>(qm);
    T* q = qo.data();
    if (qc > 0) {
        for (lapack_int j = n; j < qc; ++j) std::fill(c.begin() + static_cast<size_t>(j) * m, c.begin() + static_cast<size_t>(j + 1) * m, T(0));
        core::long_run_check_interrupt();  // between the two LAPACK steps
        const double work = double(m) * qc * k * (is_complex_v<T> ? 4.0 : 1.0);
        info = cpu::blocking(cpu::Work::Qr, work, [&] {
            return blas::orgqr(LAPACK_COL_MAJOR, m, qc, k, c.data(), ld, tau.data());
        });
        if (info != 0) throw std::runtime_error("qr: ?orgqr failed");
    }
    for (lapack_int i = 0; i < m; ++i)
        for (lapack_int j = 0; j < qc; ++j) q[static_cast<size_t>(i) * qc + j] = c[static_cast<size_t>(j) * m + i];
}

// --- LU with partial pivoting (LuFactor.hpp, ?getrf's result): A = P L U, P m x m (real), L m x k unit lower, U k x n.
// A singular A still factors (U has a zero pivot), as SciPy's lu.
template <typename T>
void lu_t(const MatrixBase& in, MatrixBase& pm, MatrixBase& lm, MatrixBase& um) {
    std::vector<T> a;
    copy_input<T>(in, a, "lu", 2.0);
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
    T* u = out_matrix<T>(um).data();
    for (lapack_int i = 0; i < k; ++i)
        for (lapack_int j = 0; j < n; ++j) u[i * n + j] = j >= i ? a[i * n + j] : T(0);
    T* l = out_matrix<T>(lm).data();
    for (lapack_int i = 0; i < m; ++i)
        for (lapack_int j = 0; j < k; ++j) l[i * k + j] = j < i ? a[i * n + j] : (j == i ? T(1) : T(0));
    using R = real_of_t<T>;
    R* p = out_matrix<R>(pm).data();
    std::fill(p, p + static_cast<size_t>(m) * m, R(0));
    std::vector<lapack_int> perm(m);
    for (lapack_int i = 0; i < m; ++i) perm[i] = i;
    for (lapack_int i = 0; i < k; ++i) std::swap(perm[i], perm[ipiv[i] - 1]);
    for (lapack_int i = 0; i < m; ++i) p[perm[i] * m + i] = R(1);
}

// --- LU pivots for det / slogdet (LuFactor.hpp): the diagonal of U and the permutation's parity.
template <typename T>
void pivots_t(const MatrixBase& in, LuPivots& out) {
    std::vector<T> a;
    copy_input<T>(in, a, "det", 1.1);
    const lapack_int n = static_cast<lapack_int>(in.rows());
    std::vector<lapack_int> ipiv(std::max<lapack_int>(n, 1));
    lapack_int info = 0;
    debug_trace::set_last("cpu.det.lu");
    if (n > 0) {
        // The LU of A itself, as NumPy's (the buffer transposed to column-major, O(n^2) next to the
        // O(n^3) factorization). The LU of A^T has the same determinant in exact arithmetic but
        // other roundings: an exactly singular integer matrix gives -5.3e-15 where NumPy gives 0.0.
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
}

}  // namespace

// The lower triangle of `in` is read (NumPy's UPLO = 'L').
void CpuSolver::eigh(const MatrixBase& in, VectorBase& w, MatrixBase& v) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_input(in, "eigh", [&](auto t) { eigh_t<typename decltype(t)::type>(in, w, &v); });
}

// The lower triangle of `in` is read (NumPy's UPLO = 'L').
void CpuSolver::eigvalsh(const MatrixBase& in, VectorBase& w) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_input(in, "eigvalsh", [&](auto t) { eigh_t<typename decltype(t)::type>(in, w, nullptr); });
}

void CpuSolver::eig(const MatrixBase& in, VectorBase& w, MatrixBase& v) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_input(in, "eig", [&](auto t) { eig_t<typename decltype(t)::type>(in, w, &v); });
}

void CpuSolver::eigvals(const MatrixBase& in, VectorBase& w) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_input(in, "eigvals", [&](auto t) { eig_t<typename decltype(t)::type>(in, w, nullptr); });
}

void CpuSolver::cholesky(const MatrixBase& in, MatrixBase& out) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_input(in, "cholesky", [&](auto t) { cholesky_t<typename decltype(t)::type>(in, out); });
}

LuPivots CpuSolver::lu_pivots(const MatrixBase& in) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    LuPivots out;
    with_lapack_input(in, "lu_pivots", [&](auto t) { pivots_t<typename decltype(t)::type>(in, out); });
    return out;
}

void CpuSolver::lu(const MatrixBase& in, MatrixBase& p, MatrixBase& l, MatrixBase& u) {
    with_lapack_input(in, "lu", [&](auto t) { lu_t<typename decltype(t)::type>(in, p, l, u); });
}

void CpuSolver::qr(const MatrixBase& in, MatrixBase& q, MatrixBase& r) {
    with_lapack_input(in, "qr", [&](auto t) { qr_t<typename decltype(t)::type>(in, q, r); });
}

}  // namespace pycauset
