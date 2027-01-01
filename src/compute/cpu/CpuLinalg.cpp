// The dense LAPACK kernels: eigen decompositions, Cholesky, LU, QR, SVD, solve, lstsq, the
// triangular solve and the blocked triangular inverse, one template per family for float,
// double, complex<float>, complex<double>.
//
// Kernel contract: an input is any matrix, read once in the LAPACK dtype the entry names into the
// routine's own memory (math/Load.hpp: LAPACK overwrites it, so this is the one copy a call makes);
// outputs are DenseMatrix / DenseVector of the documented element types.
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/math/Load.hpp"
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
#include <span>
#include <vector>

#include "pycauset/core/Errors.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/compute/cpu/WorkEstimate.hpp"
#include "pycauset/core/ParallelUtils.hpp"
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
    blas::raw::LAPACKE_set_nancheck(0);
    return true;
}();

using cpu_detail::require_blas_dims;

[[noreturn]] void contract(const char* op) {
    throw std::invalid_argument(std::string(op) + ": kernel contract is a float32/float64/complex64/complex128 routine of fitting shapes");
}

// The outputs the entry made for the input's type (cls::expect throws for another class).
template <typename T>
DenseMatrix<T>& out_matrix(MatrixBase& m) {
    auto& d = cls::expect<DenseMatrix<T>>(m);
    d.set_scalar(1.0);
    return d;
}

// An output the entry made, written whole from the kernel's own buffers by the shared band writer
// (io::write_rows, core/Stored.hpp): fill(i0, i1, dst) writes rows [i0, i1), row i at
// dst + (i - i0) * cols.
template <typename T, typename F>
void write_rows(MatrixBase& out, F&& fill) {
    auto& d = out_matrix<T>(out);
    io::write_rows<T>(d, d.cols(), fill);
}

template <typename T>
DenseVector<T>& out_vector(VectorBase& v) {
    auto& d = cls::expect<DenseVector<T>>(v);
    d.set_scalar(1.0);
    return d;
}

// f(type_tag<T>{}) for the LAPACK dtype `dt` a routine works in, float32 / float64 / complex64 / complex128;
// anything else is the entry's bug (contract). Outputs are checked by cls::expect.
template <typename F>
void with_lapack_type(const char* op, DataType dt, F&& f) {
    if (!visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(dt, f)) contract(op);
}

}  // namespace

core::Cost cpu::lapack_cost(const char* label, DataType dt, double held, std::initializer_list<const MatrixBase*> loaded,
                            double writing) {
    // An operand of another dtype or layout is read straight into the routine's copy, a band at a time (math/Load.hpp).
    double staging = 0.0;
    for (const MatrixBase* x : loaded) staging = std::max(staging, static_cast<double>(load_staging(*x, dt)));
    const auto bytes = [&](double b) { return b >= 1.8e19 ? UINT64_MAX : static_cast<uint64_t>(b); };
    const uint64_t need = bytes(held + staging);
    // One route, in RAM: the copy and its workspace claimed for the call;
    // the outputs are placed (in RAM from the claim while they fit, else in files).
    core::Cost c = core::one_route(label, "ram.lapack", need, 1.0, "LAPACK works on the whole matrix in memory, with its workspace");
    if (writing >= 0) c.routes[0].work_writing = std::min(bytes(writing), need);
    return c;
}

// OpenBLAS's working buffers, a share for each thread, touched by the process's first blocked call and kept after: up to
// 34.4 MiB on the maintainer's PC with 20 threads (inv of 1,500; solve of 3,000 27.0; 1 January 2027), 1-9 MB at n = 800-2,000
// on a cloud machine (each call in a process of its own, beside its arrays and workspace). Counted for a copy of at least
// 12 MiB; a smaller call's share stays within the reserve. (It was 32 MiB, of which 24 were the speed probe's three blocks:
// WorkEstimate.cpp claims its own.)
double cpu::blas_buffers(double copy_bytes) {
    constexpr double kMiB = double(uint64_t{1} << 20);
    return copy_bytes >= 12 * kMiB ? std::max(12.0, 1.75 * static_cast<double>(ThreadPool::get_num_threads())) * kMiB : 0.0;
}

namespace {
// The bytes a dense factorization holds while the routine runs: its own buffers (`held` elements of `dt`) and the
// workspace LAPACK's query asks for (blas::*_workspace, which LAPACKE allocates around the call); `kept` elements of
// them while its outputs are written. (They were copies of the operand, measured at 3,000: eig 2.2 for 4.0 used, as
// LAPACKE transposed the row-major operand and vectors; svd 5.4.)
struct Held {
    double bytes, writing;
    Held(DataType dt, double held, double kept, const blas::Workspace& ws) {
        const double width = rules::element_bits(dt) / 8, real = width / (is_complex_dtype(dt) ? 2 : 1);
        bytes = (held + ws.work) * width + ws.rwork * real + ws.iwork * sizeof(lapack_int);
        writing = kept * width;
        const double buffers = cpu::blas_buffers(held * width);
        bytes += buffers, writing += buffers;
    }
};

// query(T{}) for the LAPACK dtype `dt`: a routine's workspace (none for an empty operand).
template <typename F>
blas::Workspace workspace(DataType dt, bool empty, const F& query) {
    blas::Workspace ws;
    if (!visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(dt, [&](auto t) {
            if (!empty) ws = query(static_cast<typename decltype(t)::type*>(nullptr));
        }))
        throw std::logic_error("lapack_cost: not a LAPACK dtype");
    return ws;
}

void declare_eigen(cpu::EigenCost& c, uint64_t n, DataType values, DataType vectors, bool wanted) {
    if (wanted) c.vectors = c.returned("vectors", {n, n, vectors}, core::How::Once);
    c.values = c.returned("values", core::Shape::vector(n, values), core::How::Once);
    c.hint = "With k (pc.eigh(a, k=...), pc.eigvalsh, pc.eig, pc.eigvals) the k eigenpairs of largest magnitude "
             "are computed out of core";
}
}  // namespace

// The column-major copy, which then holds the vectors.
cpu::EigenCost cpu::eigh_cost(uint64_t n, DataType dt, bool vectors, std::initializer_list<const MatrixBase*> loaded) {
    const double nn = static_cast<double>(n) * static_cast<double>(n);
    const Held h(dt, nn, nn, workspace(dt, n == 0, [&](auto* t) { return blas::heevd_workspace(vectors ? 'V' : 'N', static_cast<lapack_int>(n), t); }));
    EigenCost c{lapack_cost(vectors ? "eigh" : "eigvalsh", dt, h.bytes, loaded, h.writing), {}};
    declare_eigen(c, n, promotion::resolve_real(dt), dt, vectors);
    return c;
}

// The copy (the vectors are written from it), the right vectors and a real routine's wr, wi.
cpu::EigenCost cpu::eig_cost(uint64_t n, DataType dt, bool vectors, std::initializer_list<const MatrixBase*> loaded) {
    const double nn = static_cast<double>(n) * static_cast<double>(n);
    const double held = nn + (vectors ? nn : 0.0) + (is_complex_dtype(dt) ? 0.0 : 2.0 * static_cast<double>(n));
    const Held h(dt, held, nn, workspace(dt, n == 0, [&](auto* t) { return blas::geev_workspace(vectors ? 'V' : 'N', static_cast<lapack_int>(n), t); }));
    EigenCost c{lapack_cost(vectors ? "eig" : "eigvals", dt, h.bytes, loaded, h.writing), {}};
    declare_eigen(c, n, promotion::resolve_complex(dt), promotion::resolve_complex(dt), vectors);
    return c;
}

// ?geqrf + ?orgqr: the m x max(n, k) column-major buffer, Q's columns at the end, and tau.
cpu::QrCost cpu::qr_cost(uint64_t m, uint64_t n, uint64_t k, DataType dt, std::initializer_list<const MatrixBase*> loaded) {
    const bool empty = m == 0 || n == 0;
    const double held = empty ? 0.0 : static_cast<double>(m) * static_cast<double>(std::max(n, k)) + static_cast<double>(std::min(m, n));
    const Held h(dt, held, held, workspace(dt, empty, [&](auto* t) {
        return blas::qr_workspace(static_cast<lapack_int>(m), static_cast<lapack_int>(n), static_cast<lapack_int>(k), t);
    }));
    QrCost c{lapack_cost("qr", dt, h.bytes, loaded, h.writing), {}};
    c.q = c.returned("Q", {m, k, dt}, core::How::Once);
    c.r = c.returned("R", {k, n, dt, k == n ? Structure::TRIANGULAR : Structure::DENSE, k == n}, core::How::Once);
    return c;
}

// ?gesdd: the copy, freed before the outputs are written, and the factors' buffers.
cpu::SvdCost cpu::svd_cost(uint64_t m, uint64_t n, uint64_t uc, uint64_t vr, DataType dt, std::initializer_list<const MatrixBase*> loaded) {
    const uint64_t k = std::min(m, n);
    const char job = uc == 0 ? 'N' : uc == k && vr == k ? 'S' : 'A';
    const bool empty = k == 0;
    const double factors = empty ? 0.0 : static_cast<double>(m) * static_cast<double>(uc) + static_cast<double>(vr) * static_cast<double>(n);
    const Held h(dt, static_cast<double>(m) * static_cast<double>(n) + factors, factors, workspace(dt, empty, [&](auto* t) {
        return blas::gesdd_workspace(job, static_cast<lapack_int>(m), static_cast<lapack_int>(n), static_cast<lapack_int>(std::max<uint64_t>(1, vr)), t);
    }));
    SvdCost c{lapack_cost(uc || vr ? "svd" : "svdvals", dt, h.bytes, loaded, h.writing), {}};
    c.u = c.returned("U", {m, uc, dt}, core::How::Once);
    c.s = c.returned("s", core::Shape::vector(k, promotion::resolve_real(dt)), core::How::Once);
    c.vt = c.returned("Vh", {vr, n, dt}, core::How::Once);
    return c;
}

// The matrix (or its factor) and the right-hand sides.
cpu::SolutionCost cpu::solve_cost(uint64_t n, uint64_t nrhs, DataType dt, std::initializer_list<const MatrixBase*> loaded) {
    const double held = 1.1 * static_cast<double>(n) * static_cast<double>(n + nrhs);
    SolutionCost c{lapack_cost("solve", dt, held * (rules::element_bits(dt) / 8), loaded), {}};
    c.x = c.returned("result", {n, nrhs, dt}, core::How::Once);
    return c;
}

// ?gelsd: both copied, column-major, B padded to max(m, n).
cpu::SolutionCost cpu::lstsq_cost(uint64_t m, uint64_t n, uint64_t nrhs, DataType dt, std::initializer_list<const MatrixBase*> loaded) {
    const double held = 2.0 * (static_cast<double>(m) * static_cast<double>(n) + static_cast<double>(std::max(m, n)) * static_cast<double>(nrhs));
    SolutionCost c{lapack_cost("lstsq", dt, held * (rules::element_bits(dt) / 8), loaded), {}};
    c.x = c.returned("result", {n, nrhs, dt}, core::How::Once);
    return c;
}

namespace {

// Every LAPACK call here is column-major on the row-major buffer, i.e. on A^T, so LAPACKE does
// not transpose operands in and out (that cost about half of each factorization).

// --- Hermitian / symmetric eigen decomposition (?syevd / ?heevd) reading A's lower triangle
// (NumPy's UPLO='L'), on NumPy's layout: A copied column-major and the 'L' routine, so the
// eigenvectors are NumPy's bit for bit with the same LAPACK (the 'U' routine on the row-major
// buffer, A^T, gave the same values but vectors that differed at rounding level and could differ
// in sign).
// (A caller that refuses an inf or nan element, in its own words.)
template <typename T>
void refuse_non_finite(const core::PoolScratch<T>& a, const std::string& message) {
    for (const T& x : a)
        if (!std::isfinite(std::abs(x))) throw std::runtime_error(message);
}

template <typename T>
void eigh_t(const MatrixBase& in, VectorBase& w, MatrixBase* v, const std::string* not_finite) {
    // ?heevd with vectors: lwork n^2 complex and lrwork 2n^2 real besides the copy (measured peak
    // of eigvalsh about 2.1-2.3x the n^2 complex matrix, its input included).
    const core::PoolScratch<T> a = load_copy<T>(in, Order::Columns);
    if (not_finite) refuse_non_finite(a, *not_finite);
    const lapack_int n = static_cast<lapack_int>(in.rows());
    core::Line<typename rules::Rules<T>::Real> values(out_vector<typename rules::Rules<T>::Real>(w));
    debug_trace::set_last(v ? "cpu.eigh.heevd" : "cpu.eigvalsh.heevd");
    // One LAPACK call (minutes at n = 10^4 on a laptop): a blocking step of the operation, for
    // its progress line and the Ctrl-C notice (WorkEstimate.hpp).
    const char job = v ? 'V' : 'N';
    const lapack_int info = cpu::blocking(v ? cpu::Work::EighVectors : cpu::Work::EighValues, blas::units<T>(blas::cost::heevd(v != nullptr, n)),
                                          [&] { return blas::heevd(LAPACK_COL_MAJOR, job, 'L', n, a, std::max<lapack_int>(1, n), values); });
    // NumPy's LinAlgError and message (a NaN or infinity can stop ?heevd converging).
    if (info > 0) throw linalg_error("Eigenvalues did not converge");
    if (info < 0) throw std::runtime_error("eigh: illegal argument to ?heevd");
    values.finish();
    // The eigenvectors are the columns of the column-major result.
    if (v)
        write_rows<T>(*v, [&](uint64_t i0, uint64_t i1, T* dst) {
            transpose_rows<T>(a.data(), static_cast<size_t>(n), static_cast<size_t>(n), i0, i1, dst, static_cast<size_t>(n));
        });
}

// --- General eigen decomposition (?geev), right eigenvectors, on NumPy's layout: A copied
// column-major, its vectors column-major (the row-major LAPACKE call transposed both into
// copies of its own: 4 matrices held where 2 do, the same LAPACK input bit for bit).
template <typename T>
void eig_t(const MatrixBase& in, VectorBase& w, MatrixBase* v, const std::string* not_finite) {
    using C = std::complex<typename rules::Rules<T>::Real>;
    core::PoolScratch<T> a = load_copy<T>(in, Order::Columns);
    if (not_finite) refuse_non_finite(a, *not_finite);
    const lapack_int n = static_cast<lapack_int>(in.rows());
    auto& wv = out_vector<C>(w);
    if (n == 0) return;  // empty results, as NumPy (geev rejected ldvr = 0: RuntimeError)
    core::PoolScratch<T> vr(v ? static_cast<size_t>(n) * n : 1);
    const char jobvr = v ? 'V' : 'N';
    const lapack_int ldvr = v ? n : 1;
    lapack_int info = 0;
    require_finite(a.data(), a.size(), "Array must not contain infs or NaNs");  // NumPy's eig message
    debug_trace::set_last(v ? "cpu.eig.geev" : "cpu.eigvals.geev");
    const cpu::Work kind = v ? cpu::Work::EigVectors : cpu::Work::EigValues;
    // One ?geev call: complex T fills w (wi unused); real T fills wr, wi.
    const auto geev = [&](core::Ram<T> wr, core::Ram<T> wi) {
        return cpu::blocking(kind, blas::units<T>(blas::cost::geev(jobvr != 'N', n)),
                             [&] { return blas::geev(LAPACK_COL_MAJOR, 'N', jobvr, n, a, n, wr, wi, nullptr, 1, vr, ldvr); });
    };
    if constexpr (rules::Rules<T>::is_complex) {
        core::Line<C> values(wv);
        info = geev(values, nullptr);
        values.finish();
        a = {};
        if (v) write_rows<C>(*v, [&](uint64_t i0, uint64_t i1, C* dst) { transpose_rows<T>(vr.data(), n, n, i0, i1, dst, n); });
    } else {
        const core::Line<T> wr(n), wi(n);
        info = geev(wr, wi);
        wv.fill([&](uint64_t i) { return C(wr[i], wi[i]); });
        // The vectors row-major, in the factored copy's buffer. A complex pair (j, j+1) stores
        // v_j = vr[:, j] + i vr[:, j+1]; v_{j+1} = conj(v_j).
        if (v) {
            transpose_into<T>(vr.data(), static_cast<size_t>(n), static_cast<size_t>(n), a.data(), static_cast<size_t>(n));
            vr = {};
            write_rows<C>(*v, [&](uint64_t i0, uint64_t i1, C* dst) {
                for (uint64_t r = i0; r < i1; ++r) {
                    const T* src = a.data() + r * n;
                    C* o = dst + (r - i0) * n;
                    for (lapack_int j = 0; j < n; ++j) {
                        if (wi[j] != 0 && j + 1 < n) {
                            o[j] = C(src[j], src[j + 1]);
                            o[j + 1] = std::conj(o[j]);
                            ++j;
                        } else {
                            o[j] = C(src[j], 0);
                        }
                    }
                }
            });
        }
    }
    if (info > 0) throw linalg_error("Eigenvalues did not converge");
    if (info < 0) throw std::runtime_error("eig: illegal argument to ?geev");
}

// --- QR, k = min(m, n) reflectors. Reduced: Q m x k, R k x n. Complete: Q m x m, R m x n (the
// shapes of the outputs say which). NumPy's routine on NumPy's layout: ?geqrf + ?orgqr / ?ungqr
// on a column-major copy. (The LQ of the row-major buffer, A^T, has the same reflectors in exact
// arithmetic, but a subcolumn whose leading entry is exactly 0 after the earlier reflectors
// came out +0 there and -0 in NumPy's route, and the reflector's sign follows it: a row of R and
// a column of Q of a full-rank matrix are -1 times NumPy's.)
template <typename T>
void qr_t(const MatrixBase& in, MatrixBase& qm, MatrixBase& rm) {
    const lapack_int m = static_cast<lapack_int>(in.rows()), n = static_cast<lapack_int>(in.cols());
    const lapack_int k = std::min(m, n);
    const lapack_int qc = static_cast<lapack_int>(qm.cols()), rr = static_cast<lapack_int>(rm.rows());
    if (qm.rows() != in.rows() || (qc != k && qc != m) || rr != qc || rm.cols() != in.cols()) contract("qr");
    // The column-major m x max(n, qc) buffer: A's columns, then ?orgqr's extra columns (zeros, set before it).
    const lapack_int w = std::max(n, qc);
    const core::PoolScratch<T> c(static_cast<size_t>(std::max<lapack_int>(m, 1)) * std::max<lapack_int>(w, 1));
    load_into<T>(in, Order::Columns, static_cast<size_t>(m), c.data());
    const core::Line<T> tau(std::max<lapack_int>(k, 1));
    lapack_int info = 0;
    debug_trace::set_last("cpu.qr.geqrf");
    const lapack_int ld = std::max<lapack_int>(m, 1);
    if (k > 0) {
        info = cpu::blocking(cpu::Work::Qr, blas::units<T>(blas::cost::geqrf(m, n)), [&] {
            return blas::geqrf(LAPACK_COL_MAJOR, m, n, c, ld, tau);
        });
        if (info != 0) throw std::runtime_error("qr: ?geqrf failed");
    }
    // R: the upper triangle of the factored columns' first k rows (c's columns are R's rows).
    if (rm.rows() == rm.cols())  // (packed: qr_cost)
        io::write_each_row<T>(rm, static_cast<uint64_t>(n), [&](uint64_t i, T* dst) {
            for (uint64_t j = i; j < static_cast<uint64_t>(n); ++j) dst[j - i] = c[j * static_cast<size_t>(m) + i];
        });
    else
        write_rows<T>(rm, [&](uint64_t i0, uint64_t i1, T* dst) {
            transpose_rows<T>(c.data(), static_cast<size_t>(n), static_cast<size_t>(m), i0, i1, dst, static_cast<size_t>(n));
            for (uint64_t i = i0; i < i1; ++i)
                std::fill(dst + (i - i0) * n, dst + (i - i0) * n + (i < static_cast<uint64_t>(k) ? i : n), T(0));
        });
    if (qc > 0) {
        for (lapack_int j = n; j < qc; ++j) std::fill(c.begin() + static_cast<size_t>(j) * m, c.begin() + static_cast<size_t>(j + 1) * m, T(0));
        core::check_interrupt();  // between the two LAPACK steps
        info = cpu::blocking(cpu::Work::Qr, blas::units<T>(blas::cost::orgqr(m, qc, k)), [&] {
            return blas::orgqr(LAPACK_COL_MAJOR, m, qc, k, c, ld, tau);
        });
        if (info != 0) throw std::runtime_error("qr: ?orgqr failed");
    }
    write_rows<T>(qm, [&](uint64_t i0, uint64_t i1, T* dst) {
        transpose_rows<T>(c.data(), static_cast<size_t>(qc), static_cast<size_t>(m), i0, i1, dst, static_cast<size_t>(qc));
    });
}

}  // namespace

// The lower triangle of `in` is read (NumPy's UPLO = 'L').
void cpu::eigh(const MatrixBase& in, DataType dt, VectorBase& w, MatrixBase& v, const std::string* not_finite) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_type("eigh", dt, [&](auto t) { eigh_t<typename decltype(t)::type>(in, w, &v, not_finite); });
}

// The lower triangle of `in` is read (NumPy's UPLO = 'L').
void cpu::eigvalsh(const MatrixBase& in, DataType dt, VectorBase& w, const std::string* not_finite) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_type("eigvalsh", dt, [&](auto t) { eigh_t<typename decltype(t)::type>(in, w, nullptr, not_finite); });
}

void cpu::eig(const MatrixBase& in, DataType dt, VectorBase& w, MatrixBase& v, const std::string* not_finite) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_type("eig", dt, [&](auto t) { eig_t<typename decltype(t)::type>(in, w, &v, not_finite); });
}

void cpu::eigvals(const MatrixBase& in, DataType dt, VectorBase& w, const std::string* not_finite) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_type("eigvals", dt, [&](auto t) { eig_t<typename decltype(t)::type>(in, w, nullptr, not_finite); });
}

void cpu::qr(const MatrixBase& in, DataType dt, MatrixBase& q, MatrixBase& r) {
    with_lapack_type("qr", dt, [&](auto t) { qr_t<typename decltype(t)::type>(in, q, r); });
}

namespace {

// SVD with LAPACK ?gesdd (divide and conquer), on NumPy's layout: A copied column-major and
// factored as m x n, its U (m x uc) and Vh (vr x n) column-major, transposed into the row-major
// outputs, so the factors are NumPy's bit for bit with the same LAPACK. (Factoring the row-major
// buffer as A^T saved the copies but gave other rounding and, for some matrices, singular
// vectors of the other sign.) gesdd writes the factors into buffers of the kernel's own; the
// outputs are written from them (write_rows), the input's copy freed first.
template <typename T>
bool svd_dense(const MatrixBase& in, MatrixBase& U, VectorBase& S, MatrixBase& VT) {
    using R = typename rules::Rules<T>::Real;
    core::Line<R> s(cls::expect<DenseVector<R>>(S));
    debug_trace::set_last("cpu.svd.gesdd");
    const uint64_t m = in.rows(), n = in.cols();
    if (m == 0 || n == 0) {
        // No singular values; the square factors of full_matrices=True are identities, as in
        // NumPy (job 'N' left them zero).
        auto identity = [](uint64_t i0, uint64_t i1, uint64_t w, T* dst) {
            std::fill(dst, dst + (i1 - i0) * w, T(0));
            for (uint64_t i = i0; i < i1; ++i) dst[(i - i0) * w + i] = T(1);
        };
        if (U.cols() == m) write_rows<T>(U, [&](uint64_t i0, uint64_t i1, T* dst) { identity(i0, i1, m, dst); });
        if (VT.rows() == n) write_rows<T>(VT, [&](uint64_t i0, uint64_t i1, T* dst) { identity(i0, i1, n, dst); });
        return true;
    }
    core::PoolScratch<T> a = load_copy<T>(in, Order::Columns);  // gesdd destroys its input
    // A non-finite element: refused with NumPy's error. gesdd
    // is undefined for it (?lascl reports an illegal value): with a NaN NumPy raises everywhere,
    // with an infinity the result depends on the LAPACK build (NumPy 2.5 raises on Windows and
    // returns nan values on Linux). Some LAPACK versions loop on a NaN.
    require_finite(a.data(), a.size(), "SVD did not converge");
    // U's shape says which: (m, m) is NumPy's full_matrices=True (job 'A'), (m, k) reduced
    // ('S'), (m, 0) singular values only ('N').
    const char job = U.cols() == 0 ? 'N'
                   : (U.cols() == m && m != std::min(m, n)) || (VT.rows() == n && n != std::min(m, n)) ? 'A' : 'S';
    const uint64_t uc = U.cols(), vr = VT.rows();
    // gesdd writes U and Vh column-major (m x uc, vr x n), transposed into the row-major outputs.
    const core::PoolScratch<T> uf(m * uc), vf(vr * n);
    const double work = blas::units<T>(blas::cost::gesdd(job != 'N', static_cast<int64_t>(m), static_cast<int64_t>(n)));
    const lapack_int info = cpu::blocking(job == 'N' ? cpu::Work::SvdValues : cpu::Work::SvdVectors, work, [&]() -> lapack_int {
        return blas::gesdd(LAPACK_COL_MAJOR, job, (lapack_int)m, (lapack_int)n, a, (lapack_int)m, s,
                           uf, (lapack_int)std::max<uint64_t>(1, m), vf, (lapack_int)std::max<uint64_t>(1, vr));
    });
    if (info > 0) throw pycauset::linalg_error("SVD did not converge");
    if (info < 0) throw std::runtime_error("SVD: illegal argument to gesdd");
    s.finish();
    if (job != 'N') {
        a = {};
        // A column-major rows x cols factor is the row-major cols x rows one.
        write_rows<T>(U, [&](uint64_t i0, uint64_t i1, T* dst) { transpose_rows<T>(uf.data(), uc, m, i0, i1, dst, uc); });
        write_rows<T>(VT, [&](uint64_t i0, uint64_t i1, T* dst) { transpose_rows<T>(vf.data(), n, vr, i0, i1, dst, n); });
    }
    return true;
}
}  // namespace

void cpu::svd(const MatrixBase& in, DataType dt, MatrixBase& U, VectorBase& S, MatrixBase& VT) {
    with_lapack_type("svd", dt, [&](auto tag) { svd_dense<typename decltype(tag)::type>(in, U, S, VT); });
}

namespace {
// One ?trsm, B := B inv(op(F)), on m rows of B (leading dimension ldb) and the k x k triangle at
// f (leading dimension ldf).
template <typename T>
void trsm_call(CBLAS_UPLO uplo, CBLAS_TRANSPOSE trans, CBLAS_DIAG diag, int m, int k, core::Ram<const T> f, int ldf, core::Ram<T> b, int ldb) {
    blas::trsm(CblasColMajor, CblasRight, uplo, trans, diag, m, k, T(1), f, ldf, b, ldb);
}

// C := C - A op(B) (C m x n, A m x k, op(B) k x n; column-major).
template <typename T>
void gemm_subtract(CBLAS_TRANSPOSE tb, int m, int n, int k, core::Ram<const T> a, int lda, core::Ram<const T> b, int ldb, core::Ram<T> c, int ldc) {
    blas::gemm(CblasColMajor, CblasNoTrans, tb, m, n, k, T(-1), a, lda, b, ldb, T(1), c, ldc);
}

// B := B * inv(op(F)) for the column-major nrhs x n matrix B and the triangle of F (n x n), with
// Ctrl-C between blocks (one ?trsm of inv at n = 11,000 ran 11 s past Ctrl-C). A large solve runs
// as block substitution along the triangle: per block of 512 columns of B, a ?trsm on the
// diagonal block (all of B's rows) and a ?gemm that takes it out of the columns still to solve.
// Panels of B's rows (they were: 256 at n = 9,000) starve OpenBLAS, whose right-sided ?trsm
// divides its work over the rows: 27 GFLOP/s against 200 on all of them, and solve / inv ran
// 3.2x NumPy at n = 9,000. The ?gemm updates run at the machine's full rate.
template <typename T>
void trsm_right(CBLAS_UPLO uplo, CBLAS_TRANSPOSE trans, CBLAS_DIAG diag, int nrhs, int n, core::Ram<const T> f, core::Ram<T> b) {
    constexpr bool cplx = rules::Rules<T>::is_complex;
    const double flops = double(nrhs) * double(n) * double(n) * (cplx ? 4.0 : 1.0);
    constexpr int nb = 512;
    if (flops < 2e10 || n <= 2 * nb) {
        trsm_call<T>(uplo, trans, diag, nrhs, n, f, n, b, nrhs);
        return;
    }
    // op(F) upper: X T = B solves block by block forwards; lower: backwards.
    const bool upper = (uplo == CblasUpper) == (trans == CblasNoTrans);
    // The update's columns in chunks of about 10^11 flops (a quarter of a second here).
    const int chunk = std::max(1024, static_cast<int>(1e11 / (2.0 * nrhs * nb * (cplx ? 4.0 : 1.0))));
    const int blocks = (n + nb - 1) / nb;
    for (int s = 0; s < blocks; ++s) {
        const int j = upper ? s : blocks - 1 - s;
        const int j0 = j * nb, w = std::min(nb, n - j0);
        if (s) core::check_interrupt();
        const core::Ram<T> xj = b + static_cast<size_t>(j0) * nrhs;
        trsm_call<T>(uplo, trans, diag, nrhs, w, f + static_cast<size_t>(j0) * n + j0, n, xj, nrhs);
        // The columns still to solve: after the block (upper) or before it (lower).
        const int k0 = upper ? j0 + w : 0, k1 = upper ? n : j0;
        for (int c0 = k0; c0 < k1; c0 += chunk) {
            if (c0 != k0) core::check_interrupt();
            const int cw = std::min(chunk, k1 - c0);
            // T's block (rows j0.., columns c0..): F's at (j0, c0), or the transpose of F's at (c0, j0).
            const core::Ram<const T> tb = trans == CblasNoTrans ? f + static_cast<size_t>(c0) * n + j0 : f + static_cast<size_t>(j0) * n + c0;
            gemm_subtract<T>(trans, nrhs, cw, w, xj, nrhs, tb, n, b + static_cast<size_t>(c0) * nrhs, nrhs);
        }
    }
}

// trsm_right for B's rows, except one row (a vector b), solved as op(F)^T x = b on the left:
// OpenBLAS's right-sided ?trsm of a single row ran at a third of the left-sided speed (lu_solve
// of one vector at n = 2000: 9 ms, SciPy's getrs 3). conj(F) x = b is F conj(x) = conj(b).
template <typename T>
void trsm_rows(CBLAS_UPLO uplo, CBLAS_TRANSPOSE trans, CBLAS_DIAG diag, int nrhs, int n, core::Ram<const T> f, core::Ram<T> b) {
    if (nrhs != 1) return trsm_right<T>(uplo, trans, diag, nrhs, n, f, b);
    const bool conj = rules::Rules<T>::is_complex && trans == CblasConjTrans;
    auto conjugate = [&] {
        for (int i = 0; i < n; ++i) b[i] = rules::Rules<T>::conj(b[i]);
    };
    if (conj) conjugate();
    blas::trsm(CblasColMajor, CblasLeft, uplo, trans == CblasNoTrans ? CblasTrans : CblasNoTrans, diag, n, 1, T(1), f, n, b, n);
    if (conj) conjugate();
}

// X = op(A)^-1 B from lu_factor_t's factor F (A = P L U column by column in F's row-major
// buffer) and its 0-based interchanges: trans 0 A, 1 A^T, 2 A^H (SciPy's lu_solve). The row-major
// B buffer is the column-major B^T (nrhs x n), and A X = B <=> X^T A^T = B^T, so
// X^T = B^T P L^-T U^-T: the interchanges as column swaps of B^T in order, then two right-sided
// triangular solves with the transposed factors (NumPy's solve, ?gesv's algorithm). A^T X = B:
// X^T = B^T U^-1 L^-1 P^T, the interchanges in reverse order last; A^H X = B is
// A^T conj(X) = conj(B). `singular_raises`: an exact zero pivot raises (solve's LinAlgError)
// instead of giving inf / nan (SciPy's lu_solve).
// The factor `f` and, in `x`, the right-hand sides, which the solution replaces.
template <typename T>
void lu_solve_rows(uint64_t n, uint64_t nrhs, core::Ram<const T> f, const int64_t* piv, core::Ram<T> x, int trans) {
    if (n == 0 || nrhs == 0) return;
    T* const xp = x.get();
    constexpr bool cplx = rules::Rules<T>::is_complex;
    auto conjugate = [&] {
        for (uint64_t i = 0; i < n * nrhs; ++i) xp[i] = rules::Rules<T>::conj(xp[i]);
    };
    auto swap_row = [&](uint64_t j) {
        const uint64_t p = static_cast<uint64_t>(piv[j]);
        if (p != j) std::swap_ranges(xp + j * nrhs, xp + (j + 1) * nrhs, xp + p * nrhs);
    };
    if (trans == 0) {
        for (uint64_t j = 0; j < n; ++j) swap_row(j);
        trsm_rows<T>(CblasLower, CblasTrans, CblasUnit, (int)nrhs, (int)n, f, x);
        trsm_rows<T>(CblasUpper, CblasTrans, CblasNonUnit, (int)nrhs, (int)n, f, x);
        return;
    }
    if (cplx && trans == 2) conjugate();
    trsm_rows<T>(CblasUpper, CblasNoTrans, CblasNonUnit, (int)nrhs, (int)n, f, x);
    trsm_rows<T>(CblasLower, CblasNoTrans, CblasUnit, (int)nrhs, (int)n, f, x);
    for (uint64_t j = n; j-- > 0;) swap_row(j);
    if (cplx && trans == 2) conjugate();
}

// A zero on the factor's diagonal: solve's LinAlgError.
template <typename T>
void raise_on_zero_pivot(const T* f, uint64_t n) {
    for (uint64_t j = 0; j < n; ++j)
        if (f[j * n + j] == T(0)) throw pycauset::linalg_error("Singular matrix (zero pivot at " + std::to_string(j + 1) + ")");
}

template <typename T>
void lu_solve_t(const MatrixBase& f, std::span<const int64_t> piv, const MatrixBase& b, MatrixBase& x, int trans,
                bool singular_raises) {
    debug_trace::set_last("cpu.lu_solve");
    const uint64_t n = f.rows(), nrhs = b.cols();
    const auto fa = load<T>(f);
    if (singular_raises) raise_on_zero_pivot(fa.get(), n);
    core::ResultInMemory<T> xr(out_matrix<T>(x));
    load_into<T>(b, Order::Rows, nrhs, xr.get());
    lu_solve_rows<T>(n, nrhs, fa, piv.data(), xr, trans);
    xr.finish();
}

// X = A^-1 B for A = L L^H (lower: C's lower triangle is L) or A = U^H U (C's upper triangle is
// U), SciPy's cho_solve (?potrs's two triangular solves). Only that triangle of C is read. C's
// row-major buffer is the column-major F = C^T. A X = B <=> X^T A^T = B^T, with
// A^T = conj(L) L^T (lower; L^T is F's upper triangle) or U^T conj(U) (upper; U^T is F's lower
// triangle): the right factor's solve first, then the left's.
template <typename T>
void cho_solve_t(const MatrixBase& c, bool lower, const MatrixBase& b, MatrixBase& x) {
    debug_trace::set_last("cpu.cho_solve");
    const uint64_t n = c.rows(), nrhs = b.cols();
    const auto fa = load<T>(c);
    core::ResultInMemory<T> xp(out_matrix<T>(x));
    load_into<T>(b, Order::Rows, nrhs, xp.get());
    if (n == 0 || nrhs == 0) return;
    const CBLAS_UPLO uplo = lower ? CblasUpper : CblasLower;
    trsm_rows<T>(uplo, lower ? CblasNoTrans : CblasConjTrans, CblasNonUnit, (int)nrhs, (int)n, fa, xp);
    trsm_rows<T>(uplo, lower ? CblasConjTrans : CblasNoTrans, CblasNonUnit, (int)nrhs, (int)n, fa, xp);
    xp.finish();
}
}  // namespace

namespace {
// min ||A X - B|| with LAPACK ?gelsd (SVD, divide and conquer): NumPy's lstsq, with NumPy's
// cutoff rcond = eps * max(m, n). gelsd is column-major only in effect (its B must have
// max(m, n) rows), so A and B are copied column-major (gelsd destroys both anyway) and X is
// copied back: O(mn) next to the O(mn min(m, n)) solve.
template <typename T>
bool lstsq_dense(const MatrixBase& a, const MatrixBase& b, MatrixBase& x) {
    using R = typename rules::Rules<T>::Real;
    debug_trace::set_last("cpu.lstsq.gelsd");
    const uint64_t m = a.rows(), n = a.cols(), k = b.cols();
    if (m == 0 || n == 0 || k == 0) {
        write_rows<T>(x, [&](uint64_t i0, uint64_t i1, T* dst) { std::fill(dst, dst + (i1 - i0) * k, T(0)); });
        return true;
    }
    const uint64_t ldb = std::max(m, n);
    const core::PoolScratch<T> ac(m * n), bc(ldb * k);
    load_into<T>(a, Order::Columns, m, ac.data());
    load_into<T>(b, Order::Columns, ldb, bc.data());
    // A non-finite A: ?lascl rejects it through xerbla (stderr) and NumPy raises; refused first
    // with NumPy's message. A non-finite b NumPy solves (nan results): passed on (it raised).
    require_finite(ac.data(), ac.size(), "SVD did not converge in Linear Least Squares");
    const core::Line<R> s(std::min(m, n));
    const R rcond = std::numeric_limits<R>::epsilon() * static_cast<R>(std::max(m, n));
    lapack_int rank = 0, info = 0;
    const auto M = static_cast<lapack_int>(m), N = static_cast<lapack_int>(n), K = static_cast<lapack_int>(k);
    const auto LDB = static_cast<lapack_int>(ldb);
    info = cpu::blocking(cpu::Work::Lstsq, blas::units<T>(blas::cost::gelsd(M, N, K)), [&]() -> lapack_int {
        return blas::gelsd(LAPACK_COL_MAJOR, M, N, K, ac, M, bc, LDB, s, rcond, &rank);
    });
    if (info > 0) throw pycauset::linalg_error("SVD did not converge in Linear Least Squares");
    if (info < 0) throw std::runtime_error("lstsq: illegal argument to gelsd");
    // X's rows are the first n of B's column-major ldb x k buffer, transposed.
    write_rows<T>(x, [&](uint64_t i0, uint64_t i1, T* dst) { transpose_rows<T>(bc.data(), k, ldb, i0, i1, dst, k); });
    return true;
}
}  // namespace

void cpu::lstsq(const MatrixBase& a, const MatrixBase& b, DataType dt, MatrixBase& x) {
    with_lapack_type("lstsq", dt, [&](auto tag) { lstsq_dense<typename decltype(tag)::type>(a, b, x); });
}

namespace {
// A X = B for a triangular A: X^T A^T = B^T on the row-major buffers read column-major, one
// right-sided ?trsm (O(n^2) per right-hand side, not a full LU). A zero
// on the diagonal is NumPy's singular-matrix error. `x` holds B on entry, where `fill` puts it.
template <typename T, typename Fill>
void solve_triangular_rows(uint64_t n, uint64_t nrhs, core::Ram<const T> a, core::Ram<T> x, bool upper, Fill&& fill) {
    debug_trace::set_last("cpu.solve.trsm");
    for (uint64_t i = 0; i < n; ++i)
        if (a[i * n + i] == T(0)) throw pycauset::linalg_error("Singular matrix");
    fill();
    if (n == 0 || nrhs == 0) return;
    // The buffer read column-major is A^T: lower for an upper A.
    trsm_rows<T>(upper ? CblasLower : CblasUpper, CblasNoTrans, CblasNonUnit, (int)nrhs, (int)n, a, x);
}
// (On the matrices as they lie, a file's mapping too: core::Lies::TriangularSolve.)
template <typename T>
void solve_triangular_dense(const MatrixBase& a, const MatrixBase& b, MatrixBase& x, bool upper) {
    const auto A = core::as_it_lies(core::Lies::TriangularSolve, cls::expect<DenseMatrix<T>>(a).data(PYCAUSET_READ));
    const auto X = core::as_it_lies(core::Lies::TriangularSolve, out_matrix<T>(x).data(PYCAUSET_RAW));
    solve_triangular_rows<T>(a.rows(), b.cols(), A, X, upper, [&] { load_into<T>(b, Order::Rows, b.cols(), X.get()); });
}
}  // namespace

void cpu::solve_triangular(const MatrixBase& a, const MatrixBase& b, MatrixBase& x, bool upper) {
    with_lapack_type("solve_triangular", x.get_data_type(), [&](auto tag) { solve_triangular_dense<typename decltype(tag)::type>(a, b, x, upper); });
}

template <typename T>
void cpu_detail::solve(uint64_t n, core::Ram<const T> a, core::Ram<const T> b, core::Ram<T> x, core::Ram<T> f, bool upper) {
    const auto fill = [&] { std::copy(b.get(), b.get() + n * n, x.get()); };
    if (upper) return solve_triangular_rows<T>(n, n, a, x, true, fill);
    debug_trace::set_last("cpu.lu_factor");
    transpose_into<T>(a.get(), n, n, f.get(), n);
    const core::Line<lapack_int> piv(std::max<uint64_t>(n, 1));
    (void)lu_factor<T>(static_cast<int64_t>(n), static_cast<int64_t>(n), f, static_cast<int64_t>(n), piv);
    for (uint64_t i = 0; i < n; ++i) --piv[i];  // (0-based)
    debug_trace::set_last("cpu.lu_solve");
    raise_on_zero_pivot(f.get(), n);
    fill();
    lu_solve_rows<T>(n, n, f, piv.get(), x, 0);
}
template void cpu_detail::solve<float>(uint64_t, core::Ram<const float>, core::Ram<const float>, core::Ram<float>, core::Ram<float>, bool);
template void cpu_detail::solve<double>(uint64_t, core::Ram<const double>, core::Ram<const double>, core::Ram<double>, core::Ram<double>, bool);
template void cpu_detail::solve<std::complex<float>>(uint64_t, core::Ram<const std::complex<float>>, core::Ram<const std::complex<float>>,
                                                     core::Ram<std::complex<float>>, core::Ram<std::complex<float>>, bool);
template void cpu_detail::solve<std::complex<double>>(uint64_t, core::Ram<const std::complex<double>>, core::Ram<const std::complex<double>>,
                                                      core::Ram<std::complex<double>>, core::Ram<std::complex<double>>, bool);

// x + 0 for every real number of the upper triangle of a row-major n x n matrix of `parts` reals
// per element (1 real, 2 complex): -0.0 becomes +0.0, every other value (nan too) stays.
template <typename R>
static void plus_zero_upper(R* p, uint64_t n, uint64_t parts) {
    for (uint64_t i = 0; i < n; ++i) {
        R* row = p + i * n * parts;
        for (uint64_t k = i * parts; k < n * parts; ++k) row[k] += R(0);
    }
}

// ?trtri of the upper triangle of the row-major n x n block at `a` (leading dimension ld).
template <typename T>
lapack_int trtri_call(lapack_int n, core::Ram<T> a, lapack_int ld) {
    return blas::trtri(LAPACK_ROW_MAJOR, 'U', 'N', n, a, ld);
}

// B := alpha op(T) B (left) or alpha B op(T) (right) for the upper triangle T, row-major ?trmm.
template <typename T>
void trmm_call(bool left, lapack_int m, lapack_int n, double alpha, core::Ram<const T> t, lapack_int ldt, core::Ram<T> b, lapack_int ldb) {
    blas::trmm(CblasRowMajor, left ? CblasLeft : CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, m, n, T(alpha), t, ldt, b, ldb);
}

// The upper triangle's inverse in place, by blocks: inv [[A, B], [0, D]] is
// [[inv A, -inv A B inv D], [0, inv D]]: ?trtri below 1024, the corner's two ?trmm in panels with
// Ctrl-C between them (one ?trtri of an n = 11,000 matrix ran 12 s past Ctrl-C). The same n^3 / 3
// work as ?trtri. Returns ?trtri's info: the 1-based index of a zero on the diagonal, or 0.
template <typename T>
lapack_int trtri_blocked(lapack_int n, core::Ram<T> a, lapack_int ld) {
    if (n <= 1024) return trtri_call<T>(n, a, ld);
    const lapack_int n1 = n / 2, n2 = n - n1;
    const core::Ram<T> A = a, B = a + n1, D = a + static_cast<size_t>(n1) * ld + n1;
    lapack_int info = trtri_blocked<T>(n1, A, ld);
    if (info) return info;
    core::check_interrupt();
    info = trtri_blocked<T>(n2, D, ld);
    if (info) return info + n1;
    // Panels of about 2 x 10^10 flops (a tenth of a second here), 256 wide or more.
    auto panel = [](double per_unit, lapack_int count) {
        return std::clamp<lapack_int>(static_cast<lapack_int>(2e10 / std::max(per_unit, 1.0)), 256, std::max<lapack_int>(count, 256));
    };
    const lapack_int cw = panel(double(n1) * n1, n2);  // B := inv(A) B, B's columns independent
    for (lapack_int c0 = 0; c0 < n2; c0 += cw) {
        core::check_interrupt();
        trmm_call<T>(true, n1, std::min(cw, n2 - c0), 1.0, A, ld, B + c0, ld);
    }
    const lapack_int rh = panel(double(n2) * n2, n1);  // B := -B inv(D), B's rows independent
    for (lapack_int r0 = 0; r0 < n1; r0 += rh) {
        core::check_interrupt();
        trmm_call<T>(false, std::min(rh, n1 - r0), n2, -1.0, D, ld, B + static_cast<size_t>(r0) * ld, ld);
    }
    return 0;
}

cpu::InverseCost cpu::inverse_cost(const MatrixBase& a, DataType dt, Structure result) {
    const uint64_t n = a.rows();
    const double held = 1.1 * static_cast<double>(n) * static_cast<double>(n);
    InverseCost c{lapack_cost("inv", dt, held * (rules::element_bits(dt) / 8), {&a}), {}};
    c.inverse = c.returned("result", {n, n, dt, result, result == Structure::TRIANGULAR}, core::How::Once);
    return c;
}

namespace {
// The upper triangle of the row-major n x n matrix at `p` replaced by its inverse (?trtri; the part
// below the diagonal is not read or written). A zero on the diagonal raises (singular).
template <typename T>
void triangular_inverse(uint64_t n, core::Ram<T> p) {
    using R = typename rules::Rules<T>::Real;
    debug_trace::set_last("cpu.inverse.trtri");
    const lapack_int ln = static_cast<lapack_int>(n);
    // A step of the operation that checks for Ctrl-C itself (trtri_blocked's panels).
    core::begin_blocking_step(cpu::estimate_seconds(cpu::Work::Triangular, double(n) * n * n * (rules::Rules<T>::is_complex ? 4.0 : 1.0)), true);
    const lapack_int info = trtri_blocked<T>(ln, p, ln);
    if (info > 0) throw pycauset::linalg_error("Singular matrix");
    if (info < 0) throw std::logic_error("triangular_inverse: LAPACK rejected argument " + std::to_string(-info));
    // ?trtri negates exact zeros (-0.0 where NumPy's inverse has 0.0), and its threaded blocking
    // negates other ones than its serial code (inv(I - C) differs between 1 and 2 threads).
    // Adding +0.0 to each real part makes every zero +0.0 and changes nothing else.
    plus_zero_upper(reinterpret_cast<R*>(p.get()), n, rules::Rules<T>::parts);
}

// The row-major n x n matrix at `p`, symmetric, Hermitian or skew-Hermitian, to its inverse's upper triangle, by the
// Bunch-Kaufman factorization (?sytrf / ?sytri, complex symmetric too; ?hetrf / ?hetri; a skew-Hermitian A: iA is
// Hermitian, A^-1 = i (iA)^-1). A zero pivot raises. False (p unchanged): an inf or nan element, which ?sytrf would
// stop at as at a zero pivot.
template <typename T>
bool symmetric_inverse(uint64_t n, core::Ram<T> p, Structure st) {
    debug_trace::set_last("cpu.inverse.sytri");
    const lapack_int ln = static_cast<lapack_int>(n);
    constexpr bool cplx = rules::Rules<T>::is_complex;
    for (uint64_t q = 0; q < n * n; ++q) {
        if constexpr (cplx) {
            if (!std::isfinite(p[q].real()) || !std::isfinite(p[q].imag())) return false;
        } else if (!std::isfinite(p[q])) {
            return false;
        }
    }
    const bool herm = cplx && st != Structure::SYMMETRIC;
    auto scale_i = [&] {  // x *= i (skew-Hermitian <-> Hermitian)
        if constexpr (cplx) for (uint64_t k = 0; k < n * n; ++k) p[k] = T(-p[k].imag(), p[k].real());
    };
    if (st == Structure::SKEW_HERMITIAN) scale_i();
    // The row-major buffer read column-major is A^T (conj(A) for a Hermitian A), whose inverse is
    // the transpose (conjugate) of A^-1: its lower triangle is A^-1's upper one, row-major.
    const core::Line<lapack_int> ipiv(n);
    // Each call a blocking step (Ctrl-C noticed, the progress line drawn), as the other inverses'.
    lapack_int info = cpu::blocking(cpu::Work::Triangular, blas::units<T>(blas::cost::hetrf(ln)), [&] {
        return herm ? blas::hetrf(LAPACK_COL_MAJOR, 'L', ln, p, ln, ipiv) : blas::sytrf(LAPACK_COL_MAJOR, 'L', ln, p, ln, ipiv);
    });
    if (info > 0) throw pycauset::linalg_error("Singular matrix");
    if (info < 0) throw std::logic_error("symmetric_inverse: LAPACK rejected argument " + std::to_string(-info));
    info = cpu::blocking(cpu::Work::Triangular, blas::units<T>(blas::cost::hetri(ln)), [&] {
        return herm ? blas::hetri(LAPACK_COL_MAJOR, 'L', ln, p, ln, ipiv) : blas::sytri(LAPACK_COL_MAJOR, 'L', ln, p, ln, ipiv);
    });
    if (info > 0) throw pycauset::linalg_error("Singular matrix");
    if (info < 0) throw std::logic_error("symmetric_inverse: LAPACK rejected argument " + std::to_string(-info));
    // Every zero made +0.0 (?sytri negates exact zeros, where NumPy's inverse has 0.0: adding +0.0
    // changes nothing else).
    for (uint64_t i = 0; i < n; ++i)
        for (uint64_t j = i; j < n; ++j) p[i * n + j] += T(0);
    if (st == Structure::SKEW_HERMITIAN) scale_i();
    return true;
}
}  // namespace

std::unique_ptr<MatrixBase> cpu::structured_inverse(const MatrixBase& a, DataType dt, Structure result, core::Plan& plan,
                                                    const InverseCost& stores) {
    const uint64_t n = a.rows();
    require_blas_dims({n}, "inv");
    std::unique_ptr<MatrixBase> out;
    with_lapack_type("inv", dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        const core::PoolScratch<T> p = load_copy<T>(a, Order::Rows);
        if (result == Structure::TRIANGULAR) triangular_inverse<T>(n, p);
        else if (!symmetric_inverse<T>(n, p, result)) return;
        // (Packed rows from the diagonal: the upper triangle.)
        out = plan.make(stores.inverse);
        io::write_each_row<T>(*out, n, [&](uint64_t i, T* dst) {
            std::copy(p.data() + i * n + i, p.data() + (i + 1) * n, dst);
            if constexpr (rules::Rules<T>::is_complex) {  // (the classes' diagonals: real, imaginary)
                if (result == Structure::HERMITIAN) dst[0] = T(dst[0].real(), 0);
                if (result == Structure::SKEW_HERMITIAN) dst[0] = T(0, dst[0].imag());
            }
        });
    });
    return out;
}

void cpu::lu_solve(const MatrixBase& f, std::span<const int64_t> piv, const MatrixBase& b, DataType dt, MatrixBase& x, int trans,
                   bool singular_raises) {
    with_lapack_type("lu_solve", dt, [&](auto tag) { lu_solve_t<typename decltype(tag)::type>(f, piv, b, x, trans, singular_raises); });
}

void cpu::cho_solve(const MatrixBase& c, bool lower, const MatrixBase& b, DataType dt, MatrixBase& x) {
    with_lapack_type("cho_solve", dt, [&](auto tag) { cho_solve_t<typename decltype(tag)::type>(c, lower, b, x); });
}

}  // namespace pycauset
