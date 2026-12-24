// The dense LAPACK kernels: eigen decompositions, Cholesky, LU, QR, SVD, solve, lstsq, the
// triangular solve and the blocked triangular inverse, one template per family for float,
// double, complex<float>, complex<double>.
//
// Kernel contract: the input is a plain DenseMatrix<T> (the entry functions in
// math/LinearAlgebra.cpp normalise every dtype, structure and view with convert in NumPy's
// LAPACK dtype); outputs are DenseMatrix / DenseVector of the documented element types.
// Anything else is a contract violation and throws.
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include <complex>
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ScalarOps.hpp"  // is_plain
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
#include "pycauset/core/MemoryPlan.hpp"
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
using cpu_detail::require_blas_dims;

[[noreturn]] void contract(const char* op) {
    throw std::invalid_argument(std::string(op) +
                                ": kernel contract is a plain dense float32/float64/complex64/complex128 input");
}

// Rows [i0, i1) of dst = src^T (dst cols x rows, row-major; src rows x cols, row-major), row i
// at dst + (i - i0) * rows, conjugated when Conj: a row-major buffer copied column-major for
// LAPACK, or a column-major result read back (the eigenvectors of A from those of A^T). 64 x 64
// tiles: the element-by-element loop (writes a column apart) took 4.5 ms of solve's 20 at n = 1024.
template <bool Conj, typename T>
void transpose_rows(const T* src, size_t rows, size_t cols, size_t i0, size_t i1, T* dst) {
    constexpr size_t B = 64;
    for (size_t t0 = i0; t0 < i1; t0 += B) {
        const size_t t1 = std::min(i1, t0 + B);
        for (size_t j0 = 0; j0 < rows; j0 += B) {
            const size_t j1 = std::min(rows, j0 + B);
            for (size_t i = t0; i < t1; ++i)
                for (size_t j = j0; j < j1; ++j) {
                    const T v = src[j * cols + i];
                    if constexpr (Conj) dst[(i - i0) * rows + j] = rules::Rules<T>::conj(v);
                    else dst[(i - i0) * rows + j] = v;
                }
        }
    }
}

// All of dst = src^T, 64-row tiles of dst in parallel (into the kernels' own buffers).
template <bool Conj, typename T>
void transpose_into(const T* src, size_t rows, size_t cols, T* dst) {
    constexpr size_t B = 64;
    ParallelFor(0, (cols + B - 1) / B, [&](size_t bi) {
        const size_t i0 = bi * B;
        transpose_rows<Conj, T>(src, rows, cols, i0, std::min(cols, i0 + B), dst + i0 * rows);
    });
}

// The kernels' input, a plain dense matrix of T (with_lapack_input checked it), copied into a
// row-major buffer (LAPACK overwrites it), or column-major with `column_major`. Its RAM was
// claimed by the entry's plan (lapack_cost).
template <typename T>
void copy_input(const MatrixBase& in, std::vector<T>& buf, bool column_major = false) {
    const auto& m = cls::expect<DenseMatrix<T>>(in);
    if (!column_major) {
        buf.assign(m.data(), m.data() + in.rows() * in.cols());
        return;
    }
    buf.resize(in.rows() * in.cols());
    transpose_into<false, T>(m.data(), in.rows(), in.cols(), buf.data());
}

// The outputs the entry made for the input's type (cls::expect throws for another class).
template <typename T>
DenseMatrix<T>& out_matrix(MatrixBase& m) {
    auto& d = cls::expect<DenseMatrix<T>>(m);
    d.set_scalar(1.0);
    return d;
}

// An output the entry made, written whole through its io::Stored (core/Stored.hpp) from the
// kernel's own buffers: fill(i0, i1, dst) writes rows [i0, i1), row i at dst + (i - i0) * cols.
// Bands of at most 4 MiB, at least 4 per thread, in parallel: in RAM a band is the output's own
// bytes; a file past the memory gets each stripe once, as an explicit write, never through dirty
// mapped pages.
template <typename T, typename F>
void write_rows(MatrixBase& out, F&& fill) {
    auto& d = out_matrix<T>(out);
    const uint64_t rows = d.rows(), cols = d.cols();
    if (rows == 0 || cols == 0) return;
    io::Stored r(d, /*whole=*/true);
    const uint64_t threads = std::max<uint64_t>(ThreadPool::get_num_threads(), 1);
    const uint64_t band = std::max<uint64_t>(
        1, std::min<uint64_t>((uint64_t{4} << 20) / (cols * sizeof(T)), (rows + 4 * threads - 1) / (4 * threads)));
    const uint64_t bands = (rows + band - 1) / band;
    ParallelBlocks(bands, band * cols, [&](size_t b0, size_t b1) {
        for (size_t b = b0; b < b1; ++b) {
            const uint64_t i0 = b * band, i1 = std::min(rows, i0 + band);
            const io::Span s = r.write({i0, i1});
            fill(i0, i1, reinterpret_cast<T*>(s.p));
            r.done(s);
        }
    });
    r.finish();
}

template <typename T>
DenseVector<T>& out_vector(VectorBase& v) {
    auto& d = cls::expect<DenseVector<T>>(v);
    d.set_scalar(1.0);
    return d;
}

// f(type_tag<T>{}) for the inputs' LAPACK type T. The kernels' contract is plain dense inputs of
// one dtype, float32 / float64 / complex64 / complex128 (the conjugation of real storage is
// plain); anything else is the entry's bug (contract). Outputs are checked by cls::expect.
template <typename F>
void with_lapack_input(const char* op, std::initializer_list<const MatrixBase*> ins, F&& f) {
    const DataType dt = (*ins.begin())->get_data_type();
    for (const MatrixBase* m : ins)
        if (!cpu::lapack_reads_in_place(*m, dt)) contract(op);
    if (!visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(dt, f)) contract(op);
}

}  // namespace

bool cpu::lapack_reads_in_place(const MatrixBase& m, DataType dt) {
    return m.get_structure() == Structure::DENSE && m.get_data_type() == dt && is_plain(m);
}

core::Cost cpu::lapack_cost(LapackWork w, uint64_t m, uint64_t n, uint64_t nrhs, DataType dt,
                            std::initializer_list<const MatrixBase*> written) {
    const double mn = static_cast<double>(m) * static_cast<double>(n);
    const double k = static_cast<double>(std::min(m, n));
    // The routines not sized by a query: copies of the m x n operand they hold in RAM, measured.
    // Solve: A and the right-hand sides; lstsq: both copied, column-major, B padded to max(m, n).
    // expm: A, its powers, U, V, the solution, |A| and a scratch matrix. sqrtm / logm: the input,
    // Z, their complex forms, the product's scratch and the result, in complex (a real operand's
    // Schur form is taken in complex: twice its width).
    double copies = 1.1;
    if (w == LapackWork::Expm) copies = 10.0;
    if (w == LapackWork::Sqrtm || w == LapackWork::Logm) copies = is_complex_dtype(dt) ? 6.0 : 12.0;
    double bytes = copies * mn;
    if (w == LapackWork::Solve) bytes = 1.1 * static_cast<double>(n) * static_cast<double>(n + nrhs);
    if (w == LapackWork::Lstsq) bytes = 2.0 * (mn + static_cast<double>(std::max(m, n)) * static_cast<double>(nrhs));
    // The factors' shapes: svd's U m x uc and V^H vr x n, qr's Q m x uc and R vr x n
    // (full_matrices: U m x m, V^H n x n, ?gesdd job 'A'; mode='complete': Q m x m, R m x n).
    const bool svd = w == LapackWork::Svd || w == LapackWork::SvdFull || w == LapackWork::Pinv || w == LapackWork::Svdvals;
    const bool qr = w == LapackWork::Qr || w == LapackWork::QrComplete;
    const bool full = (w == LapackWork::SvdFull || w == LapackWork::QrComplete) && m != n;
    const double uc = full ? static_cast<double>(m) : k;
    const double vr = !full ? k : w == LapackWork::SvdFull ? static_cast<double>(n) : static_cast<double>(m);
    const bool eigen = w == LapackWork::Eigvalsh || w == LapackWork::Eigh || w == LapackWork::Eigvals ||
                       w == LapackWork::Eig;
    // The dense factorizations: what the kernel holds while the routine runs, its own buffers (in
    // elements of T) and the workspace LAPACK's query asks for (blas::*_workspace, which LAPACKE
    // allocates around the call). ?heevd: the column-major copy. ?geev: the copy, the right
    // vectors and a real routine's wr, wi. ?geqrf + ?orgqr: the m x max(n, uc) column-major buffer
    // and tau. ?gesdd: the copy and the factors' buffers. (They were copies of the operand,
    // measured at 3,000: eig 2.2 for 4.0 used, as LAPACKE transposed the row-major operand and
    // vectors; svd 5.4.)
    double width = 0.0, kept = 0.0;  // kept: what the kernel still holds while it writes its outputs
    if (!visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(dt, [&](auto t) {
            using T = typename decltype(t)::type;
            width = sizeof(T);
            if (!(eigen || qr || svd) || m == 0 || n == 0) return;
            const auto lm = static_cast<lapack_int>(m), ln = static_cast<lapack_int>(n);
            const bool vectors = w == LapackWork::Eigh || w == LapackWork::Eig;
            double held = mn;
            blas::Workspace ws;
            // (While the outputs are written: ?heevd's and ?geev's copy, which then holds the
            // vectors; qr's buffer, Q's columns; svd's factors, the copy freed.)
            if (w == LapackWork::Eigvalsh || w == LapackWork::Eigh) {
                kept = mn;
                ws = blas::heevd_workspace(vectors ? 'V' : 'N', ln, static_cast<T*>(nullptr));
            } else if (eigen) {
                kept = mn;
                held += (vectors ? mn : 0.0) + (is_complex_dtype(dt) ? 0.0 : 2.0 * n);
                ws = blas::geev_workspace(vectors ? 'V' : 'N', ln, static_cast<T*>(nullptr));
            } else if (qr) {
                held = kept = static_cast<double>(m) * std::max(static_cast<double>(n), uc) + k;
                ws = blas::qr_workspace(lm, ln, static_cast<lapack_int>(uc), static_cast<T*>(nullptr));
            } else {
                const char job = w == LapackWork::Svdvals ? 'N' : full ? 'A' : 'S';
                kept = job == 'N' ? 0.0 : static_cast<double>(m) * uc + vr * static_cast<double>(n);
                held += kept;
                ws = blas::gesdd_workspace(job, lm, ln, static_cast<lapack_int>(std::max(1.0, vr)), static_cast<T*>(nullptr));
            }
            kept *= width;
            const double real = width / (is_complex_dtype(dt) ? 2 : 1);
            bytes = (held + ws.work) * width + ws.rwork * real + ws.iwork * sizeof(lapack_int);
            // And OpenBLAS's working buffers: 28-30 MB touched by the first blocked call in a
            // process (from n of about 1,000, on any thread count; measured with eigvalsh, qr in a
            // 200 MB container was OOM-killed without it) and kept after. Counted as 32 MiB for a
            // copy at least that large; a smaller call's share stays within the reserve.
            constexpr double kBlasBuffers = double(uint64_t{32} << 20);
            if (held * width >= kBlasBuffers) bytes += kBlasBuffers, kept += kBlasBuffers;
        }))
        throw std::logic_error("lapack_cost: not a LAPACK dtype");
    if (!(eigen || qr || svd)) bytes *= width;
    static constexpr const char* kName[] = {"eigvalsh", "eigh", "eigvals", "eig", "qr", "svdvals",
                                            "svd", "solve", "lstsq", "expm", "sqrtm", "logm", "pinv", "svd", "qr"};
    // An operand it reads in another dtype or layout is converted first, and the copy is in RAM
    // while the routine runs (it is the routine's input): part of what the call needs, not of what
    // placement may put in a file (a bool svd of 3,000 claimed 288 MB and used 413: catalog 810).
    for (const MatrixBase* x : written)
        if (x && !lapack_reads_in_place(*x, dt)) {
            bytes += static_cast<double>(x->rows()) * static_cast<double>(x->cols()) * width;
            kept += static_cast<double>(x->rows()) * static_cast<double>(x->cols()) * width;
        }
    const uint64_t need = bytes >= 1.8e19 ? UINT64_MAX : static_cast<uint64_t>(bytes);
    core::Cost c;
    c.op = kName[static_cast<int>(w)];
    // The storage the call creates (placed in RAM from the claim while it fits): the operands it
    // writes out in dt, and the outputs: values only, a vector; a solve, n x nrhs; svd U and V^H
    // (k = min(m, n) each way); qr Q and R; a real matrix's eigenvectors, complex (twice its
    // width); otherwise one copy of the operand. (U, V^H, R and complex vectors were counted as one
    // copy: 65 MB short at n = 3,000.)
    double out = mn;
    if (w == LapackWork::Eigvals || w == LapackWork::Eigvalsh || w == LapackWork::Svdvals) out = 2.0 * k;
    if (w == LapackWork::Solve || w == LapackWork::Lstsq) out = static_cast<double>(n) * static_cast<double>(nrhs);
    // pinv: the SVD's (its peak): then V S^+ and U^H replace U and V^H, and the m x n product
    // takes what the SVD's workspace gave back (measured: pinv's peak is svd's, 402 MB at 3,000;
    // counting both stages at once claimed 618).
    if (w == LapackWork::Svd || w == LapackWork::SvdFull || qr || w == LapackWork::Pinv)
        out = static_cast<double>(m) * uc + vr * static_cast<double>(n) + k;
    if (w == LapackWork::Eig && !is_complex_dtype(dt)) out = 2.0 * mn + 2.0 * k;
    c.result_bytes = static_cast<uint64_t>(std::min(out * width, 1.8e19));
    // One route, in RAM: the copy, its workspace and the converted operands claimed for the call;
    // the outputs are placed (in RAM from the claim while they fit, else in files).
    c.routes[0] = core::Route{"ram.lapack", need, need, 0, 1.0, false};
    if (eigen || qr || svd) c.routes[0].work_writing = static_cast<uint64_t>(std::min(kept, bytes));
    c.bound_storage = false;
    c.why = "LAPACK works on the whole matrix in memory, with its workspace";
    if (eigen)
        c.hint = "With k (pc.eigh(a, k=...), pc.eigvalsh, pc.eig, pc.eigvals) the k eigenpairs of largest magnitude "
                 "are computed out of core";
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
template <typename T>
lapack_int heevd(char jobz, lapack_int n, T* a, real_of_t<T>* w) {
    return blas::heevd(LAPACK_COL_MAJOR, jobz, 'L', n, a, std::max<lapack_int>(1, n), w);
}

// n^3, 4x for complex values: a factorization's work for its estimate (WorkEstimate.hpp).
template <typename T>
double cube_work(double n) {
    return n * n * n * (rules::Rules<T>::is_complex ? 4.0 : 1.0);
}

template <typename T>
void eigh_t(const MatrixBase& in, VectorBase& w, MatrixBase* v) {
    std::vector<T> a;
    // ?heevd with vectors: lwork n^2 complex and lrwork 2n^2 real besides the copy (measured peak
    // of eigvalsh about 2.1-2.3x the n^2 complex matrix, its input included).
    copy_input<T>(in, a, /*column_major=*/true);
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
    // The eigenvectors are the columns of the column-major result.
    if (v)
        write_rows<T>(*v, [&](uint64_t i0, uint64_t i1, T* dst) {
            transpose_rows<false, T>(a.data(), static_cast<size_t>(n), static_cast<size_t>(n), i0, i1, dst);
        });
}

// --- General eigen decomposition (?geev), right eigenvectors, on NumPy's layout: A copied
// column-major, its vectors column-major (the row-major LAPACKE call transposed both into
// copies of its own: 4 matrices held where 2 do, the same LAPACK input bit for bit).
// One ?geev call: complex T fills w (wi unused); real T fills wr, wi.
template <typename T>
lapack_int geev_call(char jobvr, lapack_int n, T* a, T* w, T* wi, T* vr, lapack_int ldvr) {
    return blas::geev(LAPACK_COL_MAJOR, 'N', jobvr, n, a, n, w, wi, nullptr, 1, vr, ldvr);
}

template <typename T>
void eig_t(const MatrixBase& in, VectorBase& w, MatrixBase* v) {
    using C = std::complex<real_of_t<T>>;
    std::vector<T> a;
    copy_input<T>(in, a, /*column_major=*/true);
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
    if constexpr (rules::Rules<T>::is_complex) {
        info = cpu::blocking(kind, cube_work<T>(n), [&] { return geev_call<T>(jobvr, n, a.data(), wv.data(), nullptr, vr.data(), ldvr); });
        std::vector<T>().swap(a);
        if (v) write_rows<C>(*v, [&](uint64_t i0, uint64_t i1, C* dst) { transpose_rows<false, T>(vr.data(), n, n, i0, i1, dst); });
    } else {
        std::vector<T> wr(n), wi(n);
        info = cpu::blocking(kind, cube_work<T>(n), [&] { return geev_call<T>(jobvr, n, a.data(), wr.data(), wi.data(), vr.data(), ldvr); });
        C* wp = wv.data();
        for (lapack_int i = 0; i < n; ++i) wp[i] = C(wr[i], wi[i]);
        // The vectors row-major, in the factored copy's buffer. A complex pair (j, j+1) stores
        // v_j = vr[:, j] + i vr[:, j+1]; v_{j+1} = conj(v_j).
        if (v) {
            transpose_into<false, T>(vr.data(), static_cast<size_t>(n), static_cast<size_t>(n), a.data());
            std::vector<T>().swap(vr);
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
    // The column-major m x max(n, qc) buffer: A's columns, then zeros for ?orgqr's extra columns.
    const lapack_int w = std::max(n, qc);
    std::vector<T> c(static_cast<size_t>(std::max<lapack_int>(m, 1)) * std::max<lapack_int>(w, 1), T(0));
    transpose_into<false, T>(cls::expect<DenseMatrix<T>>(in).data(), static_cast<size_t>(m), static_cast<size_t>(n), c.data());
    std::vector<T> tau(std::max<lapack_int>(k, 1));
    lapack_int info = 0;
    debug_trace::set_last("cpu.qr.geqrf");
    const lapack_int ld = std::max<lapack_int>(m, 1);
    if (k > 0) {
        const double work = double(m) * n * k * (rules::Rules<T>::is_complex ? 4.0 : 1.0);
        info = cpu::blocking(cpu::Work::Qr, work, [&] {
            return blas::geqrf(LAPACK_COL_MAJOR, m, n, c.data(), ld, tau.data());
        });
        if (info != 0) throw std::runtime_error("qr: ?geqrf failed");
    }
    // R: the upper triangle of the factored columns' first k rows (c's columns are R's rows).
    write_rows<T>(rm, [&](uint64_t i0, uint64_t i1, T* dst) {
        transpose_rows<false, T>(c.data(), static_cast<size_t>(n), static_cast<size_t>(m), i0, i1, dst);
        for (uint64_t i = i0; i < i1; ++i)
            std::fill(dst + (i - i0) * n, dst + (i - i0) * n + (i < static_cast<uint64_t>(k) ? i : n), T(0));
    });
    if (qc > 0) {
        for (lapack_int j = n; j < qc; ++j) std::fill(c.begin() + static_cast<size_t>(j) * m, c.begin() + static_cast<size_t>(j + 1) * m, T(0));
        core::long_run_check_interrupt();  // between the two LAPACK steps
        const double work = double(m) * qc * k * (rules::Rules<T>::is_complex ? 4.0 : 1.0);
        info = cpu::blocking(cpu::Work::Qr, work, [&] {
            return blas::orgqr(LAPACK_COL_MAJOR, m, qc, k, c.data(), ld, tau.data());
        });
        if (info != 0) throw std::runtime_error("qr: ?orgqr failed");
    }
    write_rows<T>(qm, [&](uint64_t i0, uint64_t i1, T* dst) {
        transpose_rows<false, T>(c.data(), static_cast<size_t>(qc), static_cast<size_t>(m), i0, i1, dst);
    });
}

// --- LU with partial pivoting (LuFactor.hpp, ?getrf's result), held as SciPy's lu_factor: the
// m x n factor (L below the diagonal, its unit diagonal implied; U on and above it) column by
// column in F's storage (F is n x m: its row-major buffer is the factor in column-major order,
// what ?getrf works on and the solves read), and the 0-based row interchanges. The LU of A
// itself, as NumPy's: the LU of the row-major buffer (A^T) has the same determinant in exact
// arithmetic but other roundings (an exactly singular integer matrix gives -5.3e-15 where NumPy
// gives 0.0, and solve a huge "inverse" where NumPy raises). A singular A still factors (U has a
// zero pivot), as SciPy's. For cpu::solve (a kernel's own matrix, in RAM); pc.lu_factor factors
// by slabs with the same kernel (compute/ooc/SlabLu.hpp).
template <typename T>
void lu_factor_t(const MatrixBase& in, MatrixBase& f, VectorBase& piv) {
    const T* a = cls::expect<DenseMatrix<T>>(in).data();
    const lapack_int m = static_cast<lapack_int>(in.rows()), n = static_cast<lapack_int>(in.cols());
    const lapack_int k = std::min(m, n);
    T* c = out_matrix<T>(f).data();
    transpose_into<false, T>(a, static_cast<size_t>(m), static_cast<size_t>(n), c);
    std::vector<lapack_int> ipiv(std::max<lapack_int>(k, 1));
    debug_trace::set_last("cpu.lu_factor");
    if (k > 0) (void)lu_factor<T>(m, n, c, m, ipiv.data());  // a zero pivot: singular, still factored
    int32_t* p = out_vector<int32_t>(piv).data();
    for (lapack_int i = 0; i < k; ++i) p[i] = static_cast<int32_t>(ipiv[i] - 1);
}

}  // namespace

// The lower triangle of `in` is read (NumPy's UPLO = 'L').
void cpu::eigh(const MatrixBase& in, VectorBase& w, MatrixBase& v) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_input("eigh", {&in}, [&](auto t) { eigh_t<typename decltype(t)::type>(in, w, &v); });
}

// The lower triangle of `in` is read (NumPy's UPLO = 'L').
void cpu::eigvalsh(const MatrixBase& in, VectorBase& w) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_input("eigvalsh", {&in}, [&](auto t) { eigh_t<typename decltype(t)::type>(in, w, nullptr); });
}

void cpu::eig(const MatrixBase& in, VectorBase& w, MatrixBase& v) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_input("eig", {&in}, [&](auto t) { eig_t<typename decltype(t)::type>(in, w, &v); });
}

void cpu::eigvals(const MatrixBase& in, VectorBase& w) {
    if (in.rows() != in.cols()) throw linalg_error("Last 2 dimensions of the array must be square");
    with_lapack_input("eigvals", {&in}, [&](auto t) { eig_t<typename decltype(t)::type>(in, w, nullptr); });
}

void cpu::qr(const MatrixBase& in, MatrixBase& q, MatrixBase& r) {
    with_lapack_input("qr", {&in}, [&](auto t) { qr_t<typename decltype(t)::type>(in, q, r); });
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
    using R = real_of_t<T>;
    auto* s = &cls::expect<DenseVector<R>>(S);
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
    std::vector<T> a;
    copy_input<T>(in, a, /*column_major=*/true);  // gesdd destroys its input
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
    std::vector<T> uf(std::max<uint64_t>(m * uc, 1)), vf(std::max<uint64_t>(vr * n, 1));
    const double work = double(m) * n * std::min(m, n) * (rules::Rules<T>::is_complex ? 4.0 : 1.0);
    const lapack_int info = cpu::blocking(job == 'N' ? cpu::Work::SvdValues : cpu::Work::SvdVectors, work, [&]() -> lapack_int {
        return blas::gesdd(LAPACK_COL_MAJOR, job, (lapack_int)m, (lapack_int)n, a.data(), (lapack_int)m, s->data(),
                           uf.data(), (lapack_int)std::max<uint64_t>(1, m), vf.data(), (lapack_int)std::max<uint64_t>(1, vr));
    });
    if (info > 0) throw pycauset::linalg_error("SVD did not converge");
    if (info < 0) throw std::runtime_error("SVD: illegal argument to gesdd");
    if (job != 'N') {
        std::vector<T>().swap(a);
        // A column-major rows x cols factor is the row-major cols x rows one.
        write_rows<T>(U, [&](uint64_t i0, uint64_t i1, T* dst) { transpose_rows<false, T>(uf.data(), uc, m, i0, i1, dst); });
        write_rows<T>(VT, [&](uint64_t i0, uint64_t i1, T* dst) { transpose_rows<false, T>(vf.data(), n, vr, i0, i1, dst); });
    }
    return true;
}
}  // namespace

// Input is dense, plain, float32/float64/complex64/complex128 (LinearAlgebra::svd writes it out).
void cpu::svd(const MatrixBase& in, MatrixBase& U, VectorBase& S, MatrixBase& VT) {
    with_lapack_input("svd", {&in}, [&](auto tag) { svd_dense<typename decltype(tag)::type>(in, U, S, VT); });
}

namespace {
// One ?trsm, B := B inv(op(F)), on m rows of B (leading dimension ldb) and the k x k triangle at
// f (leading dimension ldf).
template <typename T>
void trsm_call(CBLAS_UPLO uplo, CBLAS_TRANSPOSE trans, CBLAS_DIAG diag, int m, int k, const T* f, int ldf, T* b, int ldb) {
    blas::trsm(CblasColMajor, CblasRight, uplo, trans, diag, m, k, T(1), f, ldf, b, ldb);
}

// C := C - A op(B) (C m x n, A m x k, op(B) k x n; column-major).
template <typename T>
void gemm_subtract(CBLAS_TRANSPOSE tb, int m, int n, int k, const T* a, int lda, const T* b, int ldb, T* c, int ldc) {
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
void trsm_right(CBLAS_UPLO uplo, CBLAS_TRANSPOSE trans, CBLAS_DIAG diag, int nrhs, int n, const T* f, T* b) {
    constexpr bool cplx = !std::is_floating_point_v<T>;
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
        if (s) core::long_run_check_interrupt();
        T* xj = b + static_cast<size_t>(j0) * nrhs;
        trsm_call<T>(uplo, trans, diag, nrhs, w, f + static_cast<size_t>(j0) * n + j0, n, xj, nrhs);
        // The columns still to solve: after the block (upper) or before it (lower).
        const int k0 = upper ? j0 + w : 0, k1 = upper ? n : j0;
        for (int c0 = k0; c0 < k1; c0 += chunk) {
            if (c0 != k0) core::long_run_check_interrupt();
            const int cw = std::min(chunk, k1 - c0);
            // T's block (rows j0.., columns c0..): F's at (j0, c0), or the transpose of F's at (c0, j0).
            const T* tb = trans == CblasNoTrans ? f + static_cast<size_t>(c0) * n + j0 : f + static_cast<size_t>(j0) * n + c0;
            gemm_subtract<T>(trans, nrhs, cw, w, xj, nrhs, tb, n, b + static_cast<size_t>(c0) * nrhs, nrhs);
        }
    }
}

// trsm_right for B's rows, except one row (a vector b), solved as op(F)^T x = b on the left:
// OpenBLAS's right-sided ?trsm of a single row ran at a third of the left-sided speed (lu_solve
// of one vector at n = 2000: 9 ms, SciPy's getrs 3). conj(F) x = b is F conj(x) = conj(b).
template <typename T>
void trsm_rows(CBLAS_UPLO uplo, CBLAS_TRANSPOSE trans, CBLAS_DIAG diag, int nrhs, int n, const T* f, T* b) {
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
template <typename T>
void lu_solve_t(const MatrixBase& f, const std::vector<int64_t>& piv, const MatrixBase& b, MatrixBase& x, int trans,
                bool singular_raises) {
    const T* fa = cls::expect<DenseMatrix<T>>(f).data();
    const T* bp = cls::expect<DenseMatrix<T>>(b).data();
    T* xp = out_matrix<T>(x).data();
    debug_trace::set_last("cpu.lu_solve");
    const uint64_t n = f.rows(), nrhs = b.cols();
    if (singular_raises)
        for (uint64_t j = 0; j < n; ++j)
            if (fa[j * n + j] == T(0))
                throw pycauset::linalg_error("Singular matrix (zero pivot at " + std::to_string(j + 1) + ")");
    std::copy(bp, bp + n * nrhs, xp);
    if (n == 0 || nrhs == 0) return;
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
        trsm_rows<T>(CblasLower, CblasTrans, CblasUnit, (int)nrhs, (int)n, fa, xp);
        trsm_rows<T>(CblasUpper, CblasTrans, CblasNonUnit, (int)nrhs, (int)n, fa, xp);
        return;
    }
    if (cplx && trans == 2) conjugate();
    trsm_rows<T>(CblasUpper, CblasNoTrans, CblasNonUnit, (int)nrhs, (int)n, fa, xp);
    trsm_rows<T>(CblasLower, CblasNoTrans, CblasUnit, (int)nrhs, (int)n, fa, xp);
    for (uint64_t j = n; j-- > 0;) swap_row(j);
    if (cplx && trans == 2) conjugate();
}

// X = A^-1 B for A = L L^H (lower: C's lower triangle is L) or A = U^H U (C's upper triangle is
// U), SciPy's cho_solve (?potrs's two triangular solves). Only that triangle of C is read. C's
// row-major buffer is the column-major F = C^T. A X = B <=> X^T A^T = B^T, with
// A^T = conj(L) L^T (lower; L^T is F's upper triangle) or U^T conj(U) (upper; U^T is F's lower
// triangle): the right factor's solve first, then the left's.
template <typename T>
void cho_solve_t(const MatrixBase& c, bool lower, const MatrixBase& b, MatrixBase& x) {
    const T* fa = cls::expect<DenseMatrix<T>>(c).data();
    const T* bp = cls::expect<DenseMatrix<T>>(b).data();
    T* xp = out_matrix<T>(x).data();
    debug_trace::set_last("cpu.cho_solve");
    const uint64_t n = c.rows(), nrhs = b.cols();
    std::copy(bp, bp + n * nrhs, xp);
    if (n == 0 || nrhs == 0) return;
    const CBLAS_UPLO uplo = lower ? CblasUpper : CblasLower;
    trsm_rows<T>(uplo, lower ? CblasNoTrans : CblasConjTrans, CblasNonUnit, (int)nrhs, (int)n, fa, xp);
    trsm_rows<T>(uplo, lower ? CblasConjTrans : CblasNoTrans, CblasNonUnit, (int)nrhs, (int)n, fa, xp);
}
}  // namespace

namespace {
// min ||A X - B|| with LAPACK ?gelsd (SVD, divide and conquer): NumPy's lstsq, with NumPy's
// cutoff rcond = eps * max(m, n). gelsd is column-major only in effect (its B must have
// max(m, n) rows), so A and B are copied column-major (gelsd destroys both anyway) and X is
// copied back: O(mn) next to the O(mn min(m, n)) solve.
template <typename T>
bool lstsq_dense(const MatrixBase& a, const MatrixBase& b, MatrixBase& x) {
    using R = real_of_t<T>;
    auto* A = &cls::expect<DenseMatrix<T>>(a);
    auto* B = &cls::expect<DenseMatrix<T>>(b);
    debug_trace::set_last("cpu.lstsq.gelsd");
    const uint64_t m = a.rows(), n = a.cols(), k = b.cols();
    if (m == 0 || n == 0 || k == 0) {
        write_rows<T>(x, [&](uint64_t i0, uint64_t i1, T* dst) { std::fill(dst, dst + (i1 - i0) * k, T(0)); });
        return true;
    }
    const uint64_t ldb = std::max(m, n);
    std::vector<T> ac(m * n), bc(ldb * k, T(0));
    const T* ap = A->data();
    const T* bp = B->data();
    transpose_into<false, T>(ap, m, n, ac.data());
    for (uint64_t i = 0; i < m; ++i)
        for (uint64_t c = 0; c < k; ++c) bc[c * ldb + i] = bp[i * k + c];
    // A non-finite A: ?lascl rejects it through xerbla (stderr) and NumPy raises; refused first
    // with NumPy's message. A non-finite b NumPy solves (nan results): passed on (it raised).
    require_finite(ac.data(), ac.size(), "SVD did not converge in Linear Least Squares");
    std::vector<R> s(std::min(m, n));
    const R rcond = std::numeric_limits<R>::epsilon() * static_cast<R>(std::max(m, n));
    lapack_int rank = 0, info = 0;
    const auto M = static_cast<lapack_int>(m), N = static_cast<lapack_int>(n), K = static_cast<lapack_int>(k);
    const auto LDB = static_cast<lapack_int>(ldb);
    const double lwork = double(M) * N * std::min(M, N) * (rules::Rules<T>::is_complex ? 4.0 : 1.0);
    info = cpu::blocking(cpu::Work::Lstsq, lwork, [&]() -> lapack_int {
        return blas::gelsd(LAPACK_COL_MAJOR, M, N, K, ac.data(), M, bc.data(), LDB, s.data(), rcond, &rank);
    });
    if (info > 0) throw pycauset::linalg_error("SVD did not converge in Linear Least Squares");
    if (info < 0) throw std::runtime_error("lstsq: illegal argument to gelsd");
    // X's rows are the first n of B's column-major ldb x k buffer, transposed.
    write_rows<T>(x, [&](uint64_t i0, uint64_t i1, T* dst) { transpose_rows<false, T>(bc.data(), k, ldb, i0, i1, dst); });
    return true;
}
}  // namespace

void cpu::lstsq(const MatrixBase& a, const MatrixBase& b, MatrixBase& x) {
    with_lapack_input("lstsq", {&a, &b}, [&](auto tag) { lstsq_dense<typename decltype(tag)::type>(a, b, x); });
}

namespace {
// A X = B for a triangular A: X^T A^T = B^T on the row-major buffers read column-major, one
// right-sided ?trsm (O(n^2) per right-hand side, not a full LU). A zero
// on the diagonal is NumPy's singular-matrix error.
template <typename T>
bool solve_triangular_dense(const MatrixBase& a, const MatrixBase& b, MatrixBase& x, bool upper) {
    auto* A = &cls::expect<DenseMatrix<T>>(a);
    auto* B = &cls::expect<DenseMatrix<T>>(b);
    auto* X = &cls::expect<DenseMatrix<T>>(x);
    debug_trace::set_last("cpu.solve.trsm");
    const uint64_t n = a.rows(), nrhs = b.cols();
    const T* ap = A->data();
    for (uint64_t i = 0; i < n; ++i)
        if (ap[i * n + i] == T(0)) throw pycauset::linalg_error("Singular matrix");
    T* xp = X->data();
    std::copy(B->data(), B->data() + n * nrhs, xp);
    if (n == 0 || nrhs == 0) return true;
    // The buffer read column-major is A^T: lower for an upper A.
    trsm_rows<T>(upper ? CblasLower : CblasUpper, CblasNoTrans, CblasNonUnit, (int)nrhs, (int)n, ap, xp);
    return true;
}
}  // namespace

void cpu::solve_triangular(const MatrixBase& a, const MatrixBase& b, MatrixBase& x, bool upper) {
    with_lapack_input("solve_triangular", {&a, &b}, [&](auto tag) { solve_triangular_dense<typename decltype(tag)::type>(a, b, x, upper); });
}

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
lapack_int trtri_call(lapack_int n, T* a, lapack_int ld) {
    return blas::trtri(LAPACK_ROW_MAJOR, 'U', 'N', n, a, ld);
}

// B := alpha op(T) B (left) or alpha B op(T) (right) for the upper triangle T, row-major ?trmm.
template <typename T>
void trmm_call(bool left, lapack_int m, lapack_int n, double alpha, const T* t, lapack_int ldt, T* b, lapack_int ldb) {
    blas::trmm(CblasRowMajor, left ? CblasLeft : CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, m, n, T(alpha), t, ldt, b, ldb);
}

// The upper triangle's inverse in place, by blocks: inv [[A, B], [0, D]] is
// [[inv A, -inv A B inv D], [0, inv D]]: ?trtri below 1024, the corner's two ?trmm in panels with
// Ctrl-C between them (one ?trtri of an n = 11,000 matrix ran 12 s past Ctrl-C). The same n^3 / 3
// work as ?trtri. Returns ?trtri's info: the 1-based index of a zero on the diagonal, or 0.
template <typename T>
lapack_int trtri_blocked(lapack_int n, T* a, lapack_int ld) {
    if (n <= 1024) return trtri_call<T>(n, a, ld);
    const lapack_int n1 = n / 2, n2 = n - n1;
    T* A = a;
    T* B = a + n1;
    T* D = a + static_cast<size_t>(n1) * ld + n1;
    lapack_int info = trtri_blocked<T>(n1, A, ld);
    if (info) return info;
    core::long_run_check_interrupt();
    info = trtri_blocked<T>(n2, D, ld);
    if (info) return info + n1;
    // Panels of about 2 x 10^10 flops (a tenth of a second here), 256 wide or more.
    auto panel = [](double per_unit, lapack_int count) {
        return std::clamp<lapack_int>(static_cast<lapack_int>(2e10 / std::max(per_unit, 1.0)), 256, std::max<lapack_int>(count, 256));
    };
    const lapack_int cw = panel(double(n1) * n1, n2);  // B := inv(A) B, B's columns independent
    for (lapack_int c0 = 0; c0 < n2; c0 += cw) {
        core::long_run_check_interrupt();
        trmm_call<T>(true, n1, std::min(cw, n2 - c0), 1.0, A, ld, B + c0, ld);
    }
    const lapack_int rh = panel(double(n2) * n2, n1);  // B := -B inv(D), B's rows independent
    for (lapack_int r0 = 0; r0 < n1; r0 += rh) {
        core::long_run_check_interrupt();
        trmm_call<T>(false, std::min(rh, n1 - r0), n2, -1.0, D, ld, B + static_cast<size_t>(r0) * ld, ld);
    }
    return 0;
}

// The upper triangle of a dense, plain n x n matrix replaced by its inverse (?trtri; the part
// below the diagonal is not read or written). A zero on the diagonal raises (singular).
void cpu::triangular_inverse(MatrixBase& a) {
    if (a.rows() != a.cols()) throw std::logic_error("triangular_inverse: a square dense matrix");
    const uint64_t n = a.rows();
    require_blas_dims({n}, "inv");
    if (n == 0) return;
    debug_trace::set_last("cpu.inverse.trtri");
    const lapack_int ln = static_cast<lapack_int>(n);
    with_lapack_input("triangular_inverse", {&a}, [&](auto tag) {
        using T = typename decltype(tag)::type;
        using R = typename rules::Rules<T>::Real;
        // A step of the operation that checks for Ctrl-C itself (trtri_blocked's panels).
        core::begin_blocking_step(cpu::estimate_seconds(cpu::Work::Triangular, double(n) * n * n * (rules::Rules<T>::is_complex ? 4.0 : 1.0)), true);
        T* p = cls::expect<DenseMatrix<T>>(a).data();
        const lapack_int info = trtri_blocked<T>(ln, p, ln);
        if (info > 0) throw pycauset::linalg_error("Singular matrix");
        if (info < 0) throw std::logic_error("triangular_inverse: LAPACK rejected argument " + std::to_string(-info));
        // ?trtri negates exact zeros (-0.0 where NumPy's inverse has 0.0), and its threaded blocking
        // negates other ones than its serial code (inv(I - C) differs between 1 and 2 threads).
        // Adding +0.0 to each real part makes every zero +0.0 and changes nothing else.
        plus_zero_upper(reinterpret_cast<R*>(p), n, rules::Rules<T>::parts);
    });
}

bool cpu::symmetric_inverse(MatrixBase& a, int kind) {
    if (a.rows() != a.cols()) throw std::logic_error("symmetric_inverse: a square dense matrix");
    const uint64_t n = a.rows();
    require_blas_dims({n}, "inv");
    if (n == 0) return true;
    debug_trace::set_last("cpu.inverse.sytri");
    bool finite = true;
    const lapack_int ln = static_cast<lapack_int>(n);
    with_lapack_input("symmetric_inverse", {&a}, [&](auto tag) {
        using T = typename decltype(tag)::type;
        constexpr bool cplx = rules::Rules<T>::is_complex;
        core::begin_blocking_step(cpu::estimate_seconds(cpu::Work::Triangular, double(n) * n * n * (cplx ? 4.0 : 1.0)), false);
        T* p = cls::expect<DenseMatrix<T>>(a).data();
        // An inf or nan element: not factored here (?sytrf would stop at it as at a zero pivot); the
        // caller's LU solve gives NumPy's values for it.
        for (uint64_t q = 0; q < n * n && finite; ++q) {
            if constexpr (cplx) finite = std::isfinite(p[q].real()) && std::isfinite(p[q].imag());
            else finite = std::isfinite(p[q]);
        }
        if (!finite) return;
        const bool herm = cplx && kind != 0;
        auto scale_i = [&] {  // x *= i (skew-Hermitian <-> Hermitian)
            if constexpr (cplx) for (uint64_t k = 0; k < n * n; ++k) p[k] = T(-p[k].imag(), p[k].real());
        };
        if (kind == 2) scale_i();
        // The row-major buffer read column-major is A^T (conj(A) for a Hermitian A), whose inverse is
        // the transpose (conjugate) of A^-1: its lower triangle is A^-1's upper one, row-major.
        std::vector<lapack_int> ipiv(n);
        lapack_int info = herm ? blas::hetrf(LAPACK_COL_MAJOR, 'L', ln, p, ln, ipiv.data())
                               : blas::sytrf(LAPACK_COL_MAJOR, 'L', ln, p, ln, ipiv.data());
        if (info > 0) throw pycauset::linalg_error("Singular matrix");
        if (info < 0) throw std::logic_error("symmetric_inverse: LAPACK rejected argument " + std::to_string(-info));
        info = herm ? blas::hetri(LAPACK_COL_MAJOR, 'L', ln, p, ln, ipiv.data())
                    : blas::sytri(LAPACK_COL_MAJOR, 'L', ln, p, ln, ipiv.data());
        if (info > 0) throw pycauset::linalg_error("Singular matrix");
        if (info < 0) throw std::logic_error("symmetric_inverse: LAPACK rejected argument " + std::to_string(-info));
        // The row-major upper triangle mirrored below (n^2, against n^3), and every zero made +0.0
        // (?sytri negates exact zeros, where NumPy's inverse has 0.0: adding +0.0 changes nothing else).
        for (uint64_t i = 0; i < n; ++i) {
            for (uint64_t j = i; j < n; ++j) p[i * n + j] += T(0);
            for (uint64_t j = 0; j < i; ++j) {
                const T u = p[j * n + i];
                if constexpr (cplx) p[i * n + j] = herm ? std::conj(u) : u;
                else p[i * n + j] = u;
            }
        }
        if (kind == 2) scale_i();
    });
    return finite;
}

// Inputs are dense, plain and of the result dtype (the entries in math/ write them out).
void cpu::lu_solve(const MatrixBase& f, const std::vector<int64_t>& piv, const MatrixBase& b, MatrixBase& x, int trans,
                   bool singular_raises) {
    with_lapack_input("lu_solve", {&f, &b},
                      [&](auto tag) { lu_solve_t<typename decltype(tag)::type>(f, piv, b, x, trans, singular_raises); });
}

// A X = B by lu_factor and lu_solve (a zero pivot raises), for a kernel that solves with a
// matrix of its own (expm's Pade step).
void cpu::solve(const MatrixBase& a, const MatrixBase& b, MatrixBase& x) {
    with_lapack_input("solve", {&a, &b}, [&](auto tag) {
        using T = typename decltype(tag)::type;
        const uint64_t n = a.rows();
        DenseMatrix<T> f(n, n, std::string());
        DenseVector<int32_t> piv(n, std::string());
        lu_factor_t<T>(a, f, piv);
        const std::vector<int64_t> p(piv.data(), piv.data() + n);
        lu_solve_t<T>(f, p, b, x, 0, true);
    });
}

void cpu::cho_solve(const MatrixBase& c, bool lower, const MatrixBase& b, MatrixBase& x) {
    with_lapack_input("cho_solve", {&c, &b}, [&](auto tag) { cho_solve_t<typename decltype(tag)::type>(c, lower, b, x); });
}

}  // namespace pycauset
