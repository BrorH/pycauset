// The panel product (documentation/dev/design/MEMORY_PLAN.md §3.4.3): Y = M X for X of w columns
// (w = 1: the matrix-vector product), X and Y in RAM, M read once by its stored row panels
// (Panels.hpp), one BLAS call (or the packed kernel's pass) a panel. Dense storage is read as
// stored: a transpose, a window (the base's stride), a factor and a conjugation are the BLAS
// call's arguments, never a copy. Packed classes (a triangle, the symmetric family) take the
// packed kernel (CpuMatvecPacked.cpp) w columns wide; dense integer storage is read in float64
// a panel of rows at a time.
//
// The panels are the same in RAM and in a file (their boundaries depend on the shape and the
// dtype only), so the values never depend on where M lives. Untransposed, a panel is a range of
// outputs; transposed, the panels' sums add into Y in panel order.
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h>
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../cpu/CpuKernelsCommon.hpp"
#include "Panels.hpp"
#include "TiledGemm.hpp"

namespace pycauset {
using namespace cpu_detail;

namespace ooc {
namespace {
// One panel of stored rows [i0, i0 + k) at ap (leading dimension ld, sc columns): its outputs
// (untransposed) or its sum into y (transposed; the first panel writes, the others add).
template <typename T>
void panel_call(bool tr, bool conj, uint64_t i0, blas_int k, uint64_t sc, const T* ap, blas_int ld, T f, const T* x,
                uint64_t w, T* y) {
    const blas_int c = static_cast<blas_int>(sc), W = static_cast<blas_int>(w);
    const T beta = i0 ? T(1) : T(0);
    if (w == 1) {
        if (tr)  // y += S_p^T x_p (S_p^H with conj)
            blas::gemv(CblasRowMajor, conj ? CblasConjTrans : CblasTrans, k, c, f, ap, ld, x + i0, 1, beta, y, 1);
        else if (!conj)  // y_p = S_p x
            blas::gemv(CblasRowMajor, CblasNoTrans, k, c, f, ap, ld, x, 1, T(0), y + i0, 1);
        else  // y_p = conj(S_p) x: columns i0.. of the column-major S^T
            blas::gemv(CblasColMajor, CblasConjTrans, c, k, f, ap, ld, x, 1, T(0), y + i0, 1);
    } else if (tr) {  // Y += op(S_p)^T X_p
        blas::gemm(CblasRowMajor, conj ? CblasConjTrans : CblasTrans, CblasNoTrans, c, W, k, f, ap, ld, x + i0 * w, W, beta,
                   y, W);
    } else {  // Y_p = op(S_p) X
        blas::gemm(CblasRowMajor, conj ? CblasConjNoTrans : CblasNoTrans, CblasNoTrans, k, W, c, f, ap, ld, x, W, T(0),
                   y + i0 * w, W);
    }
}

// The panels of sr stored rows of row_bytes each: a function of the shape and dtype only.
std::vector<uint64_t> row_panels(uint64_t sr, uint64_t row_bytes) {
    const uint64_t pr = panel_rows(row_bytes);
    std::vector<uint64_t> starts{0};
    for (uint64_t i = pr; i < sr; i += pr) starts.push_back(i);
    starts.push_back(sr);
    return starts;
}
}  // namespace

template <typename T>
void panel_gemm(bool tr, bool conj, uint64_t sr, uint64_t sc, const T* a, blas_int ld, T f, const T* x, uint64_t w, T* y,
                bool file_backed, StoredMagnitudes* seen) {
    if (seen && static_cast<uint64_t>(ld) != sc) throw std::logic_error("panel_gemm: magnitudes of a window");
    // The leading dimension is at least 1: a matrix of no columns (lda 0) makes OpenBLAS print
    // "On entry to DGEMV parameter number 6 had an illegal value".
    ld = std::max<blas_int>(ld, 1);
    const uint64_t row_bytes = static_cast<uint64_t>(ld) * sizeof(T);
    if (sr == 0) {
        if (tr) std::fill(y, y + sc * w, T(0));
        return;
    }
    for_each_panel(row_panels(sr, row_bytes), reinterpret_cast<const char*>(a), file_backed,
                   [&](uint64_t i) { return i * row_bytes; }, [&](size_t, uint64_t i0, uint64_t i1) {
                       const T* p = a + i0 * static_cast<uint64_t>(ld);
                       panel_call(tr, conj, i0, static_cast<blas_int>(i1 - i0), sc, p, ld, f, x, w, y);
                       if (!seen) return;
                       std::mutex lock;
                       ParallelForRange(0, (i1 - i0) * sc, [&](size_t q0, size_t q1) {
                           StoredMagnitudes part;
                           span_magnitudes(part, p + q0, q1 - q0);
                           const std::lock_guard<std::mutex> hold(lock);
                           merge_magnitudes(*seen, part);
                       });
                   }, sc < static_cast<uint64_t>(ld) ? sc * sizeof(T) : 0);  // a window: its runs of each row
}
#define PYCAUSET_PANEL_GEMM(T) \
    template void panel_gemm<T>(bool, bool, uint64_t, uint64_t, const T*, blas_int, T, const T*, uint64_t, T*, bool, \
                                 StoredMagnitudes*);
PYCAUSET_PANEL_GEMM(float)
PYCAUSET_PANEL_GEMM(double)
PYCAUSET_PANEL_GEMM(std::complex<float>)
PYCAUSET_PANEL_GEMM(std::complex<double>)
#undef PYCAUSET_PANEL_GEMM
}  // namespace ooc

namespace {
// Y (rows x w) = f op(S) X over dense storage S of T (row-major, the base's stride; a window's
// rows and columns), op one of S, S^T, conj(S), S^H as the view says (ooc::panel_gemm).
template <typename T>
void dense_panels(const MatrixBase& m, T f, const T* x, uint64_t w, T* y, StoredMagnitudes* seen = nullptr) {
    const bool tr = m.is_transposed();
    const blas_int ld = static_cast<blas_int>(m.base_cols());
    const T* a = cls::expect<DenseMatrix<T>>(m).data() + m.row_offset() * static_cast<uint64_t>(ld) + m.col_offset();
    ooc::panel_gemm<T>(tr, rules::Rules<T>::is_complex && m.is_conjugated(), tr ? m.cols() : m.rows(),
                       tr ? m.rows() : m.cols(), a, ld, f, x, w, y, m.is_file_backed(), seen);
}

// The factor of a dense view as T (the one view rule, ViewValue.hpp: value = conj?(raw * s),
// so conj(raw) * conj(s)), times the vector's.
template <typename T>
T dense_alpha(const MatrixBase& m, std::complex<double> vs) {
    std::complex<double> alpha = m.get_scalar();
    if (rules::Rules<T>::is_complex && m.is_conjugated()) alpha = std::conj(alpha);
    alpha *= vs;
    if (!rules::Rules<T>::is_complex && alpha.imag() != 0.0) throw std::logic_error("panel product: complex factor on real storage");
    return rules::Rules<T>::from_complex(alpha);
}

// Which route the float64 block product takes for m (block_product_ok / block_product).
enum class BlockKind { None, Dense, Packed, DenseRows };
BlockKind block_kind(const MatrixBase& m) {
    const Structure st = m.get_structure();
    const DataType d = m.get_data_type();
    const std::complex<double> s = m.get_scalar();
    if (m.rows() != m.cols() || m.rows() == 0 || s.imag() != 0.0 || !std::isfinite(s.real()) || cls::bit_view(m) ||
        cls::closure(m) || !m.shared_mapper() || m.shared_mapper()->is_pending())
        return BlockKind::None;
    if (st == Structure::DENSE && d == DataType::FLOAT64) return BlockKind::Dense;
    if (st == Structure::DENSE && is_int_dtype(d)) return BlockKind::DenseRows;
    if (d == DataType::FLOAT64 && !m.is_subview() &&
        (st == Structure::TRIANGULAR || st == Structure::SYMMETRIC || st == Structure::ANTISYMMETRIC))
        return BlockKind::Packed;
    return BlockKind::None;
}
}  // namespace

// Kernel contract: M a DenseMatrix<T> (T float32 / float64 / complex64 / complex128) with any
// transpose, conjugation, factor and window; x a DenseVector<T> (a factor allowed, not a
// conjugated complex one); y a DenseVector<T> of M's rows. One ?gemv a panel of stored rows.
bool cpu::dense_gemv(const MatrixBase& m, const VectorBase& v, VectorBase& out, StoredMagnitudes* seen) {
    require_blas_dims({m.rows(), m.cols(), m.base_cols()}, "matrix-vector product");
    const DataType d = m.get_data_type();
    if (m.get_structure() != Structure::DENSE || v.get_structure() != Structure::VECTOR || v.get_data_type() != d ||
        out.get_data_type() != d)
        return false;
    bool done = false;
    visit_dtype(d, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            auto* X = &cls::expect<DenseVector<T>>(v);
            auto* Y = &cls::expect<DenseVector<T>>(out);
            if ((rules::Rules<T>::is_complex && v.is_conjugated()) || Y->size() != m.rows() || X->size() != m.cols())
                throw std::logic_error("dense_gemv: contract violated (conjugated vector or sizes)");
            if (seen && m.is_subview()) throw std::logic_error("dense_gemv: magnitudes of a window");
            dense_panels<T>(m, dense_alpha<T>(m, v.get_scalar()), X->data(), 1, Y->data(), seen);
            Y->set_scalar(1.0);
            done = true;
        }
    });
    if (done) debug_trace::set_last("cpu.matvec.gemv");
    return done;
}

// Kernel contract: a and b whole untransposed DenseMatrix<T> of one shape (T float32 / float64 /
// complex64 / complex128; any real or complex factor, not conjugated) with storage of their own;
// x a DenseVector<T> without factor or conjugation; y a DenseVector<T>. y = op(a +- b) x, op the
// transpose when `tr`: the panels of the sum's stored rows (the panel product's, the shape's
// only) made from one read of both terms' rows (their logical values, one add in T: the eager
// sum's), then the panel's BLAS call. So the values are the eager sum's product, bit for bit,
// and each file is read once, nothing n x n written (row 9, (A + A) @ v).
bool cpu::sum_gemv(const MatrixBase& a, const MatrixBase& b, bool subtract, bool tr, const VectorBase& x, VectorBase& y) {
    const DataType d = a.get_data_type();
    auto plain = [d](const MatrixBase& m) {
        return m.get_structure() == Structure::DENSE && m.get_data_type() == d && !m.is_subview() && !m.is_transposed() &&
               !m.is_conjugated() && m.shared_mapper() && !m.shared_mapper()->is_pending();
    };
    if (!plain(a) || !plain(b) || b.rows() != a.rows() || b.cols() != a.cols() || x.get_data_type() != d ||
        y.get_data_type() != d || x.get_structure() != Structure::VECTOR || x.get_scalar() != std::complex<double>(1.0, 0.0) ||
        x.is_conjugated())
        return false;
    const uint64_t sr = a.rows(), sc = a.cols();
    require_blas_dims({sr, sc}, "matrix-vector product");
    bool done = false;
    visit_dtype(d, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            const T* xp = cls::expect<DenseVector<T>>(x).data();
            auto* Y = &cls::expect<DenseVector<T>>(y);
            if (Y->size() != (tr ? sc : sr) || cls::expect<DenseVector<T>>(x).size() != (tr ? sr : sc))
                throw std::logic_error("sum_gemv: contract violated (sizes)");
            T* yp = Y->data();
            if (sr == 0) {
                std::fill(yp, yp + Y->size(), T(0));
            } else {
                const uint64_t row_bytes = sc * sizeof(T);
                const std::vector<uint64_t> starts = ooc::row_panels(sr, row_bytes);
                const uint64_t rows = starts.size() > 2 ? starts[1] : sr;
                const core::PoolScratch<T> pa(rows * sc), pb(rows * sc);
                const MatrixBase* terms[2] = {&a, &b};
                // The next panel's bytes asked for and a used panel let go, for each term in a file.
                auto files = [&](uint64_t i0, uint64_t i1, bool done_with) {
                    for (const MatrixBase* t : terms) {
                        if (!t->is_file_backed() || i1 <= i0) continue;
                        const char* base = reinterpret_cast<const char*>(cls::expect<DenseMatrix<T>>(*t).data());
                        if (done_with) core::read_done(base + i0 * row_bytes, (i1 - i0) * row_bytes);
                        else core::read_soon(base + i0 * row_bytes, (i1 - i0) * row_bytes);
                    }
                };
                files(starts[0], starts[1], false);
                for (size_t p = 0; p + 1 < starts.size(); ++p) {
                    const uint64_t i0 = starts[p], i1 = starts[p + 1], len = (i1 - i0) * sc;
                    if (p + 2 < starts.size()) files(i1, starts[p + 2], false);
                    read_rows(a, i0, i1, pa.get());
                    read_rows(b, i0, i1, pb.get());
                    T* __restrict s = pa.get();
                    const T* __restrict t = pb.get();
                    ParallelForRange(0, len, [&](size_t q0, size_t q1) {
                        if (subtract) for (size_t q = q0; q < q1; ++q) s[q] = s[q] - t[q];
                        else for (size_t q = q0; q < q1; ++q) s[q] = s[q] + t[q];
                    });
                    ooc::panel_call(tr, false, i0, static_cast<blas_int>(i1 - i0), sc, s, static_cast<blas_int>(sc), T(1), xp,
                                    1, yp);
                    files(i0, i1, true);
                }
            }
            Y->set_scalar(1.0);
            done = true;
        }
    });
    if (done) debug_trace::set_last("cpu.matvec.sum_panels");
    return done;
}

// Kernel contract (the eigensolver's block product, matrix_block_multiply): M square, a real
// finite factor, not a view over bits or a closure, with storage of its own, and one of: dense
// float64 (any transpose and window), dense integer storage (read in float64), a float64
// triangle or symmetric / antisymmetric class (no window). X and Y n x w row-major float64, w
// >= 1. Y = M X, each column M x_c to rounding (not bit for bit M's matrix-vector product: one
// ?gemm or one packed pass for all w columns), from one read of M's storage.
bool cpu::block_product_ok(const MatrixBase& m) { return block_kind(m) != BlockKind::None; }

bool cpu::block_product(const MatrixBase& m, const double* x, uint64_t w, double* y) {
    const BlockKind kind = block_kind(m);
    const uint64_t n = m.rows();
    if (kind == BlockKind::None || w < 1) return false;
    require_blas_dims({n, m.base_cols(), n * w}, "block product");
    if (kind == BlockKind::Dense) {
        dense_panels<double>(m, dense_alpha<double>(m, 1.0), x, w, y);
        debug_trace::set_last("cpu.block.gemm");
        return true;
    }
    if (kind == BlockKind::Packed) {
        if (!packed_product<double>(m, x, w, y)) return false;
        debug_trace::set_last("cpu.block.packed");
        return true;
    }
    // Dense integer storage: a panel of rows at a time in float64 (the value reader), one ?gemm.
    const uint64_t pr = std::min<uint64_t>(ooc::panel_rows(n * sizeof(double)), n);
    const core::PoolScratch<double> buf(pr * n);
    for (uint64_t i0 = 0; i0 < n; i0 += pr) {
        const uint64_t i1 = std::min(n, i0 + pr);
        read_rows(m, i0, i1, buf.get());
        blas::gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<blas_int>(i1 - i0), static_cast<blas_int>(w),
                   static_cast<blas_int>(n), 1.0, buf.get(), static_cast<blas_int>(n), x, static_cast<blas_int>(w), 0.0,
                   y + i0 * w, static_cast<blas_int>(w));
    }
    debug_trace::set_last("cpu.block.rows");
    return true;
}

}  // namespace pycauset
