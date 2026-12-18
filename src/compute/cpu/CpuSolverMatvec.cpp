// CPU kernels: matrix-vector products (dense_gemv, matrix_vector_multiply) and the bit, closure,
// diagonal and blocked-row kernels. The packed kernel is in CpuMatvecPacked.cpp, the
// half-precision one in CpuMatvecHalf.cpp (units of their own to keep each one's compile
// memory down).
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/RelationMatrix.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "CpuKernelsCommon.hpp"

namespace pycauset {
using namespace cpu_detail;

namespace {
// From this many columns a lazy closure's block product (closure_block_multiply) takes the
// eigensolver's blocks (matrix_block_width).
constexpr uint64_t kRowPassCols = 32768;

// Kernel contract: a bit matrix (DenseMatrix<bool> / TriangularMatrix<bool>, either
// orientation, not a window, view scalar 1), a real vector, and a DenseVector<R> result with R
// int8..int64, uint8..uint32, float32 or float64. Every output is the exact sum of the selected
// values, rounded once to R (order::product); an integer sum that does not fit R raises.
template <typename R>
bool bit_matvec(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    auto* out = result.get_data_type() == MatrixTraits<R>::data_type ? &cls::expect<DenseVector<R>>(result) : nullptr;
    if (!out || m.is_subview() || m.get_scalar() != std::complex<double>(1.0, 0.0)) return false;
    const auto b = order::relation_of(m);
    if (!b) return false;
    const bool tr = m.is_transposed();
    const uint64_t nx = tr ? b->rows() : b->cols(), ny = tr ? b->cols() : b->rows();
    R* y = out->data();
    if constexpr (!rules::Rules<R>::is_float) {
        const uint64_t* xb = cls::data<bool>(v);  // the packed words of a bool vector
        if (xb && v.get_scalar() == std::complex<double>(1.0, 0.0) && v.size() == nx) {
            std::vector<int64_t> acc(ny);
            order::count_product(*b, tr, xb, nx, acc.data());  // counts: at most nx, no overflow
            for (uint64_t i = 0; i < ny; ++i) {
                if (acc[i] > static_cast<int64_t>((std::numeric_limits<R>::max)()))
                    throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                y[i] = static_cast<R>(acc[i]);
            }
        } else {
            std::vector<int64_t> x(nx);
            read_rows(*as_row_matrix(v), 0, 1, x.data());
            order::product_int<R>(*b, tr, x.data(), y);
        }
    } else {
        std::vector<double> x(nx);
        read_rows(*as_row_matrix(v), 0, 1, x.data());
        order::product<R>(*b, tr, x.data(), 1, y);
    }
    out->set_scalar(1.0);
    debug_trace::set_last("cpu.matvec.bit");
    return true;
}
}  // namespace

// Kernel contracts: (1) a lazy closure C +- C^T over causal bits, a real factor
// below 2^30, a real vector, a DenseVector<double> result: a gather and a scatter over the
// bits, nothing materialized. (2) A bit matrix with a real vector (bit_matvec). (3) A
// structured float64 / complex128 product (below). Every other matrix-vector product is matmul
// (the matvec entry, math/MatVec.cpp).
namespace {
// One ?gemv for a dense float / complex matrix view (cpu::dense_gemv). The storage S is
// row-major base_rows x base_cols; the logical matrix is factor * op(S) with op one of S, S^T,
// conj(S) (the column-major reading of S is S^T, whose conjugate transpose is conj(S)), S^H.
template <typename T>
bool gemv_t(const MatrixBase& m, const VectorBase& v, VectorBase& out) {
    auto* M = &cls::expect<DenseMatrix<T>>(m);  // (dense_gemv checked the classes and dtypes)
    auto* X = &cls::expect<DenseVector<T>>(v);
    auto* Y = &cls::expect<DenseVector<T>>(out);
    constexpr bool kComplex = rules::Rules<T>::is_complex;
    const bool conj = kComplex && m.is_conjugated();
    if (m.is_subview() || (kComplex && v.is_conjugated()) || Y->size() != m.rows() || X->size() != m.cols())
        throw std::logic_error("dense_gemv: contract violated (window, conjugated vector or sizes)");
    // The one view rule (ViewValue.hpp): value = conj?(raw * s), so conj(raw) * conj(s).
    std::complex<double> alpha = m.get_scalar();
    if (conj) alpha = std::conj(alpha);
    alpha *= v.get_scalar();
    if (!kComplex && alpha.imag() != 0.0) throw std::logic_error("dense_gemv: complex factor on real storage");
    const blas_int r = static_cast<blas_int>(m.base_rows()), c = static_cast<blas_int>(m.base_cols());
    const T* a = M->data();
    const T* x = X->data();
    T* y = Y->data();
    const bool tr = m.is_transposed();
    const CBLAS_ORDER order = (conj && !tr) ? CblasColMajor : CblasRowMajor;
    const CBLAS_TRANSPOSE op = conj ? CblasConjTrans : (tr ? CblasTrans : CblasNoTrans);
    const blas_int rows = (conj && !tr) ? c : r, cols = (conj && !tr) ? r : c;  // of the stored matrix in `order`
    // The leading dimension is at least 1: a matrix of no columns (lda 0) makes OpenBLAS print
    // "On entry to DGEMV parameter number 6 had an illegal value"; y is then 0.
    const blas_int ld = std::max<blas_int>(c, 1);
    const T f = rules::Rules<T>::from_complex(alpha);
    // A mapped file: panels of about 64 MB of stored rows, each read once in order. One ?gemv
    // over the whole file walks it in strips (OpenBLAS ?gemv_t blocks the dot products' length,
    // ?gemv_n splits the outputs among the threads): past the memory every product read the
    // file 7-8 times. Untransposed, a panel is a range of outputs and each output's dot product
    // is the one ?gemv computes, bit for bit; transposed, the panels' sums add into y.
    const uint64_t row_bytes = static_cast<uint64_t>(ld) * sizeof(T);
    const uint64_t panel = std::max<uint64_t>(1, (uint64_t{64} << 20) / row_bytes);
    if (!m.is_file_backed() || static_cast<uint64_t>(r) <= panel) {
        blas::gemv(order, op, rows, cols, f, a, ld, x, 1, T(0), y, 1);
    } else {
        for (uint64_t i0 = 0; i0 < static_cast<uint64_t>(r); i0 += panel) {
            const blas_int k = static_cast<blas_int>(std::min<uint64_t>(panel, r - i0));
            const T* ap = a + i0 * static_cast<uint64_t>(ld);
            core::read_soon(ap, static_cast<uint64_t>(k) * row_bytes);
            if (tr)  // y += S_p^T x_p (S_p^H with conj)
                blas::gemv(order, op, k, cols, f, ap, ld, x + i0, 1, i0 ? T(1) : T(0), y, 1);
            else if (order == CblasRowMajor)  // y_p = S_p x
                blas::gemv(order, op, k, cols, f, ap, ld, x, 1, T(0), y + i0, 1);
            else  // y_p = conj(S_p) x: columns i0.. of the column-major S^T
                blas::gemv(order, op, rows, k, f, ap, ld, x, 1, T(0), y + i0, 1);
        }
    }
    Y->set_scalar(1.0);
    debug_trace::set_last("cpu.matvec.gemv");
    return true;
}
}  // namespace

bool cpu::dense_gemv(const MatrixBase& m, const VectorBase& v, VectorBase& out) {
    require_blas_dims({m.rows(), m.cols()}, "matrix-vector product");
    const DataType d = m.get_data_type();
    if (m.get_structure() != Structure::DENSE || v.get_structure() != Structure::VECTOR || v.get_data_type() != d ||
        out.get_data_type() != d)
        return false;
    bool done = false;
    visit_dtype(d, [&](auto tag) {
        if constexpr (rules::is_blas_v<typename decltype(tag)::type>) done = gemv_t<typename decltype(tag)::type>(m, v, out);
    });
    return done;
}

// Kernel contract (the block product of the iterative eigensolver, matrix_block_multiply): an
// unmaterialized BitClosureMatrix k (C +- C^T) with no window and a real bit_unit k below 2^30
// (closure_product_ok), x n x w row-major float64 with every value finite, 1 <= w and
// w * max_parts <= 64 (the lanes). Writes y (n x w, row-major) = k (C x +- C^T x) from one pass
// over the bits, each value of x lifted onto max_parts digits (order::closure_product): with
// exact::kMaxParts column c of y is the closure's matrix_vector_multiply of x's column c, bit for
// bit (both sum exactly). False outside the contract (the caller multiplies column by column).
bool cpu::closure_product_ok(const MatrixBase& m) {
    const BitClosureMatrix* cl = cls::lazy_closure(m);
    if (!cl || m.is_subview() || m.rows() != m.cols()) return false;
    const std::optional<double> unit = cl->bit_unit();
    if (!unit || !(std::abs(*unit) < 1073741824.0)) return false;
    const auto b = order::relation_of(cl->bits());
    return b && b->rows() == m.rows();
}

bool cpu::closure_block_ok(const MatrixBase& m) {
    if (!closure_product_ok(m)) return false;
    const auto b = order::relation_of(cls::expect<BitClosureMatrix>(m).bits());
    return order::parallel_size(*b) && b->cols() >= kRowPassCols;
}

bool cpu::closure_block_multiply(const MatrixBase& m, const double* x, uint64_t w, double* y, int max_parts) {
    if (w < 1 || max_parts < 1 || max_parts > exact::kMaxParts || w * static_cast<uint64_t>(max_parts) > 64 ||
        !closure_product_ok(m))
        return false;
    const BitClosureMatrix* cl = &cls::expect<BitClosureMatrix>(m);  // (closure_product_ok)
    const std::optional<double> unit = cl->bit_unit();
    const auto b = order::relation_of(cl->bits());
    const uint64_t n = m.rows();
    for (uint64_t i = 0; i < n * w; ++i)
        if (!std::isfinite(x[i])) return false;
    const double k = *unit;
    order::closure_product(*b, cl->sign(), x, w, y, max_parts);
    ParallelForRange(0, n * w, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) y[i] *= k;
    });
    debug_trace::set_last("cpu.matvec.bit_closure_block");
    return true;
}

namespace {
// A diagonal matrix of any dtype and view times x into a float64 / complex128 result: d_i x_i from
// the diagonal's values (read_diagonal applies the view) and x's, O(n). Mixed dtypes (an int64,
// bool or float16 diagonal times a float64 vector, a real one times a complex vector) missed the
// typed diagonal route and read n rows of n elements each (16000: 150-450 ms, NumPy's d * x
// 0.02). A real diagonal scales a complex x's parts, as a structural zero leaves the other rows:
// the complex product added 0 * inf from the diagonal's imaginary zero. False when the reader
// does not read the operand (a window): the caller goes on to the general routes.
template <typename W>
bool diagonal_matvec_wide(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    auto* out = result.get_data_type() == MatrixTraits<W>::data_type ? &cls::expect<DenseVector<W>>(result) : nullptr;
    const uint64_t n = m.rows();
    if (!out || m.get_structure() != Structure::DIAGONAL || n != m.cols() || out->size() != n) return false;
    const core::PoolScratch<W> xs(n);
    read_rows(*as_row_matrix(v), 0, 1, xs.get());
    const W* x = xs.get();
    W* y = out->data();
    const bool real_d = !is_complex_dtype(m.get_data_type()) && m.get_scalar().imag() == 0.0;
    if (real_d || !rules::Rules<W>::is_complex) {
        const core::PoolScratch<double> ds(n);
        read_diagonal(m, ds.get());
        const double* d = ds.get();
        for (uint64_t i = 0; i < n; ++i) y[i] = d[i] * x[i];
    } else {
        const core::PoolScratch<std::complex<double>> ds(n);
        read_diagonal(m, ds.get());
        const std::complex<double>* d = ds.get();
        if constexpr (rules::Rules<W>::is_complex)
            for (uint64_t i = 0; i < n; ++i) y[i] = d[i] * x[i];
    }
    out->set_scalar(1.0);
    debug_trace::set_last(rules::Rules<W>::is_complex ? "cpu.matvec.diagonal_c128" : "cpu.matvec.diagonal_f64");
    return true;
}
}  // namespace

namespace {
// The row blocks of a blocked row-major ?gemv (rows x cols) whose sums are the bits of one ?gemv
// call over the whole matrix, NumPy's M @ x of the same values. OpenBLAS's row-major no-transpose
// gemv (interface/gemv.c, driver/level2/gemv_thread.c) runs single-threaded below
// 115200 x GEMM_MULTITHREAD_THRESHOLD (4) elements, else splits the rows into one range a BLAS
// thread, each ceil(rows left / threads left) (at least 4), and its kernel takes a range's rows
// in groups of 4 from the range's start, the last few singly, each group's sums in another
// order. So blocks start at those ranges and at multiples of 4 rows from a range's start; each
// block (at most 8K elements, or 4 rows: a range is never narrower) runs single-threaded itself,
// and its buffer comes back from the pool. tests/engine/test_products_promotion.py checks the
// bits (a BLAS update that changes these rules fails there).
// threads false: the ranges of a single-threaded call, the same bits whatever the thread count
// (structured classes: their sums never depended on it; a dense one's ?gemv did, as NumPy's).
std::vector<uint64_t> gemv_row_blocks(uint64_t rows, uint64_t cols, bool threads_split) {
    std::vector<uint64_t> ranges{0};
    const uint64_t threads = !threads_split || rows * cols < 115200 * 4
                                 ? 1 : static_cast<uint64_t>(std::max(openblas_get_num_threads(), 1));
    for (uint64_t left = rows, t = 0; left > 0; ++t) {
        const uint64_t w = std::min(left, std::max<uint64_t>(4, (left + (threads - t) - 1) / std::max<uint64_t>(threads - t, 1)));
        ranges.push_back(ranges.back() + w);
        left -= w;
    }
    const uint64_t k = 4 * std::clamp<uint64_t>((uint64_t{1} << 13) / std::max<uint64_t>(cols, 1) / 4, 1, 16);
    std::vector<uint64_t> starts{0};
    for (size_t r = 0; r + 1 < ranges.size(); ++r)
        for (uint64_t i = ranges[r] + k; i < ranges[r + 1] + k; i += k) starts.push_back(std::min(i, ranges[r + 1]));
    return starts;
}
}  // namespace

void cpu::matrix_vector_multiply(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    const uint64_t rows = m.rows();
    require_blas_dims({m.rows(), m.cols()}, "matrix-vector product");
    if (const BitClosureMatrix* cl = cls::lazy_closure(m)) {
        auto* out = result.get_data_type() == MatrixTraits<double>::data_type ? &cls::expect<DenseVector<double>>(result) : nullptr;
        const std::optional<double> unit = cl->bit_unit();
        const double k = unit.value_or(0.0);
        if (out && unit && std::abs(k) < 1073741824.0 &&
            v.get_data_type() != DataType::COMPLEX_FLOAT16 && v.get_data_type() != DataType::COMPLEX_FLOAT32 &&
            v.get_data_type() != DataType::COMPLEX_FLOAT64) {
            debug_trace::set_last("cpu.matvec.bit_closure");
            const auto b = order::relation_of(cl->bits());
            const uint64_t n = rows;
            std::vector<double> x(n);
            read_rows(*as_row_matrix(v), 0, 1, x.data());
            // C x +- C^T x from one pass over the bits (two passes read a file-backed C twice),
            // summed exactly and rounded once; then the factor.
            double* y = out->data();
            order::closure_product(*b, cl->sign(), x.data(), 1, y);
            for (uint64_t i = 0; i < n; ++i) y[i] *= k;
            out->set_scalar(1.0);
            return;
        }
    }
    // A cast view k * C (either orientation): L * (C x) or L * (C^T x) over the bits, L the
    // value of a set bit, when a clear bit reads 0, plus D x for a diagonal shift D (C + I;
    // the structured block reader would unpack every bit, many times slower than the eager
    // packed product).
    if (auto* out = result.get_data_type() == MatrixTraits<double>::data_type ? &cls::expect<DenseVector<double>>(result) : nullptr) {
        struct Unit { double L, D; const TriangularMatrix<bool>* bits; };
        auto unit = [&]() -> std::optional<Unit> {
            auto from = [&](const auto* k) -> std::optional<Unit> {
                if (!k || k->is_materialized() || k->is_subview() || m.get_scalar().imag() != 0.0 || k->zero() != 0) return std::nullopt;
                const double L = view_value(k->one(), m.get_scalar(), false).real();
                const double D = k->diag() ? view_value(*k->diag(), m.get_scalar(), false).real() : 0.0;
                if (!std::isfinite(L) || !std::isfinite(D)) return std::nullopt;
                return Unit{L, D, &k->bits()};
            };
            std::optional<Unit> r;
            cls::with_view<BitScaledMatrix>(m, [&](const auto& k) { r = from(&k); });
            return r;
        };
        const DataType vt = v.get_data_type();
        const bool real_v = vt != DataType::COMPLEX_FLOAT16 && vt != DataType::COMPLEX_FLOAT32 && vt != DataType::COMPLEX_FLOAT64;
        if (const auto u = real_v ? unit() : std::nullopt) {
            const auto b = order::relation_of(*u->bits);
            const bool tr = m.is_transposed();
            const uint64_t nx = tr ? b->rows() : b->cols(), ny = tr ? b->cols() : b->rows();
            std::vector<double> x(nx), acc(ny);
            read_rows(*as_row_matrix(v), 0, 1, x.data());
            debug_trace::set_last("cpu.matvec.bit_scaled");
            order::product<double>(*b, tr, x.data(), 1, acc.data());
            double* y = out->data();
            if (u->D != 0.0) for (uint64_t i = 0; i < ny; ++i) y[i] = u->L * acc[i] + u->D * x[i];
            else for (uint64_t i = 0; i < ny; ++i) y[i] = u->L * acc[i];
            out->set_scalar(1.0);
            return;
        }
    }
    // Bits times a real vector, the result int8..int64, uint8..uint32, float32 or float64.
    bool bits_done = false;
    visit_dtype(result.get_data_type(), [&](auto tag) {
        using R = typename decltype(tag)::type;
        using Rl = rules::Rules<R>;
        if constexpr ((Rl::is_int && (Rl::kind == rules::Kind::Signed || sizeof(R) < 8)) || (Rl::is_real && sizeof(R) >= 4))
            bits_done = bit_matvec<R>(m, v, result);
    });
    if (bits_done) return;
    // A matrix with a float32 / float64 / complex result: a block of rows at a time through the
    // typed row reader in the result's type (every view rule, any storage dtype), each block times
    // x with BLAS ?gemv. The general path wrote the whole n x n matrix out first (2-4 ms at
    // n = 1024; an int8 matrix as float64 on every product of an eigensolver).
    auto blocked = [&](auto zero) -> bool {
        using W = decltype(zero);
        auto* out = result.get_data_type() == MatrixTraits<W>::data_type ? &cls::expect<DenseVector<W>>(result) : nullptr;
        if (!out) return false;
        const uint64_t cols = m.cols();
        std::vector<W> x(cols);
        read_rows(*as_row_matrix(v), 0, 1, x.data());
        W* y = out->data();
        const std::vector<uint64_t> starts = gemv_row_blocks(rows, cols, m.get_structure() == Structure::DENSE);
        ParallelFor(0, starts.size() - 1, [&](size_t blk) {
            const uint64_t i0 = starts[blk], i1 = starts[blk + 1];
            const core::PoolScratch<W> buf((i1 - i0) * cols);
            read_rows(m, i0, i1, buf.get());
            const int r = static_cast<int>(i1 - i0), c = static_cast<int>(cols), ld = std::max(c, 1);  // lda at least 1
            blas::gemv(CblasRowMajor, CblasNoTrans, r, c, W(1), buf.get(), ld, x.data(), 1, W(0), y + i0, 1);
        });
        out->set_scalar(1.0);
        debug_trace::set_last(std::is_same_v<W, double> ? "cpu.matvec.rows_f64"
                              : std::is_same_v<W, float> ? "cpu.matvec.rows_f32"
                              : std::is_same_v<W, std::complex<float>> ? "cpu.matvec.rows_c64" : "cpu.matvec.rows_c128");
        return true;
    };
    if (diagonal_matvec_wide<double>(m, v, result) || diagonal_matvec_wide<std::complex<double>>(m, v, result)) return;
    if (half_matvec(m, v, result)) return;
    // Every matrix the entry sends here but dense storage already of the result's dtype (that is
    // ?gemv on the storage, dense_gemv): structured classes, and dense storage of another dtype
    // (int8 / float16 / float64 / bits with a float32, float64 or complex result), read a block
    // of rows at a time in the result's type, never written out whole.
    if (m.get_structure() != Structure::DENSE || m.get_data_type() != result.get_data_type()) {
        if (packed_matvec(m, v, result)) return;
        if (blocked(0.0) || blocked(std::complex<double>(0.0, 0.0)) || blocked(0.0f) ||
            blocked(std::complex<float>(0.0f, 0.0f)))
            return;
    }
    throw std::invalid_argument("matrix_vector_multiply: kernel contract is a bit closure, a bit matrix, a "
                                "structured matrix or half-precision storage");
}

}  // namespace pycauset
