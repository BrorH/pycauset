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
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "../../math/Values.hpp"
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
// y = op(a) x for rows `a` read in T and x, y in W (y + op(a) x when `add`): one ?gemv when T is W.
// A real T with a complex W (real storage times a complex vector): a real ?gemv on each part, the
// parts of x and y two apart in place, so the matrix is read once in its real type (read as
// complex rows it took twice the bytes and the complex kernel's four products a term).
template <typename T, typename W>
void parts_gemv(CBLAS_TRANSPOSE t, int r, int c, const T* a, int ld, const W* x, bool add, W* y) {
    if constexpr (rules::Rules<W>::is_complex == rules::Rules<T>::is_complex) {  // (T is W)
        blas::gemv(CblasRowMajor, t, r, c, W(1), a, ld, x, 1, add ? W(1) : W(0), y, 1);
    } else {
        for (int part = 0; part < 2; ++part)
            blas::gemv(CblasRowMajor, t, r, c, T(1), a, ld, reinterpret_cast<const T*>(x) + part, 2, add ? T(1) : T(0),
                       reinterpret_cast<T*>(y) + part, 2);
    }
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
    // The rows are read in T, the result's W or (real storage, a real factor, a finite complex x:
    // parts_gemv) W's real part type. A non-finite x, or a non-finite sum (inf in the rows), is
    // the complex read's: NumPy's complex product has 0 * inf = nan from each real value's
    // imaginary zero.
    auto all_finite = [](const auto* z, uint64_t k) {
        return std::all_of(z, z + k, [](const auto& c) { return std::isfinite(c.real()) && std::isfinite(c.imag()); });
    };
    auto blocked = [&](auto zero, auto wzero) -> bool {
        using T = decltype(zero);
        using W = decltype(wzero);
        constexpr bool kParts = rules::Rules<W>::is_complex && !rules::Rules<T>::is_complex;  // (else T is W)
        auto* out = result.get_data_type() == MatrixTraits<W>::data_type ? &cls::expect<DenseVector<W>>(result) : nullptr;
        if (!out) return false;
        if constexpr (kParts)
            if (is_complex_dtype(m.get_data_type()) || m.get_scalar().imag() != 0.0) return false;
        const uint64_t cols = m.cols();
        std::vector<W> x(cols);
        W* y = out->data();
        if (cols) read_rows(*as_row_matrix(v), 0, 1, x.data());
        else std::fill_n(y, rows, W(0));  // (no columns: an empty sum; and x.data() is null)
        if constexpr (kParts)
            if (!all_finite(x.data(), cols))
                return false;
        if (m.get_structure() == Structure::DENSE && m.is_transposed() && rows > 0) {
            // m = S^T of dense storage S: S's rows a panel at a time in W, y += panel^T x (one
            // pass over the storage). Row blocks of S^T are a few stored columns each, a walk over
            // every stored row per block: a float64 file of 17 GB times a float32 vector past the
            // memory read the file once per 4 rows (catalog 555: "30 h left").
            const auto st = m.transposed_clone();
            const values::Reader<T> reader(*st);
            const uint64_t pr = std::max<uint64_t>(1, (uint64_t{16} << 20) / (rows * sizeof(T)));
            const core::PoolScratch<T> buf(std::min(pr, cols) * rows);
            // The panels by the stored-rows source: a whole file's next panel asked for ahead, a
            // used one let go past what stays resident, or on the explicit route (a file past the
            // memory) read into the walk's buffer and taken from there (a window's panels: read
            // as they come).
            std::vector<uint64_t> starts;
            for (uint64_t p0 = 0; p0 < cols; p0 += pr) starts.push_back(p0);
            starts.push_back(cols);  // (no columns: the one start, no panel)
            const std::optional<access::Layout> file = io::dense_file_rows(*st);
            const bool stored = file && reader.reads_stored();  // (its pieces' bytes: the panel's values)
            const std::optional<core::ReadRoute> route = stored ? io::explicit_route(st.get(), file->base) : std::nullopt;
            io::StoredRows(file ? *file : io::pitched_rows(nullptr, cols, 0, false), {std::move(starts)}, io::Passes::again, {},
                           route ? &*route : nullptr)
                .for_each([&](const io::RowPiece& q) {
                const uint64_t p0 = q.r0, p1 = q.r1;
                const T* panel = buf.get();
                if (stored) panel = reader.from_stored(p0, p1, q.data, buf.get());
                else reader.read(p0, p1, buf.get());
                parts_gemv(CblasTrans, static_cast<int>(p1 - p0), static_cast<int>(rows), panel, static_cast<int>(rows),
                           x.data() + p0, p0 != 0, y);
            });
            if constexpr (kParts)  // (a non-finite sum: the complex read's terms, NumPy's nan from inf * 0j)
                if (!all_finite(y, rows))
                    return false;
            out->set_scalar(1.0);
            debug_trace::set_last("cpu.matvec.stored_panels");
            return true;
        }
        const std::vector<uint64_t> starts = gemv_row_blocks(rows, cols, m.get_structure() == Structure::DENSE);
        const values::Reader<T> reader(m);
        const std::optional<access::Layout> file = cols > 0 && reader.reads_stored() ? io::dense_file_rows(m) : std::nullopt;
        const char* base = file ? file->base : nullptr;
        const uint64_t row_bytes = file ? file->stride : 0;
        // Blocks [b0, b1) of rows; row starts[b0]'s stored bytes at `at` (a walk's piece), or none
        // (read through the reader).
        auto blocks = [&](size_t b0, size_t b1, const char* at) {
            ParallelFor(b0, b1, [&](size_t blk) {
                const uint64_t i0 = starts[blk], i1 = starts[blk + 1];
                const core::PoolScratch<T> buf((i1 - i0) * cols);
                const T* rows_at = buf.get();
                if (at) rows_at = reader.from_stored(i0, i1, at + (i0 - starts[b0]) * row_bytes, buf.get());
                else reader.read(i0, i1, buf.get());
                const int r = static_cast<int>(i1 - i0), c = static_cast<int>(cols), ld = std::max(c, 1);  // lda at least 1
                parts_gemv(CblasNoTrans, r, c, rows_at, ld, x.data(), false, y + i0);
            });
        };
        // A dense file past the memory (another dtype's: int8, float16, float64 times a float32
        // vector): its stored rows by the stored-rows source, pieces of whole blocks of about
        // 16 MB, on the explicit route read into the walk's buffer, else the next one asked for in
        // the mapping. Read through the mapping block by block, its pages came in as each block
        // faulted them (float16 96,000 @ a float64 vector, 18.4 GB: 15.4 s). The blocks, so the
        // sums, are the same.
        const std::optional<core::ReadRoute> route = file ? io::explicit_route(&m, base) : std::nullopt;
        if (route || (file && io::read_by_pieces(true, base, file->bytes))) {
            std::vector<uint64_t> at{0};  // (block indices of the pieces' first rows)
            for (size_t b = 1; b + 1 < starts.size(); ++b)
                if ((starts[b] - starts[at.back()]) * row_bytes + (starts[b + 1] - starts[b]) * row_bytes > (uint64_t{16} << 20))
                    at.push_back(b);
            at.push_back(starts.size() - 1);
            std::vector<uint64_t> piece_rows;
            for (uint64_t b : at) piece_rows.push_back(starts[b]);
            io::StoredRows(*file, {std::move(piece_rows)}, io::Passes::again, {},
                           route ? &*route : nullptr)
                .for_each([&](const io::RowPiece& q) { blocks(at[q.index], at[q.index + 1], q.data); });
        } else {
            blocks(0, starts.size() - 1, nullptr);
        }
        if constexpr (kParts)  // (a non-finite sum: the complex read's terms, NumPy's nan from inf * 0j)
            if (!all_finite(y, rows))
                return false;
        out->set_scalar(1.0);
        debug_trace::set_last(std::is_same_v<W, double> ? "cpu.matvec.rows_f64"
                              : std::is_same_v<W, float> ? "cpu.matvec.rows_f32"
                              : std::is_same_v<W, std::complex<float>> ? "cpu.matvec.rows_c64" : "cpu.matvec.rows_c128");
        return true;
    };
    if (diagonal_matvec_wide<double>(m, v, result) || diagonal_matvec_wide<std::complex<double>>(m, v, result)) return;
    // A packed class (triangular, the symmetric family) in one pass over its stored rows, half
    // precision too: the half rows' reader below took a mirrored class a stored row and its column
    // at a time, a walk over the whole storage per row (catalog 588: a 4.2 GB float16 symmetric
    // file at 1.2x the memory read 298 GB in 300 s).
    const bool structured = m.get_structure() != Structure::DENSE;
    if (structured && packed_matvec(m, v, result)) return;
    if (half_matvec(m, v, result)) return;
    // Every matrix the entry sends here but dense storage already of the result's dtype (that is
    // ?gemv on the storage, dense_gemv): structured classes, and dense storage of another dtype
    // (int8 / float16 / float64 / bits with a float32, float64 or complex result), read a block
    // of rows at a time in the result's type, never written out whole.
    if (structured || m.get_data_type() != result.get_data_type()) {
        const std::complex<double> cd(0.0, 0.0);
        const std::complex<float> cf(0.0f, 0.0f);
        if (blocked(0.0, 0.0) || blocked(0.0, cd) || blocked(cd, cd) || blocked(0.0f, 0.0f) || blocked(0.0f, cf) ||
            blocked(cf, cf))
            return;
    }
    throw std::invalid_argument("matrix_vector_multiply: kernel contract is a bit closure, a bit matrix, a "
                                "structured matrix or half-precision storage");
}

}  // namespace pycauset
