// CPU kernels: matrix-vector products (dense_gemv, matrix_vector_multiply) and the bit, closure,
// diagonal and blocked-row kernels. The packed kernel is in CpuMatvecPacked.cpp, the
// half-precision one in CpuMatvecHalf.cpp (units of their own to keep each one's compile
// memory down).
#include "pycauset/core/Doors.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/Load.hpp"  // OperandPieces, ResultPieces, BitsInMemory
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
#include "pycauset/math/EntryPlan.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "CpuKernelsCommon.hpp"
#include "../ooc/Panels.hpp"

namespace pycauset {
using namespace cpu_detail;

namespace {
// y = op(B) v, exact.
void int_sums(const order::Relation& b, bool tr, const VectorBase& v, int64_t* y) {
    const uint64_t nx = tr ? b.rows() : b.cols();
    if (BitsInMemory::lie_in(v)) order::count_product(b, tr, BitsInMemory(v).get(), nx, y);  // counts: at most nx, no overflow
    else order::product_int<int64_t>(b, tr, vector_values<int64_t>(v).data(), y);
}

// Kernel contract: a bit matrix (DenseMatrix<bool> / TriangularMatrix<bool>, either
// orientation, not a window, view scalar 1), a real vector, and a DenseVector<R> result with R
// int8..int64, uint8..uint32, float32 or float64. Every output is the exact sum of the selected
// values, rounded once to R (order::product); an integer sum that does not fit R raises.
template <typename R>
bool bit_matvec(const MatrixBase& m, const VectorBase& v, DenseVector<R>& out) {
    if (m.is_subview() || m.get_scalar() != std::complex<double>(1.0, 0.0)) return false;
    const auto b = order::relation_of(m);
    if (!b) return false;
    const bool tr = m.is_transposed();
    const uint64_t ny = tr ? b->cols() : b->rows();
    ResultPieces<R> y(out);
    if constexpr (rules::Rules<R>::is_float) {
        const auto x = vector_values<double>(v);
        order::product<R>(*b, tr, x.data(), 1, y.at(0, ny).get());
        y.done(0, ny);
    } else if (!BitsInMemory::lie_in(v)) {
        order::product_int<R>(*b, tr, vector_values<int64_t>(v).data(), y.at(0, ny).get());
        y.done(0, ny);
    } else {
        const core::Plan held = scratch_plan<int64_t>(ny);
        const core::PoolScratch<int64_t> acc(ny);
        int_sums(*b, tr, v, acc.get());
        y.write(ny, [&](uint64_t i0, uint64_t i1, R* p) {
            for (uint64_t i = i0; i < i1; ++i) {
                if (acc[i] > static_cast<int64_t>((std::numeric_limits<R>::max)()))
                    throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                p[i - i0] = static_cast<R>(acc[i]);
            }
        });
    }
    y.finish();
    out.set_scalar(1.0);
    debug_trace::set_last("cpu.matvec.bit");
    return true;
}
}  // namespace

void cpu::bit_sums(const MatrixBase& m, const VectorBase& v, int64_t* y) {
    const auto b = order::relation_of(m);
    if (!b) throw std::logic_error("bit_sums: not a bit matrix");
    int_sums(*b, m.is_transposed(), v, y);
    debug_trace::set_last("cpu.matvec.bit");
}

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
bool diagonal_matvec_wide(const MatrixBase& m, const VectorBase& v, DenseVector<W>& out) {
    const uint64_t n = m.rows();
    if (m.get_structure() != Structure::DIAGONAL || n != m.cols() || out.size() != n) return false;
    const core::Plan held = scratch_plan<std::complex<double>>(2 * n);  // (x and the diagonal)
    const core::PoolScratch<W> xs(n);
    read_rows(*as_row_matrix(v), 0, 1, xs.get());
    const W* x = xs.get();
    const bool real_d = !is_complex_dtype(m.get_data_type()) && m.get_scalar().imag() == 0.0;
    if (real_d || !rules::Rules<W>::is_complex) {
        const core::PoolScratch<double> ds(n);
        read_diagonal(m, ds.get());
        const double* d = ds.get();
        out.fill([&](uint64_t i) { return d[i] * x[i]; });
    } else {
        const core::PoolScratch<std::complex<double>> ds(n);
        read_diagonal(m, ds.get());
        const std::complex<double>* d = ds.get();
        if constexpr (rules::Rules<W>::is_complex)
            out.fill([&](uint64_t i) { return d[i] * x[i]; });
    }
    out.set_scalar(1.0);
    debug_trace::set_last(rules::Rules<W>::is_complex ? "cpu.matvec.diagonal_c128" : "cpu.matvec.diagonal_f64");
    return true;
}
}  // namespace

namespace {
// y = op(a) x for rows `a` read in T and x, y in W (y + op(a) x when `add`): one ?gemv when T is W.
// A real T with a complex W (real storage times a complex vector): a real ?gemv on each part, the
// parts of x and y two apart in place, so the matrix is read once in its real type (read as
// complex rows it took twice the bytes and the complex kernel's four products a term).
template <typename T, typename W>
void parts_gemv(CBLAS_TRANSPOSE t, int r, int c, core::Ram<const T> a, int ld, core::Ram<const W> x, bool add, core::Ram<W> y) {
    if constexpr (rules::Rules<W>::is_complex == rules::Rules<T>::is_complex) {  // (T is W)
        blas::gemv(CblasRowMajor, t, r, c, W(1), a, ld, x, 1, add ? W(1) : W(0), y, 1);
    } else {
        for (int part = 0; part < 2; ++part)
            blas::gemv(CblasRowMajor, t, r, c, T(1), a, ld, x.template parts<T>() + part, 2, add ? T(1) : T(0),
                       y.template parts<T>() + part, 2);
    }
}

// y = (C +- C^T) x k for a lazy closure (contract (1) above). False: not this case.
bool closure_matvec(const MatrixBase& m, const VectorBase& v, DenseVector<double>& out) {
    const BitClosureMatrix* cl = cls::lazy_closure(m);
    const std::optional<double> unit = cl ? cl->bit_unit() : std::nullopt;
    if (!unit || !(std::abs(*unit) < 1073741824.0) || is_complex_dtype(v.get_data_type())) return false;
    debug_trace::set_last("cpu.matvec.bit_closure");
    const auto b = order::relation_of(cl->bits());
    auto x = vector_values<double>(v);
    // C x +- C^T x from one pass over the bits (two passes read a file-backed C twice),
    // summed exactly and rounded once; then the factor.
    const uint64_t n = m.rows();
    ResultPieces<double> result(out);
    double* const y = result.at(0, n).get();
    order::closure_product(*b, cl->sign(), x.data(), 1, y);
    for (uint64_t i = 0; i < n; ++i) y[i] *= *unit;
    result.done(0, n);
    result.finish();
    out.set_scalar(1.0);
    return true;
}

// A cast view k * C (either orientation): L * (C x) or L * (C^T x) over the bits, L the
// value of a set bit, when a clear bit reads 0, plus D x for a diagonal shift D (C + I;
// the structured block reader would unpack every bit, many times slower than the eager
// packed product). False: not this case.
bool bit_scaled_matvec(const MatrixBase& m, const VectorBase& v, DenseVector<double>& out) {
    if (is_complex_dtype(v.get_data_type())) return false;
    bool done = false;
    cls::with_view<BitScaledMatrix>(m, [&](const auto& k) {
        if (k.is_materialized() || k.is_subview() || m.get_scalar().imag() != 0.0 || k.zero() != 0) return;
        const double L = view_value(k.one(), m.get_scalar(), false).real();
        const double D = k.diag() ? view_value(*k.diag(), m.get_scalar(), false).real() : 0.0;
        if (!std::isfinite(L) || !std::isfinite(D)) return;
        const auto b = order::relation_of(k.bits());
        const bool tr = m.is_transposed();
        const uint64_t ny = tr ? b->cols() : b->rows();
        const auto x = vector_values<double>(v);
        std::vector<double> acc(ny);
        debug_trace::set_last("cpu.matvec.bit_scaled");
        order::product<double>(*b, tr, x.data(), 1, acc.data());
        if (D != 0.0) out.fill([&](uint64_t i) { return L * acc[i] + D * x[i]; });
        else out.fill([&](uint64_t i) { return L * acc[i]; });
        out.set_scalar(1.0);
        done = true;
    });
    return done;
}
}  // namespace

void cpu::matrix_vector_multiply(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    const uint64_t rows = m.rows();
    require_blas_dims({m.rows(), m.cols()}, "matrix-vector product");
    bool bits_done = false;
    visit_dtype_in<double>(result.get_data_type(), [&](auto) {
        auto& out = cls::expect<DenseVector<double>>(result);
        bits_done = closure_matvec(m, v, out) || bit_scaled_matvec(m, v, out);
    });
    if (bits_done) return;
    // Bits times a real vector, the result int8..int64, uint8..uint32, float32 or float64.
    visit_dtype(result.get_data_type(), [&](auto tag) {
        using R = typename decltype(tag)::type;
        using Rl = rules::Rules<R>;
        if constexpr ((Rl::is_int && (Rl::kind == rules::Kind::Signed || sizeof(R) < 8)) || (Rl::is_real && sizeof(R) >= 4))
            bits_done = bit_matvec<R>(m, v, cls::expect<DenseVector<R>>(result));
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
    PYCAUSET_DOOR(check) auto all_finite = [](const auto* z, uint64_t k) {
        return std::all_of(z, z + k, [](const auto& c) { return std::isfinite(c.real()) && std::isfinite(c.imag()); });
    };
    auto blocked = [&](auto zero, auto wzero) -> bool {
        using T = decltype(zero);
        using W = decltype(wzero);
        constexpr bool kParts = rules::Rules<W>::is_complex && !rules::Rules<T>::is_complex;  // (else T is W)
        auto& out = cls::expect<DenseVector<W>>(result);
        if constexpr (kParts)
            if (is_complex_dtype(m.get_data_type()) || m.get_scalar().imag() != 0.0) return false;
        const uint64_t cols = m.cols();
        OperandPieces<W> x(v, OperandPieces<W>::As::Values);
        const core::Ram<const W> x_at = x.at(0, cols);  // (whole: a block of rows needs it all, and holds rows as long)
        if constexpr (kParts)
            if (!all_finite(x_at.get(), cols))
                return false;
        ResultPieces<W> y(out);
        // y's values [i0, i1) are there. Parts: a non-finite sum is the complex read's (its terms, NumPy's nan from
        // inf * 0j), which writes y again.
        bool finite = true;
        auto written = [&](uint64_t i0, uint64_t i1, core::Ram<W> at) {
            if (!cols) std::fill_n(at.get(), i1 - i0, W(0));  // (no columns: an empty sum)
            if constexpr (kParts) finite = finite && all_finite(at.get(), i1 - i0);
            y.done(i0, i1);
        };
        if (m.get_structure() == Structure::DENSE && m.is_transposed() && rows > 0) {
            // m = S^T of dense storage S: S's rows a panel at a time in W, y += panel^T x (one
            // pass over the storage). Row blocks of S^T are a few stored columns each, a walk over
            // every stored row per block: a float64 file of 17 GB times a float32 vector past the
            // memory read the file once per 4 rows (catalog 555: "30 h left").
            const auto st = m.transposed_clone();
            const values::Reader<T> reader(*st);
            const uint64_t pr = std::max<uint64_t>(1, (uint64_t{16} << 20) / (rows * sizeof(T)));
            const core::Plan held = scratch_plan<T>(std::min(pr, cols) * rows);
            const core::PoolScratch<T> buf(std::min(pr, cols) * rows);
            const core::Ram<W> y_at = y.at(0, rows);  // (whole: every panel's stored rows are as long)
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
                core::Ram<const T> panel = buf;
                if (!stored) reader.read(p0, p1, buf.get());
                else if (reader.from_stored(p0, p1, q.data, buf.get()) != buf.get()) panel = q.block<T>();  // (the piece itself)
                parts_gemv<T, W>(CblasTrans, static_cast<int>(p1 - p0), static_cast<int>(rows), panel, static_cast<int>(rows),
                                 x_at + p0, p0 != 0, y_at);
            });
            written(0, rows, y_at);
            y.finish();
            if (!finite) return false;
            out.set_scalar(1.0);
            debug_trace::set_last("cpu.matvec.stored_panels");
            return true;
        }
        // The blocks of NumPy's one ?gemv (ooc::gemv_row_blocks; threads: a dense class's, whose sums
        // depended on the thread count as NumPy's do; a structured class's never did).
        // Blocks of at most 8K elements (or 4 rows): each its own scratch, from the pool.
        const std::vector<uint64_t> starts = ooc::gemv_row_blocks(
            rows, cols, m.get_structure() == Structure::DENSE, 4 * std::clamp<uint64_t>((uint64_t{1} << 13) / std::max<uint64_t>(cols, 1) / 4, 1, 16));
        const values::Reader<T> reader(m);
        const std::optional<access::Layout> file = cols > 0 && reader.reads_stored() ? io::dense_file_rows(m) : std::nullopt;
        const uint64_t row_bytes = file ? file->stride : 0;
        uint64_t most = 0;  // (rows of a block)
        for (size_t b = 0; b + 1 < starts.size(); ++b) most = std::max(most, starts[b + 1] - starts[b]);
        const core::Plan held = reading_plan<T>(m, most, cols);
        // Blocks [b0, b1) of rows; row starts[b0] the first of the walk's `piece`, or none
        // (read through the reader).
        auto blocks = [&](size_t b0, size_t b1, const io::RowPiece* piece) {
            const uint64_t r0 = starts[b0], r1 = starts[b1];
            const core::Ram<W> y_at = y.at(r0, r1);
            ParallelFor(b0, b1, [&](size_t blk) {
                const uint64_t i0 = starts[blk], i1 = starts[blk + 1];
                const core::PoolScratch<T> buf((i1 - i0) * cols);
                core::Ram<const T> rows_at = buf;
                const uint64_t skip = (i0 - starts[b0]) * row_bytes;
                if (!piece) reader.read(i0, i1, buf.get());
                else if (reader.from_stored(i0, i1, piece->data + skip, buf.get()) != buf.get()) rows_at = piece->block<T>() + skip / sizeof(T);
                const int r = static_cast<int>(i1 - i0), c = static_cast<int>(cols), ld = std::max(c, 1);  // lda at least 1
                parts_gemv<T, W>(CblasNoTrans, r, c, rows_at, ld, x_at, false, y_at + (i0 - r0));
            });
            written(r0, r1, y_at);
        };
        // A dense file past the memory (another dtype's: int8, float16, float64 times a float32
        // vector): its stored rows by the stored-rows source, pieces of whole blocks
        // (ooc::gemv_pieces), on the explicit route read into the walk's buffer, else the next one
        // asked for in the mapping. Read through the mapping block by block, its pages came in as
        // each block faulted them (float16 96,000 @ a float64 vector, 18.4 GB: 15.4 s). The
        // blocks, so the sums, are the same.
        const std::optional<io::Walk> walk = file ? io::walk_of(m, *file) : std::nullopt;
        // (In pieces too where y is a file: a piece's values of y, as its rows, are a panel at most.)
        if (walk || y.buffered()) {
            const ooc::GemvPieces g = ooc::gemv_pieces(starts, std::max<uint64_t>(row_bytes, sizeof(W)),
                                                       walk ? ooc::gemv_piece_cap(true, file->bytes) : ooc::kPanelBytes);
            if (walk)
                io::StoredRows(*file, {g.rows}, io::Passes::again, {}, walk->explicit_route())
                    .for_each([&](const io::RowPiece& q) { blocks(g.first[q.index], g.first[q.index + 1], &q); });
            else
                for (size_t p = 0; p + 1 < g.rows.size(); ++p) blocks(g.first[p], g.first[p + 1], nullptr);
        } else {
            blocks(0, starts.size() - 1, nullptr);
        }
        y.finish();
        if (!finite) return false;
        out.set_scalar(1.0);
        debug_trace::set_last(std::is_same_v<W, double> ? "cpu.matvec.rows_f64"
                              : std::is_same_v<W, float> ? "cpu.matvec.rows_f32"
                              : std::is_same_v<W, std::complex<float>> ? "cpu.matvec.rows_c64" : "cpu.matvec.rows_c128");
        return true;
    };
    bool done = false;
    visit_dtype_in<double, std::complex<double>>(result.get_data_type(), [&](auto tag) {
        using W = typename decltype(tag)::type;
        done = diagonal_matvec_wide<W>(m, v, cls::expect<DenseVector<W>>(result));
    });
    if (done) return;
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
        visit_dtype_in<double, std::complex<double>, float, std::complex<float>>(result.get_data_type(), [&](auto tag) {
            using W = typename decltype(tag)::type;
            if constexpr (rules::Rules<W>::is_complex) done = blocked(typename rules::Rules<W>::Real(0), W(0));
            if (!done) done = blocked(W(0), W(0));
        });
        if (done) return;
    }
    throw std::invalid_argument("matrix_vector_multiply: kernel contract is a bit closure, a bit matrix, a "
                                "structured matrix or half-precision storage");
}

}  // namespace pycauset
