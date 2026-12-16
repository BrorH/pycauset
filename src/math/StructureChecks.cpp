// Whether a matrix has a structure (has_structure: symmetric, antisymmetric, Hermitian, by
// NumPy's isclose on each mirrored pair) and what a causal-matrix input holds
// (causal_input_check). Declared in ScalarOps.hpp.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ScalarOpsDetail.hpp"
#include "Values.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

namespace {

// f(type_tag<W>) with W the type a's values are read in: its compute type (half precision in
// single, bools as uint8), every value exact.
template <typename F>
void with_compute_type(const MatrixBase& a, F&& f) {
    const DataType dt = a.get_data_type();
    const DataType w = promotion::compute_dtype_for(dt == DataType::BIT ? DataType::UINT8 : dt, dt, promotion::Compute::Convert);
    visit_dtype(w, [&](auto tag) {
        if constexpr (values::is_compute_v<typename decltype(tag)::type>) f(tag);
        else throw std::logic_error(std::string("no compute type for ") + dtype_name(dt));
    });
}

// Rows [i0, i1) of r's operand (cols wide): rows[i - i0] is row i, in storage where the reader
// has it as it is, else in buf ((i1 - i0) * cols values). A block is read whole where the reader
// reads rows so (bits, closures, transposed and mirrored classes).
template <typename W>
void row_block(const values::Reader<W>& r, uint64_t i0, uint64_t i1, uint64_t cols, W* buf, const W** rows) {
    if (r.reads_rows()) {
        r.rows(i0, i1, buf);
        for (uint64_t i = i0; i < i1; ++i) rows[i - i0] = buf + (i - i0) * cols;
        return;
    }
    for (uint64_t i = i0; i < i1; ++i) rows[i - i0] = r.segment(i, 0, cols, buf + (i - i0) * cols);
}

// NumPy's isclose(x, y, rtol, atol, equal_nan=True): |x - y| <= atol + rtol * |y| for
// finite operands, x == y otherwise (inf matches the same inf), and NaN matches NaN (a complex
// value is NaN when either part is): a nan and its mirror are as symmetric as NumPy's
// array_equal(a, a.T, equal_nan=True) finds them ([[nan, 2], [2, 1]] is symmetric).
template <typename W>
bool numpy_isclose(const W& x, const W& y, double rtol, double atol) {
    using R = rules::Rules<W>;
    if (R::isnan(x) && R::isnan(y)) return true;
    if (!R::isfinite(x) || !R::isfinite(y)) return x == y;
    return std::abs(x - y) <= atol + rtol * std::abs(y);
}

// Whether x = a(i, j) and its mirror y = a(j, i) agree with structure s (diag: i == j).
// Integers and bools exactly, in the dtype's wrapping arithmetic (NumPy's -A of int8 -128 is
// -128; packing such a matrix as antisymmetric then raises OverflowError, pack_as); floats and
// complex values by NumPy's isclose in double precision.
template <typename W>
PYCAUSET_SCALAR_INLINE bool mirrors(Structure s, const W& x, const W& y, bool diag, double rtol, double atol) {
    using R = rules::Rules<W>;
    if constexpr (R::is_int) {
        if (s == Structure::ANTISYMMETRIC) return R::add(x, y) == W(0) && (!diag || x == W(0));
        return x == y;
    } else {
        using D = typename R::Wide;
        const D u = R::widen(x), v = R::widen(y);
        if (s == Structure::SYMMETRIC) return numpy_isclose(u, v, rtol, atol);
        if (s == Structure::ANTISYMMETRIC) return numpy_isclose(u, D(-v), rtol, atol) && (!diag || numpy_isclose(u, D(0), rtol, atol));
        return numpy_isclose(u, rules::Rules<D>::conj(v), rtol, atol);
    }
}

// Whether an antisymmetric matrix of a signed integer dtype W (one this file made: its stored
// rows are W) stores W's most negative value, which has no negative (-(-128) is not an int8): the
// class cannot hold it. Its strict upper rows read from storage, in parallel.
template <typename W>
bool stores_lowest(const MatrixBase& m) {
    if constexpr (rules::Rules<W>::kind != rules::Kind::Signed) {
        return false;
    } else {
        const uint64_t n = m.rows();
        const values::Reader<W> r(m);
        std::atomic<bool> found{false};
        ParallelBlocks(n, n / 2 + 1, [&](size_t i0, size_t i1) {
            const core::PoolScratch<W> buf(n);
            unsigned hit = 0;  // no early exit: the loop vectorises
            for (uint64_t i = i0; i < i1 && i + 1 < n; ++i) {
                const W* row = r.segment(i, i + 1, n, buf.get());
                for (uint64_t k = 0; k < n - i - 1; ++k) hit |= static_cast<unsigned>(row[k] == std::numeric_limits<W>::min());
            }
            if (hit) found.store(true, std::memory_order_relaxed);
        });
        return found.load();
    }
}

// Whether a (n x n) has structure s, read as W (has_structure).
template <typename W>
bool mirrored(const MatrixBase& a, Structure s, double rtol, double atol) {
    const uint64_t n = a.rows();
    const values::Reader<W> r(a);
    std::atomic<bool> ok{true};
    constexpr uint64_t kTile = 64;
    if (r.segments_cheap()) {
        // Segments from storage (dense values, every segment in storage: no whole-row reads):
        // 64 x 64 tiles of the upper triangle, each against its mirror tile, rows of tiles in
        // parallel (each element read once; the rows of A and of A.T read as int64 took 28 ms
        // for int8 at n = 3000).
        const W* flat = r.contiguous();  // (the storage as it is: no segment to find)
        ParallelFor(0, (n + kTile - 1) / kTile, [&](size_t b) {
            const uint64_t i0 = b * kTile, i1 = std::min(n, i0 + kTile);
            const core::PoolScratch<W> bx(kTile), by(kTile * kTile);
            for (uint64_t j0 = i0; j0 < n && ok.load(std::memory_order_relaxed); j0 += kTile) {
                const uint64_t j1 = std::min(n, j0 + kTile);
                // The mirror tile, (j, i) at y[(j - j0) * ys + i - i0]: the storage, or its rows
                // gathered into one buffer.
                const W* y = flat ? flat + j0 * n + i0 : by.get();
                const uint64_t ys = flat ? n : kTile;
                for (uint64_t j = j0; j < j1 && !flat; ++j) {
                    W* dst = by.get() + (j - j0) * kTile;
                    const W* p = r.segment(j, i0, i1, dst);
                    if (p != dst) std::copy(p, p + (i1 - i0), dst);
                }
                bool good = true;
                for (uint64_t i = i0; i < i1; ++i) {
                    const W* x = flat ? flat + i * n + j0 : r.segment(i, j0, j1, bx.get());
                    for (uint64_t j = std::max(j0, i); j < j1; ++j) good &= mirrors(s, x[j - j0], y[(j - j0) * ys + i - i0], i == j, rtol, atol);
                }
                if (!good) ok.store(false, std::memory_order_relaxed);
            }
        });
        return ok.load();
    }
    // Otherwise blocks of whole rows of a and of its transpose side by side. (The class's own
    // transpose, O(1) for every class: the symmetric family and C +- C.T hold theirs as a factor
    // and a conjugation, and their readers do not read the transposed flag that
    // transposed_clone() toggles.)
    const auto t = a.transpose();
    const values::Reader<W> rt(*t);
    ParallelFor(0, (n + kTile - 1) / kTile, [&](size_t b) {
        const uint64_t i0 = b * kTile, i1 = std::min(n, i0 + kTile);
        if (!ok.load(std::memory_order_relaxed)) return;
        const core::PoolScratch<W> bx((i1 - i0) * n), by((i1 - i0) * n);
        const W *x[kTile], *y[kTile];
        row_block(r, i0, i1, n, bx.get(), x);
        row_block(rt, i0, i1, n, by.get(), y);  // y[i - i0][j] = a(j, i)
        bool good = true;
        for (uint64_t i = i0; i < i1; ++i)
            for (uint64_t j = 0; j < n; ++j) good &= mirrors(s, x[i - i0][j], y[i - i0][j], i == j, rtol, atol);
        if (!good) ok.store(false, std::memory_order_relaxed);
    });
    return ok.load();
}

// (nonbinary, lower) of causal_input_check from a's values read as W, a block of rows at a time.
template <typename W>
std::pair<bool, bool> causal_values(const MatrixBase& a) {
    const uint64_t rows = a.rows(), cols = a.cols();
    const values::Reader<W> r(a);
    std::atomic<bool> nonbinary{false}, lower{false};
    constexpr uint64_t kBlock = 16;
    ParallelFor(0, (rows + kBlock - 1) / kBlock, [&](size_t blk) {
        const uint64_t i0 = blk * kBlock, i1 = std::min(rows, i0 + kBlock);
        const core::PoolScratch<W> buf((i1 - i0) * cols);
        const W* v[kBlock];
        row_block(r, i0, i1, cols, buf.get(), v);
        unsigned nb = 0, lo = 0;  // (no early exit: the loops vectorise)
        for (uint64_t i = i0; i < i1; ++i) {
            const W* x = v[i - i0];
            for (uint64_t j = 0, k = std::min(i + 1, cols); j < k; ++j) lo |= static_cast<unsigned>(x[j] != W(0));
            for (uint64_t j = 0; j < cols; ++j) nb |= static_cast<unsigned>(x[j] != W(0)) & static_cast<unsigned>(x[j] != W(1));
        }
        if (nb) nonbinary.store(true, std::memory_order_relaxed);
        if (lo) lower.store(true, std::memory_order_relaxed);
    });
    return {nonbinary.load(), lower.load()};
}

}  // namespace

bool detail::antisymmetric_stores_lowest(const MatrixBase& m) {
    bool r = false;
    if (m.get_structure() == Structure::ANTISYMMETRIC && is_signed_int_dtype(m.get_data_type()))
        with_compute_type(m, [&](auto tag) { r = stores_lowest<typename decltype(tag)::type>(m); });
    return r;
}

bool has_structure(const MatrixBase& a, Structure s, double rtol, double atol) {
    if (s != Structure::SYMMETRIC && s != Structure::ANTISYMMETRIC && s != Structure::HERMITIAN)
        throw std::invalid_argument("has_structure: symmetric, antisymmetric or hermitian");
    const DataType dt = a.get_data_type();
    if (s == Structure::ANTISYMMETRIC && (dt == DataType::BIT || is_unsigned_int_dtype(dt)))
        throw std::invalid_argument(std::string("antisymmetric matrices need a signed dtype (got ") + dtype_name(dt) + ")");
    detail::require_square(s, a.rows(), a.cols());
    debug_trace::set_last("has_structure");
    bool r = false;
    with_compute_type(a, [&](auto tag) { r = mirrored<typename decltype(tag)::type>(a, s, rtol, atol); });
    return r;
}

std::pair<bool, bool> causal_input_check(const MatrixBase& a) {
    const uint64_t rows = a.rows(), cols = a.cols();
    debug_trace::set_last("causal_input_check");
    if (rows == 0 || cols == 0) return {false, false};
    std::atomic<bool> lower{false};
    // Bits whose clear and set bits read 0 and 1 (the usual input, a NumPy bool array, and a
    // causal matrix): only "lower" can hold. Dense bits: read from the words of columns 0 .. i of
    // each row (through int64 rows: 40 ms at n = 4000). A triangle has nothing below its diagonal
    // by construction, so only a stored diagonal can be "lower" (n reads; element by element a
    // large causal set was far too slow, and its constructor checks the matrix).
    if (const auto b = values::Reader<std::complex<double>>(a).bit_storage(); b.words && b.v0 == 0.0 && b.v1 == 1.0) {
        if (b.triangle) {
            bool diag = false;
            for (uint64_t i = 0; i < std::min(rows, cols) && b.has_diagonal && !diag; ++i) diag = a.get_element_as_double(i, i) != 0.0;
            return {false, diag};
        }
        ParallelFor(0, rows, [&](size_t i) {
            if (lower.load(std::memory_order_relaxed)) return;
            const uint64_t last = std::min<uint64_t>(i, cols - 1);  // columns 0 .. last
            const uint64_t* r = b.words + i * b.stride;
            uint64_t any = 0;
            for (uint64_t q = 0; q < last / 64; ++q) any |= r[q];
            const uint64_t rem = last % 64;
            any |= r[last / 64] & (rem == 63 ? ~uint64_t{0} : (uint64_t{2} << rem) - 1);
            if (any) lower.store(true, std::memory_order_relaxed);
        });
        return {false, lower.load()};
    }
    // Otherwise the values, in their compute type.
    std::pair<bool, bool> r;
    with_compute_type(a, [&](auto tag) { r = causal_values<typename decltype(tag)::type>(a); });
    return r;
}

}  // namespace pycauset
