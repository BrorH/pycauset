// Whether a matrix has a structure (has_structure: symmetric, antisymmetric, Hermitian, by
// NumPy's isclose on each mirrored pair) and what a causal-matrix input holds
// (causal_input_check). Declared in ScalarOps.hpp.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "ScalarOpsDetail.hpp"
#include "Values.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/BlockOps.hpp"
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

// How a mirrored pair is compared: NumPy's isclose(x, y, rtol, atol, equal_nan=True) for
// has_structure, or exactly (has_exact_structure: x == y, NaN equal to nothing).
struct Tol {
    double rtol = 0.0, atol = 0.0;
    bool exact = false;
};

// NumPy's isclose(x, y, rtol, atol, equal_nan=True): |x - y| <= atol + rtol * |y| for
// finite operands, x == y otherwise (inf matches the same inf), and NaN matches NaN (a complex
// value is NaN when either part is): a nan and its mirror are as symmetric as NumPy's
// array_equal(a, a.T, equal_nan=True) finds them ([[nan, 2], [2, 1]] is symmetric). Exact: x == y.
template <typename W>
bool numpy_isclose(const W& x, const W& y, const Tol& t) {
    using R = rules::Rules<W>;
    if (t.exact) return x == y;
    if (R::isnan(x) && R::isnan(y)) return true;
    if (!R::isfinite(x) || !R::isfinite(y)) return x == y;
    return std::abs(x - y) <= t.atol + t.rtol * std::abs(y);
}

// Whether x = a(i, j) and its mirror y = a(j, i) agree with structure s (diag: i == j).
// Integers and bools exactly, in the dtype's wrapping arithmetic (NumPy's -A of int8 -128 is
// -128; packing such a matrix as antisymmetric then raises OverflowError, pack_as), but an
// unsigned pair is antisymmetric only as two zeros (the exact question: 1 and 255 are not
// opposite numbers); floats and complex values by numpy_isclose in double precision.
template <typename W>
PYCAUSET_SCALAR_INLINE bool mirrors(Structure s, const W& x, const W& y, bool diag, const Tol& t) {
    using R = rules::Rules<W>;
    if constexpr (R::is_int) {
        if (s == Structure::ANTISYMMETRIC) {
            if constexpr (R::kind != rules::Kind::Signed) return x == W(0) && y == W(0);
            else return R::add(x, y) == W(0) && (!diag || x == W(0));
        }
        return x == y;
    } else {
        using D = typename R::Wide;
        const D u = R::widen(x), v = R::widen(y);
        if (s == Structure::SYMMETRIC) return numpy_isclose(u, v, t);
        if (s == Structure::ANTISYMMETRIC) return numpy_isclose(u, D(-v), t) && (!diag || numpy_isclose(u, D(0), t));
        return numpy_isclose(u, rules::Rules<D>::conj(v), t);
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

// Whether x(i, j) mirrors y(j, i) by structure s for every (i, j), read as W: x is r x c, y is
// c x r. `same`: x is y, a principal block, and only its upper triangle (diagonal included) is
// compared with the lower one.
template <typename W>
bool mirrored_pair(const MatrixBase& x, const MatrixBase& y, Structure s, const Tol& t, bool same) {
    const uint64_t rows = x.rows(), cols = x.cols();
    const values::Reader<W> rx(x);
    const std::optional<values::Reader<W>> ry_own = same ? std::nullopt : std::optional<values::Reader<W>>(std::in_place, y);
    const values::Reader<W>& ry = same ? rx : *ry_own;
    std::atomic<bool> ok{true};
    if (rx.segments_cheap() && ry.segments_cheap()) {
        // Segments from storage (dense values, every segment in storage: no whole-row reads):
        // panels of kPanel rows of x, each against the mirror strip of y (its rows, columns of the
        // panel), the panels in parallel. A strip's rows are kPanel values (4 KB of float64: whole
        // pages), so out of core each page is read once a pass, not once for each of 8 narrower
        // strips; the comparison runs on 64 x 64 tiles of the panel pair (in cache). Each element
        // is read once.
        const W* fx = rx.contiguous();  // (the storage as it is: no segment to find)
        const W* fy = ry.contiguous();
        // A file: its strips are read page by page (no read-around: ReadAroundOff), asked for a
        // strip at a time (read_soon), and each panel of x as one range. In RAM, panels of 64
        // rows (more of them for the threads) and no hints (a system call per strip row).
        auto in_file = [](const MatrixBase& m) {
            const std::string f = m.get_backing_file();
            return !f.empty() && f != ":memory:";
        };
        const bool hints = fy && in_file(y);
        const uint64_t kTile = 64, kPanel = hints ? 512 : kTile;
        std::optional<core::ReadAroundOff> quiet_y;
        if (hints) quiet_y.emplace(fy, rows * cols * sizeof(W));
        ParallelFor(0, (rows + kPanel - 1) / kPanel, [&](size_t b) {
            const uint64_t i0 = b * kPanel, i1 = std::min(rows, i0 + kPanel);
            const core::PoolScratch<W> bx(kTile), by(fy ? 1 : kPanel * kPanel);
            if (fx && in_file(x)) core::read_soon(fx + i0 * cols, (i1 - i0) * cols * sizeof(W));
            for (uint64_t j0 = same ? i0 : 0; j0 < cols && ok.load(std::memory_order_relaxed); j0 += kPanel) {
                const uint64_t j1 = std::min(cols, j0 + kPanel);
                // The mirror strip, y(j, i) at ys0[(j - j0) * ys + i - i0]: the storage, or its rows
                // gathered into one buffer.
                const W* ys0 = fy ? fy + j0 * rows + i0 : by.get();
                const uint64_t ys = fy ? rows : kPanel;
                for (uint64_t j = j0; j < j1 && hints; ++j) core::read_soon(ys0 + (j - j0) * ys, (i1 - i0) * sizeof(W));
                for (uint64_t j = j0; j < j1 && !fy; ++j) {
                    W* dst = by.get() + (j - j0) * kPanel;
                    const W* p = ry.segment(j, i0, i1, dst);
                    if (p != dst) std::copy(p, p + (i1 - i0), dst);
                }
                bool good = true;
                for (uint64_t ii = i0; ii < i1; ii += kTile)
                    for (uint64_t jj = j0; jj < j1; jj += kTile) {
                        const uint64_t ie = std::min(i1, ii + kTile), je = std::min(j1, jj + kTile);
                        if (same && je <= ii) continue;  // (wholly below the diagonal)
                        for (uint64_t i = ii; i < ie; ++i) {
                            const uint64_t from = same ? std::max(jj, i) : jj;
                            if (from >= je) continue;
                            const W* xr = fx ? fx + i * cols + jj : rx.segment(i, jj, je, bx.get());
                            for (uint64_t j = from; j < je; ++j)
                                good &= mirrors(s, xr[j - jj], ys0[(j - j0) * ys + i - i0], same && i == j, t);
                        }
                    }
                if (!good) ok.store(false, std::memory_order_relaxed);
            }
        });
        return ok.load();
    }
    // Otherwise blocks of whole rows of x and of y's transpose side by side. (The class's own
    // transpose, O(1) for every class: the symmetric family and C +- C.T hold theirs as a factor
    // and a conjugation, and their readers do not read the transposed flag that
    // transposed_clone() toggles.)
    constexpr uint64_t kRows = 64;
    const auto yt = y.transpose();
    const values::Reader<W> rt(*yt);
    ParallelFor(0, (rows + kRows - 1) / kRows, [&](size_t b) {
        const uint64_t i0 = b * kRows, i1 = std::min(rows, i0 + kRows);
        if (!ok.load(std::memory_order_relaxed)) return;
        const core::PoolScratch<W> bx((i1 - i0) * cols), by((i1 - i0) * cols);
        const W *xr[kRows], *yr[kRows];
        row_block(rx, i0, i1, cols, bx.get(), xr);
        row_block(rt, i0, i1, cols, by.get(), yr);  // yr[i - i0][j] = y(j, i)
        bool good = true;
        for (uint64_t i = i0; i < i1; ++i)
            for (uint64_t j = 0; j < cols; ++j) good &= mirrors(s, xr[i - i0][j], yr[i - i0][j], same && i == j, t);
        if (!good) ok.store(false, std::memory_order_relaxed);
    });
    return ok.load();
}

// Whether a (square) has structure s, read as W: a grid tile pair by tile pair (a diagonal tile
// as a matrix of its own, an off-diagonal pair against each other: BlockOps' mirrored_tiles), any
// other matrix by mirrored_pair.
template <typename W>
bool mirrored(const MatrixBase& a, Structure s, const Tol& t) {
    bool all = true;
    if (block::mirrored_tiles(a, [&](const MatrixBase& x, const MatrixBase& y, bool diagonal) {
            all = diagonal ? mirrored<W>(x, s, t) : mirrored_pair<W>(x, y, s, t, false);
            return all;
        }))
        return all;
    return mirrored_pair<W>(a, a, s, t, true);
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
    with_compute_type(a, [&](auto tag) { r = mirrored<typename decltype(tag)::type>(a, s, Tol{rtol, atol, false}); });
    return r;
}

bool has_exact_structure(const MatrixBase& a, Structure s) {
    if (s != Structure::SYMMETRIC && s != Structure::ANTISYMMETRIC && s != Structure::HERMITIAN)
        throw std::invalid_argument("has_exact_structure: symmetric, antisymmetric or hermitian");
    if (a.rows() != a.cols()) return false;
    // A few pairs first (the first row against the first column, the first superdiagonal): most
    // matrices that are not s show it there, and a pair that differs as doubles differs exactly,
    // so this only ever answers "no", without reading the matrix (an antisymmetric C - C^T asked
    // whether it is symmetric, every top-k call: the bits of a causal set of points were built
    // for it).
    if (!is_complex_dtype(a.get_data_type()) && s != Structure::HERMITIAN) {
        const uint64_t n = a.rows(), probe = std::min<uint64_t>(n, 64);
        const double sign = s == Structure::ANTISYMMETRIC ? -1.0 : 1.0;
        auto differs = [&](uint64_t i, uint64_t j) {
            const double x = a.get_element_as_double(i, j), y = a.get_element_as_double(j, i);
            return !std::isnan(x) && !std::isnan(y) && x != sign * y;
        };
        for (uint64_t k = 0; k < probe; ++k)
            if (differs(0, k) || (k + 1 < n && differs(k, k + 1))) return false;
    }
    debug_trace::set_last("has_exact_structure");
    bool r = false;
    with_compute_type(a, [&](auto tag) { r = mirrored<typename decltype(tag)::type>(a, s, Tol{0.0, 0.0, true}); });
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
