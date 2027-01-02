// Whether a matrix has a structure (has_structure: symmetric, antisymmetric, Hermitian, by
// NumPy's isclose on each mirrored pair) and what a causal-matrix input holds
// (causal_input_check). Declared in ScalarOps.hpp.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "ScalarOpsDetail.hpp"
#include "Values.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/LinearAlgebra.hpp"  // (elementwise_rows)
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/ValueBounds.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

namespace {

// f(type_tag<W>) with W the type a's values are read in: its compute type (half precision in
// single, bools as uint8), every value exact.
template <typename F>
void with_compute_type(const MatrixBase& a, F&& f) {
    const DataType dt = a.get_data_type();
    const DataType w = promotion::compute_dtype_for(dt == DataType::BIT ? promotion::kBoolByte : dt, dt, promotion::Compute::Convert);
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
    bool by_class = false;  // (has_exact_structure's by_class)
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

// Rows [i0, i1) x columns [j0, j1) of r's operand: rows[i - i0][j - j0] is (i, j), read by mirror
// tiles (a transposed dense operand) or as segments (in storage where they lie there), in buf
// ((i1 - i0) x (j1 - j0)) otherwise.
template <typename W>
void tile_of(const values::Reader<W>& r, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, W* buf, const W** rows) {
    const uint64_t w = j1 - j0;
    if (r.tiles()) r.block(i0, i1, j0, j1, buf);
    for (uint64_t i = i0; i < i1; ++i) rows[i - i0] = r.tiles() ? buf + (i - i0) * w : r.segment(i, j0, j1, buf + (i - i0) * w);
}

// Whether x(i, j) mirrors y(j, i) by structure s for every (i, j), read as W: x is r x c, y is
// c x r. `same`: x is y, a principal block, and only its upper triangle (diagonal included) is
// compared with the lower one. x is read beside y's transpose (O(1) for every class: the
// symmetric family and C +- C.T hold theirs as a factor and a conjugation, and their readers do
// not read the transposed flag that transposed_clone() toggles).
template <typename W>
bool mirrored_pair(const MatrixBase& x, const MatrixBase& y, Structure s, const Tol& t, bool same) {
    const uint64_t rows = x.rows(), cols = x.cols();
    const values::Reader<W> rx(x);
    const auto yt = y.transpose();
    const values::Reader<W> rt(*yt);  // rt's (i, j) is y(j, i)
    std::atomic<bool> ok{true};
    const auto tiled = [](const values::Reader<W>& r) { return r.tiles() || r.segments_cheap(); };
    const auto scratch = [](const values::Reader<W>& r, uint64_t count) { return r.tiles() || !r.contiguous() ? count : 0; };
    const bool by_tiles = tiled(rx) && tiled(rt);
    // The blocks every worker holds, claimed for the step (core::Plan::step): two tiles, or two blocks
    // of whole rows, with fewer rows a block where 64 are not there. (64 rows on every worker with
    // no claim: 40 GB at n = 10^6 on 20 threads, past the machine.)
    constexpr uint64_t b = access::kTile, bw = 256, kRows = 64, kSmall = uint64_t{1} << 20;
    const uint64_t spans = (cols + bw - 1) / bw, tiles = (rows + b - 1) / b * spans;
    const uint64_t threads = std::max<size_t>(1, ThreadPool::get_num_threads()), per_row = 2 * cols * sizeof(W) * threads;
    const uint64_t a_tile = std::min(rows, b) * std::min(cols, bw);
    const uint64_t in_tiles = (scratch(rx, a_tile) + scratch(rt, a_tile)) * sizeof(W) * std::min(tiles, threads);
    const core::Plan held = core::Plan::step("structure check: blocks", by_tiles ? in_tiles : per_row, kSmall,
                                             by_tiles ? in_tiles : kRows * per_row);
    const uint64_t br = kRows * per_row <= kSmall ? kRows : std::clamp<uint64_t>(held.claimed() / per_row, 1, kRows);
    // (What reading two of them takes, on every worker, and of the blocks what that claim does not hold: the least are
    // held whatever the room.)
    const uint64_t h = std::min(rows, by_tiles ? b : br), w = by_tiles ? std::min(cols, bw) : cols;
    const core::Plan reading = past_work((by_tiles ? in_tiles : br * per_row) + threads * (rx.scratch_bytes(h, w) + rt.scratch_bytes(h, w)),
                                         held.claimed());
    if (by_tiles) {
        // Dense values: tiles of x and y^T side by side (access::kTile rows, 256 columns: a mirror
        // tile's runs are its rows, so a narrower one reads the same pages and holds 1 MB), the
        // tiles in parallel. One of them is a transposed dense operand, read by mirror tiles
        // (math/Access.hpp: each stored page about once, out of core too), the other as
        // segments of its stored rows (in place where it is stored as W). Each element is read once.
        ParallelFor(0, tiles, [&](size_t k) {
            const uint64_t i0 = k / spans * b, i1 = std::min(rows, i0 + b), j0 = k % spans * bw, j1 = std::min(cols, j0 + bw);
            if ((same && j1 <= i0) || !ok.load(std::memory_order_relaxed)) return;  // (wholly below the diagonal)
            const core::PoolScratch<W> bx(scratch(rx, (i1 - i0) * (j1 - j0))), by(scratch(rt, (i1 - i0) * (j1 - j0)));
            const W *xr[b], *yr[b];
            tile_of(rx, i0, i1, j0, j1, bx.get(), xr);
            tile_of(rt, i0, i1, j0, j1, by.get(), yr);
            bool good = true;
            for (uint64_t i = i0; i < i1; ++i)
                for (uint64_t j = same ? std::max(j0, i) : j0; j < j1; ++j)
                    good &= mirrors(s, xr[i - i0][j - j0], yr[i - i0][j - j0], same && i == j, t);
            if (!good) ok.store(false, std::memory_order_relaxed);
        });
        return ok.load();
    }
    // Otherwise blocks of whole rows of x and of y's transpose side by side.
    ParallelFor(0, (rows + br - 1) / br, [&](size_t b) {
        const uint64_t i0 = b * br, i1 = std::min(rows, i0 + br);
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
// Exactly (t.exact), a diagonal tile is asked as a matrix (has_exact_structure: its class first, so
// a joined set's antisymmetric blocks are not read), and an off-diagonal pair of identity tiles
// (scaled identities: zero blocks, held so by the top-k solvers) is mirrored when their one value is.
template <typename W>
bool mirrored(const MatrixBase& a, Structure s, const Tol& t) {
    bool all = true;
    auto identity_pair = [&](const MatrixBase& x, const MatrixBase& y) {
        const auto value = [](const MatrixBase& t) { return cls::identity_value(t); };  // (one question, both tiles)
        const auto vx = value(x), vy = value(y);
        if (!vx || !vy || vx->imag() != 0.0 || vy->imag() != 0.0) return false;
        const double sign = s == Structure::ANTISYMMETRIC ? -1.0 : 1.0;
        all = std::min(x.rows(), x.cols()) == 0 || vx->real() == sign * vy->real();
        return true;
    };
    if (block::mirrored_tiles(a, [&](const MatrixBase& x, const MatrixBase& y, bool diagonal) {
            if (t.exact && diagonal) return all = has_exact_structure(x, s, t.by_class);
            if (t.exact && !diagonal && s != Structure::HERMITIAN && identity_pair(x, y)) return all;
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
    const core::Plan held = scratch_plan<char>(kBlock * cols * sizeof(W) + r.scratch_bytes(kBlock, cols), core::Per::Thread);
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
    if (m.get_structure() != Structure::ANTISYMMETRIC || !is_signed_int_dtype(m.get_data_type())) return false;
    const auto r = int_range(m);
    return r && r->lo <= dtype_range(m.get_data_type()).lo;
}

// The class holds s by construction, with no read: for every class when asked so (by_class),
// else where its values are known finite too (a nan would fail the value test; ClassQuestions).
static bool held_by_class(const MatrixBase& a, Structure s, bool by_class) {
    return cls::holds_structure(a, s, /*finite=*/!by_class);
}

// The plan of a check's reads of a; none in a preview, which takes the check to pass. `mirror`: a's transpose is read
// too, which computes a lazy a first.
static std::optional<core::Plan> check_plan(const MatrixBase& a, bool mirror) {
    const MatrixBase* in[] = {&a};
    return core::Plan::answer([&] { return std::optional(entry_plan(EntryCost(in))); }, [&] {
        if (const auto storage = mirror ? a.shared_mapper() : nullptr) storage->ensure();
        return std::optional<core::Plan>();
    });
}

bool has_structure(const MatrixBase& a, Structure s, double rtol, double atol) {
    if (s != Structure::SYMMETRIC && s != Structure::ANTISYMMETRIC && s != Structure::HERMITIAN)
        throw std::invalid_argument("has_structure: symmetric, antisymmetric or hermitian");
    const DataType dt = a.get_data_type();
    if (s == Structure::ANTISYMMETRIC && (dt == DataType::BIT || is_unsigned_int_dtype(dt)))
        throw std::invalid_argument(std::string("antisymmetric matrices need a signed dtype (got ") + dtype_name(dt) + ")");
    detail::require_square(s, a.rows(), a.cols());
    if (held_by_class(a, s, false)) return true;  // exactly, so within any tolerance
    debug_trace::set_last("has_structure");
    // One plan over the call's reads of a and a^T (residency and read route decided once).
    const auto plan = check_plan(a, true);
    if (!plan) return true;
    bool r = false;
    with_compute_type(a, [&](auto tag) { r = mirrored<typename decltype(tag)::type>(a, s, Tol{rtol, atol, false}); });
    return r;
}

bool has_exact_structure(const MatrixBase& a, Structure s, bool by_class) {
    if (s != Structure::SYMMETRIC && s != Structure::ANTISYMMETRIC && s != Structure::HERMITIAN)
        throw std::invalid_argument("has_exact_structure: symmetric, antisymmetric or hermitian");
    if (a.rows() != a.cols()) return false;
    if (held_by_class(a, s, by_class)) return true;
    // A pending cast (astype, a solver's dtype=: elementwise_rows) has its operand's structure
    // exactly (each value rounded alone, the same for x and -x): asked of the operand, so the
    // check does not write the cast out (n = 6,000: 289 MB for one probe of a float64 cast).
    if (const auto rows = elementwise_rows(a);
        rows && rows->op == ElementwiseRecipe::Op::Cast && a.get_scalar().imag() == 0.0 && !a.is_conjugated())
        return has_exact_structure(*rows->a, s, by_class);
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
    // One plan over the call's reads of a and a^T (residency and read route decided once).
    const auto plan = check_plan(a, true);
    if (!plan) return true;
    bool r = false;
    with_compute_type(a, [&](auto tag) { r = mirrored<typename decltype(tag)::type>(a, s, Tol{0.0, 0.0, true, by_class}); });
    return r;
}

std::pair<bool, bool> causal_input_check(const MatrixBase& a) {
    const uint64_t rows = a.rows(), cols = a.cols();
    debug_trace::set_last("causal_input_check");
    if (rows == 0 || cols == 0) return {false, false};
    const auto plan = check_plan(a, false);
    if (!plan) return {false, false};
    std::atomic<bool> lower{false};
    // Bits whose clear and set bits read 0 and 1 (the usual input, a NumPy bool array, and a
    // causal matrix): only "lower" can hold. Dense bits: read from the words of columns 0 .. i of
    // each row (through int64 rows: 40 ms at n = 4000). A triangle has nothing below its diagonal
    // by construction, so only a stored diagonal can be "lower" (n reads; element by element a
    // large causal set was far too slow, and its constructor checks the matrix).
    if (const auto b = values::Reader<std::complex<double>>(a).bit_storage(); b.words && b.v0 == 0.0 && b.v1 == 1.0) {
        if (b.triangle) {
            if (!b.has_diagonal) return {false, false};
            const auto d = diagonal_values<int8_t>(a);  // (0 or 1 each)
            return {false, std::any_of(d.begin(), d.end(), [](int8_t x) { return x != 0; })};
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
