#pragma once
// The once-through loop (documentation/dev/design/STREAM_FAMILY.md): every element of an operand read
// once, in order along its lines, into a result of the operand's size, with a running value a line.
// The map, zip and reduce families are its steps (MapFamily.hpp, ZipFamily.hpp, ReduceFamily.hpp). A step
// without a running value takes N operands ("Steps without a running value", below).
//
// It knows how the operand is stored and which way the running value goes, never which operation
// asks. What to do with the values is the step, a template argument:
//     using Value = R;    // the compute type the operand is read in
//     using Result = Out; // the stored type of the result
//     using State = ...;  // a line's running value
//     State begin() const;                                                  // before a line's first element
//     void span(State&, const Value* x, uint64_t len, Result* o) const;     // the line's next len values
//     void repeat(State&, Value v, uint64_t count, Result* o) const;        // count times v (o null: not stored)
//     void across(Value* z, const Value* x, uint64_t len, Result* o, bool first) const;
//                                                                           // the next value of len lines
//     bool zeros_stay(Value zero) const;  // whether a line that starts with zeros gives 0 for each
// A step whose Result is void keeps each line's running value and nothing else; the State then takes the values
// itself and says what it needs (its options: below):
//     State begin(uint64_t line) const;
//     State: void values(const C* x, uint64_t len, Mirror m);              // a span (m: what it also stands for)
//            void scaled(const C* x, uint64_t len, double k, Mirror m);    // C(double(x) * k) (floats)
//            void repeat(C v, uint64_t count, Mirror m);                   // count times v
//            void merge(const State& next);  bool done() const;            // the next part's; nothing can change it
//            static constexpr bool kCounts;  bool covers(C v) const;       // not kCounts: v would change nothing
//            static constexpr bool kNegates, kConjugates, kExact, kMirrorBlind, kPositions;  // (the last four optional)
//            void at(uint64_t k, uint64_t step);                           // kPositions: where the next values are
//            Lane, lanes(z, x, len), absorb(z), join(z, y), kLightLanes;   // down the columns, a row at a time
// x and o may be the same storage (out= the operand itself): element k is read before it is written.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "Pattern.hpp"
#include "Values.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/LinearAlgebra.hpp"  // (elementwise_rows)
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/Reductions.hpp"  // (record_extremes)
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/RelationMatrix.hpp"

namespace pycauset::stream {

// Where the lines run: along the rows, down the columns, or one line through all the rows in turn. A
// line is one thread's (its values depend on the shape alone, not on the thread count).
enum class Lines { Rows, Columns, One };

// Rows read in bulk whose lower part is stored columns (the symmetric family's mirror, a transposed
// operand's tiles): a band of at least a page of each stored row's run, so each stored page is read
// once a band, not once a tile of 32 rows (n / 32 passes: the read gate's 13-16 reads a page).
inline constexpr uint64_t kPageRun = 4096;
// A row's values read and written at once: a longer row goes piece by piece.
inline constexpr uint64_t kPiece = uint64_t{1} << 16;
// The bytes of a band of rows a walk wants at once (4 MB; the plan grants them: each_band).
inline constexpr uint64_t kBandBytes = 64 * kPiece;
// The values of a mirrored walk's tile of whole rows, and the running values a walk's blocks may hold together
// (a set of n each): fixed figures, not the plan's grant, because a float's digits depend on the tiles and the
// blocks and may not follow the memory that is free.
inline constexpr uint64_t kTileValues = 32 * kPiece;
inline constexpr uint64_t kStatesBytes = io::kStreamPieceBytes;
// Values of whole rows taken together (they stay in the first cache), and the rows short enough for a row at
// a time to cost more than its values.
inline constexpr uint64_t kBlock = uint64_t{1} << 12;
inline constexpr uint64_t kShortRow = 64;

// The most a walk of a's stored rows holds of them (what its entry's plan declares): the two buffers of one
// stream, or of each thread's own cursor and the values made from them; nothing in memory.
inline uint64_t walk_bytes(const MatrixBase& a) {
    if (computed_when_read(a.shared_mapper()) || !core::detail::in_file(&a)) return 0;
    const uint64_t each = 3 * io::kScanPieceBytes * std::max<uint64_t>(ThreadPool::get_num_threads(), 1);
    return std::min(a.shared_mapper()->get_data_size() / 4, std::max(2 * io::kStreamPieceBytes, each));
}

// ---- What the loop reads a piece at a time: an operand under the result's shape (Side), what it is over a stretch
// of a row (Piece: bits, one value, or values) and its values whatever the piece is.

// One operand as the loop sees it: its reader and how it broadcasts to the result's shape.
template <typename C>
struct Side {
    const MatrixBase& m;
    values::Reader<C> r;
    bool row_bc, col_bc, bits;
    // (view: another factor and conjugation than a's, as the reader takes them.)
    template <typename... View>
    Side(const MatrixBase& a, uint64_t rows, uint64_t cols, View... view)
        : m(a), r(a, view...), row_bc(a.rows() == 1 && rows != 1), col_bc(a.cols() == 1 && cols != 1),
          bits(r.two_valued() && !row_bc && !col_bc) {
        if (row_bc && col_bc) {  // a 1 x 1 operand: its value, read once
            C buf[1];
            k = *r.segment(0, 0, 1, buf);
        }
    }
    C k{};
    uint64_t row(uint64_t i) const { return row_bc ? 0 : i; }
};

// A scratch buffer taken from the pool on first use (most pieces need none of them).
template <typename T>
class Lazy {
public:
    Lazy() = default;
    explicit Lazy(uint64_t n) : n_(n) {}
    void resize(uint64_t n) { n_ = n; }  // (before the first get)
    PYCAUSET_SCALAR_INLINE T* get() { return (buf_ ? buf_ : take())->get(); }  // (asked for every row)

private:
    const std::unique_ptr<core::PoolScratch<T>>& take() {
        buf_ = std::make_unique<core::PoolScratch<T>>(n_);
        return buf_;
    }
    uint64_t n_ = 0;
    // (not a std::optional: GCC 15 takes its payload for maybe uninitialized where the reader's
    // stored rows are inlined beside it, ReduceLines.hpp, and -Werror stops the build)
    std::unique_ptr<core::PoolScratch<T>> buf_;
};

enum class Mode { Bits, Const, Values };

// What an operand is over row i's columns from j: its mode, where that mode ends, and its value
// (Const) or its bits and their two values (Bits).
template <typename C>
struct Piece {
    Mode mode = Mode::Const;
    uint64_t end = 0;
    C value{};
    typename values::Reader<C>::BitRun run{};
};

// Written in place, a field at a time, never returned: a copy reads two fresh fields in one load, which waits for every
// earlier store, a row of the result among them (antisymmetric + dense, 2,000 square: 24 ms became 32).
template <typename C>
void piece_of(const Side<C>& s, uint64_t i, uint64_t j, uint64_t j1, Lazy<C>& buf, Piece<C>& p) {
    const auto constant = [&](uint64_t end, const C& v) { p.mode = Mode::Const, p.end = end, p.value = v; };
    if (s.col_bc) return constant(j1, s.row_bc ? s.k : *s.r.segment(i, 0, 1, buf.get()));
    uint64_t end = j1;
    if (s.bits && s.r.bit_run(i, j, p.run)) {
        p.mode = Mode::Bits, p.end = std::min(j1, p.run.end);
        return;
    }
    C d;
    const bool diag_const = !s.row_bc && s.r.diagonal_constant(d);
    if (diag_const && j == i) return constant(j + 1, d);
    if (!s.row_bc && s.r.zeros_known()) {  // a triangle's (or its transpose's) or a diagonal's empty part: its structural zero
        const auto c = s.r.columns(i);
        if (j < c.j0) return constant(std::min(j1, c.j0), s.r.zero());
        if (j >= c.j1) return constant(j1, s.r.zero());
        end = std::min(end, c.j1);
    }
    // A bit run or the diagonal's constant starts at the diagonal or just past it.
    if (s.bits || diag_const) end = std::min(end, j < i ? i : j == i ? i + 1 : end);
    p.mode = Mode::Values, p.end = end;
}

// Per-task scratch of one operand's rows: its row buffer, and a span of values made from another mode.
template <typename C>
struct Scratch {
    Lazy<C> a, sa, sb;
    Scratch() = default;
    Scratch(uint64_t width, uint64_t row) { resize(width, row); }
    void resize(uint64_t width, uint64_t row) { a.resize(row), sa.resize(width), sb.resize(width); }
};
// The pool scratch a part's Scratch(width, row) takes at most (its buffers are taken on use).
template <typename C>
constexpr uint64_t scratch_bytes(uint64_t width, uint64_t row) {
    return (row + 2 * width) * sizeof(C);
}

// N operands over one run of values, as a step's loop takes them: operand q is the span x[q], or the constant
// k[q] where x[q] is null; or a real dense row's storage under its factor (Reader::scaled_row: the value
// C(double(x) * scale), applied in the loop instead of through a buffer) where bit q of `scaled` is set.
template <typename C, size_t N>
struct Args {
    std::array<const C*, N> x{};
    std::array<C, N> k{};
    std::array<double, N> scale{};
    unsigned scaled = 0;
};

// Operand values over row i's columns [j0, j1) as C, whatever the piece's mode (a block holds the
// row's columns from bj as the tile read them in bulk).
template <typename C>
const C* values_of(const Side<C>& s, const Piece<C>& p, uint64_t i, uint64_t j0, uint64_t j1, Lazy<C>& buf, Lazy<C>& span,
                   const C* block, uint64_t bj = 0) {
    switch (p.mode) {
        case Mode::Const: std::fill(span.get(), span.get() + (j1 - j0), p.value); return span.get();
        case Mode::Bits: select_words(p.run.words, p.run.bit0, j1 - j0, p.run.v0, p.run.v1, span.get()); return span.get();
        default:
            if (block) return block + (j0 - bj);
            return s.r.segment(s.row(i), j0, j1, buf.get());
    }
}

// Operand values at (i, i) for i in [i0, i1): a diagonal's storage, or element by element.
template <typename C>
const C* diagonal_of(const Side<C>& s, uint64_t i0, uint64_t i1, Lazy<C>& made, Lazy<C>& buf, Lazy<C>& one) {
    if (!s.row_bc && !s.col_bc && s.r.reads_diagonal()) {
        const C* p = s.r.diagonal(i0, i1, nullptr);
        return p ? p : s.r.diagonal(i0, i1, made.get());
    }
    C* const span = made.get();
    for (uint64_t i = i0; i < i1; ++i) {
        Piece<C> p;
        piece_of(s, i, i, i + 1, buf, p);
        span[i - i0] = *values_of(s, p, i, i, i + 1, buf, one, static_cast<const C*>(nullptr));
    }
    return span;
}

// C^T's bits for a closure operand's lower half (the reader reads them from then on), or none.
template <typename C>
std::unique_ptr<MatrixBase> lower_bits(Side<C>& s) {
    return s.bits ? values::lower_bits(s.r) : nullptr;
}

// How whole rows of an operand are had side by side: its storage's own (Stored), the reader's bulk
// read (Bulk: mirror tiles, transposed packed classes, closures' values), or a row at a time.
// Decided by the storage alone.
enum class Rows { Stored, Bulk, Single };
template <typename C>
Rows rows_by(const Side<C>& S) {
    if (S.r.reads_stored()) return Rows::Stored;
    return !S.bits && (S.r.tiles() || S.r.reads_rows()) ? Rows::Bulk : Rows::Single;
}

// Row i's columns [j0, j1) as values into `to`, whatever they are stored as.
template <typename C>
void fill_row(const Side<C>& S, uint64_t i, uint64_t j0, uint64_t j1, Lazy<C>& one, C* to) {
    for (uint64_t j = j0; j < j1;) {
        Piece<C> p;
        piece_of(S, i, j, j1, one, p);
        const uint64_t e = std::min(p.end, j1);
        if (p.mode == Mode::Const) std::fill(to, to + (e - j), p.value);
        else if (p.mode == Mode::Bits) select_words(p.run.words, p.run.bit0, e - j, p.run.v0, p.run.v1, to);
        else if (const C* x = S.r.segment(i, j, e, to); x != to) std::copy(x, x + (e - j), to);
        to += e - j, j = e;
    }
}

// Whether rows [i0, i1) are one constant v (bit for bit) in columns [j0, j1): a triangle's empty part.
template <typename C>
bool one_constant(const Side<C>& S, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, Lazy<C>& one, C& v) {
    for (uint64_t i = i0; i < i1; ++i) {
        Piece<C> p;
        piece_of(S, i, j0, j1, one, p);
        if (p.mode != Mode::Const || p.end < j1 || (i > i0 && std::memcmp(&p.value, &v, sizeof(C)) != 0)) return false;
        v = p.value;
    }
    return true;
}

// Rows [i0, i1), n wide, side by side: the storage itself where it holds them so in C, else in buf.
template <typename C>
const C* rows_block(const Side<C>& S, Rows by, uint64_t i0, uint64_t i1, uint64_t n, C* buf) {
    if (by == Rows::Stored) return S.r.stored_rows(i0, i1, buf);
    if (by == Rows::Bulk) {
        if (S.r.tiles()) return S.r.block(i0, i1, 0, n, buf), buf;
        if (S.r.rows(i0, i1, buf)) return buf;
    }
    if (const uint64_t stride = S.bits ? S.r.bit_storage().stride : 0) {  // (dense bits: whole rows of words)
        typename values::Reader<C>::BitRun r;
        S.r.bit_run(i0, 0, r);
        if (n == 1)
            for (uint64_t q = 0; q < i1 - i0; ++q) buf[q] = r.words[q * stride] & 1u ? r.v1 : r.v0;
        else
            for (uint64_t q = 0; q < i1 - i0; ++q) select_words(r.words + q * stride, 0, n, r.v0, r.v1, buf + q * n);
        return buf;
    }
    Lazy<C> one(1);
    for (uint64_t i = i0; i < i1; ++i) fill_row(S, i, 0, n, one, buf + (i - i0) * n);
    return buf;
}

// The same for a walk that keeps only running values: in memory the reader's whole rows (mirror tiles, for a file's
// pages, hold three times the scratch).
template <typename C>
const C* rows_read(const Side<C>& S, Rows by, uint64_t i0, uint64_t i1, uint64_t n, C* buf) {
    const bool paged = S.r.in_file() && S.r.tiles();
    if (by == Rows::Bulk && !paged && S.r.rows(i0, i1, buf)) return buf;
    return rows_block(S, by, i0, i1, n, buf);
}

// Rows of a band: a bulk read's page runs, else kBandBytes, at most `most` rows or `values` values,
// and no more than a walk can hold (values::walk_tile).
template <typename C>
uint64_t band_rows(Rows by, uint64_t rows, uint64_t n, uint64_t most, uint64_t values) {
    if (by == Rows::Bulk) return std::clamp<uint64_t>(kPageRun / sizeof(C), std::min<uint64_t>(rows, 32), std::max<uint64_t>(rows, 1));
    return values::walk_tile(rows, std::clamp<uint64_t>(kBandBytes / (n * sizeof(C)), 1, std::max(most, values / n)));
}

// Rows of a tile of whole rows, tiles side by side: a band's; in memory, which has no pages to read once, about
// a 64th of the work (`cost`: a row's) for a bulk read (its buffer stays in a cache; a page run's rows were 2-5x
// slower) and for rows that cost less than their values (counted bits).
template <typename C>
uint64_t tile_rows(const Side<C>& S, Rows by, uint64_t rows, uint64_t n, uint64_t cost) {
    if (S.r.in_file() || (by != Rows::Bulk && cost == n)) return band_rows<C>(by, rows, n, 32, kBlock);
    return std::clamp<uint64_t>(std::max(kBlock, rows * cost / 64) / cost, 1, std::max<uint64_t>(rows, 1));
}

// The pieces of a flat span of `total` values cut in parts of `part` values (fixed by the size
// alone): whole parts, at most a panel (ooc::kPanelBytes) of `elem`-byte values and a 32nd of
// the span each (the explicit route's two buffers stay a 16th of it), when `split`; else one piece
// (a mapped span: its threads fault their own parts in; by pieces, the 18.4 GB file's sum took
// 13 s, not 11).
inline io::Pieces flat_pieces(uint64_t total, uint64_t part, uint64_t elem, bool split) {
    if (!split) return io::Pieces{{0, total}};
    io::Pieces pieces{{0}};
    const uint64_t step = std::max<uint64_t>(1, std::min(io::kStreamPieceBytes, total * elem / 32) / (part * elem)) * part;
    for (uint64_t k = step; k < total; k += step) pieces.starts.push_back(k);
    pieces.starts.push_back(total);
    return pieces;
}

// A flat span: `total` values in tasks of `block` (fixed by the size
// alone: the bounds' parts), the stored operands (flat[q], m[q]'s storage; null: a constant)
// walked together by the stored-rows source, in flat_pieces: read on the explicit route where it
// is an operand's (a file past the memory: C + 1 of the 18.4 GB file faulted its pages in through
// the mapping), else in the mapping. body(t, k0, k1, x): task t's values [k0, k1), x[q] operand
// q's values from k0 (null for a constant).
template <typename C, size_t N, typename Body>
void flat_walk(uint64_t total, uint64_t block, const std::array<const C*, N>& flat,
               const std::array<const MatrixBase*, N>& m, const Body& body) {
    std::array<std::optional<core::ReadRoute>, N> route;
    std::vector<io::StoredRows> walk;
    std::array<size_t, N> slot{};
    bool split = false;
    for (size_t q = 0; q < N; ++q)  // (every operand's route is asked for, whatever the others')
        if ((route[q] = io::explicit_route(m[q], flat[q]))) split = true;
    if (!split) {  // every operand in memory or in its mapping: one piece, nothing read ahead (no walk to set up)
        ParallelFor(0, (total + block - 1) / block, [&](size_t t) {
            const uint64_t k0 = t * block, k1 = std::min(total, k0 + block);
            std::array<const C*, N> x;
            for (size_t q = 0; q < N; ++q) x[q] = flat[q] ? flat[q] + k0 : nullptr;
            body(t, k0, k1, x);
        });
        return;
    }
    const io::Pieces pieces = flat_pieces(total, block, sizeof(C), split);
    walk.reserve(N);
    for (size_t q = 0; q < N; ++q) {
        if (!flat[q]) continue;
        // An operand given twice (C * C) is walked once: two walks read its bytes twice.
        const size_t same = static_cast<size_t>(std::find(flat.begin(), flat.begin() + q, flat[q]) - flat.begin());
        if (same < q) {
            slot[q] = slot[same];
            continue;
        }
        slot[q] = walk.size();
        walk.emplace_back(io::pitched_rows(flat[q], total, sizeof(C), route[q].has_value()), pieces, io::Passes::once,
                          io::MadeRows{}, route[q] ? &*route[q] : nullptr);
    }
    std::vector<const io::StoredRows*> walks;
    for (const io::StoredRows& w : walk) walks.push_back(&w);
    io::StoredRows::together(pieces.starts.size() - 1, walks, [&](size_t p, const std::vector<const char*>& at) {
        const uint64_t v0 = pieces.starts[p], v1 = pieces.starts[p + 1], t0 = v0 / block;
        ParallelFor(0, (v1 - v0 + block - 1) / block, [&](size_t i) {
            const uint64_t t = t0 + i, k0 = t * block, k1 = std::min(v1, k0 + block);
            std::array<const C*, N> x;
            for (size_t q = 0; q < N; ++q) x[q] = flat[q] ? reinterpret_cast<const C*>(at[slot[q]]) + (k0 - v0) : nullptr;
            body(t, k0, k1, x);
        });
        return true;
    });
}

// ---- Steps without a result (Result = void): each line's running value is kept, and is the answer.

// What a value read stands for besides itself: its mirror's in a symmetric kind read by its stored half.
enum class Mirror { None, Same, Negated, Conjugated, NegConjugated };

// The options a running value declares (each off where it says nothing):
template <typename St>  // it needs each value's place (at)
inline constexpr bool positions_v = requires { requires St::kPositions; };
template <typename St>  // down the columns it takes a row at a time into a lane a column
inline constexpr bool lanes_v = requires { typename St::Lane; requires !std::is_void_v<typename St::Lane>; };
template <typename St>  // a value and any mirror of it are the same to it
inline constexpr bool mirror_blind_v = requires { requires St::kMirrorBlind; };
template <typename St>  // the same answer however its spans are grouped
inline constexpr bool exact_v = requires { requires St::kExact; };
template <typename St>  // it takes a span standing for its conjugate mirror too
inline constexpr bool conjugates_v = requires { requires St::kConjugates; };
template <typename St>  // a value goes into its lane by one plain operation (add, or), about what reading it costs
inline constexpr bool light_lanes_v = requires { requires St::kLightLanes; };
// The order from which a packed kind's lines along the rows are read by its stored rows in memory, for a step
// without light lanes (with them: always). Whole rows were 1.3-2.5x faster at n = 2,048 and the stored rows
// 1.03-1.4x at 8,000 (max, argmax; float64, int32); 6,144 lies between their crossings.
inline constexpr uint64_t kMirroredRows = 6144;
template <typename St, typename C, typename = void>
struct LaneOf {
    using type = C;
};
template <typename St, typename C>
struct LaneOf<St, C, std::void_t<typename St::Lane>> {
    using type = std::conditional_t<std::is_void_v<typename St::Lane>, C, typename St::Lane>;
};
// Lanes of two row blocks of a column as one: the running value's join, else their sum.
template <typename St, typename Lane>
inline void join_lane(Lane& z, const Lane& y) {
    if constexpr (requires { St::join(z, y); }) St::join(z, y);
    else z += y;
}
// Rows a lane takes before it is absorbed (32-bit values in 64-bit lanes stay exact).
inline constexpr uint64_t kLaneRows = uint64_t{1} << 16;

// Tells a positional running value where its next values start (nothing for the others).
template <typename St>
PYCAUSET_SCALAR_INLINE void at(St& st, uint64_t k, uint64_t step = 1) {
    if constexpr (positions_v<St>) st.at(k, step);
}

// x's mirror element under m (an integer's negation wraps: the class's one rule).
template <typename C>
PYCAUSET_SCALAR_INLINE C mirrored_value(C x, Mirror m) {
    if constexpr (rules::Rules<C>::is_complex) {
        if (m == Mirror::Conjugated) return std::conj(x);
        if (m == Mirror::NegConjugated) return -std::conj(x);
    }
    if (m == Mirror::Negated) return SymmetricMatrix<C>::template mirror_as<Structure::ANTISYMMETRIC>(x);
    return x;
}

// The mirror by which a's stored half gives the other half, by its class (no window, not transposed);
// a complex factor breaks a conjugate one: k conj(x) is not conj(k x).
inline Mirror stored_mirror(const MatrixBase& a) {
    if (a.is_subview() || a.is_transposed() || a.rows() != a.cols() || a.rows() < 2) return Mirror::None;
    const Structure s = a.get_structure();
    if (s == Structure::SYMMETRIC) return Mirror::Same;
    if (s == Structure::ANTISYMMETRIC) return Mirror::Negated;
    if (a.get_scalar().imag() != 0.0) return Mirror::None;
    return s == Structure::HERMITIAN ? Mirror::Conjugated : s == Structure::SKEW_HERMITIAN ? Mirror::NegConjugated : Mirror::None;
}
// Whether St may take a whole matrix by its stored half (a value and its mirror in one call). (Positions too:
// an upper element comes before its mirror in C order.)
template <typename St>
Mirror half_mirror(const MatrixBase& a) {
    const Mirror m = stored_mirror(a);
    if (m == Mirror::Negated && !(St::kNegates || positions_v<St>)) return Mirror::None;
    if ((m == Mirror::Conjugated || m == Mirror::NegConjugated) && !(conjugates_v<St> || positions_v<St>)) return Mirror::None;
    return m;
}

namespace bits {
// The set bits among len bits of w from bit b.
inline uint64_t count(const uint64_t* w, uint64_t b, uint64_t len) {
    uint64_t c = 0;
    const uint64_t* p = w + b / 64;
    const uint64_t r = b % 64;
    if (r) {
        const uint64_t m = std::min<uint64_t>(len, 64 - r);
        c += cpu_detail::popcount_word((p[0] >> r) & low_bits(m));
        len -= m;
        ++p;
    }
    c += cpu_detail::popcount_bits(p, len);
    return c;
}

// Whether len bits of w from bit b include a set one / a clear one (a scan that stops once both
// are seen).
inline void seen(const uint64_t* w, uint64_t b, uint64_t len, bool& one, bool& zero) {
    const auto partial = [&](uint64_t q, uint64_t r, uint64_t m) {  // m bits of word q from bit r
        const uint64_t mask = low_bits(m), v = (w[q] >> r) & mask;
        one = one || v != 0;
        zero = zero || v != mask;
    };
    uint64_t k = 0;
    if (b % 64 && len) {
        const uint64_t m = std::min<uint64_t>(len, 64 - b % 64);
        partial(b / 64, b % 64, m);
        k = m;
    }
    // Whole words, 8 at a time (a word at a time with its shift ran at 1.3 bytes a cycle).
    const uint64_t* p = w + (b + k) / 64;
    const uint64_t words = (len - k) / 64;
    for (uint64_t q = 0; q < words && !(one && zero);) {
        const uint64_t e = std::min(words, q + 8);
        uint64_t any = 0, all = ~uint64_t{0};
        for (; q < e; ++q) any |= p[q], all &= p[q];
        one = one || any != 0;
        zero = zero || all != ~uint64_t{0};
    }
    k += words * 64;
    if (k < len && !(one && zero)) partial((b + k) / 64, 0, len - k);
}

// The first set (one) or clear (!one) bit among len bits of w from bit b: its offset, or len.
inline uint64_t first(const uint64_t* w, uint64_t b, uint64_t len, bool one) {
    const uint64_t flip = one ? 0 : ~uint64_t{0};
    for (uint64_t k = 0; k < len;) {
        const uint64_t q = (b + k) / 64, r = (b + k) % 64, m = std::min<uint64_t>(len - k, 64 - r);
        const uint64_t mask = low_bits(m), v = ((w[q] ^ flip) >> r) & mask;
        if (v) return k + static_cast<uint64_t>(std::countr_zero(v));
        k += m;
    }
    return len;
}
}  // namespace bits

// A run of bits as its two values, without writing them out: how often each occurs, whether each does, or
// where each occurs first (k: the run's place).
template <typename St, typename C>
void picked(St& st, const typename values::Reader<C>::BitRun& r, uint64_t len, Mirror m, uint64_t k) {
    if constexpr (positions_v<St>) {
        for (const bool one : {true, false}) {
            if (st.covers(one ? r.v1 : r.v0)) continue;
            const uint64_t q = bits::first(r.words, r.bit0, len, one);
            if (q < len) st.at(k + q), st.repeat(one ? r.v1 : r.v0, 1, m);
        }
    } else if constexpr (St::kCounts) {
        const uint64_t ones = bits::count(r.words, r.bit0, len);
        if (ones) st.repeat(r.v1, ones, m);
        if (len > ones) st.repeat(r.v0, len - ones, m);
    } else {
        bool one = st.covers(r.v1), zero = st.covers(r.v0);
        const bool need_one = !one, need_zero = !zero;
        if (need_one || need_zero) bits::seen(r.words, r.bit0, len, one, zero);
        if (need_one && one) st.repeat(r.v1, 1, m);
        if (need_zero && zero) st.repeat(r.v0, 1, m);
    }
}

// Row i's columns [j0, j1) through the step, cut where the operand's values, bits and constants
// meet; o[j] is the result's (i, j); `row`: the row's values where they were read already. A step without a
// result: `to` what each value also stands for, column j at place base + j, a run of bits by its two values, a real
// factor in the step's own loop.
using NoMirror = std::integral_constant<Mirror, Mirror::None>;  // (a constant: the step's loops drop the mirror)
template <typename Step, typename C, typename Out, typename To = NoMirror>
void cut_row(const Step& step, typename Step::State& st, const Side<C>& S, uint64_t i, uint64_t j0, uint64_t j1,
             Scratch<C>& sc, const C* row, Out* o, [[maybe_unused]] To to = {}, [[maybe_unused]] uint64_t base = 0) {
    for (uint64_t j = j0; j < j1;) {
        Piece<C> p;
        piece_of(S, i, j, j1, sc.a, p);
        const uint64_t e = std::min(p.end, j1);
        if constexpr (std::is_void_v<typename Step::Result>) {
            at(st, base + j);
            const C* x = nullptr;
            if constexpr (rules::Rules<C>::scaled_reads)
                if (p.mode == Mode::Values && !row && (x = S.r.scaled_row(i, j))) st.scaled(x, e - j, S.r.scale(), to);
            if (p.mode == Mode::Const) st.repeat(p.value, e - j, to);
            else if (p.mode == Mode::Bits) picked<typename Step::State, C>(st, p.run, e - j, to, base + j);
            else if (!x) st.values(values_of(S, p, i, j, e, sc.a, sc.sa, row, 0), e - j, to);
        } else if (p.mode == Mode::Const) {
            step.repeat(st, p.value, e - j, o + j);
        } else {
            step.span(st, values_of(S, p, i, j, e, sc.a, sc.sa, row, 0), e - j, o + j);
        }
        j = e;
    }
}

// Bands of rows in order, body(i0, i1, x) on the calling thread with the band's rows side by side at
// x, read in parallel; the next bands of a file past the memory in flight (values::walk_bands). `beside`:
// the bytes body holds of its own for the whole walk.
template <typename C, typename Body>
void each_band(const Side<C>& S, Rows by, uint64_t rows, uint64_t n, uint64_t beside, const Body& body) {
    uint64_t band = band_rows<C>(by, rows, n, 256, kPiece);
    const uint64_t task = std::max<uint64_t>(32, kBlock / n), row = n * sizeof(C);
    // Rows already side by side in C are read where they lie. Others go through a buffer of the rows the
    // plan grants, never under a task's. A shorter bulk band reads its stored pages again: the claim's
    // least is all of it, and it shrinks only past access::kHeld (access::bands' rule).
    const bool in_place = S.r.contiguous() != nullptr;
    core::Plan scratch;
    if (const uint64_t want = (in_place ? 0 : band * row) + beside; want >= core::budget::kSmallBytes) {
        const uint64_t least = in_place || by == Rows::Bulk ? want : std::min(want, task * row + beside);
        scratch = core::Plan::step("stream: bands", least, 0, want);
        const uint64_t held = std::max(std::max(scratch.claimed(), beside) - beside, by == Rows::Bulk ? access::kHeld : 0);
        if (!in_place) band = std::clamp<uint64_t>(held / row, std::min(band, task), band);
    }
    const core::PoolScratch<C> buf(in_place ? 0 : band * n);
    values::walk_bands(rows, band, [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            const uint64_t i0 = b * band, i1 = std::min(rows, i0 + band);
            const C* x = buf.get();
            if (by == Rows::Single || (by == Rows::Stored && !in_place)) {
                ParallelBlocks((i1 - i0 + task - 1) / task, task * n, [&](size_t t0, size_t t1) {
                    const uint64_t r0 = i0 + t0 * task, r1 = std::min(i1, i0 + t1 * task);
                    rows_block(S, by, r0, r1, n, buf.get() + (r0 - i0) * n);
                });
            } else {
                x = rows_block(S, by, i0, i1, n, buf.get());
            }
            body(i0, i1, x);
            core::long_run_check_interrupt();
        }
    }, S.r);
}

// One line through every row: read in parallel, stepped on one thread.
template <typename Step, typename C, typename Sink>
void one_line(const Step& step, const Side<C>& S, Rows by, uint64_t rows, uint64_t n, Sink& dst) {
    typename Step::State st = step.begin();
    if (n > kPiece && by != Rows::Bulk) {  // (long rows: no whole row is held)
        const core::Plan scratch = core::Plan::loop(1, scratch_bytes<C>(kPiece, kPiece));
        Scratch<C> sc(kPiece, kPiece);
        values::walk_bands(rows, 1, [&](uint64_t i0, uint64_t i1) {
            for (uint64_t i = i0; i < i1; ++i)
                for (uint64_t j0 = 0; j0 < n; j0 += kPiece) {
                    const uint64_t j1 = std::min(n, j0 + kPiece);
                    auto* o = dst.flat(i * n + j0, j1 - j0);
                    cut_row(step, st, S, i, j0, j1, sc, static_cast<const C*>(nullptr), o - j0);
                    dst.put_flat(o, i * n + j0, j1 - j0);
                    core::long_run_check_interrupt();
                }
        }, S.r);
        return;
    }
    each_band(S, by, rows, n, 0, [&](uint64_t i0, uint64_t i1, const C* x) {
        for (uint64_t q = i0 * n, e = i1 * n; q < e; q += kPiece) {
            const uint64_t len = std::min(kPiece, e - q);
            auto* o = dst.flat(q, len);
            step.span(st, x + (q - i0 * n), len, o);
            dst.put_flat(o, q, len);
        }
    });
}

// A line down each column: bands of rows in order, in a band the columns in spans in parallel, each
// band written before the next is read (the sink's stripes complete in order).
template <typename Step, typename C, typename Sink>
void columns(const Step& step, const Side<C>& S, Rows by, uint64_t rows, uint64_t n, Sink& dst) {
    const core::PoolScratch<C> lanes(n);
    C* z = lanes.get();
    constexpr uint64_t span = 256;
    const uint64_t some = n <= span ? kBlock / n : 1;  // rows written at once (one span: whole rows, side by side)
    each_band(S, by, rows, n, n * sizeof(C), [&](uint64_t i0, uint64_t i1, const C* x) {
        ParallelBlocks((n + span - 1) / span, (i1 - i0) * span, [&](size_t s0, size_t s1) {
            for (size_t s = s0; s < s1; ++s) {
                const uint64_t j0 = s * span, j1 = std::min(n, j0 + span);
                const C* v = x + j0;
                for (uint64_t r0 = i0; r0 < i1; r0 += some) {
                    const uint64_t len = some > 1 ? (std::min(i1, r0 + some) - r0) * n : j1 - j0;
                    auto* o = some > 1 ? dst.span(r0, len) : dst.get(r0, j0, j1, 0) + j0;
                    for (uint64_t q = 0; q < len; q += j1 - j0, v += n) step.across(z + j0, v, j1 - j0, o + q, r0 + q == 0);
                    if (some > 1) dst.put_span(o, r0, len);
                    else dst.put(o - j0, r0, j0, j1, 0);
                }
            }
        });
    });
}

// The class of the result: along the rows of an upper triangle or a diagonal (the reader's pattern) the
// leading zeros stay zeros where the step keeps them, so the result is an upper triangle (a diagonal's row i is
// one value from column i on); dense otherwise.
struct ResultClass {
    Structure structure = Structure::DENSE;
    bool has_diagonal = false;
};
template <typename Step>
ResultClass result_class(const Step& step, const MatrixBase& a, Lines lines) {
    if (lines != Lines::Rows || a.rows() != a.cols()) return {};
    const values::Reader<typename Step::Value> r(a);
    if (!r.patterned() || !step.zeros_stay(r.zero())) return {};
    return {Structure::TRIANGULAR, r.columns(0).j0 == 0};
}

// Tiles of rows in parallel, body(i0, i1), in the bands the stored-rows source holds (ONE_READ_PATH.md);
// `cost`: a row's work; `scratch`: the bytes a tile takes of its own.
template <typename C, typename Body>
void each_tile(const Side<C>& S, uint64_t rows, uint64_t tile, uint64_t cost, uint64_t scratch, const Body& body) {
    const core::Plan held_scratch = core::Plan::loop((rows + tile - 1) / tile, scratch);
    values::walk_bands(rows, tile, [&](uint64_t t0, uint64_t t1) {
        const auto one = [&](size_t t) { body((t0 + t) * tile, std::min(rows, (t0 + t + 1) * tile)); };
        if ((t1 - t0) * tile * cost >= kParallelBlocksWork) return ParallelForFew(t1 - t0, one);
        for (uint64_t t = 0; t < t1 - t0; ++t) one(t);
    }, S.r);
}

// A line along each row: tiles of rows in parallel. A triangular result stores columns [first, n) of
// row i; what lies before them is the operand's structural zero (the caller chose the class for it) and goes
// into the running value only.
template <typename Step, typename C, typename Sink>
void along_rows(const Step& step, const Side<C>& S, Rows by, uint64_t rows, uint64_t n, ResultClass c, Sink& dst) {
    // Rows that cross the stored order (a mirrored matrix's) keep bands in memory too: this walk writes a row for each it
    // reads, and tiles of a cache's size visit each page 23-43 times, bands 3-7 (the read gate, one thread).
    const uint64_t tile = S.r.tiles() ? band_rows<C>(by, rows, n, 32, kBlock) : tile_rows(S, by, rows, n, n);
    const uint64_t piece = std::min(n, kPiece);
    // Whole rows side by side into whole rows side by side, a cache's worth at a time.
    const bool blocks = c.structure == Structure::DENSE && n <= kPiece && !S.r.zeros_known() &&
                        (by != Rows::Single || (n <= kShortRow && !S.r.bit_triangle()));
    const uint64_t some = std::clamp<uint64_t>(kBlock / n, 1, tile);  // rows written at once
    const uint64_t read = by == Rows::Bulk ? tile : blocks && !S.r.contiguous() ? some : 0;  // rows read at once into a buffer
    const auto one_tile = [&](uint64_t i0, uint64_t i1) {
        const core::PoolScratch<C> buf(std::min(read, i1 - i0) * n);
        const C* bulk = by == Rows::Bulk ? rows_block(S, by, i0, i1, n, buf.get()) : nullptr;
        if (blocks) {
            for (uint64_t r0 = i0; r0 < i1; r0 += some) {
                const uint64_t r1 = std::min(i1, r0 + some), len = (r1 - r0) * n;
                const C* x = bulk ? bulk + (r0 - i0) * n : rows_block(S, by, r0, r1, n, buf.get());
                auto* o = dst.span(r0, len);
                for (uint64_t q = 0; q < len; q += n) {
                    typename Step::State state = step.begin();
                    step.span(state, x + q, n, o + q);
                }
                dst.put_span(o, r0, len);
            }
            return;
        }
        Scratch<C> sc(piece, piece);
        for (uint64_t i = i0; i < i1; ++i) {
            typename Step::State state = step.begin();
            const uint64_t first = pattern::stored_columns(c.structure, c.has_diagonal, i, n).j0;
            if (first > 0) step.repeat(state, S.r.zero(), std::min(first, n), nullptr);
            for (uint64_t j0 = first; j0 < n; j0 += kPiece) {
                const uint64_t j1 = std::min(n, j0 + kPiece);
                const io::Place to = dst.place(i, j0, j1, first);
                auto* o = dst.get(to, j0);
                cut_row(step, state, S, i, j0, j1, sc, bulk ? bulk + (i - i0) * n : nullptr, o);
                dst.put(o, to, i, j0, j1);
            }
        }
    };
    each_tile(S, rows, tile, n, read * n * sizeof(C) + scratch_bytes<C>(piece, piece), one_tile);
}

// The entry of a step with a result: a's elements through the step, stored as dt (Step::Result) in class c
// (result_class): the destination's storage where one is open (out=), else new storage, each stored
// element written once. One line's result is one row. The call's plan is the caller's.
template <typename Step>
std::unique_ptr<MatrixBase> run(const Step& step, const MatrixBase& a, Lines lines, DataType dt, ResultClass c) {
    using C = typename Step::Value;
    const uint64_t rows = a.rows(), n = a.cols();
    const uint64_t out_rows = lines == Lines::One ? 1 : rows, out_cols = lines == Lines::One ? rows * n : n;
    const MatrixBase* operand = &a;
    auto out = core::Destination::take(out_rows, out_cols, dt, c.structure, c.has_diagonal, true, {&operand, 1});
    const bool created = !out;
    if (created) {
        UninitializedStorage u;
        out = ObjectFactory::create_matrix(out_rows, out_cols, dt, c.structure, "", MatrixOptions{c.has_diagonal});
    }
    if (rows == 0 || n == 0) return out;
    Side<C> S(a, rows, n);
    const std::unique_ptr<MatrixBase> lower = lower_bits(S);  // (a closure: its lower half from C^T's bits)
    const Rows by = rows_by(S);
    io::Stored stored(*out, created);
    auto dst = stored.template rows<typename Step::Result>();
    if (lines == Lines::One || (lines == Lines::Columns && n == 1)) one_line(step, S, by, rows, n, dst);
    else if (lines == Lines::Columns) columns(step, S, by, rows, n, dst);
    else along_rows(step, S, by, rows, n, c, dst);
    stored.finish();
    return out;
}

// ---- Steps without a running value: out = f(x_0, ..., x_{N-1}) element by element, the N operands broadcast to the
// result's shape. The step says how it uses values:
//     using Value = C; using Result = Out;
//     C or bool value(const std::array<C, N>& v) const;             // f of one value of each operand
//     Out one(const std::array<C, N>& v) const;                     // the same as it is stored
//     void span(const Args<C, N>& x, uint64_t len, Out* o) const;   // len values
//     void bits(const Args<C, N>& x, uint64_t len, uint64_t* w, uint64_t b) const;  // a bool result's, from bit b of w
//     static constexpr bool kMeasured;  // a dense integer result's extremes are kept (it is often bounded again)
//     static constexpr bool kOnlyRead;  // f may be asked only of values that occur together (it reports what it sees)
//     static constexpr bool kSame;      // one operand, and the result is the value read: it is read into the result itself
//     static constexpr bool kScaled;    // span takes an operand under its factor (Args::scaled); bits always does
// (Each, below, makes one of a functor.)

// Whether the values of a step's one operand read as C are the result's bytes.
template <typename Step>
inline constexpr bool in_place_v = Step::kSame && std::is_same_v<typename Step::Value, typename Step::Result>;

// Whether a dense result of f(a) is zeros but for its diagonal (a diagonal or an identity, f(0) = +0): then `elements`
// takes storage that is zeros already and writes n values (np.eye's way: identity(3000) as uint8 7.8 ms -> 0.5).
template <typename Step>
bool zeros_beside_diagonal(const Step& step, const MatrixBase& a, Structure result) {
    if (rules::Rules<typename Step::Result>::is_bool || result != Structure::DENSE || !is_diagonal_family(a.get_structure()) ||
        a.is_subview())
        return false;  // (bits are written a row's words at a time)
    const auto f0 = step.one({typename Step::Value{}});
    const typename Step::Result z{};
    return std::memcmp(&f0, &z, sizeof(z)) == 0;
}

// An integer result's exact extremes, measured while written (one min / max per task while the
// values are in cache) and kept with the result (derived-value cache), so the next integer
// operation needs no scan. Only when value ranges are kept.
template <typename Out>
struct Bounds {
    static constexpr bool kInt = rules::Rules<Out>::is_int;
    bool on = false;
    std::atomic<bool> dropped{false};  // a piece picked from bits: not measured, nothing kept
    std::vector<Out> lo, hi;
    std::vector<char> seen;
    explicit Bounds(size_t tasks) {
        if constexpr (kInt) {
            on = derived_cache::ranges_on() && tasks > 0;
            if (on) lo.resize(tasks), hi.resize(tasks), seen.assign(tasks, 0);
        }
    }
    void add(size_t t, const Out* __restrict p, uint64_t n) {
        if constexpr (kInt) {
            if (!on || n == 0) return;
            Out l, h;
            span_extremes(p, n, l, h);
            if (!seen[t]) lo[t] = l, hi[t] = h, seen[t] = 1;
            else lo[t] = std::min(lo[t], l), hi[t] = std::max(hi[t], h);
        }
    }
    // Kept for a dense result only: a structured one also holds values it does not store (an
    // antisymmetric matrix's mirrored negatives, a triangle's zeros).
    void drop() {
        if (on) dropped.store(true, std::memory_order_relaxed);
    }
    void record(const MatrixBase& m) {
        if constexpr (kInt) {
            if (!on || dropped.load()) return;
            bool any = false;
            Out l{}, h{};
            for (size_t t = 0; t < seen.size(); ++t)
                if (seen[t]) l = any ? std::min(l, lo[t]) : lo[t], h = any ? std::max(h, hi[t]) : hi[t], any = true;
            if (!any) return;
            Extremes e;
            e.lo.kind = e.hi.kind = ReductionValue::Kind::Int;
            e.lo.i = static_cast<int128>(l);
            e.hi.i = static_cast<int128>(h);
            record_extremes(m, e);
        }
    }
};

// How the general loop splits a result: tiles of `tile` rows, each row in `spans` column spans of
// `span` columns. Tiles of rows (about 128 KB of values, at most 32 rows, at least 64 tiles where
// there are rows for them) or, for a few long rows (a vector), column spans. A dense result reads
// an operand read row by row anyway (transposed, closures) a tile of rows at a time (`bulk`: how many are).
struct Tiling {
    uint64_t tile, spans, span;
};
template <typename C, typename Out>
Tiling tiling(uint64_t rows, uint64_t n, uint64_t bulk, bool one_span) {
    uint64_t tile, spans;
    if (rows < 32 && rows * n >= (uint64_t{1} << 15)) {
        tile = 1;
        spans = std::clamp<uint64_t>(n >> 14, 1, 64);
        if (bulk) spans = 1;
        if constexpr (rules::Rules<Out>::is_bool) spans = std::max<uint64_t>(1, std::min(spans, n / 64));
    } else {
        // (A bool result: tiles of 32 rows where there are rows for them. Its rows are short, and
        // per-task costs dominated a diagonal's D != 1 at 4 rows a task.)
        constexpr uint64_t kWidth = std::is_same_v<Out, bool> ? 1 : std::max(sizeof(C), sizeof(Out));
        tile = std::clamp<uint64_t>((uint64_t{1} << 17) / (kWidth * n), 1, std::clamp<uint64_t>(rows / 64, 1, 32));
        tile = std::max<uint64_t>(tile, (uint64_t{1} << 12) / n);
        // A bulk read gathers columns of a transposed operand: 16 rows read 16 values of each
        // storage row (4 read half a cache line: A.T < B ran at 1.9x r2); one alone has room for 32 (in tiles
        // of 10, a 384 x 384 float32 symmetric write-out ran at 1.15x the packed copy's time).
        if (bulk) tile = std::max<uint64_t>(tile, std::min<uint64_t>(bulk > 1 ? 16 : 32, rows));
        spans = 1;
    }
    if (one_span) spans = 1;
    uint64_t span = (n + spans - 1) / spans;
    if constexpr (rules::Rules<Out>::is_bool) span = (span + 63) / 64 * 64;  // (tasks own whole words)
    return {tile, (n + span - 1) / span, span};
}

// The tasks in order, one at a time (an atomic counter: the workers go on into the next band while
// the sink writes the last one's rows), task(t, k, bytes): a
// bool result stored as bits (`bits`) computed as bytes into its band's rows (`bytes`, n a row:
// pieces share the words at their edges), packed into the result's words once the band is read. `whole`: a
// piece is a band (on the pool however few).
template <typename Cols, typename Task>
void by_pieces(const std::vector<access::PieceTask>& tasks, io::Bits& out, uint64_t n, bool bits, bool whole, const Cols& row_cols,
               const Task& task) {
    if (!bits) {
        std::atomic<size_t> next{0};
        const auto one = [&](size_t) {
            const size_t t = next.fetch_add(1, std::memory_order_relaxed);
            task(t, tasks[t], static_cast<bool*>(nullptr));
        };
        if (whole) ParallelForFew(tasks.size(), one);
        else ParallelFor(0, tasks.size(), one);
        return;
    }
    const core::PoolScratch<bool> band(tasks.empty() ? 0 : (tasks[0].g.i1 - tasks[0].g.i0) * n);
    for (size_t b0 = 0; b0 < tasks.size();) {
        size_t b1 = b0;
        while (b1 < tasks.size() && tasks[b1].band == tasks[b0].band) ++b1;
        const access::Region g = tasks[b0].g;
        ParallelFor(b0, b1, [&](size_t t) { task(t, tasks[t], band.get()); });
        ParallelFor(0, g.i1 - g.i0, [&](size_t r) {
            const uint64_t i = g.i0 + r;
            const auto c = row_cols(i);
            if (c.j0 >= c.j1) return;
            const bool* x = band.get() + r * n + c.j0;
            const uint64_t len = c.j1 - c.j0, words = out.words(i);
            uint64_t* w = out.get(i, 0, words);
            for (uint64_t q = 0; q < words; ++q) w[q] = pack_bytes(x + 64 * q, std::min<uint64_t>(64, len - 64 * q));
            out.put(w, i, 0, words);  // (with the row's padding)
        });
        b0 = b1;
    }
}

// A bool result's row: column j is bit j - c0 of `words`.
struct BitSink {
    uint64_t* words;  // words[w] is word w of the row (only the piece's words, from w0, are its)
    uint64_t c0, w0;
    io::Place at;
};

// Row i's bits in a bool result stored as bits (dense, or an upper triangle; its stored columns c),
// for a task writing its columns [jb, je) (jb - c.j0 a multiple of 64: tasks own whole words; a
// triangle's task the whole row, it has no column spans: it is square): the piece of the row's
// words from the result's sink, its last word cleared (io::Bits), given back by put_bits.
PYCAUSET_SCALAR_INLINE BitSink bit_sink(io::Bits& out, uint64_t i, pattern::Columns c, uint64_t jb, uint64_t je) {
    const uint64_t w0 = (std::max(jb, c.j0) - c.j0) / 64, w1 = words_of(std::min(je, c.j1) - c.j0);
    const io::Place at = out.place(i, w0, w1);
    return {out.get(at, w0), c.j0, w0, at};
}
inline void put_bits(io::Bits& out, const BitSink& s) { out.put(s.words, s.at, s.w0); }

// A kSame step's columns [j0, j1) of row i into o: the operand's own bytes where they are the result's (a copy in one
// dtype: float16 without a trip through single), else the reader's values, read into o itself. False where they take the
// step's loop (another type).
template <typename Step>
bool same_values(const Side<typename Step::Value>& S, uint64_t i, uint64_t j0, uint64_t j1, typename Step::Result* o) {
    using Out = typename Step::Result;
    if (S.m.get_data_type() == MatrixTraits<Out>::data_type)
        if (const void* p = S.r.stored_bytes(i, j0, j1)) {
            if (p != o) std::memcpy(o, p, (j1 - j0) * sizeof(Out));
            return true;
        }
    if constexpr (in_place_v<Step>) {
        if (const Out* x = S.r.segment(i, j0, j1, o); x != o) std::copy(x, x + (j1 - j0), o);
        return true;
    }
    return false;
}

// The step over columns [j, e) of row i, where no operand's piece ends: p[q] is operand q's (kValues: each is its
// values, p is null).
template <bool kValues, typename Step, typename C, size_t N, typename Out>
PYCAUSET_SCALAR_INLINE void element_run(const Step& step, const std::array<Side<C>, N>& S, const Piece<C>* p, uint64_t i, uint64_t j,
                                        uint64_t e, Out* o, std::array<Scratch<C>, N>& sc, const std::array<const C*, N>& rows,
                                        uint64_t bj, const BitSink* sink) {
    constexpr bool kBool = rules::Rules<Out>::is_bool;
    if constexpr (Step::kSame && !kBool)
        if ((kValues || p[0].mode == Mode::Values) && !rows[0] && same_values<Step>(S[0], i, j, e, o + j)) return;
    Args<C, N> x;
    for (size_t q = 0; q < N; ++q) {
        if constexpr (!kValues) {
            x.k[q] = p[q].value;
            if (p[q].mode == Mode::Const) continue;
        }
        if constexpr (rules::Rules<C>::scaled_reads && (kBool || Step::kScaled))
            if ((sink || Step::kScaled) && (kValues || p[q].mode == Mode::Values) && !rows[q] && !S[q].row_bc)
                if ((x.x[q] = S[q].r.scaled_row(i, j))) {
                    x.scale[q] = S[q].r.scale(), x.scaled |= 1u << q;
                    continue;
                }
        if constexpr (kValues) x.x[q] = rows[q] ? rows[q] + (j - bj) : S[q].r.segment(i, j, e, sc[q].a.get());
        else x.x[q] = values_of(S[q], p[q], i, j, e, sc[q].a, sc[q].sa, rows[q], bj);
    }
    if constexpr (kBool)
        if (sink) return step.bits(x, e - j, sink->words, j - sink->c0);
    step.span(x, e - j, o + j);
}

// f of the constants an operand's rows hold (its structural zero, its diagonal's one value, a clear and a set bit's),
// asked once a task and only where a row holds one.
template <typename Out>
struct Beside {
    std::optional<Out> zero, diagonal, clear, set;
};
template <typename Step, typename C, typename Out>
PYCAUSET_SCALAR_INLINE void fill_run(const Step& step, const C& k, std::optional<Out>& f, uint64_t j, uint64_t e, Out* o, const BitSink* sink) {
    if (!f) f = step.one({k});
    if constexpr (rules::Rules<Out>::is_bool)
        if (sink) {
            const uint64_t t = *f ? ~uint64_t{0} : 0;
            return pick_bits(0, sink->words, j - sink->c0, e - j, {}, {}, &t);
        }
    std::fill(o + j, o + e, *f);
}

// How every row of an operand lies under a result of class st, asked once a call: one stored run of its values (`stored`),
// or of its bits (`bits`), or that run with known zeros on either side (`zeros`), its diagonal a constant (`diagonal`, d)
// where not read in bulk.
template <typename C>
struct Lie {
    C d{};  // (before `diagonal`, whose initializer writes it)
    bool stored, bits, zeros, diagonal;
    Lie(const Side<C>& S, Structure st, bool has_diagonal)
        : stored(!S.bits && !S.row_bc && !S.col_bc), bits(S.bits && !S.row_bc && !S.col_bc && S.r.bit_storage().words),
          zeros(S.r.zeros_known() && !(st == Structure::TRIANGULAR && S.r.stores_upper(has_diagonal))), diagonal(S.r.diagonal_constant(d)) {}
    bool values_only() const { return stored && !zeros && !diagonal; }
};

// Row i of one operand whose rows are one stored run each.
template <typename Step, typename C, typename Out>
PYCAUSET_SCALAR_INLINE void stored_row(const Step& step, const std::array<Side<C>, 1>& S, const Lie<C>& lie, uint64_t i, uint64_t j0,
                                       uint64_t j1, Out* o, std::array<Scratch<C>, 1>& sc, const std::array<const C*, 1>& rows,
                                       uint64_t bj, const BitSink* sink, Beside<Out>& f) {
    constexpr const Piece<C>* kNone = nullptr;
    if (lie.zeros) {
        const auto c = S[0].r.columns(i);
        const uint64_t a = std::clamp(c.j0, j0, j1), b = std::clamp(c.j1, a, j1);
        if (j0 < a) fill_run(step, S[0].r.zero(), f.zero, j0, a, o, sink);
        if (b < j1) fill_run(step, S[0].r.zero(), f.zero, b, j1, o, sink);
        j0 = a, j1 = b;
    }
    if (lie.diagonal && !rows[0] && j0 <= i && i < j1) {
        fill_run(step, lie.d, f.diagonal, i, i + 1, o, sink);
        if (j0 < i) element_run<true>(step, S, kNone, i, j0, i, o, sc, rows, bj, sink);
        j0 = i + 1;
    }
    if (lie.bits && j0 < j1) {
        typename values::Reader<C>::BitRun run;
        S[0].r.bit_run(i, j0, run);
        if (!f.clear) f.clear = step.one({run.v0}), f.set = step.one({run.v1});
        if constexpr (rules::Rules<Out>::is_bool)
            if (sink) {
                const uint64_t t[] = {*f.clear ? ~uint64_t{0} : 0, *f.set ? ~uint64_t{0} : 0};
                return pick_bits(1, sink->words, j0 - sink->c0, j1 - j0, {run.words}, {run.bit0}, t);
            }
        return select_words(run.words, run.bit0, j1 - j0, *f.clear, *f.set, o + j0);
    }
    if (j0 < j1) element_run<true>(step, S, kNone, i, j0, j1, o, sc, rows, bj, sink);
}

// The step over row i's columns [j0, j1), cut where the nearest operand's piece ends, written to o[j] (o is the
// result row, indexed by column), or for a bool result with a sink to its bits. rows[q]: operand q's columns from bj,
// where a tile read them in bulk. Where no operand is values, the step runs once for each pair of values the bits pick
// from. Returns false when a piece was picked or filled (its values were not measured).
template <typename Step, typename C, size_t N, typename Out>
bool cut_elements(const Step& step, const std::array<Side<C>, N>& S, uint64_t i, uint64_t j0, uint64_t j1, Out* o,
                 std::array<Scratch<C>, N>& sc, const std::array<const C*, N>& rows, uint64_t bj, const BitSink* sink) {
    constexpr bool kBool = rules::Rules<Out>::is_bool;
    bool measured = true;
    for (uint64_t j = j0; j < j1;) {
        std::array<Piece<C>, N> p;
        uint64_t e = j1;
        size_t bits = 0, values = 0;
        std::array<size_t, N> at{};  // the operands that are bits
        for (size_t q = 0; q < N; ++q) {
            piece_of(S[q], i, j, j1, sc[q].a, p[q]);
            e = std::min(e, p[q].end);
            if (p[q].mode == Mode::Bits) at[bits++] = q;
            else if (p[q].mode == Mode::Values) ++values;
        }
        const uint64_t len = e - j;
        if (values == 0 && bits <= (sink ? 3u : 2u) && !(Step::kOnlyRead && bits)) {
            measured = false;
            std::array<Out, size_t{1} << N> tab;  // (the first operand's bit the highest)
            std::array<C, N> v;
            for (size_t q = 0; q < N; ++q) v[q] = p[q].value;
            for (size_t m = 0; m < size_t{1} << bits; ++m) {
                for (size_t b = 0; b < bits; ++b) v[at[b]] = (m >> (bits - 1 - b)) & 1u ? p[at[b]].run.v1 : p[at[b]].run.v0;
                tab[m] = step.one(v);
            }
            if constexpr (kBool) {
                if (sink) {
                    std::array<uint64_t, 8> t{};
                    std::array<const uint64_t*, 3> w{};
                    std::array<uint64_t, 3> b0{};
                    for (size_t m = 0; m < size_t{1} << bits; ++m) t[m] = tab[m] ? ~uint64_t{0} : 0;
                    for (size_t b = 0; b < bits; ++b) w[b] = p[at[b]].run.words, b0[b] = p[at[b]].run.bit0;
                    pick_bits(bits, sink->words, j - sink->c0, len, w, b0, t.data());
                    j = e;
                    continue;
                }
            }
            const auto& a = p[at[0]].run;
            if (bits == 0) {
                std::fill(o + j, o + e, tab[0]);
            } else if (bits == 1) {
                select_words(a.words, a.bit0, len, tab[0], tab[1], o + j);
            } else if constexpr (N > 1) {
                const auto& b = p[at[1]].run;
                pick4_words(a.words, a.bit0, b.words, b.bit0, len, tab.data(), o + j);
            }
        } else {
            element_run<false>(step, S, p.data(), i, j, e, o, sc, rows, bj, sink);
        }
        j = e;
    }
    return measured;
}

// Row i's columns [j0, j1) through the step: at once where every operand's rows are one stored run (`at_once`), else cut
// (cut_elements).
template <typename Step, typename C, size_t N, typename Out>
PYCAUSET_SCALAR_INLINE bool element_row(const Step& step, const std::array<Side<C>, N>& S, bool at_once, const Lie<C>& lie, uint64_t i,
                                        uint64_t j0, uint64_t j1, Out* o, std::array<Scratch<C>, N>& sc,
                                        const std::array<const C*, N>& rows, uint64_t bj, const BitSink* sink, Beside<Out>& beside) {
    if (!at_once) return cut_elements(step, S, i, j0, j1, o, sc, rows, bj, sink);
    if constexpr (N == 1) stored_row(step, S, lie, i, j0, j1, o, sc, rows, bj, sink, beside);
    else element_run<true>(step, S, static_cast<const Piece<C>*>(nullptr), i, j0, j1, o, sc, rows, bj, sink);
    return true;
}

// Rows [i0, i1) of a short-rowed operand as the result has them, n wide, side by side: rows_block's, one row or one
// column repeated (h x 1 values lie first in buf, then spread from the last).
template <typename C>
const C* spread_block(const Side<C>& S, Rows by, bool one_row, bool one_col, uint64_t i0, uint64_t i1, uint64_t n, C* buf) {
    const uint64_t h = i1 - i0;
    if (one_row) {
        const C* x = rows_block(S, by, 0, 1, n, buf);
        for (uint64_t r = x == buf ? 1 : 0; r < h; ++r) std::copy(x, x + n, buf + r * n);
        return buf;
    }
    const C* x = rows_block(S, by, i0, i1, one_col ? 1 : n, buf);
    if (!one_col) return x;
    for (uint64_t r = h; r-- > 0;) {
        const C v = x[r];
        std::fill(buf + r * n, buf + (r + 1) * n, v);
    }
    return buf;
}

// Rows [i0, i1) of one short-rowed operand into a dense result without a buffer: dense bits as the two results they
// pick, a kSame step's values as they are read. False where the values go through the step's loop.
template <typename Step, typename C, typename Sink>
bool short_row_values(const Step& step, const Side<C>& S, Rows by, uint64_t i0, uint64_t i1, uint64_t n, Sink& dst) {
    const uint64_t stride = S.bits ? S.r.bit_storage().stride : 0, len = (i1 - i0) * n;
    if (!stride && !Step::kSame) return false;
    auto* o = dst.flat(i0 * n, len);
    bool done = stride != 0;
    if (stride) {
        typename values::Reader<C>::BitRun r{};
        S.r.bit_run(i0, 0, r);
        const auto v0 = step.one({r.v0}), v1 = step.one({r.v1});
        for (uint64_t q = 0; q < i1 - i0; ++q) {
            if (n == 1) o[q] = r.words[q * stride] & 1u ? v1 : v0;
            else select_words(r.words + q * stride, 0, n, v0, v1, o + q * n);
        }
    } else if constexpr (in_place_v<Step>) {
        if (const C* x = rows_block(S, by, i0, i1, n, o); x != o) std::copy(x, x + len, o);
        done = true;
    } else if constexpr (Step::kSame) {
        done = true;  // (a symmetric kind's row 0 is stored whole, its others are not)
        for (uint64_t i = i0; done && i < i1; ++i) done = same_values<Step>(S, i, 0, n, o + (i - i0) * n);
    }
    if (!done) {  // (a file's piece is given back as it was taken: written by the loop)
        const core::PoolScratch<C> buf(len);
        Args<C, 1> x;
        x.x[0] = rows_block(S, by, i0, i1, n, buf.get());
        step.span(x, len, o);
    }
    dst.put_flat(o, i0 * n, len);
    return true;
}

// One operand read by mirror tiles (a transposed one, the symmetric family under a dense result) into `out`: the
// planner's pieces of a band of rows, each run stepped as the reader hands it over, no block in between (two operands
// meet in one: elements), and read into the result itself where it is their values, in memory.
template <typename Step, typename C, typename Sink, typename Cols>
void mirror_pieces(const Step& step, const Side<C>& S, const MatrixBase& out, io::Stored& stored, Sink& dst, io::Bits& words,
                   bool as_bits, const Cols& row_cols) {
    using Out = typename Step::Result;
    const uint64_t rows = out.rows(), n = out.cols();
    const access::Layout& L = S.r.layout();
    const Structure st = out.get_structure();
    const bool plain = !as_bits && st == Structure::DENSE && stored.direct();  // (a dense result in memory)
    const access::Bands bands = access::bands(L, as_bits ? 1 : sizeof(Out));  // (held for the pieces)
    stored.hold(bands);
    // Bits in memory: whole rows, in about 32 bands of 64-row blocks, each one piece as wide as the result (a piece
    // gathers 64 rows' words at a time: its scratch is a word per stored row). Pieces kWide columns wide had the workers
    // write parts of the same fresh rows: B.T.astype(float64) at n = 20,000 670 -> 310 ms. Past the memory each band
    // reads a part of every stored page: the planner's bands.
    const bool whole = plain && S.r.wide_pieces();
    const uint64_t height = whole ? std::clamp<uint64_t>(rows / 32 / 64 * 64, 64, std::max<uint64_t>(bands.rows, 64)) : bands.rows;
    const auto tasks = access::piece_tasks(L, rows, n, height, row_cols, whole ? n : access::kStrip);
    uint64_t widest = 0;
    for (const access::PieceTask& p : tasks)
        widest = std::max(widest, (access::scratch_values(L, p.g, p.p) + (p.p.mirror ? p.p.r1 - p.p.r0 : p.g.j1 - p.g.j0)) * sizeof(C));
    const uint64_t band_bytes = as_bits ? std::min(rows, height) * n : 0;
    const core::Plan held = core::Plan::loop(tasks.size(), widest,
                                             band_bytes - std::min(band_bytes, bands.claim.claimed()));
    C* place = nullptr;
    if constexpr (in_place_v<Step>)
        if (plain) place = dst.span(0, rows * n);
    by_pieces(tasks, words, n, as_bits, whole, row_cols, [&](size_t, const access::PieceTask& p, bool* band) {
        S.r.piece(p.g, p.p, [&](uint64_t i, uint64_t a, uint64_t b, const C* x) {
            const auto c = row_cols(i);
            const uint64_t j0 = std::max(a, c.j0), j1 = std::min(b, c.j1);
            if (j0 >= j1) return;
            Args<C, 1> v;
            v.x[0] = x + (j0 - a);
            if constexpr (rules::Rules<Out>::is_bool)
                if (as_bits) return step.span(v, j1 - j0, band + (i - p.g.i0) * n + j0);
            const io::Place to = dst.place(i, j0, j1, c.j0);
            Out* o = dst.get(to, j0);
            if (!place || x != place + i * n + a) step.span(v, j1 - j0, o + j0);  // (else the piece put them in place)
            dst.put(o, to, i, j0, j1);
        }, place ? place + p.g.i0 * n : nullptr);
    });
}

// A diagonal result, or a dense one of diagonals and constants (`scattered`; `zeroed`: elements').
// The n values: each operand's diagonal as a span (a diagonal's storage), or element by element; a 1 x 1 one's
// value or an identity's as a constant (read as a piece per element, D == 1 at n = 10^6 took 2.6 ms, NumPy's
// d == 1 0.36).
template <typename Step, typename C, size_t N>
void on_the_diagonal(const Step& step, const std::array<const MatrixBase*, N>& in, const std::array<Side<C>, N>& S, Args<C, N>& k,
                     std::array<bool, N>& constant, MatrixBase& out, bool scattered, bool zeroed) {
    using Out = typename Step::Result;
    const uint64_t rows = out.rows(), n = out.cols();
    io::Stored stored(out, !scattered);
    auto dst = stored.template rows<Out>();
    constexpr uint64_t kChunk = uint64_t{1} << 12;
    const uint64_t len = std::min(rows, n), chunks = (len + kChunk - 1) / kChunk, total = rows * n;
    for (size_t q = 0; q < N; ++q)
        if (!constant[q] && !S[q].row_bc && !S[q].col_bc) constant[q] = S[q].r.diagonal_constant(k.k[q]);
    // Another class's diagonal in one bulk read (an element at a time, a dense 1,000 square's took 4x as long).
    std::array<bool, N> bulk{};
    for (size_t q = 0; q < N; ++q) bulk[q] = !constant[q] && !S[q].row_bc && !S[q].col_bc && !S[q].r.reads_diagonal();
    Lazy<C> read(static_cast<uint64_t>(std::count(bulk.begin(), bulk.end(), true)) * len);
    std::array<const C*, N> diagonal{};
    for (size_t q = 0, at = 0; q < N; ++q)
        if (bulk[q]) read_diagonal(*in[q], read.get() + at), diagonal[q] = read.get() + at, at += len;
    Bounds<Out> bounds(scattered && Step::kMeasured ? chunks + 1 : 0);
    Out* const whole = scattered ? dst.span(0, total) : nullptr;
    if (scattered && total > len) {
        std::array<C, N> v = k.k;
        for (size_t q = 0; q < N; ++q)
            if (!S[q].row_bc && S[q].r.diagonal_pattern()) v[q] = S[q].r.zero();  // (a 1 x 1 diagonal is its value)
        const Out f0 = step.one(v);
        if (!zeroed) ParallelForRange(0, total, [&](size_t q0, size_t q1) { std::fill(whole + q0, whole + q1, f0); });
        bounds.add(chunks, &f0, 1);
    }
    ParallelFor(0, chunks, [&](size_t t) {
        const uint64_t i0 = t * kChunk, i1 = std::min(len, i0 + kChunk), m = i1 - i0;
        std::array<Scratch<C>, N> sc;
        std::array<Lazy<C>, N> spans;
        Lazy<Out> made(m);
        Args<C, N> x = k;
        for (size_t q = 0; q < N; ++q) {
            sc[q].resize(1, in[q]->cols()), spans[q].resize(m);
            if (bulk[q]) x.x[q] = diagonal[q] + i0;
            else if (!constant[q]) x.x[q] = diagonal_of(S[q], i0, i1, spans[q], sc[q].a, sc[q].sa);
        }
        Out* o = scattered ? made.get() : dst.span(i0, m);
        step.span(x, m, o);
        bounds.add(t, o, m);
        if (!scattered) return dst.put_span(o, i0, m);
        for (uint64_t i = i0; i < i1; ++i) whole[i * (n + 1)] = o[i - i0];
    });
    if (scattered) dst.put_span(whole, 0, total);
    stored.finish();
    bounds.record(out);
}

// Operands stored in C as plain dense rows (or constants) into such a result (`dense`, or a vector): one span of rows * n
// values. False where they are not.
template <typename Step, typename C, size_t N>
bool side_by_side(const Step& step, const std::array<const MatrixBase*, N>& in, const std::array<Side<C>, N>& S, const Args<C, N>& k,
                  const std::array<bool, N>& constant, MatrixBase& out, bool dense) {
    using Out = typename Step::Result;
    const uint64_t rows = out.rows(), n = out.cols();
    std::array<const C*, N> x{};
    bool all = true, any = false;
    for (size_t q = 0; q < N && all; ++q) {
        x[q] = S[q].row_bc || S[q].col_bc ? nullptr : S[q].r.contiguous();
        all = x[q] || constant[q], any = any || x[q];
    }
    if (!all || !any) return false;
    constexpr uint64_t kSpan = std::max<uint64_t>(32768 / sizeof(Out), 1024);
    const uint64_t total = rows * n, tasks = (total + kSpan - 1) / kSpan;
    io::Stored stored(out, true);
    auto dst = stored.template rows<Out>();
    Bounds<Out> bounds(dense && Step::kMeasured ? tasks : 0);
    flat_walk<C, N>(total, kSpan, x, in, [&](size_t t, uint64_t k0, uint64_t k1, const std::array<const C*, N>& at) {
        Out* o = dst.flat(k0, k1 - k0);
        Args<C, N> a = k;
        a.x = at;
        step.span(a, k1 - k0, o);
        bounds.add(t, o, k1 - k0);
        dst.put_flat(o, k0, k1 - k0);
    });
    stored.finish();
    bounds.record(out);
    return true;
}

// The result of one value before it is stored: a bool, the compute type C narrowed to a small integer, C's real type
// narrowed to half precision, else the stored type itself.
template <typename C, typename Out>
using value_t = std::conditional_t<std::is_same_v<Out, bool>, bool,
                std::conditional_t<std::is_same_v<Out, float16_t>, typename rules::real_of<C>::type,
                std::conditional_t<std::is_integral_v<Out> && std::is_integral_v<C>, C, Out>>>;

// Any step without a running value of one pair of types and options, its loops behind pointers, called once a span. The
// walk (elements_of) is compiled for these alone, once, in StreamWalks*.cpp: a functor compiles its span loops only.
template <typename C, typename Out, size_t N, bool kM, bool kO, bool kI>
struct AnyStep {
    using Value = C;
    using Result = Out;
    using V = value_t<C, Out>;
    static constexpr bool kMeasured = kM, kOnlyRead = kO, kSame = kI, kScaled = N == 1 && rules::Rules<C>::scaled_reads;
    const void* step;
    V (*value_of)(const void*, const std::array<C, N>&);
    Out (*one_of)(const void*, const std::array<C, N>&);
    void (*span_of)(const void*, const Args<C, N>&, uint64_t, Out*);
    void (*bits_of)(const void*, const Args<C, N>&, uint64_t, uint64_t*, uint64_t);  // (a bool result's)
    V value(const std::array<C, N>& v) const { return value_of(step, v); }
    Out one(const std::array<C, N>& v) const { return one_of(step, v); }
    void span(const Args<C, N>& x, uint64_t len, Out* o) const { span_of(step, x, len, o); }
    void bits(const Args<C, N>& x, uint64_t len, uint64_t* w, uint64_t b) const { bits_of(step, x, len, w, b); }
};

// The entry of a step without a running value: into `out`, a result the caller created (dense, an upper triangle, the
// symmetric family, a diagonal or an identity) of element type Step::Result. The call's plan is the caller's.
// `zeroed`: its storage is zeros (zeros_beside_diagonal).
template <typename Step, size_t N>
void elements_of(const Step& step, const std::array<const MatrixBase*, N>& in, MatrixBase& out, bool zeroed);

template <typename Step, size_t N>
void elements(const Step& step, const std::array<const MatrixBase*, N>& in, MatrixBase& out, bool zeroed = false) {
    using C = typename Step::Value;
    using Out = typename Step::Result;
    using Any = AnyStep<C, Out, N, Step::kMeasured, Step::kOnlyRead, Step::kSame>;
    static_assert(Step::kScaled == Any::kScaled);
    static_assert(std::is_same_v<decltype(step.value(std::declval<const std::array<C, N>&>())), typename Any::V>);
    Any any{&step, [](const void* s, const std::array<C, N>& v) { return static_cast<const Step*>(s)->value(v); },
            [](const void* s, const std::array<C, N>& v) { return static_cast<const Step*>(s)->one(v); },
            [](const void* s, const Args<C, N>& x, uint64_t len, Out* o) { static_cast<const Step*>(s)->span(x, len, o); }, nullptr};
    if constexpr (rules::Rules<Out>::is_bool)
        any.bits_of = [](const void* s, const Args<C, N>& x, uint64_t len, uint64_t* w, uint64_t b) {
            static_cast<const Step*>(s)->bits(x, len, w, b);
        };
    elements_of(any, in, out, zeroed);
}

#ifdef PYCAUSET_STREAM_WALKS  // (StreamWalks*.cpp alone: no other unit can compile the walk again)
template <typename Step, size_t N>
void elements_of(const Step& step, const std::array<const MatrixBase*, N>& in, MatrixBase& out, bool zeroed) {
    using C = typename Step::Value;
    using Out = typename Step::Result;
    constexpr bool kBool = rules::Rules<Out>::is_bool;
    const uint64_t rows = out.rows(), n = out.cols();
    const Structure st = out.get_structure();
    if (rows == 0 || n == 0) return;
    std::array<Side<C>, N> S = [&]<size_t... Q>(std::index_sequence<Q...>) {
        return std::array<Side<C>, N>{Side<C>(*in[Q], rows, n)...};
    }(std::make_index_sequence<N>{});
    Args<C, N> k;  // the 1 x 1 operands' values
    std::array<bool, N> constant;
    for (size_t q = 0; q < N; ++q) k.k[q] = S[q].k, constant[q] = S[q].row_bc && S[q].col_bc;
    if (st == Structure::IDENTITY) {  // no storage: the value is the factor
        std::array<C, N> v;
        for (size_t q = 0; q < N; ++q) {
            const core::PoolScratch<C> buf(in[q]->cols());
            v[q] = *S[q].r.segment(0, 0, 1, buf.get());
        }
        const auto value = step.value(v);
        out.set_scalar(rules::Rules<std::remove_const_t<decltype(value)>>::to_complex(value));
        return;
    }
    const bool dense = st == Structure::DENSE, flat = dense || st == Structure::VECTOR;
    // Operands that are one value off the diagonal under a dense result: that value of f, then the diagonal's.
    bool scattered = dense && !kBool, on_diagonal = false;
    for (size_t q = 0; q < N && scattered; ++q) {
        const bool d = !S[q].row_bc && !S[q].col_bc && S[q].r.diagonal_pattern();
        scattered = d || constant[q], on_diagonal = on_diagonal || d;
    }
    scattered = scattered && on_diagonal;
    if (st == Structure::DIAGONAL || scattered) return on_the_diagonal(step, in, S, k, constant, out, scattered, zeroed);
    if constexpr (!kBool)
        if (flat && side_by_side(step, in, S, k, constant, out, dense)) return;
    // Rows of at most kShortRow values go many at a time, side by side (a row at a time cost more than its values).
    // (Not where a file's rows are its storage's columns: its pages want the bands below.)
    bool narrow = (dense || (flat && !kBool)) && n <= kShortRow;
    for (const Side<C>& s : S) narrow = narrow && !(s.r.in_file() && s.r.tiles());
    // (One operand with a constant part or a bit triangle's two values is square, so few rows: f once for each of those.)
    if constexpr (N == 1) narrow = narrow && !S[0].r.zeros_known() && !S[0].r.bit_triangle();
    // Symmetric operands (and 1 x 1 ones) under a dense bool result: the result is symmetric too, so its upper triangle
    // is computed and mirrored by 64 x 64 bit block transposes (two closures' lower halves were two bit transposes:
    // X < Y at 1.5x r2). Else a closure's lower half under a dense result comes from C^T's bits (one bit transpose;
    // read a bit per element down a column it was 20x slower).
    bool mirror = kBool && dense && !narrow && rows == n;
    for (size_t q = 0; q < N; ++q)
        mirror = mirror && (constant[q] || stored_mirror(*in[q]) == Mirror::Same);
    std::array<std::unique_ptr<MatrixBase>, N> lower;
    if (dense && !mirror)
        for (size_t q = 0; q < N; ++q) lower[q] = lower_bits(S[q]);
    const bool has_diagonal = pattern::has_diagonal(out);
    // The values through one sink (io::Stored::rows; a bool result's words: io::Bits), each byte
    // once but for a mirrored result's lower half (written as zeros, then mirrored in place).
    io::Stored stored(out, !mirror);
    auto dst = stored.template rows<Out>();
    io::Bits words = stored.bits();

    const bool as_bits = kBool && (dense || st == Structure::TRIANGULAR);
    if constexpr (kBool && !Step::kOnlyRead) {
        // Two-valued operands (or 1 x 1 ones) stored in the result's own bit layout, f false on the
        // clear bits (so the rows' zero padding stays zero): one span of words, no rows.
        // (Row by row, C & D of a 256 x 256 causal pair spent its time on 256 short rows: 24 us, NumPy 3.)
        const bool tri = st == Structure::TRIANGULAR;
        const uint64_t stride = dense ? cls::expect<DenseMatrix<bool>>(out).stride_bytes() / 8 : 0;
        std::array<typename values::Reader<C>::BitStorage, N> store{};
        std::array<const uint64_t*, N> stored_words{};
        std::array<size_t, N> at{};
        size_t bits = 0;
        bool fits = as_bits;
        for (size_t q = 0; q < N && fits; ++q) {
            if (constant[q]) continue;
            if (S[q].bits) store[q] = S[q].r.bit_storage();
            const auto& s = store[q];
            fits = bits < 3 && s.words && s.triangle == tri && (tri ? s.has_diagonal == has_diagonal : s.stride == stride);
            if (fits) stored_words[q] = s.words, at[bits++] = q;
        }
        std::array<uint64_t, 8> t{};
        for (size_t m = 0; fits && m < size_t{1} << bits; ++m) {
            std::array<C, N> v = k.k;
            for (size_t b = 0; b < bits; ++b) v[at[b]] = (m >> (bits - 1 - b)) & 1u ? store[at[b]].v1 : store[at[b]].v0;
            t[m] = step.one(v) ? ~uint64_t{0} : 0;
        }
        if (fits && bits && !t[0]) {
            const uint64_t total = tri ? out.require_mapper()->get_data_size() / 8 : rows * stride;
            constexpr uint64_t kWords = uint64_t{1} << 13;
            flat_walk<uint64_t, N>(total, kWords, stored_words, in, [&](size_t, uint64_t k0, uint64_t k1, const std::array<const uint64_t*, N>& x) {
                std::array<const uint64_t*, 3> w{};
                for (size_t b = 0; b < bits; ++b) w[b] = x[at[b]];
                uint64_t* o = words.flat(k0, k1 - k0);
                pick_bits(bits, o, 0, 64 * (k1 - k0), w, {0, 0, 0}, t.data());
                words.put_flat(o, k0, k1 - k0);
            });
            stored.finish();
            return;
        }
    }

    const auto row_cols = [&](uint64_t i) { return pattern::stored_columns(st, has_diagonal, i, n); };
    const Lie<C> lie(S[0], st, has_diagonal);
    bool at_once = N == 1 ? lie.stored || (lie.bits && !Step::kOnlyRead) : lie.values_only();
    for (size_t q = 1; q < N; ++q) at_once = at_once && Lie<C>(S[q], st, has_diagonal).values_only();
    // How each operand is read: whole rows of a tile in bulk, or by the pieces of mirror tiles (a transposed dense
    // operand, or the symmetric family under a dense result), where no other operand is read in whole rows; then every
    // dense operand is read by the same blocks (catalog 567). A mirrored result reads only the upper half (j >= i): a
    // packed operand's stored rows, not its full rows, whose lower half is its stored columns, a page of every stored
    // row each (catalog 586: sum(S > 10) of a 4.2 GB int8 packed file past the memory over 150 s, 134 GB read).
    std::array<bool, N> read{};
    bool square = !mirror && !narrow;
    size_t ref = N;  // the first operand read by mirror tiles: its layout plans the pieces
    for (size_t q = 0; q < N; ++q) {
        const bool own = !S[q].row_bc && !S[q].col_bc, tiled = own && S[q].r.tiles(st);
        read[q] = dense && own && !S[q].bits && S[q].r.reads_rows(mirror ? Structure::SYMMETRIC : Structure::DENSE);
        square = square && (!read[q] || tiled);
        if (tiled && ref == N) ref = q;
    }
    square = square && ref < N;
    const auto row_scratch = [&](uint64_t width) {  // the bytes a part's Scratch may take
        uint64_t bytes = 0;
        for (size_t q = 0; q < N; ++q) bytes += scratch_bytes<C>(width, S[q].r.segments_cheap() ? width : in[q]->cols());
        return bytes;
    };
    if constexpr (N == 1)
        if (square) {
            mirror_pieces(step, S[0], out, stored, dst, words, as_bits, row_cols);
            stored.finish();
            return;
        }
    if constexpr (N > 1) if (square) {
        for (size_t q = 0; q < N; ++q) read[q] = !S[q].row_bc && !S[q].col_bc && S[q].r.blocks();
        const uint64_t blocks = static_cast<uint64_t>(std::count(read.begin(), read.end(), true));
        const access::Layout& L = S[ref].r.layout();
        const access::Bands bands = access::bands(L, as_bits ? 1 : sizeof(Out));  // (held for the pieces)
        stored.hold(bands);
        const auto tasks = access::piece_tasks(L, rows, n, bands.rows, row_cols);
        uint64_t widest = 0;
        for (const access::PieceTask& p : tasks) {
            const access::Region x = access::piece_box(L, p);
            widest = std::max(widest, blocks * (x.i1 - x.i0) * (x.j1 - x.j0) * sizeof(C) + row_scratch(x.j1 - x.j0));
        }
        const uint64_t band_bytes = as_bits ? std::min(rows, bands.rows) * n : 0;
        const core::Plan held = core::Plan::loop(tasks.size(), widest,
                                                 band_bytes - std::min(band_bytes, bands.claim.claimed()));
        Bounds<Out> bounds(dense && Step::kMeasured ? tasks.size() : 0);
        by_pieces(tasks, words, n, as_bits, false, row_cols, [&](size_t t, const access::PieceTask& p, bool* band) {
            std::array<io::BandAsk, N> asks;
            for (size_t q = 0; q < N; ++q)
                if (read[q]) asks[q] = access::ask_task(S[q].r.layout(), tasks, t);
            const access::Region x = access::piece_box(L, p);
            const uint64_t w = x.j1 - x.j0, h = x.i1 - x.i0;
            std::array<Scratch<C>, N> sc;
            Beside<Out> beside;
            const core::PoolScratch<C> buf(blocks * h * w);
            std::array<C*, N> box{};
            for (size_t q = 0, at = 0; q < N; ++q) {
                sc[q].resize(w, S[q].r.segments_cheap() ? w : in[q]->cols());
                if (!read[q]) continue;
                box[q] = buf.get() + at, at += h * w;
                S[q].r.block(x.i0, x.i1, x.j0, x.j1, box[q]);
            }
            for (uint64_t i = x.i0; i < x.i1; ++i) {
                const auto c = row_cols(i);
                const auto pc = access::piece_cols(L, p, i);  // (another type than c's)
                const uint64_t j0 = std::max(c.j0, pc.j0), j1 = std::min(c.j1, pc.j1);
                if (j0 >= j1) continue;
                std::array<const C*, N> at{};
                for (size_t q = 0; q < N; ++q)
                    if (box[q]) at[q] = box[q] + (i - x.i0) * w;
                if constexpr (kBool) {
                    if (as_bits) {
                        element_row(step, S, at_once, lie, i, j0, j1, band + (i - p.g.i0) * n, sc, at, x.j0, nullptr, beside);
                        continue;
                    }
                }
                const io::Place to = dst.place(i, j0, j1, c.j0);
                Out* o = dst.get(to, j0);
                if (element_row(step, S, at_once, lie, i, j0, j1, o, sc, at, x.j0, nullptr, beside)) bounds.add(t, o + j0, j1 - j0);
                else bounds.drop();
                dst.put(o, to, i, j0, j1);
            }
        });
        stored.finish();
        bounds.record(out);
        return;
    }

    const Tiling tl = tiling<C, Out>(rows, n, static_cast<uint64_t>(std::count(read.begin(), read.end(), true)), mirror);
    const uint64_t tile = tl.tile, spans = tl.spans, span = tl.span, tiles = (rows + tile - 1) / tile;
    Bounds<Out> bounds(dense && Step::kMeasured ? tiles * spans : 0);
    std::array<bool, N> one_row{}, one_col{};
    std::array<Rows, N> by{};
    if (narrow)
        for (size_t q = 0; q < N; ++q) {  // (each operand in its own shape: spread_block spreads it)
            one_row[q] = S[q].row_bc, one_col[q] = S[q].col_bc;
            S[q].row_bc = S[q].col_bc = false, S[q].bits = S[q].r.two_valued();
            by[q] = rows_by(S[q]);
        }
    const uint64_t blocks = narrow ? N : static_cast<uint64_t>(std::count(read.begin(), read.end(), true));
    const core::Plan held = core::Plan::loop(tiles * spans,
                                             blocks * tile * n * sizeof(C) + (narrow ? (kBool ? tile * n : 0) : row_scratch(span)));
    const auto short_rows = [&](size_t t) {
        const uint64_t i0 = t * tile, i1 = std::min(rows, i0 + tile), len = (i1 - i0) * n;
        if constexpr (N == 1 && !kBool)
            if (short_row_values(step, S[0], by[0], i0, i1, n, dst)) return;
        const core::PoolScratch<C> buf(N * len);
        Args<C, N> x = k;
        for (size_t q = 0; q < N; ++q)
            if (!constant[q]) x.x[q] = spread_block(S[q], by[q], one_row[q], one_col[q], i0, i1, n, buf.get() + q * len);
        if constexpr (kBool) {
            const core::PoolScratch<bool> bytes(len);
            step.span(x, len, bytes.get());
            const uint64_t stride = cls::expect<DenseMatrix<bool>>(out).stride_bytes() / 8;
            uint64_t* w = words.flat(i0 * stride, (i1 - i0) * stride);
            std::fill(w, w + (i1 - i0) * stride, uint64_t{0});
            for (uint64_t r = 0; r < i1 - i0; ++r) w[r * stride] = pack_bytes(bytes.get() + r * n, n);
            words.put_flat(w, i0 * stride, (i1 - i0) * stride);
        } else {
            Out* o = dst.flat(i0 * n, len);
            step.span(x, len, o);
            bounds.add(t, o, len);
            dst.put_flat(o, i0 * n, len);
        }
    };
    const auto long_rows = [&](size_t t) {
        const uint64_t i0 = (t / spans) * tile, i1 = std::min(rows, i0 + tile);
        const uint64_t jb = (t % spans) * span, je = std::min(n, jb + span);
        if constexpr (in_place_v<Step>)
            if (read[0]) {  // (whole rows of a dense result)
                Out* o = dst.span(i0, (i1 - i0) * n);
                S[0].r.rows(i0, i1, o);
                return dst.put_span(o, i0, (i1 - i0) * n);
            }
        std::array<Scratch<C>, N> sc;
        Beside<Out> beside;
        const core::PoolScratch<C> buf(blocks * (i1 - i0) * n);
        std::array<C*, N> box{};
        for (size_t q = 0, at = 0; q < N; ++q) {
            sc[q].resize(je - jb, S[q].r.segments_cheap() ? je - jb : in[q]->cols());
            if (!read[q]) continue;
            box[q] = buf.get() + at, at += (i1 - i0) * n;
            S[q].r.rows(i0, i1, box[q]);
        }
        for (uint64_t i = i0; i < i1; ++i) {
            const auto c = row_cols(i);
            const uint64_t j0 = std::max(mirror ? i : c.j0, jb), j1 = std::min(c.j1, je);
            if (j0 >= j1) continue;
            std::array<const C*, N> at{};
            for (size_t q = 0; q < N; ++q)
                if (box[q]) at[q] = box[q] + (i - i0) * n;
            if constexpr (kBool) {
                if (as_bits) {
                    const BitSink sink = bit_sink(words, i, c, jb, je);
                    if (mirror) std::fill(sink.words, sink.words + i / 64 + 1, uint64_t{0});  // (the lower part: mirrored below; one span: the row)
                    element_row(step, S, at_once, lie, i, j0, j1, static_cast<bool*>(nullptr), sc, at, 0, &sink, beside);
                    put_bits(words, sink);
                    continue;
                }
            }
            const io::Place to = dst.place(i, j0, j1, c.j0);
            Out* o = dst.get(to, j0);  // o[j] is (i, j)
            if (element_row(step, S, at_once, lie, i, j0, j1, o, sc, at, 0, nullptr, beside)) bounds.add(t, o + j0, j1 - j0);
            else bounds.drop();
            dst.put(o, to, i, j0, j1);
        }
    };
    // The tiles in bands the stored-rows source holds (ONE_READ_PATH.md).
    const auto band = [&](uint64_t t0, uint64_t t1) {
        if (narrow) ParallelFor(t0, t1, short_rows);
        else ParallelFor(t0 * spans, t1 * spans, long_rows);
        core::long_run_check_interrupt();
    };
    [&]<size_t... Q>(std::index_sequence<Q...>) { values::walk_bands(rows, tile, band, S[Q].r...); }(std::make_index_sequence<N>{});
    if constexpr (kBool)
        if (mirror) {  // (its sink is the storage's own bytes: io::Stored::direct)
            const uint64_t stride = cls::expect<DenseMatrix<bool>>(out).stride_bytes() / 8;
            mirror_upper_bits(words.flat(0, n * stride), stride, n, [](size_t count, auto&& g) { ParallelFor(0, count, g); });
        }
    stored.finish();
    bounds.record(out);
}
#endif  // PYCAUSET_STREAM_WALKS

// ---- A functor as a step without a running value (Each), for one operand (the
// map family) as for two and three (the zip family): the span loops, one a combination of values and constants, and the
// types they are compiled for. The functor is a template argument of these loops only.
//
// A functor is a struct with
//     template <typename C> static constexpr bool accepts;   // the compute types it has a loop for
//     template <typename C> R operator()(C x, ...) const;     // one argument an operand; R is C, C's real type, or bool
// and says what else holds for it:
//     static constexpr bool kPredicate;  // two operands, a bool result (a comparison)
//     static constexpr bool kNoBounds;   // its results are rarely bounded again (& | ^): no min / max pass
//     static constexpr bool kOnlyRead;   // it reports what it sees (an overflow): never asked of a pair not there
//     static constexpr bool kSame;       // one operand: the result is the value itself (a conversion)
//     using Stored = std::tuple<...>;    // the result types of its loop, where not stored_types
// The result is stored as R, or narrowed (half precision from single or double, the narrow integer dtypes from their
// compute dtype: the callers' value bounds make every value fit).

// An operand of a span loop: values (a span), a constant, or a real dense row's storage under its
// factor (Reader::scaled_row: the value C(double(x) * s), applied here instead of through a buffer).
enum class Operand { Span, Const, Scaled };
template <Operand M, typename C>
PYCAUSET_SCALAR_INLINE C operand_at(const C* p, C k, double s, uint64_t q) {
    if constexpr (M == Operand::Const) return k;
    else if constexpr (M == Operand::Scaled) return static_cast<C>(static_cast<double>(p[q]) * s);
    else return p[q];
}

template <typename Out>
inline constexpr bool is_half_v = std::is_same_v<Out, float16_t>;

// `len` computed values as half precision, in bulk (F16C). A double precision value is narrowed to single rounding to odd
// first, so the half is rounded once (float16_t's own rule).
inline constexpr uint64_t kHalfChunk = 512;
template <typename R>
PYCAUSET_SCALAR_INLINE void to_halves(const R* v, float16_t* o, uint64_t len) {
    using Real = typename rules::Rules<R>::Real;
    constexpr uint64_t per = sizeof(R) / sizeof(Real);
    const Real* x = reinterpret_cast<const Real*>(v);
    if constexpr (sizeof(Real) > sizeof(float)) {
        float narrow[per * kHalfChunk];
        for (uint64_t k = 0; k < per * len; ++k) narrow[k] = detail::double_to_float_round_odd(x[k]);
        cpu_detail::floats_to_halves(narrow, reinterpret_cast<uint16_t*>(o), per * len);
    } else {
        cpu_detail::floats_to_halves(x, reinterpret_cast<uint16_t*>(o), per * len);
    }
}

// One computed value as Out (half precision through the bulk conversion, as every other value).
template <typename Out, typename R>
Out narrow1(const R& v) {
    if constexpr (is_half_v<Out>) {
        Out o[8]{};  // (room for a full vector store: GCC 15 sees the bulk loop's and warns on one element)
        to_halves(&v, o, 1);
        return o[0];
    } else {
        return static_cast<Out>(v);
    }
}

// The modes of N operands as one number, the template argument of a loop: a digit (Operand) each, the first the lowest.
constexpr unsigned mode_base(bool scaled) { return scaled ? 3u : 2u; }
constexpr Operand mode_at(unsigned modes, unsigned base, size_t q) {
    for (; q > 0; --q) modes /= base;
    return static_cast<Operand>(modes % base);
}
constexpr unsigned all_modes(unsigned base, size_t n) {  // base^n
    unsigned m = 1;
    for (; n > 0; --n) m *= base;
    return m;
}
constexpr unsigned const_modes(unsigned base, size_t n) {  // every operand a constant
    return static_cast<unsigned>(Operand::Const) * (all_modes(base, n) - 1) / (base - 1);
}
constexpr bool all_const(unsigned modes, unsigned base, size_t n) {
    for (size_t q = 0; q < n; ++q)
        if (mode_at(modes, base, q) != Operand::Const) return false;
    return true;
}

// o[k] = g(x_0[k], ..., x_{N-1}[k]) for k < len, stored as Out.
template <unsigned M, unsigned Base, typename C, typename Out, typename F, size_t N, size_t... Q>
PYCAUSET_SCALAR_INLINE void span_body(const Args<C, N>& a, Out* __restrict o, uint64_t len, const F& f, std::index_sequence<Q...>) {
    // Local copies: an int8 / uint8 store may alias anything, so through the references every store
    // would reload the functor's fields and the loop would not vectorize.
    const F g = f;
    const C* const x[] = {a.x[Q]...};  // (each by itself: a copy of the array waits for its stores, as in piece_of)
    const C c[] = {a.k[Q]...};
    const double s[] = {a.scale[Q]...};
    if constexpr (is_half_v<Out>) {
        decltype(g(c[Q]...)) tmp[kHalfChunk];
        for (uint64_t k0 = 0; k0 < len; k0 += kHalfChunk) {
            const uint64_t m = std::min(kHalfChunk, len - k0);
            for (uint64_t k = 0; k < m; ++k) tmp[k] = g(operand_at<mode_at(M, Base, Q)>(x[Q], c[Q], s[Q], k0 + k)...);
            to_halves(tmp, o + k0, m);
        }
    } else {
        for (uint64_t k = 0; k < len; ++k) o[k] = static_cast<Out>(g(operand_at<mode_at(M, Base, Q)>(x[Q], c[Q], s[Q], k)...));
    }
}
// (noinline: inlined into the walk of the rows, its loops spilled registers: int64 ** 3 took 2.3 instructions more a value.)
template <unsigned M, unsigned Base, typename C, typename Out, typename F, size_t N>
PYCAUSET_NOINLINE void span_loop(const Args<C, N>& a, Out* o, uint64_t len, const F& f) {
    span_body<M, Base>(a, o, len, f, std::make_index_sequence<N>{});
}
#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
// The loop of float / double spans compiled for AVX2 (no FMA: the same roundings), chosen at
// run time (cpu_has_avx2): four doubles a step where the baseline build does two (v / w of 2^22
// ran 5-10% behind r2's AVX2 element-wise kernels).
template <typename C, typename F, size_t N>
__attribute__((target("avx2"))) void span_loop_avx2(const Args<C, N>& a, C* o, uint64_t len, const F& f) {
    span_body<0, 2>(a, o, len, f, std::make_index_sequence<N>{});
}
#endif
template <unsigned M, unsigned Base, typename C, typename Out, typename F, size_t N>
void pick_span(unsigned modes, const Args<C, N>& a, Out* o, uint64_t len, const F& f) {
    if constexpr (all_const(M, Base, N)) {  // (every operand a constant: Each::span fills)
        if constexpr (M + 1 < all_modes(Base, N)) return pick_span<M + 1, Base>(modes, a, o, len, f);
    } else {
        if constexpr (M + 1 < all_modes(Base, N))
            if (modes != M) return pick_span<M + 1, Base>(modes, a, o, len, f);
        span_loop<M, Base>(a, o, len, f);
    }
}

// The same into bits [b, b + len) of w, a word at a time: 64 results as bytes (a loop the compiler vectorizes)
// packed into the word.
template <unsigned M, unsigned Base, typename C, typename F, size_t N, size_t... Q>
void bits_loop(const Args<C, N>& a, uint64_t* w, uint64_t b, uint64_t len, const F& f, std::index_sequence<Q...>) {
    const F g = f;
    const C* const x[] = {a.x[Q]...};  // (each by itself: a copy of the array waits for its stores, as in piece_of)
    const C c[] = {a.k[Q]...};
    const double s[] = {a.scale[Q]...};
    alignas(64) bool t[64];
    for (uint64_t k = 0; k < len;) {
        const uint64_t m = std::min(len - k, 64 - (b + k) % 64);
        if (m < 64) {
            for (uint64_t q = 0; q < m; ++q) t[q] = g(operand_at<mode_at(M, Base, Q)>(x[Q], c[Q], s[Q], k + q)...);
            store_bits(w, b + k, m, pack_bytes(t, m));
            k += m;
        }
        for (; k + 64 <= len && (b + k) % 64 == 0; k += 64) {  // whole words (a fixed trip count: vectorized)
            for (uint64_t q = 0; q < 64; ++q) t[q] = g(operand_at<mode_at(M, Base, Q)>(x[Q], c[Q], s[Q], k + q)...);
            w[(b + k) / 64] = pack_bytes(t, 64);
        }
    }
}
template <unsigned M, unsigned Base, typename C, typename F, size_t N>
void pick_bits_loop(unsigned modes, const Args<C, N>& a, uint64_t* w, uint64_t b, uint64_t len, const F& f) {
    if constexpr (all_const(M, Base, N)) {
        if constexpr (M + 1 < all_modes(Base, N)) return pick_bits_loop<M + 1, Base>(modes, a, w, b, len, f);
    } else {
        if constexpr (M + 1 < all_modes(Base, N))
            if (modes != M) return pick_bits_loop<M + 1, Base>(modes, a, w, b, len, f);
        bits_loop<M, Base>(a, w, b, len, f, std::make_index_sequence<N>{});
    }
}

// The operands' modes as the number the loops are picked by (scaled ones where Base has a digit for them).
template <unsigned Base, typename C, size_t N>
unsigned modes_of(const Args<C, N>& a) {
    unsigned modes = 0;
    for (size_t q = N; q-- > 0;)
        modes = modes * Base + static_cast<unsigned>(!a.x[q] ? Operand::Const : (a.scaled >> q) & 1u ? Operand::Scaled : Operand::Span);
    return modes;
}

// The functor F as a step of the once-through loop: N operands read in C, the result stored as Out.
template <typename C, typename Out, size_t N, typename F>
struct Each {
    using Value = C;
    using Result = Out;
    // (Of one operand: a scalar operation has the extremes from its operand's, without a pass.)
    static constexpr bool kMeasured = N > 1 && !requires { F::kNoBounds; };
    static constexpr bool kOnlyRead = requires { F::kOnlyRead; };
    static constexpr bool kSame = requires { F::kSame; };
    // (Of one operand: one loop more. Of N there would be 3^N.)
    static constexpr bool kScaled = N == 1 && rules::Rules<C>::scaled_reads;
    F f;
    bool avx2 = cpu_detail::cpu_has_avx2();  // (asked once a call, not once a span)
    auto value(const std::array<C, N>& v) const { return std::apply(f, v); }
    Out one(const std::array<C, N>& v) const { return narrow1<Out>(value(v)); }
    PYCAUSET_SCALAR_INLINE void span(const Args<C, N>& a, uint64_t len, Out* o) const {
        constexpr unsigned kBase = mode_base(kScaled);
        const unsigned modes = modes_of<kBase>(a);
        if (modes == const_modes(kBase, N)) {
            std::fill(o, o + len, one(a.k));
            return;
        }
#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
        if constexpr (rules::Rules<C>::is_real && std::is_same_v<Out, C>)
            if (modes == 0 && avx2) return span_loop_avx2(a, o, len, f);
#endif
        pick_span<0, kBase>(modes, a, o, len, f);
    }
    void bits(const Args<C, N>& a, uint64_t len, uint64_t* w, uint64_t b) const {
        constexpr unsigned kBase = mode_base(rules::Rules<C>::scaled_reads);
        pick_bits_loop<0, kBase>(modes_of<kBase>(a), a, w, b, len, f);
    }
};

// The types a functor's results are stored as (what promotion::compute_dtype_for computes in C, read backwards): of N
// operands by the arithmetic rule, of one, whose result may be of another type than C, by any.
template <typename C, size_t N, typename F>
auto stored_types() {
    using promotion::Compute;
    if constexpr (requires { F::kPredicate; }) return static_cast<std::tuple<bool>*>(nullptr);
    else if constexpr (requires { typename F::Stored; }) return static_cast<typename F::Stored*>(nullptr);
    else if constexpr (N > 1) return static_cast<stored_as<C, Compute::Arithmetic>*>(nullptr);
    else return static_cast<stored_as<decltype(std::declval<const F&>()(C{})), Compute::Arithmetic, Compute::Mixed, Compute::Math, Compute::Convert>*>(nullptr);
}
template <typename C, typename Go, typename... Outs>
void in_stored(DataType d, const Go& go, std::tuple<Outs...>*) {
    const bool done = visit_dtype_in<Outs...>(d, [&](auto tag) { go.template operator()<C, typename decltype(tag)::type>(); });
    if (!done) throw std::logic_error(std::string("element-wise: no result type ") + dtype_name(d) + " for this compute type");
}
// go<C, Out>() for a functor F of N operands computed in `compute` and stored as `result`.
template <size_t N, typename F, typename Go>
void in_types(DataType compute, DataType result, const Go& go) {
    visit_dtype(compute, [&](auto ct) {
        using K = typename decltype(ct)::type;
        if constexpr (!values::is_compute_v<K>) {
            throw std::logic_error(std::string("element-wise: ") + dtype_name(compute) + " is not a compute type");
        } else if constexpr (!F::template accepts<K>) {
            throw std::logic_error(std::string("element-wise: the operation has no loop for ") + dtype_name(compute));
        } else {
            in_stored<K>(result, go, stored_types<K, N, F>());
        }
    });
}

// The running values of lines [q0, q1) begun in a walk's scratch, by the part that uses them. (All blocks' lie in one
// pool block: a vector a block was new pages every call on Windows, 3,000 faults for var(axis=0) of a 4,000 triangle.)
template <typename Step, typename St = typename Step::State>
St* begin_lines(const Step& step, St* to, uint64_t q0, uint64_t q1) {
    for (uint64_t q = q0; q < q1; ++q) std::construct_at(to + (q - q0), step.begin(q));
    return to;
}

// `count` values and room behind them, so that the next part's in the same block share no cache line with them (nor
// the pair of lines read together): max down a 1M x 1 matrix was 2.8 times slower with its 64 parts' lanes side by side.
template <typename T>
constexpr uint64_t apart(uint64_t count) {
    return count + 128 / sizeof(T) + 1;
}

// Merged parts, fixed by the shape alone, as a balanced tree in order (pairwise: a long float sum keeps
// its accuracy, and no value depends on the thread count).
template <typename St>
St merge_parts(const std::vector<St>& part, size_t lo, size_t hi) {
    if (hi - lo == 1) return part[lo];
    const size_t mid = lo + (hi - lo) / 2;
    St left = merge_parts(part, lo, mid);
    left.merge(merge_parts(part, mid, hi));
    return left;
}

// The parts of one line through all the rows: tiles of `tile` rows, each row in `spans` column spans of
// `span` columns. At least kPartCost values a part (bits count a 32nd: a popcount), at most 64 of them; a
// few long rows (a vector) cut into column spans instead.
inline constexpr uint64_t kPartCost = uint64_t{1} << 12;
struct Parts {
    uint64_t tile, spans, span, tiles;
};
inline Parts parts_of(uint64_t rows, uint64_t n, bool bits) {
    const uint64_t row_cost = bits ? (n + 31) / 32 : n;
    const uint64_t target = std::max<uint64_t>(kPartCost, rows * row_cost / 64);
    uint64_t tile = std::clamp<uint64_t>(target / std::max<uint64_t>(row_cost, 1), 1, rows), spans = 1;
    if (rows < 32 && rows * row_cost >= 2 * target) spans = std::clamp<uint64_t>(row_cost / target, 1, 64), tile = 1;
    uint64_t span = (n + spans - 1) / spans;
    span = (span + 63) / 64 * 64;
    spans = (n + span - 1) / span;
    return {tile, spans, span, (rows + tile - 1) / tile};
}

// One line whose values lie side by side (stored, before a real factor `scale`, or made: a pending
// result's rows): parts of a 256th, 64 KB to 4 MB (a piece of a file, at most 64 MB, then holds many for the
// pool), walked through the stored-rows source. Stops once a part is done (not with positions: a
// later part's answer must not hide an earlier one).
template <typename Step, typename C>
typename Step::State flat_total(const Step& step, uint64_t total, const C* flat, const MatrixBase* stored,
                                const io::MadeRows& made, const double* scale = nullptr) {
    using St = typename Step::State;
    const uint64_t chunk = std::max<uint64_t>((uint64_t{1} << 16) / sizeof(C),
                                              std::min<uint64_t>((total + 255) / 256, io::kScanPieceBytes / sizeof(C)));
    const uint64_t parts = (total + chunk - 1) / chunk;  // (256 up to 1 GB, then one per scan piece)
    std::vector<St> part(parts, step.begin(0));
    const std::optional<core::ReadRoute> route = io::explicit_route(stored, flat);  // (a file that does not stay in memory)
    io::Pieces pieces = flat_pieces(total, chunk, sizeof(C), made.make || route);
    std::atomic<bool> stop{false};
    io::StoredRows(io::pitched_rows(flat, total, sizeof(C), route.has_value()), std::move(pieces), io::Passes::once, made,
                   route ? &*route : nullptr)
        .for_each_while([&](const io::RowPiece& q) {
            const uint64_t c0 = q.r0 / chunk;
            ParallelForFew((q.r1 + chunk - 1) / chunk - c0, [&](size_t i) {  // (a piece may hold a few parts)
                if (stop.load(std::memory_order_relaxed)) return;
                St& st = part[c0 + i];
                const uint64_t k0 = (c0 + i) * chunk, len = std::min(total, k0 + chunk) - k0;
                const C* x = reinterpret_cast<const C*>(q.data) + (k0 - q.r0);
                at(st, k0);
                bool taken = false;
                if constexpr (rules::Rules<C>::scaled_reads)
                    if (scale) st.scaled(x, len, *scale, Mirror::None), taken = true;
                if (!taken) st.values(x, len, Mirror::None);
                if (!positions_v<St> && st.done()) stop.store(true, std::memory_order_relaxed);
            });
            return !stop.load(std::memory_order_relaxed);
        });
    return merge_parts(part, 0, part.size());
}

// One line through a pending element-wise result whose rows its operands give (elementwise_rows): the
// rows made a panel at a time and stepped as the stored result's would be (the same parts and calls: the
// same digits), nothing n x n written (catalog 574). Dense, a symmetric kind (its upper half) or an upper
// triangle; none where the stored result would be read otherwise. (No reader: it would compute the result.)
template <typename Step, typename C = typename Step::Value>
std::optional<typename Step::State> made_total(const Step& step, const ElementwiseRows& src, const MatrixBase& a) {
    using St = typename Step::State;
    const uint64_t rows = a.rows(), n = a.cols();
    const Structure s = a.get_structure();
    if (positions_v<St> || src.dtype != MatrixTraits<C>::data_type || a.is_transposed() || a.is_subview() ||
        a.is_conjugated() || a.get_scalar() != std::complex<double>(1.0, 0.0))
        return std::nullopt;
    if (s == Structure::DENSE) return flat_total(step, rows * n, static_cast<const C*>(nullptr), nullptr, made_rows(src));
    Mirror m = half_mirror<St>(a);
    const bool upper = m != Mirror::None;
    if (!St::kCounts && m == Mirror::Same) m = Mirror::None;
    const Parts pt = parts_of(rows, n, false);
    if ((!upper && s != Structure::TRIANGULAR) || rows != n || pt.spans != 1) return std::nullopt;
    const auto& tri = cls::expect<TriangularMatrixBase>(a);
    const bool diag = s != Structure::TRIANGULAR || tri.has_diagonal();
    const access::Layout L = access::packed_layout(tri, sizeof(C), nullptr, src.bytes, false);  // (rows made: no base)
    io::Pieces pieces{{0}};  // panels of whole parts, about 64 MB of stored rows each
    for (uint64_t t = 1; t < pt.tiles; ++t)
        if (L.offset(t * pt.tile) - L.offset(pieces.starts.back()) >= io::kStreamPieceBytes) pieces.starts.push_back(t * pt.tile);
    pieces.starts.push_back(rows);
    std::vector<St> part(pt.tiles, step.begin(0));
    io::StoredRows(L, std::move(pieces), io::Passes::once, made_rows(src)).for_each([&](const io::RowPiece& q) {
        ParallelFor(q.r0 / pt.tile, (q.r1 + pt.tile - 1) / pt.tile, [&](size_t t) {
            St st = step.begin(0);
            for (uint64_t i = t * pt.tile; i < std::min(rows, (t + 1) * pt.tile); ++i) {
                const C* x = reinterpret_cast<const C*>(q.data + (L.offset(i) - L.offset(q.r0)));
                const uint64_t j0 = diag ? i : i + 1;  // the row's first stored column
                if (!upper && j0 > 0) st.repeat(C(0), std::min(j0, n), Mirror::None);
                const uint64_t own = upper && m != Mirror::None ? 1 : n - std::min(j0, n);  // (the diagonal stands for itself)
                if (own) st.values(x, own, Mirror::None);
                if (j0 + own < n) st.values(x + own, n - j0 - own, m);
            }
            part[t] = st;
        });
    });
    return merge_parts(part, 0, part.size());
}

// The rows of a dense file past the memory for parts that are walked side by side, each by its own cursor of
// the stored-rows source (the next piece read while this one is stepped), the values from the piece. A
// band walk (values::walk_bands) holds a 32nd of the operand, two such parts: one or two threads. `on`
// false for anything else (`allowed`: what the caller reads the operand by allows it).
template <typename C>
struct PartRows {
    const Side<C>& S;
    uint64_t n;
    bool on = false;
    access::Layout stored;
    core::ReadRoute route;
    PartRows(const MatrixBase& a, const Side<C>& s, bool allowed) : S(s), n(a.cols()) {
        bool dense = allowed && !S.bits && S.r.reads_stored();
        if constexpr (rules::Rules<C>::scaled_reads) dense = dense && !S.r.scaled_row(0, 0);
        const auto L = dense ? io::dense_file_rows(a) : std::nullopt;
        if (!L) return;
        const std::optional<io::Walk> walk = io::walk_of(a, *L);
        if ((on = walk.has_value())) stored = *L, route = walk->route;
    }
    // Rows [i0, i1) in pieces of whole groups of `step` rows from i0: f(r0, r1, x) while it returns true.
    template <typename F>
    void rows(uint64_t i0, uint64_t i1, uint64_t step, F&& f) const {
        const uint64_t per = piece_rows(step);
        io::Pieces pieces{{i0}};
        for (uint64_t r = i0; r < i1;) pieces.starts.push_back(r = std::min(i1, r + per));
        const io::StoredRows rs(stored, std::move(pieces), io::Passes::once);
        io::StoredRows::Cursor cur(rs, route);
        for (size_t p = 0; p < rs.pieces(); ++p) {
            const io::RowPiece q = cur.get(p);
            if (p + 1 < rs.pieces()) cur.prefetch(p + 1);
            const core::PoolScratch<C> buf((q.r1 - q.r0) * n);
            if (!f(q.r0, q.r1, S.r.from_stored(q.r0, q.r1, q.data, buf.get()))) return;
        }
    }
    uint64_t piece_rows(uint64_t step) const {
        return std::max<uint64_t>(1, io::kScanPieceBytes / (step * stored.stride)) * step;
    }
    // (The cursor's two buffers, and the values where they are not read in place.)
    uint64_t scratch_bytes(uint64_t step) const { return on ? piece_rows(step) * (n * sizeof(C) + 2 * stored.stride) : 0; }
};

// The same for a packed kind's stored rows, or bits', past the memory: a part holds its pieces through a reader of its
// own. In the bands of values::walk_bands (whole parts) one or two parts were in memory at a time, so past 4 GB a
// part was the piece: 498 MB of buffers for an 8.5 GB triangle. Two parts at a time with pieces of 32 MB, each piece
// read in slices side by side, hold 128 MB and read as fast; four parts with 4, 16 and 32 MB took 1.3, 1.05 and 1.05
// times as long, and one stream of 64 MB 1.2 (the buffers do not grow with the threads: the disk is the limit).
template <typename C>
struct PackedRows {
    static constexpr uint64_t kSide = 2;  // (parts side by side: ParallelForFew's `most`)
    const MatrixBase& a;
    const access::Layout& L;
    uint64_t piece = 0;
    std::optional<core::ReadRoute> route;
    PackedRows(const MatrixBase& m, const Side<C>& S, bool allowed) : a(m), L(S.r.band_layout()) {
        if (allowed && L.stored_rows() == a.rows()) route = S.r.band_route();
        if (route) piece = std::min(io::kStreamPieceBytes / kSide, route->size / 32);
        if (piece < io::kScanPieceBytes / 2) route.reset();  // (a small file: the band walk)
    }
    // Rows [i0, i1) in pieces: f(X, r0, r1) while it returns true, X the operand with those rows held.
    template <typename F>
    void rows(uint64_t i0, uint64_t i1, F&& f) const {
        const Side<C> mine(a, a.rows(), a.cols());
        access::Layout held;
        io::StoredRows(L, io::pieces_by_bytes(L, i0, i1, 1, piece), io::Passes::once, io::MadeRows{}, &*route)
            .for_each_while([&](const io::RowPiece& q) {
                held = L.rebased(q.data, q.r0);
                mine.r.hold(&held);
                return f(mine, q.r0, q.r1);
            });
    }
};

// One line through all the rows, in parts (parts_of) stepped side by side: a symmetric kind by its stored half.
template <typename Step, typename C>
typename Step::State one_total(const Step& step, const MatrixBase& a, Side<C>& S) {
    using St = typename Step::State;
    const uint64_t rows = a.rows(), n = a.cols();
    // (m: what each off-diagonal element stands for; to a step that asks only which values occur, a symmetric
    // matrix's upper half holds them all.)
    Mirror m = half_mirror<St>(a);
    const bool upper = m != Mirror::None;
    if (!St::kCounts && m == Mirror::Same) m = Mirror::None;
    const std::unique_ptr<MatrixBase> lower = upper ? nullptr : lower_bits(S);  // (a closure in full rows)
    const Rows by = upper ? Rows::Single : rows_by(S);
    const Parts pt = parts_of(rows, n, S.bits);
    const uint64_t parts = pt.tiles * pt.spans, width = S.r.segments_cheap() ? pt.span : n;
    std::vector<St> part(parts, step.begin(0));
    // Done, or every value a two-valued operand can take is in. (A mirror's positions come out of C order: a
    // part's first nan is not the first.)
    constexpr bool kPlaced = positions_v<St>;
    const bool in_order = !(kPlaced && m != Mirror::None);
    C vals[6];
    const int nv = St::kCounts || !in_order ? 0 : S.r.value_set(vals);
    const auto finished = [&](const St& st) {
        if (st.done()) return in_order;
        for (int q = 0; q < nv; ++q)
            if (!st.covers(vals[q])) return false;
        return nv > 0;
    };
    const PartRows<C> file(a, S, !upper && by != Rows::Bulk && pt.spans == 1);
    const bool bulk = by == Rows::Bulk;
    const PackedRows<C> packed(a, S, !file.on && !bulk && !lower && pt.spans == 1);
    const core::Plan held_scratch = core::Plan::loop(
        parts, std::max(file.scratch_bytes(1), (bulk ? pt.tile * n : 0) * sizeof(C)) + scratch_bytes<C>(pt.span, width));
    // Row i's columns [jb, je) of X, S or a part's own reader (x: the row, where it was read already).
    const auto one_row = [&](const Side<C>& X, St& st, uint64_t i, uint64_t jb, uint64_t je, const C* x, Scratch<C>& sc) {
        const auto cut = [&](uint64_t j0, uint64_t j1, Mirror to) {
            if (j0 < j1) cut_row(step, st, X, i, j0, j1, sc, x, static_cast<C*>(nullptr), to, i * n);
        };
        if (!upper) return cut(jb, je, Mirror::None);
        if (m == Mirror::None) return cut(std::max(jb, i), je, m);
        if (i >= jb) cut(i, std::min(je, i + 1), Mirror::None);  // (the diagonal stands for itself)
        const uint64_t j0 = std::max(jb, i + 1);
        if constexpr (kPlaced) {
            // The row's values, then their mirror at its own places: column i below the diagonal, (j, i) at j * n + i.
            cut(j0, je, Mirror::None);
            if (j0 >= je) return;
            C* y = sc.sb.get();
            fill_row(X, i, j0, je, sc.a, y);
            for (uint64_t q = 0; q < je - j0; ++q) y[q] = mirrored_value(y[q], m);
            st.at(j0 * n + i, n);
            st.values(y, je - j0, Mirror::None);
        } else {
            cut(j0, je, m);
        }
    };
    std::atomic<bool> stop{false};
    const auto one_part = [&](uint64_t t) {
        if (stop.load(std::memory_order_relaxed)) return;
        const uint64_t i0 = t / pt.spans * pt.tile, i1 = std::min(rows, i0 + pt.tile);
        const uint64_t jb = t % pt.spans * pt.span, je = std::min(n, jb + pt.span);
        Scratch<C> sc(je - jb, S.r.segments_cheap() ? je - jb : n);
        St st = step.begin(0);
        const Side<C>* X = &S;
        const auto some = [&](uint64_t r0, uint64_t r1, const C* x) {
            for (uint64_t i = r0; i < r1; ++i) {
                if (finished(st) || stop.load(std::memory_order_relaxed)) return false;
                one_row(*X, st, i, jb, je, x ? x + (i - r0) * n : nullptr, sc);
            }
            return true;
        };
        if (file.on) {
            file.rows(i0, i1, 1, some);
        } else if (packed.route) {
            packed.rows(i0, i1, [&](const Side<C>& mine, uint64_t r0, uint64_t r1) { return X = &mine, some(r0, r1, nullptr); });
        } else {
            const core::PoolScratch<C> buf(bulk ? (i1 - i0) * n : 0);
            some(i0, i1, bulk ? rows_read(S, by, i0, i1, n, buf.get()) : nullptr);
        }
        if (!kPlaced && finished(st)) stop.store(true, std::memory_order_relaxed);
        part[t] = st;
    };
    // (A two-valued operand usually shows all its values in its first rows: the first part on this thread, the
    // rest only if it did not; waking the pool cost more than the scan.)
    const auto run_parts = [&](uint64_t t0, uint64_t t1) {
        uint64_t first = t0 * pt.spans;
        const uint64_t last = std::min(parts, t1 * pt.spans);
        if (first == 0 && nv > 0) one_part(first++);
        if (!stop.load(std::memory_order_relaxed)) ParallelFor(first, last, one_part);
        return !stop.load(std::memory_order_relaxed);  // (stopped: the walk reads no later band)
    };
    if (packed.route) ParallelForFew(parts, one_part, packed.kSide);
    else if (file.on) run_parts(0, pt.tiles);
    else values::walk_bands(rows, pt.tile, run_parts, S.r);
    return merge_parts(part, 0, part.size());
}

// A line along each row: along_rows' tiles, each row's running value kept in out. A dense file past the memory
// by PartRows, a 64th of the rows a part: a band walk has one read under way at a time (3-6x slower for 128 MB).
template <typename Step, typename C>
void row_totals(const Step& step, const MatrixBase& a, Side<C>& S, uint64_t rows, uint64_t n, std::vector<typename Step::State>& out) {
    const std::unique_ptr<MatrixBase> lower = lower_bits(S);
    const Rows by = rows_by(S);
    bool scaled = false;  // (a factor the step applies in its own loop)
    if constexpr (rules::Rules<C>::scaled_reads) scaled = S.r.scaled_row(0, 0) != nullptr;
    const uint64_t cost = S.bits ? (n + 31) / 32 : n;  // (bits are counted, not read)
    const uint64_t tile = tile_rows(S, by, rows, n, cost), some = std::clamp<uint64_t>(kBlock / n, 1, tile);
    const uint64_t read = by == Rows::Bulk ? tile : by == Rows::Stored && !scaled ? some : 0;  // rows read at once
    const bool whole = by == Rows::Stored || (by == Rows::Single && Lie<C>(S, Structure::DENSE, false).values_only());  // (a dense row: nothing to cut)
    const auto totals = [&](const Side<C>& X, uint64_t r0, uint64_t r1, const C* x, Scratch<C>& sc) {
        for (uint64_t i = r0; i < r1; ++i) {
            const C* row = x ? x + (i - r0) * n : nullptr;
            if (whole && !scaled) {
                at(out[i], 0);
                out[i].values(row ? row : X.r.segment(X.row(i), 0, n, sc.a.get()), n, Mirror::None);
                continue;
            }
            if constexpr (rules::Rules<C>::scaled_reads)
                if (scaled) {
                    at(out[i], 0), out[i].scaled(X.r.scaled_row(i, 0), n, X.r.scale(), Mirror::None);
                    continue;
                }
            cut_row(step, out[i], X, i, 0, n, sc, row, static_cast<C*>(nullptr));
        }
        return true;
    };
    const uint64_t part = (rows + 63) / 64, parts = (rows + part - 1) / part;  // (a file's)
    if (const PackedRows<C> packed(a, S, by == Rows::Single && !lower); packed.route)
        return ParallelForFew(parts, [&](size_t t) {
            Scratch<C> sc(n, n);
            packed.rows(t * part, std::min(rows, (t + 1) * part),
                        [&](const Side<C>& X, uint64_t r0, uint64_t r1) { return totals(X, r0, r1, nullptr, sc); });
        }, packed.kSide);
    if (const PartRows<C> file(a, S, true); file.on) {
        const core::Plan held = core::Plan::loop(parts, file.scratch_bytes(1) + scratch_bytes<C>(n, n));
        return ParallelForFew(parts, [&](size_t t) {
            Scratch<C> sc(n, n);
            file.rows(t * part, std::min(rows, (t + 1) * part), 1,
                      [&](uint64_t r0, uint64_t r1, const C* x) { return totals(S, r0, r1, x, sc); });
        });
    }
    each_tile<C>(S, rows, tile, cost,
                 (S.r.contiguous() ? 0 : read * n) * sizeof(C) + scratch_bytes<C>(n, n), [&](uint64_t i0, uint64_t i1) {
        const core::PoolScratch<C> buf(S.r.contiguous() ? 0 : std::min(read, i1 - i0) * n);
        Scratch<C> sc(n, n);
        for (uint64_t r0 = i0; r0 < i1;) {
            const uint64_t r1 = read ? std::min(i1, r0 + read) : i1;
            const C* x = read ? rows_read(S, by, r0, r1, n, buf.get()) : nullptr;
            totals(S, r0, r1, x, sc);
            r0 = r1;
        }
    });
}

// The lines of a packed kind (stored_mirror) from its stored rows, read once, in order, whichever way the lines
// run: line q is column q above the diagonal, then row q from it. (Read as full rows, the lower half is the
// stored columns, a value of every stored row's page: catalog 565, 569.) Blocks of rows of about
// equal stored area side by side; a block's rows give each of its rows its row part, and each column right of
// them a column part (lanes, or a span through a transposed tile); a line is its column parts in block order, then
// its row part. The mirror applies to the column parts of rows and to the row parts of columns.
// kScale (a complex factor over a conjugate or negated mirror): the stored rows are read without the view, and
// each value off the diagonal is the view of its value or of its mirror (ViewValue.hpp).
template <bool kScale, typename Step, typename C>
void mirrored_totals(const Step& step, const Side<C>& S, uint64_t n, Mirror m, bool by_rows, std::vector<typename Step::State>& out) {
    using St = typename Step::State;
    std::optional<Side<C>> raw;
    [[maybe_unused]] const std::complex<double> k = S.m.get_scalar();
    [[maybe_unused]] const bool conj = S.m.is_conjugated(),
        c64 = pycauset::visit_dtype_in<std::complex<float>>(S.m.get_data_type(), [](auto) {});  // the stored precision
    if constexpr (kScale) raw.emplace(S.m, n, n, std::complex<double>(1.0), false);
    const Side<C>& R = kScale ? *raw : S;  // the stored rows' reader
    const auto logical = [&](C x, Mirror to) {
        const C y = mirrored_value(x, to);
        if constexpr (kScale) {
            const std::complex<double> z = scalar::to_complex_double(y);
            using F = std::complex<float>;
            using D = std::complex<double>;
            return static_cast<C>(c64 ? (conj ? pycauset::detail::complex_view<2, true, F>(z, k) : pycauset::detail::complex_view<2, false, F>(z, k))
                                      : (conj ? pycauset::detail::complex_view<2, true, D>(z, k) : pycauset::detail::complex_view<2, false, D>(z, k)));
        } else {
            return y;
        }
    };
    // (Row part, column part: one of them mirrored, so one buffer serves; Same needs none.)
    if (mirror_blind_v<St>) m = Mirror::Same;
    const Mirror mr = by_rows || m == Mirror::Same ? Mirror::None : m, mc = by_rows && m != Mirror::Same ? m : Mirror::None;
    const bool copies = kScale || m != Mirror::Same;
    // (Light lanes only: the extremes' two selects a value were 1.2-2.3x slower here than the tiles.)
    constexpr bool kLanes = lanes_v<St> && light_lanes_v<St>;
    using Lane = typename LaneOf<St, C>::type;
    const uint64_t cap = std::max<uint64_t>(32, kStatesBytes / (n * sizeof(St)));
    const uint64_t nb = std::clamp<uint64_t>(n / 32, 1, std::min<uint64_t>(64, cap));
    std::vector<uint64_t> first(nb + 1, n);  // block b's first row: the stored area above it is b / nb of the triangle's
    const double area = 0.5 * static_cast<double>(n) * static_cast<double>(n + 1);
    for (uint64_t b = 0; b < nb; ++b) {
        const double left = area * static_cast<double>(nb - b) / static_cast<double>(nb);  // stored area from the row on
        const double r = static_cast<double>(n) + 0.5 - std::sqrt(2.0 * left + 0.25);  // (n - i)(n - i + 1) / 2 = left
        first[b] = std::min<uint64_t>(n, b == 0 ? 0 : static_cast<uint64_t>(std::max(0.0, std::ceil(r))));
    }
    for (uint64_t b = 1; b <= nb; ++b) first[b] = std::max(first[b], first[b - 1]);
    uint64_t states = 0;  // (the running values of all blocks, kept until they are merged)
    std::vector<uint64_t> from(nb);  // block b's column parts from here, for columns past its first row
    for (uint64_t b = 0; b < nb; ++b) from[b] = states, states += apart<St>(n - first[b]);
    constexpr uint64_t kW = 64;
    const uint64_t th = std::clamp<uint64_t>(kTileValues / n, 8, 256), kS = th + 64 / sizeof(C);
    const core::Plan held_scratch = core::Plan::loop(
        nb,
        (th * n + (kLanes ? 0 : kS * kW) + (copies ? n : 0)) * sizeof(C) + (kLanes ? n * sizeof(Lane) : 0) + scratch_bytes<C>(1, n),
        states * sizeof(St));
    const core::PoolScratch<St> cols(states);
    ParallelForFew(nb, [&](size_t b) {
        const uint64_t i0 = first[b], i1 = first[b + 1];
        if (i0 >= i1) return;
        St* col = begin_lines(step, cols.get() + from[b], i0, n) - i0;  // (col[q] for q > i0)
        Scratch<C> sc(1, n);
        const core::PoolScratch<C> rows(th * n), T(kLanes ? 0 : kS * kW), mir(copies ? n : 0);
        const core::PoolScratch<Lane> lanes(kLanes ? n : 0);
        Lane* z = lanes.get();
        if constexpr (kLanes) std::fill(z, z + n, Lane{});
        uint64_t held = 0;
        const auto absorb = [&] {
            if constexpr (kLanes)
                for (uint64_t c = i0 + 1; c < n; ++c) col[c].absorb(z[c]), z[c] = Lane{};
            held = 0;
        };
        // len values standing for their mirror under `to` where that changes them.
        const auto seen_as = [&](const C* x, uint64_t len, Mirror to) {
            if (!kScale && to == Mirror::None) return x;
            C* y = mir.get();
            for (uint64_t q = 0; q < len; ++q) y[q] = logical(x[q], to);
            return static_cast<const C*>(y);
        };
        for (uint64_t ra = i0; ra < i1; ra += th) {
            const uint64_t rb = std::min(i1, ra + th);
            // The stored rows [ra, rb) from their diagonals (row r at rows + (r - ra) * n, by column).
            for (uint64_t i = ra; i < rb; ++i) {
                C* row = rows.get() + (i - ra) * n;
                fill_row(R, i, i, n, sc.a, row + i);
                C d = row[i];  // (the diagonal through the view: its Hermitian rule)
                if constexpr (kScale) fill_row(S, i, i, i + 1, sc.a, &d);
                at(out[i], i);
                out[i].values(&d, 1, Mirror::None);
                if (i + 1 == n) continue;
                at(out[i], i + 1);
                out[i].values(seen_as(row + i + 1, n - i - 1, mr), n - i - 1, Mirror::None);
            }
            // Column c takes rows [ra, min(rb, c)).
            if constexpr (kLanes) {
                for (uint64_t i = ra; i < rb && i + 1 < n; ++i) {
                    St::lanes(z + i + 1, seen_as(rows.get() + (i - ra) * n + i + 1, n - i - 1, mc), n - i - 1);
                    if (++held >= kLaneRows) absorb();
                }
                continue;
            }
            C* t = T.get();
            for (uint64_t c0 = ra + 1; c0 < n; c0 += kW) {
                const uint64_t c1 = std::min(n, c0 + kW);
                for (uint64_t i = ra; i < rb && i + 1 < c1; ++i) {
                    const C* x = rows.get() + (i - ra) * n;
                    for (uint64_t c = std::max(c0, i + 1); c < c1; ++c) t[(c - c0) * kS + (i - ra)] = logical(x[c], mc);
                }
                for (uint64_t c = c0; c < c1; ++c) {
                    at(col[c], ra);
                    col[c].values(t + (c - c0) * kS, std::min(rb, c) - ra, Mirror::None);
                }
            }
        }
        absorb();
    });
    const uint64_t mcols = std::max<uint64_t>(16, words_of(n));
    ParallelFor(0, (n + mcols - 1) / mcols, [&](size_t t) {
        for (uint64_t q = t * mcols; q < std::min(n, (t + 1) * mcols); ++q) {
            uint64_t b = 0;
            while (b < nb && !(first[b] < q && first[b] < first[b + 1])) ++b;
            if (b == nb) continue;  // (line 0: no column part)
            St line = cols.get()[from[b] + q - first[b]];
            for (++b; b < nb && first[b] < q; ++b)
                if (first[b] < first[b + 1]) line.merge(cols.get()[from[b] + q - first[b]]);
            line.merge(out[q]);
            out[q] = std::move(line);
        }
    });
}

// A two-valued operand's pieces of 64 rows, kept while the columns move right (a bit run or a constant serves
// the next 64 columns too; piece_of per row and block cost more than the counting).
template <typename C>
struct PieceCache {
    Piece<C> p[64];
    uint64_t from[64];
    bool set[64] = {};
    const Piece<C>& get(const Side<C>& S, uint64_t r, uint64_t i, uint64_t j, uint64_t j1, Lazy<C>& buf) {
        if (!set[r] || p[r].end <= j || p[r].mode == Mode::Values) {
            piece_of(S, i, j, j1, buf, p[r]), from[r] = j, set[r] = true;
        } else if (p[r].mode == Mode::Bits) {
            p[r].run.bit0 += j - from[r], from[r] = j;
        }
        return p[r];
    }
};

// A block of h <= 64 rows from r0 by w <= 64 columns from j0 of a two-valued operand as bits: every row a bit run
// of the same two values or a constant that is one of them (or every row the same constant), transposed
// (cols[c]: column c's h bits). False when the block mixes others.
template <typename C>
bool bit_block(const Side<C>& S, PieceCache<C>& pc, uint64_t r0, uint64_t h, uint64_t j0, uint64_t w, uint64_t j1,
               Lazy<C>& buf, uint64_t* cols, C& v0, C& v1) {
    int pair = -1;
    for (uint64_t r = 0; r < h; ++r) {
        const Piece<C>& p = pc.get(S, r, r0 + r, j0, j1, buf);
        if (p.end < j0 + w || p.mode == Mode::Values) return false;
        if (pair < 0 && p.mode == Mode::Bits) pair = static_cast<int>(r);
    }
    v0 = pair < 0 ? pc.p[0].value : pc.p[pair].run.v0, v1 = pair < 0 ? pc.p[0].value : pc.p[pair].run.v1;
    std::fill(cols + h, cols + 64, uint64_t{0});
    for (uint64_t r = 0; r < h; ++r) {
        const Piece<C>& p = pc.p[r];
        if (p.mode == Mode::Bits) {
            if (!(p.run.v0 == v0 && p.run.v1 == v1)) return false;
            cols[r] = load_bits(p.run.words, p.run.bit0, w);
        } else if (p.value == v0) {
            cols[r] = 0;
        } else if (pair < 0 || !(p.value == v1)) {
            return false;
        } else {
            cols[r] = low_bits(w);
        }
    }
    transpose_bits64(cols);
    return true;
}

// The inner loops of a part's columns, as functions of plain arguments: written in the part's lambdas they read
// every pointer and count through the closure again after each store where the compiler keeps a lambda out of line
// (12-23% of max(axis=0) of a 1 x 1M bool), which is the compiler's choice, not ours.
//
// `rows` rows of up to 64 columns, `stride` apart, as columns: column c's values at c * kGap. Inlined, with the gap
// a constant: every value is stored at a multiple of it.
template <uint64_t kGap, typename C>
PYCAUSET_SCALAR_INLINE void transpose_tile(const C* x, uint64_t stride, uint64_t rows, uint64_t cols, C* __restrict to) {
    for (uint64_t r = 0; r < rows; ++r, x += stride)
        for (uint64_t c = 0; c < cols; ++c) to[c * kGap + r] = x[c];
}
// The ones and zeros of w columns of h bits each (bit_block's), added to their counts.
inline void count_columns(const uint64_t* cols, uint64_t h, uint64_t w, uint64_t* __restrict ones, uint64_t* __restrict zeros) {
    const uint64_t all = low_bits(h);
    for (uint64_t c = 0; c < w; ++c) {
        const uint64_t k = cpu_detail::popcount_word(cols[c] & all);
        ones[c] += k, zeros[c] += h - k;
    }
}
// w columns' counts of the values v1 (ones) and v0 (zeros) into their running values; the counts start again.
template <typename St, typename C>
void take_counts(St* st, uint64_t w, C v0, C v1, uint64_t* __restrict ones, uint64_t* __restrict zeros) {
    for (uint64_t c = 0; c < w; ++c) {
        if (ones[c]) st[c].repeat(v1, St::kCounts ? ones[c] : 1, Mirror::None);
        if (zeros[c]) st[c].repeat(v0, St::kCounts ? zeros[c] : 1, Mirror::None);
        ones[c] = zeros[c] = 0;
    }
}
// w columns' first set and clear bit (values v1, v0), from row r0.
template <typename St, typename C>
void take_places(St* st, const uint64_t* cols, uint64_t h, uint64_t w, C v0, C v1, uint64_t r0) {
    const uint64_t all = low_bits(h);
    for (uint64_t c = 0; c < w; ++c) {
        const uint64_t o = cols[c] & all, z = ~cols[c] & all;
        if (o && !st[c].covers(v1)) st[c].at(r0 + std::countr_zero(o)), st[c].repeat(v1, 1, Mirror::None);
        if (z && !st[c].covers(v0)) st[c].at(r0 + std::countr_zero(z)), st[c].repeat(v0, 1, Mirror::None);
    }
}
// w columns' next `rows` values, column c's at c * gap from row r0.
template <typename St, typename C>
void take_tile(St* st, uint64_t w, const C* tile, uint64_t gap, uint64_t rows, uint64_t r0) {
    for (uint64_t c = 0; c < w; ++c) {
        at(st[c], r0);
        st[c].values(tile + c * gap, rows, Mirror::None);
    }
}

// How a merged step's columns are cut: blocks of `per` rows by panels of `pw` columns, a function of the shape
// (and of how the rows are had), for memory and a file alike: a float product groups its values by it. Panels of
// whole 64-column blocks first (a column's costs a part are paid once), then blocks of rows, about 64
// parts in all; readers of whole rows, lanes (a row's values as stored) and bits one panel. Their running
// values within 64 MB; blocks of at least 32 rows. A part is a block by a panel; on a file by whole panels 8-32 KB
// of a row wide, taken in turn within each tile of `th` rows (panels as parts share the stored pages at
// their edges, each read again by every part over them: a 51 GB float32 file 2.4-4 times).
struct ColumnParts {
    uint64_t pw, per, blocks, width, across, th;
};
template <typename St, typename C>
ColumnParts column_parts(const Side<C>& S, bool panels, uint64_t rows, uint64_t n) {
    uint64_t np = panels ? std::clamp<uint64_t>(n / 64, 1, 64) : 1;
    const uint64_t pw = np == 1 ? n : ((n + np - 1) / np + 63) / 64 * 64;
    np = (n + pw - 1) / pw;
    uint64_t nb = std::clamp<uint64_t>((64 + np - 1) / np, 1, std::max<uint64_t>(1, rows / (S.bits ? 512 : 32)));
    nb = std::min<uint64_t>(nb, std::max<uint64_t>(1, rows * pw >> (lanes_v<St> ? 15 : 12)));  // (lanes: 32K values a block)
    nb = std::clamp<uint64_t>(nb, 1, std::max<uint64_t>(1, kStatesBytes / (n * sizeof(St))));
    const uint64_t per = S.bits ? ((rows + nb - 1) / nb + 63) / 64 * 64 : (rows + nb - 1) / nb;  // (bits: whole 64-row blocks)
    nb = (rows + per - 1) / per;
    uint64_t gp = 1;  // panels a part
    if (S.r.in_file()) {
        const uint64_t bytes = S.bits ? (pw + 7) / 8 : pw * sizeof(C);  // a panel's of a row
        const uint64_t lo = (8192 + bytes - 1) / bytes, hi = (access::kRunBytes + bytes - 1) / bytes;
        gp = std::clamp<uint64_t>(std::clamp<uint64_t>(np * nb / 32, lo, hi), 1, np);
        debug_trace::log_only("reduce.columns: a file's runs");
    }
    const uint64_t width = gp * pw;
    // Tiles of 256 rows, fewer for wide panels (a multiple of 64 for bits), 2^18 values at most.
    const uint64_t th = std::max<uint64_t>(S.bits ? 64 : 1, std::min<uint64_t>(256, (uint64_t{1} << 18) / pw) / 64 * 64);
    return {pw, per, nb, width, (n + width - 1) / width, th};
}

// A line down each column for a step whose parts merge (columns() is the walk of one whose values depend on
// the order): blocks of rows by panels of columns (column_parts) side by side. In a part, tiles of rows:
//   lanes   a running value with lanes takes each row's values (no transpose);
//   values  else a tile is transposed 64 columns at a time, so a column's values are one span;
//   bits    a two-valued operand by 64 x 64 bits (one bit transpose each): each column's ones and zeros
//           counted (held a part long while the two values stay), or its first set and clear bit (positions); a
//           block that is not bits as values.
template <typename Step, typename C>
void column_totals(const Step& step, const MatrixBase& a, Side<C>& S, uint64_t rows, uint64_t n, std::vector<typename Step::State>& out) {
    using St = typename Step::State;
    using Lane = typename LaneOf<St, C>::type;
    constexpr bool kLanes = lanes_v<St>, kPlaced = positions_v<St>;
    const std::unique_ptr<MatrixBase> lower = lower_bits(S);
    const Rows by = rows_by(S);
    const bool bulk = by == Rows::Bulk;
    const C* const flat = S.r.contiguous();
    const PartRows<C> file(a, S, true);
    const ColumnParts cp = column_parts<St>(S, !kLanes && !bulk && !S.bits && (flat || S.r.segments_cheap()), rows, n);
    const uint64_t nb = cp.blocks, pp = cp.across, pw = cp.pw, th = cp.th;
    const bool walk = file.on && pp == 1;  // (whole rows; parts of a part of each row keep their runs in the mapping)
    const bool buffered = !flat && !walk;
    // Transposed tiles: column c's values at c * kS (one cache line past 256, an odd number of lines apart, so a
    // row's scattered writes do not share cache sets).
    constexpr uint64_t kW = 64, kS = 256 + 64 / sizeof(C);
    const uint64_t hm = std::min(th, cp.per), wm = std::min(n, cp.width), nkm = S.bits && !kPlaced ? words_of(wm) : 0;
    // Rows made in memory (a triangle's) are made and transposed a panel at a time, about kPanel values: whole rows
    // were 2 MB a thread, past its cache, and a panel left of the diagonal is one row of zeros. (Lanes take whole rows:
    // they count the rows they hold.)
    constexpr uint64_t kPanel = uint64_t{1} << 15;
    const uint64_t cw = kLanes || !buffered || bulk || S.bits || S.r.in_file() ? pw : std::min(pw, std::max<uint64_t>(64, kPanel / hm / 64 * 64));
    // The running values of blocks 1.. (block 0: out) where a part adds to them: made by their part when it is the
    // block's only one.
    const bool own = !kLanes || S.bits || cp.per >= kLaneRows;
    const core::Plan held_scratch = core::Plan::loop(
        nb * pp,
        ((buffered ? hm * (bulk ? n : std::min(wm, cw)) : 0) + (kLanes ? 0 : kS * std::min(wm, kW)) + 2 * nkm + 1) * sizeof(C) +
            (walk ? file.scratch_bytes(th) : 0) + nkm * (2 * 64 * sizeof(uint64_t) + 1),
        (kLanes ? nb * apart<Lane>(n) * sizeof(Lane) : 0) + (own ? (nb - 1) * apart<St>(n) * sizeof(St) : 0));
    const uint64_t ln = apart<Lane>(n), sn = apart<St>(n);  // (from one block's values to the next's)
    const core::PoolScratch<Lane> lanes(kLanes ? nb * ln : 0);  // (each block's cleared by its part: one panel)
    const core::PoolScratch<St> later(own ? (nb - 1) * sn : 0);
    if (pp > 1 && own)
        for (uint64_t b = 1; b < nb; ++b) begin_lines(step, later.get() + (b - 1) * sn, 0, n);
    ParallelForFew(nb * pp, [&](size_t t) {
        const uint64_t b = t / pp, i0 = b * cp.per, i1 = std::min(rows, i0 + cp.per);
        const uint64_t j0 = (t % pp) * cp.width, j1 = std::min(n, j0 + cp.width), w = j1 - j0;
        St* st = b == 0 ? out.data() : own ? later.get() + (b - 1) * sn : nullptr;
        if (own && pp == 1 && b > 0) begin_lines(step, st, 0, n);
        Lazy<C> one(1);
        const core::PoolScratch<C> buf(buffered ? std::min(th, i1 - i0) * (bulk ? n : std::min(w, cw)) : 0);
        const core::PoolScratch<C> tile(kLanes ? 0 : kS * std::min(w, kW));
        Lane* z = kLanes ? lanes.get() + b * ln : nullptr;
        if constexpr (kLanes) std::fill(z, z + n, Lane{});
        C* T = tile.get();
        uint64_t held = 0;  // rows added to the lanes since they were absorbed
        const auto absorb = [&] {
            if constexpr (kLanes)
                for (uint64_t c = 0; c < w; ++c) st[j0 + c].absorb(z[c]), z[c] = Lane{};
            held = 0;
        };
        // Columns [ca, cb) of rows [ra, rb) as values (x: whole rows from ra, where they were read already).
        const auto values = [&](uint64_t ra, uint64_t rb, uint64_t ca, uint64_t cb, const C* x) {
            uint64_t stride = n;
            if (flat && !x) x = flat + ra * n;
            else if (bulk && !x) x = rows_read(S, by, ra, rb, n, buf.get());
            if (C v{}; x) {
                x += ca;
            } else if (one_constant(S, ra, rb, ca, cb, one, v)) {
                std::fill(buf.get(), buf.get() + (cb - ca), v);  // (one row stands for them all)
                x = buf.get(), stride = 0;
            } else {
                stride = std::min(w, cw);
                for (uint64_t i = ra; i < rb; ++i) fill_row(S, i, ca, cb, one, buf.get() + (i - ra) * stride);
                x = buf.get();
            }
            if constexpr (kLanes) {
                for (uint64_t r = 0; r < rb - ra; ++r) {
                    if constexpr (kPlaced) St::lanes(z + (ca - j0), x + r * stride, cb - ca, ra + r);  // (a row's position)
                    else St::lanes(z + (ca - j0), x + r * stride, cb - ca);
                }
                held += rb - ra;
                if (held >= kLaneRows) absorb();
            } else {
                for (uint64_t c0 = ca; c0 < cb; c0 += kW) {
                    const uint64_t wc = std::min(kW, cb - c0);
                    transpose_tile<kS>(x + (c0 - ca), stride, rb - ra, wc, T);
                    take_tile(st + c0, wc, T, kS, rb - ra, ra);
                }
            }
        };
        // Bits: each column's ones and zeros (of the values v0 / v1) until the values change, held by 64-column
        // block (a triangle's blocks change values at its diagonal).
        const uint64_t nk = S.bits && !kPlaced ? words_of(w) : 0;
        const core::PoolScratch<uint64_t> counts(2 * nk * 64);
        uint64_t* ones = counts.get();
        uint64_t* zeros = ones + nk * 64;
        std::fill(ones, ones + 2 * nk * 64, uint64_t{0});
        const core::PoolScratch<C> cvs(2 * nk);  // a block's v0, v1
        const core::PoolScratch<unsigned char> counting(nk);
        std::fill(counting.get(), counting.get() + nk, static_cast<unsigned char>(0));
        const auto flush = [&](uint64_t kb) {  // block kb's counts into its columns
            if (!counting.get()[kb]) return;
            const uint64_t c0 = kb * 64;
            take_counts(st + j0 + c0, std::min<uint64_t>(64, w - c0), cvs.get()[2 * kb], cvs.get()[2 * kb + 1], ones + c0, zeros + c0);
            counting.get()[kb] = 0;
        };
        PieceCache<C> cache;
        const auto bit_rows = [&](uint64_t b0, uint64_t h) {  // rows [b0, b0 + h), h <= 64
            std::fill(cache.set, cache.set + 64, false);
            for (uint64_t c0 = j0; c0 < j1; c0 += 64) {
                const uint64_t wc = std::min<uint64_t>(64, j1 - c0);
                uint64_t cols[64];
                C v0, v1;
                if (!bit_block(S, cache, b0, h, c0, wc, j1, one, cols, v0, v1)) {
                    values(b0, b0 + h, c0, c0 + wc, nullptr);
                    continue;
                }
                if constexpr (kPlaced) {
                    take_places(st + c0, cols, h, wc, v0, v1, b0);
                } else {
                    const uint64_t kb = (c0 - j0) / 64;
                    C* cv = cvs.get() + 2 * kb;
                    if (counting.get()[kb] && !(v0 == cv[0] && v1 == cv[1])) flush(kb);
                    cv[0] = v0, cv[1] = v1, counting.get()[kb] = 1;
                    count_columns(cols, h, wc, ones + (c0 - j0), zeros + (c0 - j0));
                }
            }
        };
        const auto some = [&](uint64_t q0, uint64_t q1, const C* x) {
            for (uint64_t r0 = q0; r0 < q1; r0 += th) {
                const uint64_t r1 = std::min(q1, r0 + th);
                bool done = own;  // (lanes alone: their running values are not reached before the end)
                for (uint64_t c = 0; c < w && done; ++c) done = st[j0 + c].done();
                if (done) return false;
                if (S.bits)
                    for (uint64_t b0 = r0; b0 < r1; b0 += 64) bit_rows(b0, std::min<uint64_t>(64, r1 - b0));
                else
                    for (uint64_t c0 = j0; c0 < j1; c0 += cw) values(r0, r1, c0, std::min(j1, c0 + cw), x ? x + (r0 - q0) * n : nullptr);
            }
            return true;
        };
        if (walk) file.rows(i0, i1, th, some);
        else some(i0, i1, nullptr);
        for (uint64_t kb = 0; kb < nk; ++kb) flush(kb);
    });
    if constexpr (kLanes) {
        if (!own) {  // the blocks' lanes added in block order (one vector pass each), then absorbed
            Lane* z0 = lanes.get();
            for (uint64_t b = 1; b < nb; ++b) {
                const Lane* __restrict zb = lanes.get() + b * ln;
                for (uint64_t j = 0; j < n; ++j) join_lane<St>(z0[j], zb[j]);
            }
            for (uint64_t j = 0; j < n; ++j) out[j].absorb(z0[j]);
            return;
        }
    }
    // Each column's blocks merged in order (a block's running value, then its lanes), the columns in parallel.
    const uint64_t mc = std::max<uint64_t>(16, words_of(n));
    ParallelFor(0, nb > 1 || kLanes ? (n + mc - 1) / mc : 0, [&](size_t t) {
        for (uint64_t j = t * mc; j < std::min(n, (t + 1) * mc); ++j)
            for (uint64_t b = 0; b < nb; ++b) {
                if (b > 0 && own) out[j].merge(later.get()[(b - 1) * sn + j]);
                if constexpr (kLanes) out[j].absorb(lanes.get()[b * ln + j]);
            }
    });
}

// A diagonal's or an identity's lines: line q its value at q, its zeros from 0 (from 1 on line 0). False for
// anything else.
template <typename Step, typename C>
bool diagonal_totals(const MatrixBase& a, const Side<C>& S, std::vector<typename Step::State>& out) {
    const uint64_t n = a.cols();
    if (!S.r.patterned() || !S.r.reads_diagonal() || a.rows() != n) return false;
    Lazy<C> buf(n);
    const C* d = S.r.diagonal(0, n, buf.get());
    for (uint64_t q = 0; q < n; ++q) {
        at(out[q], q);
        out[q].values(d + q, 1, Mirror::None);
        at(out[q], q == 0 ? 1 : 0);
        if (n > 1) out[q].repeat(S.r.zero(), n - 1, Mirror::None);
    }
    return true;
}

// The whole of a diagonal or an identity (a rectangular one too): its values, then its zeros at once.
template <typename Step, typename C>
std::optional<typename Step::State> diagonal_total(const Step& step, const MatrixBase& a, const Side<C>& S) {
    using St = typename Step::State;
    const uint64_t rows = a.rows(), n = a.cols(), nd = std::min(rows, n);
    C v{};
    const bool identity = S.r.diagonal_pattern() && S.r.diagonal_constant(v);
    if (!S.r.patterned() || !(identity || (S.r.reads_diagonal() && rows == n))) return std::nullopt;
    St st = step.begin(0);
    if (identity) {  // (one value nd times: O(1); the first at 0)
        at(st, 0);
        st.repeat(v, nd, Mirror::None);
    } else {
        Lazy<C> buf(n);
        const C* d = S.r.diagonal(0, n, buf.get());
        if constexpr (positions_v<St>)  // (element i at i * (n + 1))
            for (uint64_t i = 0; i < n; ++i) st.at(i * (n + 1)), st.values(d + i, 1, Mirror::None);
        else st.values(d, n, Mirror::None);
    }
    at(st, 1);  // (the first zero: (0, 1), or (1, 0) of one column)
    if (rows * n > nd) st.repeat(S.r.zero(), rows * n - nd, Mirror::None);
    return st;
}

// The answer of one line through all the rows, by what the storage gives: a diagonal's values, one span, a bit
// triangle's count, else the parts of its rows.
template <typename Step, typename C>
typename Step::State whole_total(const Step& step, const MatrixBase& a, Side<C>& S) {
    using St = typename Step::State;
    const uint64_t rows = a.rows(), n = a.cols();
    if (auto d = diagonal_total(step, a, S)) return *d;
    if (const C* flat = S.r.contiguous()) return flat_total(step, rows * n, flat, &a, io::MadeRows{});
    if constexpr (rules::Rules<C>::scaled_reads) {
        const C* x = S.r.scaled_row(0, 0);
        const double scale = S.r.scale();
        if (x && (rows == 1 || S.r.scaled_row(1, 0) - x == static_cast<std::ptrdiff_t>(n)))
            return flat_total(step, rows * n, x, &a, io::MadeRows{}, &scale);
    }
    // (The order layer's count of the bits: a relation held as lists answers without them.)
    if constexpr (St::kCounts) {
        C v[6];
        uint64_t count[6];
        const int k = S.r.value_set(v);
        if (k && S.r.bit_triangle() &&
            S.r.value_counts(order::relation_count(*order::relation_of(*S.r.bit_triangle())), count)) {
            St st = step.begin(0);
            for (int q = 0; q < k; ++q)
                if (count[q]) st.repeat(v[q], count[q], Mirror::None);
            return st;
        }
    }
    return one_total(step, a, S);
}

// The entries of a step without a result: the running value after the last element, of one line through all the rows
// (total) or of each row or column (line_totals). Two functions, so a unit compiles the walks it uses alone. The
// call's plan is the caller's.
template <typename Step>
typename Step::State total(const Step& step, const MatrixBase& a) {
    if (a.rows() == 0 || a.cols() == 0) return step.begin(0);
    pattern::count_loop(a, work::Route::reduce);
    if (computed_when_read(a.shared_mapper()))
        if (const auto src = elementwise_rows(a))
            if (auto r = made_total(step, *src, a)) return *r;
    Side<typename Step::Value> S(a, a.rows(), a.cols());
    return whole_total(step, a, S);
}
template <typename Step>
std::vector<typename Step::State> line_totals(const Step& step, const MatrixBase& a, bool by_rows) {
    using C = typename Step::Value;
    using St = typename Step::State;
    const uint64_t rows = a.rows(), n = a.cols(), count = by_rows ? rows : n;
    std::vector<St> out;
    out.reserve(count);
    for (uint64_t q = 0; q < count; ++q) out.push_back(step.begin(q));
    if (rows == 0 || n == 0) return out;
    pattern::count_loop(a, work::Route::reduce);
    Side<C> S(a, rows, n);
    if (diagonal_totals<Step>(a, S, out)) return out;
    // A packed kind by its stored rows: down the columns always, along the rows in a file (it can page), for a step
    // whose digits depend on the grouping (the route must not depend on where the operand lives), and in memory
    // for light lanes, and from kMirroredRows for the rest (below it the reader's full rows, each a long span, are faster).
    const Mirror m = S.bits ? Mirror::None : stored_mirror(a);
    if (m != Mirror::None && (!by_rows || (St::kCounts && !exact_v<St>) || light_lanes_v<St> || n >= kMirroredRows || S.r.in_file())) {
        debug_trace::set_last("reduce.mirrored_lines");
        if constexpr (rules::Rules<C>::is_complex)
            if (pycauset::detail::complex_factor_kind(a.get_scalar()) == 2 && m != Mirror::Same)
                return mirrored_totals<true>(step, S, n, m, by_rows, out), out;
        mirrored_totals<false>(step, S, n, m, by_rows, out);
    } else if (by_rows) {
        row_totals(step, a, S, rows, n, out);
    } else {
        column_totals(step, a, S, rows, n, out);
    }
    return out;
}

}  // namespace pycauset::stream
