#pragma once
// The reduce family (documentation/dev/design/OPERATOR_LAYER.md §3.4): one value from every logical
// element of a matrix. One loop for every reduction; the reduction is the accumulator `Acc`, a
// template argument of that loop only. The family reads the operand through the value reader
// (Values.hpp) in the zip family's pieces (ZipFamily.hpp): a row is cut into
//   bits      two values picked by a bit: `repeat` each value by its popcount;
//   constant  one value (a pattern's structural zero, a diagonal constant): `repeat` it;
//   values    a span: `values`;
// so a causal matrix, a closure C +- C^T or k * C is reduced in O(n^2 / 64) and a triangle's empty
// part in O(1) a row, through the same code as a dense matrix.
//
// A symmetric operand (C + C^T, a symmetric matrix) is read over its upper triangle only, each
// off-diagonal span standing for itself and its mirror (Mirror::Same); an antisymmetric one may be
// too (Mirror::Negated) where the accumulator says it can (`kNegates`), and a Hermitian or
// skew-Hermitian one under a real factor (Mirror::Conjugated, Mirror::NegConjugated: the mirror is
// conj(x), -conj(x)) where it says `kConjugates`. Read in full, the lower half of packed storage is
// its stored columns: a value of every stored row's page (a Hermitian file past the memory read
// three times, a freshly written one over 100 GB for 7 GB).
//
// An accumulator is a struct with
//     static constexpr bool kCounts;   // it needs how often each value occurs (a sum), or only
//                                      // which values occur (extremes: a mirror adds nothing)
//     static constexpr bool kNegates;  // it may read an antisymmetric operand over its upper half
//     void values(const C* x, uint64_t len, Mirror m);   // a span (m: what it also stands for)
//     void scaled(const C* x, uint64_t len, double k, Mirror m);  // C(double(x) * k) (floats)
//     void repeat(C v, uint64_t count, Mirror m);         // count copies of v
//     bool covers(C v) const;                              // (!kCounts) v would change nothing
//     void merge(const Acc& next);                         // the next part's result, in order
//     bool done() const;                                   // nothing more can change it
// Parts (tiles of rows, or column spans of a long row) are fixed by the shape alone and merged in
// order: the result does not depend on the thread count.
//
// An accumulator that needs positions (argmax) also has
//     static constexpr bool kPositions = true;
//     void at(uint64_t k, uint64_t step = 1);  // where the next values / scaled / repeat call
//                            // starts: a span's element q is at k + q * step (step n: a column,
//                            // reduce::run's mirror of a stored row), a repeat's first copy at k
// k is the flat index in C order (reduce::run) or the index along the line (each_row: the column,
// each_column: the row). Such an accumulator is read with no mirror and no early stop across parts
// (a later part's answer must not hide an earlier one); within a part positions only grow, so
// `covers` may say a value is no better than one already seen. Calls may come in any order of k
// (a run of bits: its first set and its first clear bit), so it keeps the first of equal values.
//
// each_row / each_column take one accumulator a line, `init(line)` (a per-line parameter: var's
// mean). An accumulator whose value is a running sum may also offer its lanes, which each_column
// updates a row at a time (NumPy's own order down a column, and no transpose):
//     using Lane = ...;                                          // a column's running value
//     static void lanes(Lane* z, const C* x, uint64_t len);      // z[q] += x[q]
//                                                                // (with positions: one more
//                                                                // argument, the row of x)
//     void absorb(const Lane& z);                                // a lane's rows into it
//     static void join(Lane& z, const Lane& y);                  // optional: z, y of two row blocks
//                                                                // as one (default z += y)
//     static constexpr uint64_t kLanesFrom;                      // optional: the order from which
//                                                                // its lanes beat whole rows
//                                                                // (each_row; 0: every size)
// A lane that is not a running sum (Seen's bits: a non-zero seen, a zero seen; the extremes' lo
// and hi) must offer join: each_column adds the blocks' lanes of a column before absorbing them,
// and 1 + 1 of Seen's "non-zero seen" bit is its "zero seen" bit (all(M, axis=0) of a matrix of
// ones was False). Lane{} is an empty lane (each_column and mirrored_lines start from it).

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

#include "ZipFamily.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/LinearAlgebra.hpp"  // (elementwise_rows)
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/RelationMatrix.hpp"
#include "../compute/cpu/CpuKernelsCommon.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"

namespace pycauset::reduce {

enum class Mirror { None, Same, Negated, Conjugated, NegConjugated };

// An antisymmetric element's mirror: the class's one rule (an integer's negation wraps).
template <typename C>
PYCAUSET_SCALAR_INLINE C negated(C v) {
    return SymmetricMatrix<C>::template mirror_as<Structure::ANTISYMMETRIC>(v);
}

// The least work of a part (values, or 32-bit words of bits): ParallelFor runs fewer than 32
// items on the calling thread, so an operand of 32 parts' work is cut into 32 to 64 of them.
// (Parts of 256 KiB left a 2048^2 int8 or an 8192^2 bit matrix on one thread.)
inline constexpr uint64_t kPartCost = uint64_t{1} << 12;

// The set bits among len bits of w from bit b.
inline uint64_t count_bits(const uint64_t* w, uint64_t b, uint64_t len) {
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
inline void bits_seen(const uint64_t* w, uint64_t b, uint64_t len, bool& one, bool& zero) {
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

// Whether Acc takes positions (kPositions above); whether it has lanes.
template <typename Acc>
inline constexpr bool positions_v = requires { requires Acc::kPositions; };
template <typename Acc>
inline constexpr bool lanes_v = requires { typename Acc::Lane; requires !std::is_void_v<typename Acc::Lane>; };
// The order from which each_row reads a packed kind's rows by mirrored_lines for every accumulator.
inline constexpr uint64_t kMirroredRows = 6144;
// Whether mirrored_lines takes Acc's lanes (kLanesFrom: they beat its transposed tiles), and the
// order from which each_row reads a packed kind's rows by mirrored_lines for Acc (kMirroredRows
// for the others).
template <typename Acc>
inline constexpr bool lanes_first_v = requires { Acc::kLanesFrom; };
// Whether Acc's value is the same under every mirror (kMirrorBlind: a count of non-zeros), so a
// mirrored span is read as it is stored.
template <typename Acc>
inline constexpr bool mirror_blind_v = requires { requires Acc::kMirrorBlind; };
// Whether Acc's value is the same however its spans are grouped (kExact: integer sums, counts and
// products in int128). A float accumulator is not, whatever the operand's dtype: an integer
// operand's squared deviations are double sums.
template <typename Acc>
inline constexpr bool exact_v = requires { requires Acc::kExact; };
template <typename Acc>
constexpr uint64_t mirrored_from() {
    if constexpr (lanes_first_v<Acc>) return Acc::kLanesFrom;
    else return kMirroredRows;
}
// Whether Acc takes a span standing for its conjugate mirror too (kConjugates: a Hermitian kind).
template <typename Acc>
inline constexpr bool conjugates_v = requires { requires Acc::kConjugates; };

// Tells a positional accumulator where its next call starts (nothing for the others).
template <typename Acc>
PYCAUSET_SCALAR_INLINE void at(Acc& acc, uint64_t k, uint64_t step = 1) {
    if constexpr (positions_v<Acc>) acc.at(k, step);
}

// The first set (one) or clear (!one) bit among len bits of w from bit b: its offset, or len.
inline uint64_t first_bit(const uint64_t* w, uint64_t b, uint64_t len, bool one) {
    const uint64_t flip = one ? 0 : ~uint64_t{0};
    for (uint64_t k = 0; k < len;) {
        const uint64_t q = (b + k) / 64, r = (b + k) % 64, m = std::min<uint64_t>(len - k, 64 - r);
        const uint64_t mask = low_bits(m), v = ((w[q] ^ flip) >> r) & mask;
        if (v) return k + static_cast<uint64_t>(std::countr_zero(v));
        k += m;
    }
    return len;
}

// x's mirror element under m.
template <typename C>
PYCAUSET_SCALAR_INLINE C mirrored_value(C x, Mirror m) {
    if constexpr (rules::Rules<C>::is_complex) {
        if (m == Mirror::Conjugated) return std::conj(x);
        if (m == Mirror::NegConjugated) return -std::conj(x);
    }
    if (m == Mirror::Negated) return negated(x);
    return x;
}

// Whether `a` may be read over its upper triangle: the symmetric class (a closure C + C^T
// included), or an antisymmetric one when the accumulator negates exactly.
template <typename Acc>
inline Mirror mirror_of(const MatrixBase& a) {
    if (a.is_subview() || a.is_transposed() || a.rows() != a.cols() || a.rows() < 2) return Mirror::None;
    // (Positions too: an upper element comes before its mirror in C order, so the first of equal
    // values is in the upper triangle. The other mirrors' positions are a stored row's column
    // below the diagonal: run reads them with the row.)
    if (a.get_structure() == Structure::SYMMETRIC) return Mirror::Same;
    if (a.get_structure() == Structure::ANTISYMMETRIC && (Acc::kNegates || positions_v<Acc>)) return Mirror::Negated;
    // (A complex factor breaks the mirror: k conj(x) is not conj(k x).)
    if ((conjugates_v<Acc> || positions_v<Acc>) && a.get_scalar().imag() == 0.0) {
        if (a.get_structure() == Structure::HERMITIAN) return Mirror::Conjugated;
        if (a.get_structure() == Structure::SKEW_HERMITIAN) return Mirror::NegConjugated;
    }
    return Mirror::None;
}

// acc over row i's columns [j0, j1), each piece standing for its mirror too (m); column j at
// position base + j (kPositions).
template <typename C, typename Acc>
void reduce_row(const zip::Side<C>& s, uint64_t i, uint64_t j0, uint64_t j1, Acc& acc, zip::Scratch<C>& sc, const C* block,
                Mirror m, uint64_t base = 0) {
    for (uint64_t j = j0; j < j1;) {
        const zip::Piece<C> p = zip::piece_of(s, i, j, j1, sc.a);
        const uint64_t e = std::min(p.end, j1), len = e - j;
        at(acc, base + j);
        if (p.mode == zip::Mode::Const) {
            acc.repeat(p.value, len, m);
        } else if (p.mode == zip::Mode::Bits) {
            const auto& r = p.run;
            if constexpr (positions_v<Acc>) {  // the first set and the first clear bit
                for (const bool one : {true, false}) {
                    if (acc.covers(one ? r.v1 : r.v0)) continue;
                    const uint64_t q = first_bit(r.words, r.bit0, len, one);
                    if (q < len) acc.at(base + j + q), acc.repeat(one ? r.v1 : r.v0, 1, m);
                }
            } else if constexpr (Acc::kCounts) {
                const uint64_t ones = count_bits(r.words, r.bit0, len);
                if (ones) acc.repeat(r.v1, ones, m);
                if (len > ones) acc.repeat(r.v0, len - ones, m);
            } else {
                bool one = acc.covers(r.v1), zero = acc.covers(r.v0);
                const bool need_one = !one, need_zero = !zero;
                if (need_one || need_zero) bits_seen(r.words, r.bit0, len, one, zero);
                if (need_one && one) acc.repeat(r.v1, 1, m);
                if (need_zero && zero) acc.repeat(r.v0, 1, m);
            }
        } else {
            const C* x = nullptr;
            if constexpr (rules::Rules<C>::scaled_reads) {
                x = block ? nullptr : s.r.scaled_row(i, j);
                if (x) acc.scaled(x, len, s.r.scale(), m);
            }
            if (!x) acc.values(zip::values_of(s, p, i, j, e, sc.a, sc.sa, block), len, m);
        }
        j = e;
    }
}

// Parts merged as a balanced tree, in order (pairwise: a long float sum keeps its accuracy).
template <typename Acc>
Acc merge_parts(const std::vector<Acc>& part) {
    const auto tree = [&](auto& self, size_t lo, size_t hi) -> Acc {
        if (hi - lo == 1) return part[lo];
        const size_t mid = lo + (hi - lo) / 2;
        Acc left = self(self, lo, mid);
        left.merge(self(self, mid, hi));
        return left;
    };
    return tree(tree, 0, part.size());
}

// run's flat span of `total` values: parts of `chunk` values (fixed by the size alone; merged by
// merge_parts), walked through the stored-rows source in pieces of whole parts, about a panel
// each: the rows made (a pending result's: `made`), or stored ones at `flat`, read on the explicit
// route when that is the storage's (a file that does not stay in memory), else one mapped piece.
// `scale`: the stored values are the values before that real factor. A part once one is done
// (no early stop with positions): nothing more can change it, and no later piece is read.
template <typename C, typename Acc>
Acc flat_parts(uint64_t total, const Acc& init, const C* flat, const MatrixBase* stored, const io::MadeRows& made,
               const double* scale = nullptr) {
    // Parts of a 256th of the span, at most 4 MB: past 1 GB more parts, so a piece (at most 64 MB)
    // holds many for the pool and no piece grows with the file (a part of a 256th was 72 MB of the
    // 18.4 GB file: one part a piece, on one thread, its buffers growing with the file).
    const uint64_t chunk = std::max<uint64_t>((uint64_t{1} << 16) / sizeof(C),
                                              std::min<uint64_t>((total + 255) / 256, (uint64_t{4} << 20) / sizeof(C)));
    std::vector<Acc> part((total + chunk - 1) / chunk, init);
    // (explicit only: a file that does not stay in memory; pieces of whole parts when made or read)
    const std::optional<core::ReadRoute> route = io::explicit_route(stored, flat);
    io::Pieces pieces = map::flat_pieces(total, chunk, sizeof(C), made.make || route);
    std::atomic<bool> stop{false};
    io::StoredRows(io::pitched_rows(flat, total, sizeof(C), route.has_value()), std::move(pieces), io::Passes::once, made,
                   route ? &*route : nullptr)
        .for_each_while([&](const io::RowPiece& q) {
            const C* x = reinterpret_cast<const C*>(q.data);
            const uint64_t c0 = q.r0 / chunk;
            ParallelForFew((q.r1 + chunk - 1) / chunk - c0, [&](size_t i) {  // (a piece may hold a few parts)
                const uint64_t c = c0 + i;
                if (stop.load(std::memory_order_relaxed)) return;
                const uint64_t k0 = c * chunk, len = std::min(total, k0 + chunk) - k0;
                at(part[c], k0);
                if constexpr (rules::Rules<C>::scaled_reads) {
                    if (scale) part[c].scaled(x + (k0 - q.r0), len, *scale, Mirror::None);
                    else part[c].values(x + (k0 - q.r0), len, Mirror::None);
                } else {
                    part[c].values(x + (k0 - q.r0), len, Mirror::None);
                }
                if (!positions_v<Acc> && part[c].done()) stop.store(true, std::memory_order_relaxed);
            });
            return !stop.load(std::memory_order_relaxed);
        });
    return merge_parts(part);
}

// The general loop's parts: tiles of `tile` rows, each row in `spans` column spans of `span`
// columns. At least kPartCost values a part (bits count a 32nd: a popcount), at most 64 of them; a
// few long rows (a vector) cut into column spans instead. Fixed by the shape alone.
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

// The pool scratch a part's zip::Scratch(width, wa, wb) takes at most (its buffers are taken on use).
template <typename C>
constexpr uint64_t zip_scratch_bytes(uint64_t width, uint64_t wa, uint64_t wb) {
    return (wa + wb + 2 * width) * sizeof(C);
}

// The reduction of a pending element-wise result whose stored rows its operands give
// (elementwise_rows): those rows made a panel at a time and reduced as run reduces the stored
// result (the same parts, the same calls in the same order: the same value, bit for bit), each
// operand read once and nothing n x n written (sum(S * S), max(abs(S)) of a file: catalog 574).
// Dense rows as run's flat span; packed rows as its general loop does a symmetric matrix (the
// upper triangle, each off-diagonal value standing for its mirror where the accumulator allows)
// or an upper triangle (its zeros repeated). None where run would read it otherwise.
template <typename C, typename Acc>
std::optional<Acc> run_rows(const ElementwiseRows& src, const MatrixBase& a, const Acc& init) {
    const uint64_t rows = a.rows(), n = a.cols();
    const Structure st = a.get_structure();
    if (positions_v<Acc> || src.dtype != MatrixTraits<C>::data_type || a.is_transposed() || a.is_subview() ||
        a.is_conjugated() || a.get_scalar() != std::complex<double>(1.0, 0.0))
        return std::nullopt;
    const uint64_t panel = uint64_t{64} << 20;  // (ooc::kPanelBytes)
    if (st == Structure::DENSE)  // (run's flat span: its parts, panels of whole parts; a row an element)
        return flat_parts<C>(rows * n, init, static_cast<const C*>(nullptr), nullptr, made_rows(src));
    Mirror m = mirror_of<Acc>(a);
    const bool upper = m != Mirror::None;
    if (!Acc::kCounts && m == Mirror::Same) m = Mirror::None;
    if ((!upper && st != Structure::TRIANGULAR) || rows != n) return std::nullopt;
    const Parts pt = parts_of(rows, n, false);
    if (pt.spans != 1) return std::nullopt;
    const auto& tri = cls::expect<TriangularMatrixBase>(a);
    const bool diag = st != Structure::TRIANGULAR || tri.has_diagonal();
    const access::Layout L = access::packed_layout(tri, sizeof(C), nullptr, src.bytes, false);  // (rows made: no base)
    auto offset = [&](uint64_t i) { return L.offset(i); };
    // Panels of whole tiles, about `panel` bytes of stored rows each.
    io::Pieces pieces{{0}};
    for (uint64_t t = 1; t < pt.tiles; ++t)
        if (offset(t * pt.tile) - offset(pieces.starts.back()) >= panel) pieces.starts.push_back(t * pt.tile);
    pieces.starts.push_back(rows);
    std::vector<Acc> part(pt.tiles, init);
    io::StoredRows(L, std::move(pieces), io::Passes::once, made_rows(src)).for_each([&](const io::RowPiece& q) {
        const uint64_t r0 = q.r0;
        ParallelFor(r0 / pt.tile, (q.r1 + pt.tile - 1) / pt.tile, [&](size_t t) {
            Acc acc = init;
            for (uint64_t i = t * pt.tile; i < std::min(rows, (t + 1) * pt.tile); ++i) {
                const C* x = reinterpret_cast<const C*>(q.data + (offset(i) - offset(r0)));
                const uint64_t j0 = diag ? i : i + 1;  // the row's first stored column
                if (!upper) {  // an upper triangle: its zeros, then its stored columns
                    if (j0 > 0) acc.repeat(C(0), std::min(j0, n), Mirror::None);
                    if (j0 < n) acc.values(x, n - j0, Mirror::None);
                } else if (m == Mirror::None) {
                    acc.values(x, n - i, Mirror::None);
                } else {  // the diagonal stands for itself, the rest for its mirror too
                    acc.values(x, 1, Mirror::None);
                    if (i + 1 < n) acc.values(x + 1, n - i - 1, m);
                }
            }
            part[t] = acc;
        });
    });
    return merge_parts(part);
}

// The rows of a dense file past the memory whose values come from its stored bytes (not
// transposed, no window; `allowed`: what the caller reads it by allows): read through a cursor of
// the stored-rows source per part (scan pieces, the next one read while this one is reduced; on
// the explicit route into the cursor's buffers), the values from the piece (from_stored). Read in
// the mapping instead, a part's pages came in as its rows faulted them (an 18.4 GB float16 file:
// sum 10.9 s, sum(H, axis=1) 10.5, sum(H, axis=0) 11.9). `on` false for anything else.
template <typename C>
struct FileRows {
    const zip::Side<C>& S;
    uint64_t n;
    bool on = false;
    access::Layout stored;
    core::ReadRoute route;
    FileRows(const MatrixBase& a, const zip::Side<C>& s, bool allowed) : S(s), n(a.cols()) {
        bool dense = allowed && !S.bits && S.r.reads_stored();
        if constexpr (rules::Rules<C>::scaled_reads) dense = dense && !S.r.scaled_row(0, 0);
        const auto L = dense ? io::dense_file_rows(a) : std::nullopt;
        if (!L) return;
        const std::optional<io::Walk> walk = io::walk_of(a, L->base, 0, L->bytes);
        if ((on = walk.has_value())) stored = *L, route = walk->route;
    }
    // Rows [i0, i1) in pieces of whole groups of `step` rows from i0 (about kScanPieceBytes): f(r0,
    // r1, x), row r0's values at x (a row n values), while f returns true.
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
    // A piece's rows (rows' pieces), and the pool scratch a call of rows() holds: one piece's values.
    uint64_t piece_rows(uint64_t step) const {
        return std::max<uint64_t>(1, io::kScanPieceBytes / (step * stored.stride)) * step;
    }
    uint64_t scratch_bytes(uint64_t step) const { return on ? piece_rows(step) * n * sizeof(C) : 0; }
};

// A positional accumulator over a transpose's storage, read in stored order: storage element
// (i, j) of b (nb columns) is the logical (j, i) at j * rows + i. A span along a stored row is a
// logical column (step rows), one down a stored column a logical row; a span crossing stored rows
// is cut at them. Positions come out of C order, so nothing stops early (the accumulator keeps the
// first of equal values by position). Without it argmax(A.T) read A's columns: 16+ reads of its
// storage in the read gate, a pass a line past the memory.
template <typename Acc>
struct Transposed {
    static constexpr bool kCounts = Acc::kCounts, kNegates = Acc::kNegates, kPositions = true, kStoredOrder = true;
    Acc acc;
    uint64_t nb = 1, rows = 1, p = 0, d = 1;
    void at(uint64_t k, uint64_t step = 1) { p = k, d = step; }
    template <typename F>
    void each(uint64_t len, F&& f) {  // f(offset, length) after acc.at(mapped position, mapped step)
        if (d != 1) {  // (down a stored column: contiguous logical positions)
            acc.at((p % nb) * rows + p / nb, 1);
            return f(0, len);
        }
        for (uint64_t q = 0; q < len;) {
            const uint64_t k = p + q, l = std::min(len - q, nb - k % nb);
            acc.at((k % nb) * rows + k / nb, rows);
            f(q, l);
            q += l;
        }
    }
    template <typename C>
    void values(const C* x, uint64_t len, Mirror m) {
        each(len, [&](uint64_t q, uint64_t l) { acc.values(x + q, l, m); });
    }
    template <typename C>
    void scaled(const C* x, uint64_t len, double k, Mirror m) {
        each(len, [&](uint64_t q, uint64_t l) { acc.scaled(x + q, l, k, m); });
    }
    template <typename C>
    void repeat(C v, uint64_t count, Mirror m) {
        each(count, [&](uint64_t, uint64_t l) { acc.repeat(v, l, m); });
    }
    template <typename C>
    bool covers(C) const { return false; }
    void merge(const Transposed& o) { acc.merge(o.acc); }
    bool done() const { return false; }
};

// The reduction of every logical element of a (a matrix the value reader reads), from `init`.
// `init` over n values already read (a diagonal).
template <typename C, typename Acc>
Acc of_values(const C* x, uint64_t n, Acc init) {
    work::add(double(n), work::Route::reduce);
    if (n) init.values(x, n, Mirror::None);
    return init;
}

template <typename C, typename Acc>
Acc run(const MatrixBase& a, const Acc& init) {
    const uint64_t rows = a.rows(), n = a.cols();
    if (rows == 0 || n == 0) return init;
    // A positional reduction of a transposed dense matrix or triangle (or one keeping the first nan
    // by position: complex extremes): its storage in stored order.
    if constexpr ((positions_v<Acc> || requires { requires Acc::kFirstByPosition; }) && !requires { Acc::kStoredOrder; }) {
        const Structure st = a.get_structure();
        if (a.is_transposed() && (st == Structure::DENSE || st == Structure::TRIANGULAR)) {
            const auto b = a.transpose();
            if (!b->is_transposed()) return run<C>(*b, Transposed<Acc>{init, b->cols(), b->rows()}).acc;
        }
    }
    const MatrixBase* const in[] = {&a};
    const core::Plan plan = entry_plan("reduce", in, 0);
    pattern::count_loop(a, work::Route::reduce);
    if (a.shared_mapper() && a.shared_mapper()->is_pending())
        if (const auto src = elementwise_rows(a))
            if (auto r = run_rows<C>(*src, a, init)) return *r;
    zip::Side<C> S(a, rows, n);
    // Read over the upper triangle (m: what each off-diagonal element stands for; only which
    // values occur: a symmetric matrix's upper half holds them all, read as it is).
    Mirror m = mirror_of<Acc>(a);
    const bool upper = m != Mirror::None;
    if (!Acc::kCounts && m == Mirror::Same) m = Mirror::None;
    // A diagonal: its stored diagonal and the zeros off it. An identity, square or rectangular:
    // one value min(rows, n) times (a rectangular one read whole was O(rows n): every complex
    // product with it scanned its magnitudes that way).
    C dv{};
    const bool identity = a.get_structure() == Structure::IDENTITY && S.r.patterned() && S.r.diagonal_constant(dv);
    if ((identity || (S.r.reads_diagonal() && rows == n)) && S.r.patterned()) {
        Acc acc = init;
        const uint64_t nd = std::min(rows, n), total = rows * n;
        if (identity) {  // (one value nd times: O(1); the first at 0)
            at(acc, 0);
            acc.repeat(dv, nd, Mirror::None);
        } else {
            zip::Lazy<C> buf(n);
            const C* d = S.r.diagonal(0, n, buf.get());
            if constexpr (positions_v<Acc>) {  // (element i at i * (n + 1))
                for (uint64_t i = 0; i < n; ++i) acc.at(i * (n + 1)), acc.values(d + i, 1, Mirror::None);
            } else {
                acc.values(d, n, Mirror::None);
            }
        }
        at(acc, 1);  // (the first zero: (0, 1), or (1, 0) of one column)
        if (total > nd) acc.repeat(S.r.zero(), total - nd, Mirror::None);
        return acc;
    }
    // Row-major storage of the values (or of the values before a real factor): one span, cut into
    // parts of about 256 KiB, at most 64.
    const C* flat = S.r.contiguous();
    const C* flat_scaled = nullptr;
    if constexpr (rules::Rules<C>::scaled_reads) {
        if (!flat && S.r.scaled_row(0, 0) && (rows == 1 || S.r.scaled_row(1, 0) - S.r.scaled_row(0, 0) == static_cast<std::ptrdiff_t>(n)))
            flat_scaled = S.r.scaled_row(0, 0);
    }
    if (flat || flat_scaled) {
        const double scale = S.r.scale();
        return flat_parts<C>(rows * n, init, flat ? flat : flat_scaled, &a, io::MadeRows{}, flat ? nullptr : &scale);
    }
    // Counts of a two-valued operand over a whole bit triangle: from the order layer's count of
    // its bits (a relation held as lists answers without them), each value repeated once.
    if constexpr (Acc::kCounts) {
        C v[6];
        uint64_t count[6];
        const int k = S.r.value_set(v);
        if (k && S.r.bit_triangle() &&
            S.r.value_counts(order::relation_count(*order::relation_of(*S.r.bit_triangle())), count)) {
            Acc acc = init;
            for (int q = 0; q < k; ++q)
                if (count[q]) acc.repeat(v[q], count[q], Mirror::None);
            return acc;
        }
    }
    // A closure read in full rows: its lower half from C^T's bits (one bit transpose).
    std::unique_ptr<MatrixBase> lower = upper ? nullptr : zip::lower_bits(S);
    const bool bulk = !S.bits && S.r.reads_rows() && !upper;
    const Parts pt = parts_of(rows, n, S.bits);
    const uint64_t tile = pt.tile, spans = pt.spans, span = pt.span, parts = pt.tiles * pt.spans;
    std::vector<Acc> part(parts, init);
    // Only which values occur, of a two-valued operand: done once each value it can take is in.
    C vals[6];
    const int nv = Acc::kCounts || (positions_v<Acc> && m != Mirror::None) ? 0 : S.r.value_set(vals);
    // (Positions of a mirror come out of C order: a part's first nan is not the first.)
    const bool in_order = !(positions_v<Acc> && m != Mirror::None);
    const auto finished = [&](const Acc& acc) {
        if (acc.done()) return in_order;
        if (nv == 0) return false;
        for (int q = 0; q < nv; ++q)
            if (!acc.covers(vals[q])) return false;
        return true;
    };
    // A dense file past the memory whose values are not its bytes as stored (half precision, a
    // complex factor; the rest is the flat span above): each part's rows by FileRows.
    const FileRows<C> file(a, S, !upper && !bulk && spans == 1);
    const uint64_t mir_values = positions_v<Acc> && m != Mirror::None ? span : 0;
    const core::Plan held_scratch = core::Plan::loop(
        "reduce: parts", parts,
        std::max(file.scratch_bytes(1), (bulk ? tile * n : 0) * sizeof(C)) + mir_values * sizeof(C) +
            zip_scratch_bytes<C>(span, S.r.segments_cheap() ? span : n, 1));
    std::atomic<bool> stop{false};
    const auto one_part = [&](size_t t) {
        if (stop.load(std::memory_order_relaxed)) return;
        const uint64_t i0 = (t / spans) * tile, i1 = std::min(rows, i0 + tile);
        const uint64_t jb = (t % spans) * span, je = std::min(n, jb + span);
        zip::Scratch<C> sc(je - jb, S.r.segments_cheap() ? je - jb : n, 1);
        if (file.on) {
            Acc acc = init;
            file.rows(i0, i1, 1, [&](uint64_t r0, uint64_t r1, const C* x) {
                for (uint64_t i = r0; i < r1 && !finished(acc); ++i) reduce_row(S, i, jb, je, acc, sc, x + (i - r0) * n, m, i * n);
                return !finished(acc) && !stop.load(std::memory_order_relaxed);
            });
            if (!positions_v<Acc> && finished(acc)) stop.store(true, std::memory_order_relaxed);
            part[t] = acc;
            return;
        }
        const core::PoolScratch<C> blk(bulk ? (i1 - i0) * n : 0), mir(positions_v<Acc> && m != Mirror::None ? je - jb : 0);
        if (bulk) S.r.rows(i0, i1, blk.get());
        Acc acc = init;
        for (uint64_t i = i0; i < i1 && !finished(acc) && !stop.load(std::memory_order_relaxed); ++i) {
            const C* row = bulk ? blk.get() + (i - i0) * n : nullptr;
            if (!upper) {
                reduce_row(S, i, jb, je, acc, sc, row, m, i * n);
                continue;
            }
            // The upper triangle: the diagonal stands for itself, the rest for its mirror too.
            if (m == Mirror::None) {
                if (std::max(jb, i) < je) reduce_row(S, i, std::max(jb, i), je, acc, sc, row, m, i * n);
                continue;
            }
            if (i >= jb && i < je) reduce_row(S, i, i, i + 1, acc, sc, row, Mirror::None, i * n);
            const uint64_t j0 = std::max(jb, i + 1);
            if (j0 >= je) continue;
            if constexpr (positions_v<Acc>) {
                // The row's values, then their mirror at its own positions: column i below the
                // diagonal, (j, i) at j * n + i (positions out of C order: the accumulator keeps
                // the first of equal values).
                reduce_row(S, i, j0, je, acc, sc, row, Mirror::None, i * n);
                C* y = mir.get();
                for (uint64_t j = j0; j < je;) {
                    const zip::Piece<C> p = zip::piece_of(S, i, j, je, sc.a);
                    const uint64_t e = std::min(p.end, je);
                    const C* x = zip::values_of(S, p, i, j, e, sc.a, sc.sa, static_cast<const C*>(nullptr));
                    for (uint64_t q = j; q < e; ++q) y[q - j0] = mirrored_value(x[q - j], m);
                    j = e;
                }
                at(acc, j0 * n + i, n);
                acc.values(y, je - j0, Mirror::None);
                continue;
            }
            reduce_row(S, i, j0, je, acc, sc, row, m, i * n);
        }
        if (!positions_v<Acc> && finished(acc)) stop.store(true, std::memory_order_relaxed);
        part[t] = acc;
    };
    // A two-valued operand usually shows all its values in its first rows: the first part on this
    // thread, the rest (in parallel) only if it did not (waking the pool cost more than the scan).
    // The parts' row tiles in bands the stored-rows source holds (ONE_READ_PATH.md); a dense file
    // FileRows reads walks itself.
    const auto run = [&](uint64_t t0, uint64_t t1) {
        size_t first = t0 * spans;
        const size_t last = std::min<size_t>(parts, t1 * spans);
        if (first == 0 && nv > 0) one_part(first++);
        if (!stop.load(std::memory_order_relaxed)) ParallelFor(first, last, one_part);
        return !stop.load(std::memory_order_relaxed);  // (stopped: the walk reads no later band)
    };
    if (file.on) run(0, (rows + tile - 1) / tile);
    else values::walk_bands(rows, tile, run, S.r);
    return merge_parts(part);
}

// A diagonal or identity read by its n values: f(i, d_i) for each i (d: null, then every value is
// v); false for anything else.
template <typename C, typename F>
bool diagonal_values(const MatrixBase& a, const zip::Side<C>& S, F&& f) {
    const uint64_t n = a.cols();
    if (!S.r.patterned() || a.rows() != n) return false;
    C v{};
    if (a.get_structure() == Structure::IDENTITY && S.r.diagonal_constant(v)) {
        for (uint64_t i = 0; i < n; ++i) f(i, v);
        return true;
    }
    if (!S.r.reads_diagonal()) return false;
    zip::Lazy<C> buf(n);
    const C* d = S.r.diagonal(0, n, buf.get());
    for (uint64_t i = 0; i < n; ++i) f(i, d[i]);
    return true;
}

// One accumulator a line, from init(line).
template <typename Acc, typename Init>
std::vector<Acc> line_accumulators(uint64_t lines, const Init& init) {
    std::vector<Acc> out;
    out.reserve(lines);
    for (uint64_t q = 0; q < lines; ++q) out.push_back(init(q));
    return out;
}

// A diagonal's line q (row or column): its value at q, its zeros from 0 (from 1 on line 0).
template <typename C, typename Acc>
void diagonal_line(Acc& acc, uint64_t q, C v, C zero, uint64_t len) {
    at(acc, q);
    acc.values(&v, 1, Mirror::None);
    at(acc, q == 0 ? 1 : 0);
    if (len > 1) acc.repeat(zero, len - 1, Mirror::None);
}

// Whether a's bits are read from a file with explicit reads (core/ReadRoute.hpp): the lines below
// read them through the mapping (the same values), the bit product kernels (a sum's route) by the
// explicit reads.
template <typename C>
bool explicit_bits(const MatrixBase& a, const zip::Side<C>& S) {
    if (!S.r.two_valued()) return false;
    const MemoryMapper* mp = S.r.bit_triangle() ? S.r.bit_triangle()->require_mapper() : a.require_mapper();
    return core::choose_read_route(*mp).explicit_route();
}

// Whether a's line sums are best read by each_row / each_column (not bits read with explicit reads).
template <typename C>
bool reads_lines(const MatrixBase& a) {
    const zip::Side<C> S(a, a.rows(), a.cols());
    return !explicit_bits(a, S);
}

// Whether a is two-valued (bits, and the views and closures over them).
template <typename C>
bool two_valued(const MatrixBase& a) {
    return zip::Side<C>(a, a.rows(), a.cols()).r.two_valued();
}

// An accumulator's lane type (a placeholder where it has none).
template <typename Acc, typename C, typename = void>
struct LaneOf {
    using type = C;
};
template <typename Acc, typename C>
struct LaneOf<Acc, C, std::void_t<typename Acc::Lane>> {
    using type = std::conditional_t<std::is_void_v<typename Acc::Lane>, C, typename Acc::Lane>;
};
// Lanes of two row blocks of a column as one: the accumulator's join, else their sum.
template <typename Acc, typename Lane>
inline void join_lane(Lane& z, const Lane& y) {
    if constexpr (requires { Acc::join(z, y); }) Acc::join(z, y);
    else z += y;
}
// Rows a lane takes before it is absorbed (32-bit values in 64-bit lanes stay exact).
inline constexpr uint64_t kLaneRows = uint64_t{1} << 16;

// The mirror a line pass reads a packed kind by: a symmetric, antisymmetric, Hermitian or
// skew-Hermitian operand (not bits, a view or a transpose) whose stored triangle is the upper one.
// Its line q is column q above the diagonal (rows i < q) then row q from the diagonal, so both come
// from the stored rows read once, in storage order; read as full rows, the lower half is the stored
// columns, a value of every stored row's page (catalog 565, 569: an 8.5 GB packed file's axis sums
// read it 18-37 times past the memory).
template <typename C>
Mirror line_mirror(const MatrixBase& a, const zip::Side<C>& S) {
    if (S.bits || a.is_subview() || a.is_transposed() || a.rows() != a.cols() || a.rows() < 2) return Mirror::None;
    const Structure s = a.get_structure();
    if (s == Structure::SYMMETRIC) return Mirror::Same;
    if (s == Structure::ANTISYMMETRIC) return Mirror::Negated;
    if constexpr (rules::Rules<C>::is_complex) {
        if (a.get_scalar().imag() == 0.0) {  // (k conj(x) is not conj(k x) for a complex k)
            if (s == Structure::HERMITIAN) return Mirror::Conjugated;
            if (s == Structure::SKEW_HERMITIAN) return Mirror::NegConjugated;
        }
    }
    return Mirror::None;
}

// acc over each line of a mirrored kind (line_mirror): one pass over the stored rows, in blocks of
// rows of about equal stored area. A block's stored rows give each of its rows its row part (the
// diagonal on) and each column right of them a column part (a block's rows, as one span, through a
// transposed tile); line q is then its column parts in block order, then its row part. The mirror
// applies to the column parts of rows (axis 1) and to the off-diagonal row parts of columns
// (axis 0). Positions are along the line. Block accumulators within 64 MB (at least 32 blocks).
// kScale (a complex factor other than +-1 over a mirror, line_mirror): the stored rows are read
// without the view, and each value off the diagonal is the view of its value or of its mirror (the
// diagonal through S's reader: its Hermitian rule).
template <bool kScale, typename C, typename Acc, typename Init>
std::vector<Acc> mirrored_lines_as(const zip::Side<C>& S, uint64_t n, const Init& init, Mirror m, bool by_rows) {
    std::optional<zip::Side<C>> raw;
    [[maybe_unused]] const std::complex<double> k = S.m.get_scalar();
    [[maybe_unused]] const bool conj = S.m.is_conjugated(), 
        c64 = pycauset::visit_dtype_in<std::complex<float>>(S.m.get_data_type(), [](auto) {});  // the stored precision
    if constexpr (kScale) raw.emplace(S.m, n, n, values::Reader<C>(S.m, 1.0, false));
    // The logical value of stored x (mirrored by `to`): the view of its mirror (ViewValue.hpp).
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
    if (mirror_blind_v<Acc>) m = Mirror::Same;
    const Mirror mr = by_rows || m == Mirror::Same ? Mirror::None : m, mc = by_rows && m != Mirror::Same ? m : Mirror::None;
    // (Lanes where they come first: the extremes' lanes were 1.2-2.3x slower here than the
    // transposed tiles, max(S, axis=0) at n = 1-4k, max(A, axis=1) 1.1-1.4x at 6-8k.)
    constexpr bool kLanes = lanes_v<Acc> && lanes_first_v<Acc>;
    std::vector<Acc> out = line_accumulators<Acc>(n, init);
    const uint64_t cap = std::max<uint64_t>(32, (uint64_t{64} << 20) / (n * sizeof(Acc)));  // (32: ParallelFor's least)
    const uint64_t nb = std::clamp<uint64_t>(n / 32, 1, std::min<uint64_t>(64, cap));
    // Block b's first row: the stored area above it is b / nb of the triangle's.
    std::vector<uint64_t> first(nb + 1, n);
    const double area = 0.5 * static_cast<double>(n) * static_cast<double>(n + 1);
    for (uint64_t b = 0; b < nb; ++b) {
        const double left = area * static_cast<double>(nb - b) / static_cast<double>(nb);  // stored area from the row on
        const double r = static_cast<double>(n) + 0.5 - std::sqrt(2.0 * left + 0.25);  // (n - i)(n - i + 1) / 2 = left
        first[b] = std::min<uint64_t>(n, b == 0 ? 0 : static_cast<uint64_t>(std::max(0.0, std::ceil(r))));
    }
    for (uint64_t b = 1; b <= nb; ++b) first[b] = std::max(first[b], first[b - 1]);
    std::vector<std::vector<Acc>> cols(nb);  // block b's column parts, for columns past its first row
    constexpr uint64_t kW = 64;
    const uint64_t th = std::clamp<uint64_t>((uint64_t{1} << 21) / n, 8, 256), kS = th + 64 / sizeof(C);
    using Lane = typename LaneOf<Acc, C>::type;  // (lanes: a column part a running value, a row at a time)
    const core::Plan held_scratch = core::Plan::loop(
        "reduce.mirrored_lines: blocks", nb,
        (th * n + (kLanes ? 0 : kS * kW) + (m == Mirror::Same && !kScale ? 0 : n)) * sizeof(C) +
            (kLanes ? n * sizeof(Lane) : 0) + zip_scratch_bytes<C>(n, n, 1));
    // (On the pool below 32 blocks too, n < 1,024: ParallelFor ran those inline, one thread, and a
    // general p-norm of a packed n = 1,000, which takes this route at every size, was 3.7x slower.)
    ParallelForFew(nb, [&](size_t b) {
        const uint64_t i0 = first[b], i1 = first[b + 1];
        if (i0 >= i1) return;
        cols[b].reserve(n - i0);
        for (uint64_t q = i0; q < n; ++q) cols[b].push_back(init(q));
        Acc* col = cols[b].data() - i0;  // (col[q] for q > i0)
        zip::Scratch<C> sc(n, n, 1);
        const zip::Side<C>& R = kScale ? *raw : S;  // the stored rows' reader
        const core::PoolScratch<C> rows(th * n), T(kLanes ? 0 : kS * kW), mir(m == Mirror::Same && !kScale ? 0 : n);
        const core::PoolScratch<Lane> lanes(kLanes ? n : 0);
        Lane* z = lanes.get();
        if constexpr (kLanes) std::fill(z, z + n, Lane{});
        uint64_t held = 0;
        const auto absorb = [&] {
            if constexpr (kLanes) {
                for (uint64_t c = i0 + 1; c < n; ++c) col[c].absorb(z[c]), z[c] = Lane{};
            }
            held = 0;
        };
        for (uint64_t ra = i0; ra < i1; ra += th) {
            const uint64_t rb = std::min(i1, ra + th);
            // The stored rows [ra, rb) from their diagonals (row r at rows + (r - ra) * n, by column).
            for (uint64_t i = ra; i < rb; ++i) {
                C* dst = rows.get() + (i - ra) * n;
                for (uint64_t j = i; j < n;) {
                    const zip::Piece<C> p = zip::piece_of(R, i, j, n, sc.a);
                    const uint64_t e = std::min(p.end, n);
                    const C* x = zip::values_of(R, p, i, j, e, sc.a, sc.sa, static_cast<const C*>(nullptr));
                    std::copy(x, x + (e - j), dst + j);
                    j = e;
                }
                // Row part: the diagonal, then the rest (mirrored for a column).
                at(out[i], i);
                if constexpr (kScale) {
                    // (A whole row's scratch: a view over bits that was written reads its row there.)
                    out[i].values(zip::values_of(S, zip::piece_of(S, i, i, i + 1, sc.a), i, i, i + 1, sc.a, sc.sa,
                                                 static_cast<const C*>(nullptr)), 1, Mirror::None);
                } else {
                    out[i].values(dst + i, 1, Mirror::None);
                }
                if (i + 1 < n) {
                    const C* x = dst + i + 1;
                    if (kScale || mr != Mirror::None) {
                        C* y = mir.get();
                        for (uint64_t j = i + 1; j < n; ++j) y[j - i - 1] = logical(dst[j], mr);
                        x = y;
                    }
                    at(out[i], i + 1);
                    out[i].values(x, n - i - 1, Mirror::None);
                }
            }
            // Column parts: column c takes rows [ra, min(rb, c)): a row at a time into the lanes, or
            // transposed 64 columns at a time.
            if constexpr (kLanes) {
                for (uint64_t i = ra; i < rb && i + 1 < n; ++i) {
                    const C* x = rows.get() + (i - ra) * n + i + 1;
                    if (kScale || mc != Mirror::None) {
                        C* y = mir.get();
                        for (uint64_t j = 0; j < n - i - 1; ++j) y[j] = logical(x[j], mc);
                        x = y;
                    }
                    Acc::lanes(z + i + 1, x, n - i - 1);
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
                    const uint64_t h = std::min(rb, c) - ra;
                    at(col[c], ra);
                    col[c].values(t + (c - c0) * kS, h, Mirror::None);
                }
            }
        }
        absorb();
    });
    // Line q: the column parts of the blocks above it, in order, then its row part.
    const uint64_t mcols = std::max<uint64_t>(16, words_of(n));
    ParallelFor(0, (n + mcols - 1) / mcols, [&](size_t t) {
        for (uint64_t q = t * mcols; q < std::min(n, (t + 1) * mcols); ++q) {
            uint64_t b = 0;
            while (b < nb && !(first[b] < q && first[b] < first[b + 1])) ++b;
            if (b == nb) continue;  // (line 0: no column part)
            Acc line = cols[b][q - first[b]];
            for (++b; b < nb && first[b] < q; ++b)
                if (first[b] < first[b + 1]) line.merge(cols[b][q - first[b]]);
            line.merge(out[q]);
            out[q] = std::move(line);
        }
    });
    return out;
}
template <typename C, typename Acc, typename Init>
std::vector<Acc> mirrored_lines(const zip::Side<C>& S, uint64_t n, const Init& init, Mirror m, bool by_rows) {
    debug_trace::set_last("reduce.mirrored_lines");
    if constexpr (rules::Rules<C>::is_complex) {
        if (pycauset::detail::complex_factor_kind(S.m.get_scalar()) == 2 && m != Mirror::Same)
            return mirrored_lines_as<true, C, Acc>(S, n, init, m, by_rows);
    }
    return mirrored_lines_as<false, C, Acc>(S, n, init, m, by_rows);
}

// acc over each row of a (NumPy's axis 1): one accumulator a row (init(i)), rows in tiles in
// parallel; positions are columns.
template <typename C, typename Acc, typename Init>
std::vector<Acc> each_row(const MatrixBase& a, const Init& init) {
    const uint64_t rows = a.rows(), n = a.cols();
    std::vector<Acc> out = line_accumulators<Acc>(rows, init);
    if (rows == 0 || n == 0) return out;
    pattern::count_loop(a, work::Route::reduce);
    zip::Side<C> S(a, rows, n);
    if (diagonal_values(a, S, [&](uint64_t i, C v) { diagonal_line(out[i], i, v, S.r.zero(), n); })) return out;
    // A packed kind's rows from its stored rows (one pass; full rows read the stored columns, a
    // page of every stored row each): for a sum's lanes at every size, a count's from n = 3,000
    // (kLanesFrom), and for the others from n = kMirroredRows. Below it the reader's full rows
    // (each a long span) are faster for those (the mirrored column parts are spans of a block's
    // height, 16-32 rows at n = 1-2k: argmax 1.6x, max 1.4x slower at n = 1,024, argmax 1.1x at
    // 5,500; 1.1-1.2x faster from 6,000; with the extremes' lanes max 1.2-2.7x slower at n = 1-3k;
    // fewer, taller blocks 3x slower), and the stored triangle is at most 302 MB: in RAM (the read
    // gate's 16 reads there are its budget, tests/atlas/reads.py).
    // A file (placed there by its size or the memory limit: it can page) takes the stored rows at
    // every size, and so does a float accumulator that counts (a product, a sum of squares, squared
    // deviations, a p-norm's |x|^p): its last bits depend on how its sums are grouped, and the
    // route must not depend on where the operand lives (MEMORY_PLAN.md §3.4; var(S, axis=1)
    // differed between RAM and a file below kMirroredRows, and norm(S, 3, axis=1) by 1 ulp: being
    // mirror-blind says nothing of the grouping).
    constexpr bool kGrouped = Acc::kCounts && !exact_v<Acc>;
    if (const Mirror m = line_mirror(a, S); m != Mirror::None && (kGrouped || n >= mirrored_from<Acc>() || a.is_file_backed()))
        return mirrored_lines<C, Acc>(S, n, init, m, true);
    // A transposed dense operand (whole rows read its storage's columns; a file of any size):
    // bands of rows in the planner's pieces (math/Access.hpp), each stored page read about once a
    // band, the band's rows then reduced from the band. Tiles of rows read by the reader's rows
    // were 16-64 rows tall, each reading a run that short of every stored row: a page of each read
    // by every tile over it. (The symmetric family below kMirroredRows keeps the reader's rows: at
    // most 150 MB stored, and the band's extra pass through memory made max(S, axis=1) 1.7x
    // slower at n = 1448.)
    if (!S.bits && S.r.tiles() && a.get_structure() == Structure::DENSE) {
        const access::Layout& L = S.r.layout();
        const access::Bands bands = access::bands(L, sizeof(C));  // (held for the loop)
        const uint64_t h = bands.rows, parts = 64;
        const core::PoolScratch<C> band(std::min(rows, h) * n);
        for (uint64_t i0 = 0; i0 < rows; i0 += h) {
            const access::Region g{i0, std::min(rows, i0 + h), 0, n};
            const auto pieces = access::plan(L, g);
            ParallelFor(0, pieces.size(), [&](size_t t) {
                S.r.piece(g, pieces[t], [&](uint64_t i, uint64_t a, uint64_t b, const C* x) {
                    std::copy(x, x + (b - a), band.get() + (i - i0) * n + a);
                });
            });
            const uint64_t k = g.i1 - i0, per = (k + parts - 1) / parts;
            ParallelFor(0, (k + per - 1) / per, [&](size_t t) {
                zip::Scratch<C> sc(n, n, 1);
                for (uint64_t i = i0 + t * per; i < std::min(g.i1, i0 + (t + 1) * per); ++i)
                    reduce_row(S, i, 0, n, out[i], sc, band.get() + (i - i0) * n, Mirror::None);
            });
        }
        return out;
    }
    std::unique_ptr<MatrixBase> lower = zip::lower_bits(S);  // (a closure: its lower half from C^T's bits)
    const FileRows<C> file(a, S, true);  // (a dense file past the memory: each tile's rows by FileRows)
    const bool bulk = !file.on && !S.bits && S.r.reads_rows();
    const uint64_t row_cost = S.bits ? (n + 31) / 32 : n;
    const uint64_t target = std::max<uint64_t>(kPartCost, rows * row_cost / 64);
    const uint64_t tile = std::clamp<uint64_t>(target / std::max<uint64_t>(row_cost, 1), 1, rows);
    const core::Plan held_scratch = core::Plan::loop(
        "reduce.rows: tiles", (rows + tile - 1) / tile,
        std::max(file.scratch_bytes(1), (bulk ? tile * n : 0) * sizeof(C)) + zip_scratch_bytes<C>(n, n, 1));
    const auto one_tile = [&](size_t t) {
        const uint64_t i0 = t * tile, i1 = std::min(rows, i0 + tile);
        zip::Scratch<C> sc(n, n, 1);
        if (file.on)
            return file.rows(i0, i1, 1, [&](uint64_t r0, uint64_t r1, const C* x) {
                for (uint64_t i = r0; i < r1; ++i) reduce_row(S, i, 0, n, out[i], sc, x + (i - r0) * n, Mirror::None);
                return true;
            });
        const core::PoolScratch<C> blk(bulk ? (i1 - i0) * n : 0);
        if (bulk) S.r.rows(i0, i1, blk.get());
        for (uint64_t i = i0; i < i1; ++i)
            reduce_row(S, i, 0, n, out[i], sc, bulk ? blk.get() + (i - i0) * n : nullptr, Mirror::None);
    };
    // The row tiles in bands the stored-rows source holds (ONE_READ_PATH.md; FileRows walks a dense file itself).
    const auto run = [&](uint64_t t0, uint64_t t1) { ParallelFor(t0, t1, one_tile); };
    if (file.on) run(0, (rows + tile - 1) / tile);
    else values::walk_bands(rows, tile, run, S.r);
    return out;
}

// Row i's piece from column j of a two-valued operand, kept while the columns move right (a bit run
// or a constant serves the next 64 columns too; piece_of per row and block cost more than the
// counting).
template <typename C>
struct PieceCache {
    zip::Piece<C> p[64];
    uint64_t from[64];
    bool set[64] = {};
    const zip::Piece<C>& get(const zip::Side<C>& S, uint64_t r, uint64_t i, uint64_t j, uint64_t j1, zip::Lazy<C>& buf) {
        if (!set[r] || p[r].end <= j || p[r].mode == zip::Mode::Values) {
            p[r] = zip::piece_of(S, i, j, j1, buf), from[r] = j, set[r] = true;
        } else if (p[r].mode == zip::Mode::Bits) {
            p[r].run.bit0 += j - from[r], from[r] = j;
        }
        return p[r];
    }
};

// A block of h <= 64 rows from r0 by w <= 64 columns from j0 of a two-valued operand as bits: every
// row a bit run of the same two values or a constant that is one of them (or every row the same
// constant), each row's w bits into rows[r], transposed (rows[c]: column c's h bits). False when
// the block mixes others.
template <typename C>
bool bit_block(const zip::Side<C>& S, PieceCache<C>& pc, uint64_t r0, uint64_t h, uint64_t j0, uint64_t w, uint64_t j1,
               zip::Lazy<C>& buf, uint64_t* rows, C& v0, C& v1) {
    int pair = -1;
    for (uint64_t r = 0; r < h; ++r) {
        const zip::Piece<C>& p = pc.get(S, r, r0 + r, j0, j1, buf);
        if (p.end < j0 + w || p.mode == zip::Mode::Values) return false;
        if (pair < 0 && p.mode == zip::Mode::Bits) pair = static_cast<int>(r);
    }
    v0 = pair < 0 ? pc.p[0].value : pc.p[pair].run.v0, v1 = pair < 0 ? pc.p[0].value : pc.p[pair].run.v1;
    const uint64_t mask = low_bits(w);
    for (uint64_t r = 0; r < 64; ++r) {
        if (r >= h) { rows[r] = 0; continue; }
        const zip::Piece<C>& p = pc.p[r];
        if (p.mode == zip::Mode::Bits) {
            if (!(p.run.v0 == v0 && p.run.v1 == v1)) return false;
            rows[r] = zip::load_bits(p.run.words, p.run.bit0, w);
        } else if (p.value == v0) {
            rows[r] = 0;
        } else if (pair < 0 || !(p.value == v1)) {
            return false;
        } else {
            rows[r] = mask;
        }
    }
    transpose_bits64(rows);
    return true;
}

// acc over each column of a (NumPy's axis 0): one accumulator a column (init(j)); positions are
// rows. Parts are blocks of rows by panels of columns, fixed by the shape (a column's blocks merged
// in order). In a part, tiles of rows are read through the reader (every class, view and bit
// matrix, as each_row):
//   lanes      an accumulator with lanes takes each row's values (no transpose);
//   values     otherwise a tile is transposed 64 columns at a time, so a column's values reach its
//              accumulator as a span;
//   bits       a two-valued operand goes by blocks of 64 x 64 bits (one bit transpose each): each
//              column's ones and zeros counted (held a part long while the two values stay), or
//              its first set and clear bit (positions); a block that is not bits as values.
template <typename C, typename Acc, typename Init>
std::vector<Acc> each_column(const MatrixBase& a, const Init& init) {
    const uint64_t rows = a.rows(), n = a.cols();
    std::vector<Acc> out = line_accumulators<Acc>(n, init);
    if (rows == 0 || n == 0) return out;
    pattern::count_loop(a, work::Route::reduce);
    zip::Side<C> S(a, rows, n);
    if (diagonal_values(a, S, [&](uint64_t j, C v) { diagonal_line(out[j], j, v, S.r.zero(), rows); })) return out;
    if (const Mirror m = line_mirror(a, S); m != Mirror::None) return mirrored_lines<C, Acc>(S, n, init, m, false);
    std::unique_ptr<MatrixBase> lower = zip::lower_bits(S);
    const bool bulk = !S.bits && S.r.reads_rows();
    const C* flat = S.r.contiguous();
    const FileRows<C> file(a, S, true);
    // Transposed tiles: column c's values at c * kS (one cache line past kH, an odd number of lines
    // apart, so a row's scattered writes do not share cache sets).
    constexpr uint64_t kH = 256, kW = 64, kS = kH + 64 / sizeof(C);
    constexpr uint64_t kTile = uint64_t{1} << 18;  // values a tile reads at most
    // The split (panels, blocks of rows, tiles: the spans an accumulator takes and the order its
    // parts merge in) is the shape's alone, for RAM and a file alike: a float product or squared
    // deviation groups its sums by it (var(A, axis=0) of a dense n = 4096 float64 differed in the
    // last bits of 3,263 of its columns between RAM and a file, MEMORY_PLAN.md §3.4). Panels of
    // whole 64-column blocks first (a column's per-part costs, its merge and its counts' flush, are
    // paid once a part), then blocks of rows, about 64 parts in all; readers of whole rows (bulk,
    // segments that are not cheap), lanes (a row's values read as stored: panels of a long row
    // cost twice the time at n = 4096) and bits one panel. Their accumulators within 64 MB. (Bits
    // in 64-column panels, 8 bytes of a row, read every page of a block once a panel: a bool
    // triangle's argmax(A, axis=0) 7 reads of its pages through the read gate, a dense bool 16.)
    const bool panels = !lanes_v<Acc> && !bulk && !S.bits && (flat || S.r.segments_cheap());
    uint64_t np = panels ? std::clamp<uint64_t>(n / 64, 1, 64) : 1;
    const uint64_t pw = np == 1 ? n : ((n + np - 1) / np + 63) / 64 * 64;  // a panel's width
    np = (n + pw - 1) / pw;
    // (Blocks of at least 32 rows (64 for bits): one panel of 1024 rows is 32 parts, which
    // ParallelFor spreads over the threads; 16 ran on the calling thread.)
    uint64_t nb = std::clamp<uint64_t>((64 + np - 1) / np, 1, std::max<uint64_t>(1, rows / (S.bits ? 512 : 32)));
    nb = std::min<uint64_t>(nb, std::max<uint64_t>(1, rows * pw >> (lanes_v<Acc> ? 15 : 12)));  // (lanes: 32K values a block)
    nb = std::clamp<uint64_t>(nb, 1, std::max<uint64_t>(1, (uint64_t{64} << 20) / (n * sizeof(Acc))));
    const uint64_t per = S.bits ? ((rows + nb - 1) / nb + 63) / 64 * 64 : (rows + nb - 1) / nb;  // (bits: whole 64-row blocks)
    nb = (rows + per - 1) / per;
    // A file reads the same split by parts of whole panels 8-32 KB of a row wide (as many as make
    // 32 parts; a part's range of each row, neighbouring parts sharing a page at most at their
    // edges), its panels taken in turn within each tile, so a tile's pages are read about once,
    // and fewer than 32 parts still on the pool (ParallelForFew). Panels
    // as parts share the stored pages at their edges, which every part over them reads again in
    // turn, and how often depends on which parts run at once (argmax(A, axis=0) of a dense
    // n = 1448 float64 read 1.35 times its pages through the read gate on 1 thread, 4.7 on 20);
    // page-wide panels still read a 51 GB float32 file 2.4-4 times on Windows (max(A, axis=0):
    // 124-202 GB, sum(A, axis=0)'s whole rows one pass). In memory a part is a block of rows by a
    // panel: the read gate's 16 reads of a panel under a page there are its budget
    // (tests/atlas/reads.py); blocks of a tile's rows read once but were 1.8x slower
    // (argmax(A, axis=0) of float32 at n = 4000, benchmarks/packed_lines.py argF0).
    uint64_t gp = 1;  // panels a part
    if (a.is_file_backed()) {
        const uint64_t bytes = S.bits ? (pw + 7) / 8 : pw * sizeof(C);  // a panel's of a row (a part byte: 1)
        const uint64_t lo = (8192 + bytes - 1) / bytes, hi = (access::kRunBytes + bytes - 1) / bytes;
        gp = std::clamp<uint64_t>(std::clamp<uint64_t>(np * nb / 32, lo, hi), 1, np);
        debug_trace::log_only("reduce.columns: a file's runs");
    }
    const uint64_t width = gp * pw, pp = (n + width - 1) / width;  // a part's columns; parts a block
    // A dense file past the memory whose parts are whole rows (one panel: lanes): each part's rows by
    // FileRows in pieces of whole tiles (the same tiles, so the same values). Parts of a part of
    // each row keep their runs in the mapping.
    const bool walk = file.on && pp == 1;
    // Tile height: 256 rows, fewer for wide panels (a multiple of 64 for bits).
    const uint64_t th = std::max<uint64_t>(S.bits ? 64 : 1, std::min<uint64_t>(kH, kTile / pw) / 64 * 64);
    // A block's lanes (lanes: each block's own, absorbed into its columns' accumulators at the
    // end, in block order), and the accumulators of blocks 1.. (block 0: out) where a part adds
    // to them (bit counts, values without lanes, lanes absorbed within a part): made by their
    // part when it is the block's only one.
    using Lane = typename LaneOf<Acc, C>::type;
    std::vector<std::unique_ptr<core::PoolScratch<Lane>>> lanes(lanes_v<Acc> ? nb : 0);  // (made by its part: one panel)
    const uint64_t hm = std::min(th, per), wm = std::min(n, width), nkm = S.bits && !positions_v<Acc> ? words_of(wm) : 0;
    const core::Plan held_scratch = core::Plan::loop(
        "reduce.columns: parts", nb * pp,
        ((bulk && !walk ? hm * n : 0) + (!flat && !bulk && !walk ? hm * std::min(wm, pw) : 0) +
         (lanes_v<Acc> ? 0 : kS * std::min(wm, kW)) + 2 * nkm) * sizeof(C) +
            (walk ? file.scratch_bytes(th) : 0) + hm * sizeof(const C*) + nkm * (2 * 64 * sizeof(uint64_t) + 1) +
            zip_scratch_bytes<C>(wm, S.r.segments_cheap() ? wm : n, 1),
        lanes_v<Acc> ? nb * n * sizeof(Lane) : 0);
    const bool accs = !lanes_v<Acc> || S.bits || per >= kLaneRows;
    std::vector<std::vector<Acc>> later(accs ? nb - 1 : 0);
    if (pp > 1)
        for (auto& l : later) l = line_accumulators<Acc>(n, init);
    ParallelForFew(nb * pp, [&](size_t t) {
        const uint64_t b = t / pp, i0 = b * per, i1 = std::min(rows, i0 + per);
        const uint64_t j0 = (t % pp) * width, j1 = std::min(n, j0 + width), w = j1 - j0;
        if (accs && pp == 1 && b > 0) later[b - 1] = line_accumulators<Acc>(n, init);
        Acc* acc = b == 0 ? out.data() : accs ? later[b - 1].data() : nullptr;
        zip::Scratch<C> sc(w, S.r.segments_cheap() ? w : n, 1);
        const uint64_t hmax = std::min(th, i1 - i0);
        const core::PoolScratch<C> blk(bulk && !walk ? hmax * n : 0), rowbuf(!flat && !bulk && !walk ? hmax * std::min(w, pw) : 0);
        const C* held_rows = nullptr;  // (walk: the piece's values, row held_from first)
        uint64_t held_from = 0;
        const core::PoolScratch<C> tile(lanes_v<Acc> ? 0 : kS * std::min(w, kW));
        const core::PoolScratch<const C*> rowp(hmax);
        if constexpr (lanes_v<Acc>) lanes[b] = std::make_unique<core::PoolScratch<Lane>>(n);
        Lane* z = lanes_v<Acc> ? lanes[b]->get() : nullptr;
        if constexpr (lanes_v<Acc>) std::fill(z, z + n, Lane{});  // (Lane{}: an empty lane, 0 for a sum)
        C* T = tile.get();
        uint64_t held = 0;  // rows added to the lanes since they were absorbed
        const auto absorb = [&] {
            if constexpr (lanes_v<Acc>) {
                for (uint64_t c = 0; c < w; ++c) acc[j0 + c].absorb(z[c]), z[c] = Lane{};
            }
            held = 0;
        };
        // Columns [ca, cb) of rows [ra, rb) as values.
        const auto values = [&](uint64_t ra, uint64_t rb, uint64_t ca, uint64_t cb) {
            if (bulk && !walk) S.r.rows(ra, rb, blk.get());
            const C** rp = rowp.get();
            for (uint64_t i = ra; i < rb; ++i) {
                if (walk) {
                    rp[i - ra] = held_rows + (i - held_from) * n + ca;
                } else if (flat) {
                    rp[i - ra] = flat + i * n + ca;
                } else if (bulk) {
                    rp[i - ra] = blk.get() + (i - ra) * n + ca;
                } else {
                    C* dst = rowbuf.get() + (i - ra) * std::min(w, pw);
                    for (uint64_t j = ca; j < cb;) {
                        const zip::Piece<C> p = zip::piece_of(S, i, j, cb, sc.a);
                        const uint64_t e = std::min(p.end, cb);
                        const C* x = zip::values_of(S, p, i, j, e, sc.a, sc.sa, static_cast<const C*>(nullptr));
                        std::copy(x, x + (e - j), dst + (j - ca));
                        j = e;
                    }
                    rp[i - ra] = dst;
                }
            }
            if constexpr (lanes_v<Acc>) {
                for (uint64_t r = 0; r < rb - ra; ++r) {
                    if constexpr (positions_v<Acc>) Acc::lanes(z + (ca - j0), rp[r], cb - ca, ra + r);  // (a row's position)
                    else Acc::lanes(z + (ca - j0), rp[r], cb - ca);
                }
                held += rb - ra;
                if (held >= kLaneRows) absorb();
            } else {
                for (uint64_t c0 = ca; c0 < cb; c0 += kW) {
                    const uint64_t wc = std::min(kW, cb - c0);
                    for (uint64_t r = 0; r < rb - ra; ++r) {
                        const C* x = rp[r] + (c0 - ca);
                        for (uint64_t c = 0; c < wc; ++c) T[c * kS + r] = x[c];
                    }
                    for (uint64_t c = 0; c < wc; ++c) {
                        at(acc[c0 + c], ra);
                        acc[c0 + c].values(T + c * kS, rb - ra, Mirror::None);
                    }
                }
            }
        };
        // Bits: each column's ones and zeros (of the values v0 / v1) until the values change, held
        // by 64-column block (a triangle's blocks change values at its diagonal: one flush of the
        // whole width each time cost twice the counting).
        const bool counted = S.bits && !positions_v<Acc>;
        const uint64_t nk = counted ? words_of(w) : 0;
        const core::PoolScratch<uint64_t> counts(2 * nk * 64);
        uint64_t* ones = counts.get();
        uint64_t* zeros = ones + nk * 64;
        std::fill(ones, ones + 2 * nk * 64, uint64_t{0});
        const core::PoolScratch<C> cvs(2 * nk);  // a block's v0, v1
        const core::PoolScratch<unsigned char> counting(nk);
        std::fill(counting.get(), counting.get() + nk, static_cast<unsigned char>(0));
        const auto flush = [&](uint64_t kb) {  // block kb's counts into its columns
            if (!counting.get()[kb]) return;
            const C cv0 = cvs.get()[2 * kb], cv1 = cvs.get()[2 * kb + 1];
            for (uint64_t c = kb * 64; c < std::min(w, kb * 64 + 64); ++c) {
                if (ones[c]) acc[j0 + c].repeat(cv1, Acc::kCounts ? ones[c] : 1, Mirror::None);
                if (zeros[c]) acc[j0 + c].repeat(cv0, Acc::kCounts ? zeros[c] : 1, Mirror::None);
                ones[c] = zeros[c] = 0;
            }
            counting.get()[kb] = 0;
        };
        PieceCache<C> cache;
        const auto finished = [&] {
            bool all_done = accs;  // (lanes alone: their accumulators are not reached before the end)
            for (uint64_t c = 0; c < w && all_done; ++c) all_done = acc[j0 + c].done();
            return all_done;
        };
        if (walk)
            return file.rows(i0, i1, th, [&](uint64_t q0, uint64_t q1, const C* x) {
                held_rows = x, held_from = q0;
                for (uint64_t r0 = q0; r0 < q1; r0 += th) {
                    if (finished()) return false;
                    for (uint64_t c0 = j0; c0 < j1; c0 += pw) values(r0, std::min(q1, r0 + th), c0, std::min(j1, c0 + pw));
                }
                return true;
            });
        for (uint64_t r0 = i0; r0 < i1; r0 += th) {
            const uint64_t r1 = std::min(i1, r0 + th);
            if (finished()) break;
            if (!S.bits) {
                for (uint64_t c0 = j0; c0 < j1; c0 += pw) values(r0, r1, c0, std::min(j1, c0 + pw));
                continue;
            }
            for (uint64_t b0 = r0; b0 < r1; b0 += 64) {
                const uint64_t h = std::min<uint64_t>(64, r1 - b0), all = low_bits(h);
                std::fill(cache.set, cache.set + 64, false);
                for (uint64_t c0 = j0; c0 < j1; c0 += 64) {
                    const uint64_t wc = std::min<uint64_t>(64, j1 - c0);
                    uint64_t bits[64];
                    C v0, v1;
                    if (!bit_block(S, cache, b0, h, c0, wc, j1, sc.a, bits, v0, v1)) {
                        values(b0, b0 + h, c0, c0 + wc);
                        continue;
                    }
                    if constexpr (positions_v<Acc>) {
                        for (uint64_t c = 0; c < wc; ++c) {
                            Acc& q = acc[c0 + c];
                            const uint64_t o = bits[c] & all, z0 = ~bits[c] & all;
                            if (o && !q.covers(v1)) q.at(b0 + std::countr_zero(o)), q.repeat(v1, 1, Mirror::None);
                            if (z0 && !q.covers(v0)) q.at(b0 + std::countr_zero(z0)), q.repeat(v0, 1, Mirror::None);
                        }
                    } else {
                        const uint64_t kb = (c0 - j0) / 64;
                        C* cv = cvs.get() + 2 * kb;
                        if (counting.get()[kb] && !(v0 == cv[0] && v1 == cv[1])) flush(kb);
                        cv[0] = v0, cv[1] = v1, counting.get()[kb] = 1;
                        for (uint64_t c = 0; c < wc; ++c) {
                            const uint64_t k = cpu_detail::popcount_word(bits[c] & all);
                            ones[c0 - j0 + c] += k, zeros[c0 - j0 + c] += h - k;
                        }
                    }
                }
            }
        }
        for (uint64_t kb = 0; kb < nk; ++kb) flush(kb);
    });
    if constexpr (lanes_v<Acc>) {
        if (!accs) {  // the blocks' lanes added in block order (one vector pass each), then absorbed
            Lane* z0 = lanes[0]->get();
            for (uint64_t b = 1; b < nb; ++b) {
                const Lane* __restrict zb = lanes[b]->get();
                for (uint64_t j = 0; j < n; ++j) join_lane<Acc>(z0[j], zb[j]);
            }
            for (uint64_t j = 0; j < n; ++j) out[j].absorb(z0[j]);
            return out;
        }
    }
    // Each column's blocks merged in order (a block's accumulator, then its lanes), the columns
    // in parallel.
    const uint64_t mc = std::max<uint64_t>(16, words_of(n));
    ParallelFor(0, nb > 1 || lanes_v<Acc> ? (n + mc - 1) / mc : 0, [&](size_t t) {
        for (uint64_t j = t * mc; j < std::min(n, (t + 1) * mc); ++j)
            for (uint64_t b = 0; b < nb; ++b) {
                if (b > 0 && accs) out[j].merge(later[b - 1][j]);
                if constexpr (lanes_v<Acc>) out[j].absorb(lanes[b]->get()[j]);
            }
    });
    return out;
}

}  // namespace pycauset::reduce
