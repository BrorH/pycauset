#pragma once
// TRIAL (part B, step 1; not for merge): the once-through loop in its general form. K operands read
// together, M results written (0, 1, 2), an optional running value a part, an optional early stop.
// The four families (map, zip, reduce, scan) are settings of it, and so are the combinations none
// of them has (two operands into one number, two results of one read).
//
// Three halves, each written once:
//   the row source  rows_block (a block of whole rows side by side, whatever the class and however
//                   short the rows) and zip::piece_of (a row cut into spans, bits and constants);
//   the driver      run: the flat span, the tiles, the bands of a file, the parts' running values;
//   the step        the operation: a struct (below) whose `span` is the innermost loop.
// The driver takes no argument that names the operation: what it may ask is what the step declares.
//
// A step is a struct with
//     static constexpr size_t kIn;           // operands
//     using Outs = std::tuple<...>;          // the results' element types
//     using State = ...;                     // the running value of a part (None: none)
//     static constexpr bool kLines;          // it starts again at every row (`begin`), a row never cut
//     static constexpr bool kMerged;         // its value depends on how the values are grouped into
//                                            // parts: the parts are the shape's alone
//     static constexpr bool kJoins;          // rows side by side may be given as one span
//     static constexpr bool kBits;           // `picked` takes bits (else they come as values)
//     State init() const;
//     void span(State&, const Ptrs& x, const std::array<C, K>& k, uint64_t len, Tuple o) const;
//     void picked(State&, const std::array<zip::Piece<C>, K>& p, uint64_t len, Tuple o) const;
//     optional: begin(State&); done(const State&); apart() (the step of a span that stands for
//               itself only, where a symmetric operand is read over its upper half)

#include <array>
#include <atomic>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

#include "ReduceFamily.hpp"
#include "ScanFamily.hpp"

namespace pycauset::stream {

struct None {};

template <typename C, size_t K>
using Ptrs = std::array<const C*, K>;
template <typename C, size_t K>
using Sides = std::array<zip::Side<C>, K>;

template <typename Tuple>
struct PointersOf;
template <typename... T>
struct PointersOf<std::tuple<T...>> {
    using type = std::tuple<T*...>;
};
template <typename... T>
PYCAUSET_SCALAR_INLINE std::tuple<T*...> plus(const std::tuple<T*...>& o, uint64_t j) {
    return std::apply([&](auto*... p) { return std::tuple<T*...>{(p + j)...}; }, o);
}

// The step's innermost loop as a function of its own: inlined into the driver, GCC kept a dead
// spill of every value in it (abs of float64: 4 instructions a value, not 3).
template <typename Step, typename C, size_t K, typename O>
PYCAUSET_NOINLINE void span_of(const Step& step, typename Step::State& st, const Ptrs<C, K>& x, const std::array<C, K>& k,
                                     uint64_t len, O o) {
    step.span(st, x, k, len, o);
}

// ---------------------------------------------------------------- the row source

// Rows of at most this many values are read as blocks where their bits would be read a row at a time.
inline constexpr uint64_t kShortRow = 64;
// The values a block holds (it stays in the first cache).
inline constexpr uint64_t kBlockValues = uint64_t{1} << 12;

// Whether whole rows of s are best read a block at a time (rows_block): a class whose rows are read
// in bulk anyway, a dense storage (its rows lie side by side: one conversion for the block), short rows
// of bits, a repeated operand beside such a one.
template <typename C>
bool by_blocks(const zip::Side<C>& s, uint64_t n, Structure st) {
    if (st != Structure::DENSE) return false;
    if (s.row_bc || s.col_bc) return n <= kShortRow;
    if (s.bits) return n <= kShortRow && s.r.bit_triangle() == nullptr;
    // (A longer row is converted a piece at a time as the loop goes: a whole one left the cache, a
    // cumulative sum of 1 x 1,000,000 int32 was 1.5x slower.)
    return (s.r.reads_stored() && n <= scan::kPiece) || s.r.reads_rows(st) || (n <= kShortRow && !s.r.zeros_known());
}
// Rows [i0, i1) of s as the loop sees it (n wide, broadcast) side by side: in storage where they
// lie so in C, else in buf.
template <typename C>
const C* rows_block(const zip::Side<C>& s, uint64_t i0, uint64_t i1, uint64_t n, C* buf, zip::Lazy<C>& row) {
    if (s.row_bc) {
        const C* x = s.r.segment(0, 0, n, row.get());
        for (uint64_t i = i0; i < i1; ++i) std::copy(x, x + n, buf + (i - i0) * n);
        return buf;
    }
    if (s.col_bc) {
        for (uint64_t i = i0; i < i1; ++i) std::fill_n(buf + (i - i0) * n, n, *s.r.segment(i, 0, 1, row.get()));
        return buf;
    }
    if (s.r.reads_stored())
        if (const void* bytes = s.r.stored_bytes(i0, 0, n)) return s.r.from_stored(i0, i1, bytes, buf);
    if (!s.r.rows(i0, i1, buf)) s.r.read(i0, i1, buf);
    return buf;
}

// ---------------------------------------------------------------- the results

// One result: rows as pointers of its element type, a bool result stored as bits through bytes.
template <typename Out>
class Sink {
public:
    Sink(MatrixBase& m, bool whole) : stored_(m, whole), rows_(stored_.rows<Out>()) {}
    Out* flat(uint64_t q, uint64_t len) { return rows_.flat(q, len); }
    void put_flat(Out* p, uint64_t q, uint64_t len) { rows_.put_flat(p, q, len); }
    Out* row(uint64_t i, uint64_t j0, uint64_t j1, uint64_t c0) { return rows_.get(i, j0, j1, c0); }
    void put_row(Out* p, uint64_t i, uint64_t j0, uint64_t j1, uint64_t c0) { rows_.put(p, i, j0, j1, c0); }
    Out* block(uint64_t i0, uint64_t len) { return rows_.span(i0, len); }
    void put_block(Out* p, uint64_t i0, uint64_t len) { rows_.put_span(p, i0, len); }
    void finish() { stored_.finish(); }

private:
    io::Stored stored_;
    io::Rows<Out> rows_;
};
template <typename Tuple>
struct Sinks;
template <typename... T>
struct Sinks<std::tuple<T...>> {
    static constexpr size_t kOut = sizeof...(T);
    using Pointers = std::tuple<T*...>;
    std::tuple<std::unique_ptr<Sink<T>>...> many;  // (two results and more)
    template <typename G>
    Pointers each(G&& g) {
        return std::apply([&](auto&... s) { return Pointers{g(*s)...}; }, many);
    }
    template <typename G>
    void put(const Pointers& p, G&& g) {
        [&]<size_t... Q>(std::index_sequence<Q...>) { (g(*std::get<Q>(many), std::get<Q>(p)), ...); }(std::index_sequence_for<T...>{});
    }
    Sinks(const std::array<MatrixBase*, kOut>& out, bool whole)
        : many([&]<size_t... Q>(std::index_sequence<Q...>) {
              return std::tuple<std::unique_ptr<Sink<T>>...>{std::make_unique<Sink<T>>(*out[Q], whole)...};
          }(std::index_sequence_for<T...>{})) {}
};
template <typename T>
struct Sinks<std::tuple<T>> {  // one result: on the stack
    static constexpr size_t kOut = 1;
    using Pointers = std::tuple<T*>;
    Sink<T> one;
    Sinks(const std::array<MatrixBase*, 1>& out, bool whole) : one(*out[0], whole) {}
    template <typename G>
    Pointers each(G&& g) { return Pointers{g(one)}; }
    template <typename G>
    void put(const Pointers& p, G&& g) { g(one, std::get<0>(p)); }
};
template <>
struct Sinks<std::tuple<>> {  // none: nothing at all
    static constexpr size_t kOut = 0;
    using Pointers = std::tuple<>;
    Sinks(const std::array<MatrixBase*, 0>&, bool) {}
    template <typename G>
    Pointers each(G&&) { return {}; }
    template <typename G>
    void put(const Pointers&, G&&) {}
};
template <typename S>
void finish(S& sinks) {
    sinks.put(sinks.each([](auto&) { return nullptr; }), [](auto& s, auto*) { s.finish(); });
}

// ---------------------------------------------------------------- the driver

// zip::piece_of written in place: returned and copied, a bit run's fields were loaded 32 bytes at a
// time just after being stored 8 at a time (14 ns a row of a bool sum). In step 1 piece_of itself.
template <typename C>
PYCAUSET_SCALAR_INLINE void piece_into(zip::Piece<C>& p, const zip::Side<C>& s, uint64_t i, uint64_t j, uint64_t j1, zip::Lazy<C>& buf) {
    if (s.bits && !s.col_bc && s.r.bit_run(i, j, p.run)) {
        p.mode = zip::Mode::Bits, p.end = std::min(j1, p.run.end);
        return;
    }
    p = zip::piece_of(s, i, j, j1, buf);
}

// Row i's columns [j0, j1), every operand's pieces cut where the nearest ends (Stored: into o; else
// for the running value only).
template <bool Stored, typename Step, typename C, size_t K, typename O>
void cut_row(const Step& step, typename Step::State& st, const Sides<C, K>& S, uint64_t i, uint64_t j0, uint64_t j1,
             const O& o, zip::ScratchN<C, K>& sc, const Ptrs<C, K>& blk) {
    for (uint64_t j = j0; j < j1;) {
        const auto go = [&](const std::array<zip::Piece<C>, K>& p) {
            O to = o;
            if constexpr (Stored) to = plus(o, j);
            uint64_t e = j1;
            bool values = false;
            for (size_t q = 0; q < K; ++q) {
                e = std::min(e, p[q].end);
                values = values || p[q].mode == zip::Mode::Values || (!Step::kBits && p[q].mode == zip::Mode::Bits);
            }
            if (!values) {
                step.picked(st, p, e - j, to);
            } else {
                Ptrs<C, K> x;
                std::array<C, K> k;
                for (size_t q = 0; q < K; ++q) {
                    k[q] = p[q].value;
                    x[q] = p[q].mode == zip::Mode::Const ? nullptr : zip::values_of(S[q], p[q], i, j, e, sc.row[q], sc.span[q], blk[q]);
                }
                span_of(step, st, x, k, e - j, to);
            }
            j = e;
        };
        [&]<size_t... Q>(std::index_sequence<Q...>) {
            std::array<zip::Piece<C>, K> p;
            (piece_into(p[Q], S[Q], i, j, j1, sc.row[Q]), ...);
            go(p);
        }(std::make_index_sequence<K>{});
    }
}

template <typename Step>
inline constexpr bool stateless_v = std::is_same_v<typename Step::State, None>;
template <typename Step>
inline constexpr bool stops_v = requires(const Step& s, const typename Step::State& t) { s.done(t); };

// The flat span: `total` values lying side by side in every operand (or one constant), in parts of
// `block` (fixed by the size alone), read by the stored-rows source where a file is on the explicit
// route (map::flat_walk, with an early stop and few heavy parts on the pool: a merged step's).
template <bool Few, typename C, size_t K, typename Body>
void flat_walk(uint64_t total, uint64_t block, const Ptrs<C, K>& flat, const std::array<const MatrixBase*, K>& m, const Body& body) {
    std::array<std::optional<core::ReadRoute>, K> route;
    std::array<size_t, K> slot{};
    bool split = false;
    for (size_t q = 0; q < K; ++q) split = split || (route[q] = io::explicit_route(m[q], flat[q])).has_value();
    const io::Pieces pieces = map::flat_pieces(total, block, sizeof(C), split);
    std::vector<io::StoredRows> walk;
    walk.reserve(K);
    for (size_t q = 0; q < K; ++q) {
        if (!flat[q]) continue;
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
        const auto part = [&](size_t i) {
            const uint64_t t = t0 + i, k0 = t * block, k1 = std::min(v1, k0 + block);
            Ptrs<C, K> x;
            for (size_t q = 0; q < K; ++q) x[q] = flat[q] ? reinterpret_cast<const C*>(at[slot[q]]) + (k0 - v0) : nullptr;
            body(t, k0, k1, x);
        };
        const size_t parts = (v1 - v0 + block - 1) / block;
        if constexpr (Few) ParallelForFew(parts, part);
        else ParallelFor(0, parts, part);
        return true;
    });
}

// The step over every element: S the operands as they broadcast to rows x n, `out` the results
// (all of one class, st: dense, a triangle, the symmetric family), `upper`: the operand is read over
// its upper half, the step's spans off the diagonal standing for their mirrors too.
template <typename Step, typename C, size_t K, size_t M>
typename Step::State run(const Step& step, const Sides<C, K>& S, const std::array<const MatrixBase*, K>& in, uint64_t rows,
                         uint64_t n, const std::array<MatrixBase*, M>& out, bool whole, Structure st = Structure::DENSE,
                         bool has_diagonal = false, bool upper = false) {
    using State = typename Step::State;
    using Outs = typename Step::Outs;
    static_assert(std::tuple_size_v<Outs> == M && Step::kIn == K);
    // (The widest result's bytes size the tiles; none: the operand's.)
    using Out0 = std::tuple_element_t<0, decltype(std::tuple_cat(Outs{}, std::tuple<C>{}))>;
    Sinks<Outs> sinks(out, whole);
    std::vector<State> part;
    const auto parts = [&](size_t count) {
        if constexpr (!stateless_v<Step>) part.assign(count, step.init());
    };
    const auto merged = [&]() -> State {
        finish(sinks);
        if constexpr (stateless_v<Step>) return {};
        else return reduce::merge_parts(part);
    };
    std::atomic<bool> stop{false};
    const auto stopped = [&] {
        if constexpr (stops_v<Step>) return stop.load(std::memory_order_relaxed);
        else return false;
    };
    const bool dense = st == Structure::DENSE && !upper;

    // The flat span.
    if constexpr (!Step::kLines) {
        Ptrs<C, K> flat;
        std::array<C, K> k;
        bool all = dense, any = false;
        for (size_t q = 0; q < K; ++q) {
            flat[q] = S[q].row_bc || S[q].col_bc ? nullptr : S[q].r.contiguous();
            k[q] = S[q].k;
            all = all && (flat[q] || (S[q].row_bc && S[q].col_bc));
            any = any || flat[q];
        }
        if (all && any) {
            const uint64_t total = rows * n;
            const uint64_t block = Step::kMerged
                                       ? std::max<uint64_t>((uint64_t{1} << 16) / sizeof(C),
                                                            std::min<uint64_t>((total + 255) / 256, (uint64_t{4} << 20) / sizeof(C)))
                                       : std::max<uint64_t>(32768 / sizeof(Out0), 1024);
            parts((total + block - 1) / block);
            flat_walk<Step::kMerged>(total, block, flat, in, [&](size_t t, uint64_t k0, uint64_t k1, const Ptrs<C, K>& x) {
                if (stopped()) return;
                const auto o = sinks.each([&](auto& s) { return s.flat(k0, k1 - k0); });
                if constexpr (stateless_v<Step>) {
                    None none;
                    span_of(step, none, x, k, k1 - k0, o);
                } else {
                    span_of(step, part[t], x, k, k1 - k0, o);
                    if constexpr (stops_v<Step>)
                        if (step.done(part[t])) stop.store(true, std::memory_order_relaxed);
                }
                sinks.put(o, [&](auto& s, auto* p) { s.put_flat(p, k0, k1 - k0); });
            });
            return merged();
        }
    }

    // Tiles of rows (or column spans of a few long ones).
    std::array<bool, K> block;
    bool bits = false, joint = dense, bulk = false;
    for (size_t q = 0; q < K; ++q) {
        const bool one = S[q].row_bc && S[q].col_bc;
        block[q] = !one && by_blocks(S[q], n, upper ? Structure::SYMMETRIC : st);
        bits = bits || S[q].bits;
        joint = joint && (one || block[q]);
        bulk = bulk || (block[q] && !S[q].r.reads_stored());
    }
    uint64_t tile, spans, span;
    if constexpr (Step::kMerged) {
        const reduce::Parts pt = reduce::parts_of(rows, n, bits);
        tile = pt.tile, spans = pt.spans, span = pt.span;
    } else {
        const zip::Tiling tl = zip::tiling<C, Out0>(rows, n, bulk, Step::kLines);
        tile = tl.tile, spans = tl.spans, span = tl.span;
    }
    if (spans > 1) joint = false, block.fill(false);
    const uint64_t tiles = (rows + tile - 1) / tile;
    // Rows a block holds: about kBlockValues of them, a tile's where the class reads its columns.
    const uint64_t step_rows = bulk && n > kShortRow ? tile : std::min(tile, std::max<uint64_t>(1, kBlockValues / n));
    bool any_block = false;
    for (size_t q = 0; q < K; ++q) any_block = any_block || block[q];
    parts(tiles * spans);
    // Whether each row of the result is one span of values of every operand: no bits, no constant
    // piece (a structural zero, a diagonal's constant, a repeated operand) inside it.
    bool plain = !Step::kLines;
    std::array<C, K> constants{};
    for (size_t q = 0; q < K; ++q) {
        C d;
        plain = plain && !S[q].row_bc && !S[q].col_bc && !S[q].bits && !S[q].r.diagonal_constant(d) &&
                (!S[q].r.zeros_known() || (S[q].r.patterned() && st == Structure::TRIANGULAR &&
                                           S[q].r.columns(0).j0 <= pattern::stored_columns(st, has_diagonal, 0, n).j0));
    }
    const auto one_task = [&](size_t t) {
        if (stopped()) return;
        const uint64_t i0 = (t / spans) * tile, i1 = std::min(rows, i0 + tile);
        const uint64_t jb = (t % spans) * span, je = std::min(n, jb + span);
        zip::ScratchN<C, K> sc;
        for (size_t q = 0; q < K; ++q) {
            sc.row[q].resize(S[q].r.segments_cheap() ? std::max<uint64_t>(je - jb, 1) : std::max(in[q]->cols(), n));
            sc.span[q].resize(je - jb);
        }
        std::array<zip::Lazy<C>, K> held;
        for (size_t q = 0; q < K; ++q) held[q].resize(block[q] ? step_rows * n : 0);
        State state = step.init();
        const uint64_t h = any_block ? step_rows : i1 - i0;
        for (uint64_t r0 = i0; r0 < i1 && !stopped(); r0 += h) {
            const uint64_t r1 = std::min(i1, r0 + h);
            Ptrs<C, K> blk{};
            for (size_t q = 0; q < K; ++q)
                if (block[q]) blk[q] = rows_block(S[q], r0, r1, n, held[q].get(), sc.row[q]);
            if (joint) {
                const uint64_t len = (r1 - r0) * n;
                std::array<C, K> k;
                for (size_t q = 0; q < K; ++q) k[q] = S[q].k;
                const auto o = sinks.each([&](auto& s) { return s.block(r0, len); });
                if constexpr (Step::kJoins) {
                    span_of(step, state, blk, k, len, o);
                } else {
                    for (uint64_t at = 0; at < len; at += n) {
                        Ptrs<C, K> x;
                        for (size_t q = 0; q < K; ++q) x[q] = blk[q] ? blk[q] + at : nullptr;
                        if constexpr (Step::kLines) step.begin(state);
                        span_of(step, state, x, k, n, plus(o, at));
                    }
                }
                sinks.put(o, [&](auto& s, auto* p) { s.put_block(p, r0, len); });
                continue;
            }
            for (uint64_t i = r0; i < r1; ++i) {
                Ptrs<C, K> x;
                for (size_t q = 0; q < K; ++q) x[q] = blk[q] ? blk[q] + (i - r0) * n : nullptr;
                pattern::Columns c{0, n};
                if constexpr (M > 0) c = pattern::stored_columns(st, has_diagonal, i, n);
                using P = typename Sinks<Outs>::Pointers;
                if constexpr (Step::kLines) {
                    // A line: what lies before the result's stored part goes into the running value
                    // only; a long row's result in pieces.
                    step.begin(state);
                    if (c.j0 > 0) cut_row<false>(step, state, S, i, 0, std::min(c.j0, n), P{}, sc, x);
                    for (uint64_t j0 = c.j0; j0 < n; j0 += scan::kPiece) {
                        const uint64_t j1 = std::min(n, j0 + scan::kPiece);
                        const auto o = sinks.each([&](auto& s) { return s.row(i, j0, j1, c.j0); });
                        cut_row<true>(step, state, S, i, j0, j1, o, sc, x);
                        sinks.put(o, [&](auto& s, auto* p) { s.put_row(p, i, j0, j1, c.j0); });
                    }
                } else {
                    uint64_t j0 = std::max(c.j0, jb);
                    const uint64_t j1 = std::min(c.j1, je);
                    if constexpr (requires { step.apart(); }) {
                        if (upper) {
                            j0 = std::max(j0, i);
                            if (j0 == i && i < j1) cut_row<false>(step.apart(), state, S, i, i, i + 1, P{}, sc, x), ++j0;
                        }
                    }
                    if (j0 >= j1) continue;
                    const auto o = sinks.each([&](auto& s) { return s.row(i, j0, j1, c.j0); });
                    if (plain) {
                        for (size_t q = 0; q < K; ++q) x[q] = x[q] ? x[q] + j0 : S[q].r.segment(i, j0, j1, sc.row[q].get());
                        span_of(step, state, x, constants, j1 - j0, plus(o, j0));
                    } else {
                        cut_row<(M > 0)>(step, state, S, i, j0, j1, o, sc, x);
                    }
                    sinks.put(o, [&](auto& s, auto* p) { s.put_row(p, i, j0, j1, c.j0); });
                }
                if constexpr (stops_v<Step>)
                    if (step.done(state)) {
                        stop.store(true, std::memory_order_relaxed);
                        break;
                    }
            }
        }
        if constexpr (!stateless_v<Step>) part[t] = state;
    };
    // (The parts' block buffers at most, said to the plan where there are any.)
    std::optional<core::Plan> scratch;
    if (any_block) scratch.emplace(core::Plan::loop("stream: tiles", tiles * spans, K * step_rows * n * sizeof(C)));
    std::vector<values::BandOperand> bands;
    bands.reserve(K);
    for (const auto& s : S) bands.push_back(values::band_operand(s.r));
    values::walk_bands_of(rows, tile, [&](uint64_t t0, uint64_t t1) {
        ParallelFor(t0 * spans, t1 * spans, one_task);
        return !stopped();
    }, bands);
    return merged();
}

// ---------------------------------------------------------------- the four shapes as steps

// out = f(a).
template <typename C, typename Out, typename F>
struct MapStep {
    static constexpr size_t kIn = 1;
    using Outs = std::tuple<Out>;
    using State = None;
    static constexpr bool kLines = false, kMerged = false, kJoins = true, kBits = true;
    F f;
    State init() const { return {}; }
    static void store(const F g, const C* __restrict x, uint64_t len, Out* __restrict o) {
        if constexpr (rules::Rules<Out>::is_half) {
            using R = decltype(g(C{}));
            static_assert(std::is_same_v<R, float>, "trial: half precision from single");
            constexpr uint64_t kChunk = 512;
            float tmp[kChunk];
            for (uint64_t k0 = 0; k0 < len; k0 += kChunk) {
                const uint64_t m = std::min(kChunk, len - k0);
                for (uint64_t k = 0; k < m; ++k) tmp[k] = g(x[k0 + k]);
                cpu_detail::floats_to_halves(tmp, reinterpret_cast<uint16_t*>(o + k0), m);
            }
        } else {
            for (uint64_t k = 0; k < len; ++k) o[k] = static_cast<Out>(g(x[k]));
        }
    }
    Out one(C x) const {
        Out v[8]{};
        store(f, &x, 1, v);
        return v[0];
    }
    void span(State&, const Ptrs<C, 1>& x, const std::array<C, 1>&, uint64_t len, std::tuple<Out*> o) const {
        store(f, x[0], len, std::get<0>(o));
    }
    void picked(State&, const std::array<zip::Piece<C>, 1>& p, uint64_t len, std::tuple<Out*> o) const {
        Out* const to = std::get<0>(o);
        if (p[0].mode == zip::Mode::Bits) select_words(p[0].run.words, p[0].run.bit0, len, one(p[0].run.v0), one(p[0].run.v1), to);
        else std::fill(to, to + len, one(p[0].value));
    }
};

// out = f(a, b), an integer result's extremes measured as it is written (the running value).
template <typename Out>
struct Range {
    Out lo{}, hi{};
    bool seen = false, dropped = false;
    void merge(const Range& o) {
        dropped = dropped || o.dropped;
        if (!o.seen) return;
        lo = seen ? std::min(lo, o.lo) : o.lo, hi = seen ? std::max(hi, o.hi) : o.hi, seen = true;
    }
};
template <typename C, typename Out, typename F>
struct ZipStep {
    static constexpr size_t kIn = 2;
    using Outs = std::tuple<Out>;
    static constexpr bool kRange = rules::Rules<Out>::is_int && zip::kKeepBounds<F>;
    using State = std::conditional_t<kRange, Range<Out>, None>;
    static constexpr bool kLines = false, kMerged = false, kJoins = true, kBits = true;
    F f;
    bool on = false;
    State init() const { return {}; }
    void span(State& st, const Ptrs<C, 2>& x, const std::array<C, 2>& k, uint64_t len, std::tuple<Out*> o) const {
        Out* const to = std::get<0>(o);
        if (x[0] && x[1]) zip::zip_span_fast(x[0], x[1], to, len, f);
        else zip::zip_span_or_k(x[0], k[0], x[1], k[1], to, len, f);
        if constexpr (kRange) {
            if (!on || !len) return;
            const Out* __restrict p = to;
            Out l = p[0], h = p[0];
            for (uint64_t q = 0; q < len; ++q) l = p[q] < l ? p[q] : l, h = h < p[q] ? p[q] : h;
            st.merge({l, h, true, false});
        }
    }
    void picked(State& st, const std::array<zip::Piece<C>, 2>& p, uint64_t len, std::tuple<Out*> o) const {
        Out* const to = std::get<0>(o);
        const auto two = [](const zip::Piece<C>& q) { return q.mode == zip::Mode::Bits ? std::array<C, 2>{q.run.v0, q.run.v1} : std::array<C, 2>{q.value, q.value}; };
        const std::array<C, 2> a = two(p[0]), b = two(p[1]);
        const auto y = [&](int i, int j) { return zip::narrow1<Out>(f(a[i], b[j])); };
        const bool ba = p[0].mode == zip::Mode::Bits, bb = p[1].mode == zip::Mode::Bits;
        if (ba && bb) {
            const Out tab[4] = {y(0, 0), y(0, 1), y(1, 0), y(1, 1)};
            zip::pick4_words(p[0].run.words, p[0].run.bit0, p[1].run.words, p[1].run.bit0, len, tab, to);
        } else if (ba) {
            select_words(p[0].run.words, p[0].run.bit0, len, y(0, 0), y(1, 0), to);
        } else if (bb) {
            select_words(p[1].run.words, p[1].run.bit0, len, y(0, 0), y(0, 1), to);
        } else {
            std::fill(to, to + len, y(0, 0));
        }
        if constexpr (kRange) st.dropped = true;
    }
};

// One value from every element (an accumulator of the reduce family; no positions in the trial).
template <typename C, typename Acc>
struct FoldStep {
    static constexpr size_t kIn = 1;
    using Outs = std::tuple<>;
    using State = Acc;
    static constexpr bool kLines = false, kMerged = true, kJoins = reduce::exact_v<Acc>, kBits = true;
    Acc start;
    reduce::Mirror m = reduce::Mirror::None;
    State init() const { return start; }
    FoldStep apart() const { return {start, reduce::Mirror::None}; }
    void span(State& st, const Ptrs<C, 1>& x, const std::array<C, 1>&, uint64_t len, std::tuple<>) const { st.values(x[0], len, m); }
    void picked(State& st, const std::array<zip::Piece<C>, 1>& p, uint64_t len, std::tuple<>) const {
        if (p[0].mode == zip::Mode::Const) return st.repeat(p[0].value, len, m);
        const auto& r = p[0].run;
        const uint64_t ones = reduce::count_bits(r.words, r.bit0, len);
        if (ones) st.repeat(r.v1, ones, m);
        if (len > ones) st.repeat(r.v0, len - ones, m);
    }
};

// A running value along each row, every prefix kept (a step of the scan family).
template <typename R, typename Out, typename F>
struct ScanStep {
    static constexpr size_t kIn = 1;
    using Outs = std::tuple<Out>;
    static constexpr bool kLines = true, kMerged = false, kJoins = false, kBits = false;
    F f;
    const char* name;
    DataType dt;
    struct State {
        R r{};
        bool started = false;
        void merge(const State&) {}
    };
    State init() const { return {}; }
    void begin(State& st) const { st.started = false; }
    template <typename G>
    void in_run(State& st, G&& g) const {
        scan::Run<R, Out, F> run{f, st.r, st.started, name, dt};
        g(run);
        st.r = run.r, st.started = run.started;
    }
    void span(State& st, const Ptrs<R, 1>& x, const std::array<R, 1>&, uint64_t len, std::tuple<Out*> o) const {
        in_run(st, [&](auto& run) { run.values(x[0], len, std::get<0>(o)); });
    }
    void picked(State& st, const std::array<zip::Piece<R>, 1>& p, uint64_t len, std::tuple<Out*> o) const {
        in_run(st, [&](auto& run) { run.repeat(p[0].value, len, std::get<0>(o)); });
    }
};

// ---------------------------------------------------------------- combinations no family has

// Two operands into one number: the sum of products (integers exact, floats in double).
template <typename C>
struct DotStep {
    static constexpr size_t kIn = 2;
    using Outs = std::tuple<>;
    static constexpr bool kInt = rules::Rules<C>::is_int;
    struct State {
        std::conditional_t<kInt, int128, double> s = 0;
        void merge(const State& o) { s = s + o.s; }
    };
    static constexpr bool kLines = false, kMerged = true, kJoins = kInt, kBits = true;
    State init() const { return {}; }
    void span(State& st, const Ptrs<C, 2>& x, const std::array<C, 2>& k, uint64_t len, std::tuple<>) const {
        if (!x[0] || !x[1]) {
            const C* const v = x[0] ? x[0] : x[1];
            const C c = x[0] ? k[1] : k[0];
            for (uint64_t q = 0; q < len; ++q) st.s = st.s + static_cast<decltype(st.s)>(v[q]) * static_cast<decltype(st.s)>(c);
            return;
        }
        const C* __restrict a = x[0];
        const C* __restrict b = x[1];
        if constexpr (kInt) {
            // (32-bit values: at most 2^62 a product, two a word: summed in 64 bits by halves.)
            static_assert(sizeof(C) <= 4, "trial: integers of 32 bits");
            int64_t lo = 0, hi = 0;
            for (uint64_t q = 0; q < len; ++q) {
                const int64_t p = static_cast<int64_t>(a[q]) * static_cast<int64_t>(b[q]);
                lo += p & 0xffffffff, hi += p >> 32;
            }
            st.s = st.s + int128(hi) * int128(int64_t{1} << 32) + int128(lo);
        } else {
            for (uint64_t q0 = 0; q0 < len; q0 += 4096) {
                const uint64_t m = std::min<uint64_t>(4096, len - q0);
                double s = 0;
#pragma omp simd reduction(+ : s)
                for (uint64_t q = q0; q < q0 + m; ++q) s += static_cast<double>(a[q]) * static_cast<double>(b[q]);
                st.s += s;
            }
        }
    }
    void picked(State& st, const std::array<zip::Piece<C>, 2>& p, uint64_t len, std::tuple<>) const {
        uint64_t n[4] = {};
        const auto at = [&](const zip::Piece<C>& q, uint64_t k, uint64_t m) {
            return q.mode == zip::Mode::Bits ? zip::load_bits(q.run.words, q.run.bit0 + k, m) : uint64_t{0};
        };
        for (uint64_t k = 0; k < len; k += 64) {
            const uint64_t m = std::min<uint64_t>(64, len - k), u = at(p[0], k, m), v = at(p[1], k, m);
            const uint64_t c = cpu_detail::popcount_word(u & v), cu = cpu_detail::popcount_word(u), cv = cpu_detail::popcount_word(v);
            n[3] += c, n[2] += cu - c, n[1] += cv - c, n[0] += m - cu - cv + c;
        }
        const auto two = [](const zip::Piece<C>& q) { return q.mode == zip::Mode::Bits ? std::array<C, 2>{q.run.v0, q.run.v1} : std::array<C, 2>{q.value, q.value}; };
        const std::array<C, 2> a = two(p[0]), b = two(p[1]);
        using T = decltype(st.s);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                if (n[2 * i + j]) st.s = st.s + static_cast<T>(a[i]) * static_cast<T>(b[j]) * static_cast<T>(static_cast<double>(n[2 * i + j]));
    }
};

// Two results of one read: f(x, y, r) gives the quotient, r the remainder.
template <typename C, typename Out, typename F>
struct PairStep {
    static constexpr size_t kIn = 2;
    using Outs = std::tuple<Out, Out>;
    using State = None;
    static constexpr bool kLines = false, kMerged = false, kJoins = true, kBits = false;
    F f;
    State init() const { return {}; }
    void span(State&, const Ptrs<C, 2>& x, const std::array<C, 2>& k, uint64_t len, std::tuple<Out*, Out*> o) const {
        const F g = f;
        const C *a = x[0], *b = x[1];
        Out* __restrict q = std::get<0>(o);
        Out* __restrict r = std::get<1>(o);
        for (uint64_t i = 0; i < len; ++i) {
            C rem;
            q[i] = static_cast<Out>(g(a ? a[i] : k[0], b ? b[i] : k[1], rem));
            r[i] = static_cast<Out>(rem);
        }
    }
    void picked(State&, const std::array<zip::Piece<C>, 2>& p, uint64_t len, std::tuple<Out*, Out*> o) const {
        C rem;
        const Out q = static_cast<Out>(f(p[0].value, p[1].value, rem));
        std::fill_n(std::get<0>(o), len, q);
        std::fill_n(std::get<1>(o), len, static_cast<Out>(rem));
    }
};

// ---------------------------------------------------------------- entries (the families' own, for the trial)

// The cells the trial's driver has. The others stay with the families: mirror tiles (a transposed or
// symmetric operand under a dense result), a diagonal's n values, a closure's lower half, the factor
// applied in the kernel's own loop, bool results stored as bits.
template <typename C>
bool carried(const zip::Side<C>& s, Structure st) {
    if (s.row_bc || s.col_bc) return true;
    const values::Reader<C>& r = s.r;
    if (r.diagonal_pattern() || r.reads_diagonal() || r.closure_bits() || r.tiles(st) || s.m.is_transposed()) return false;
    if constexpr (rules::Rules<C>::scaled_reads)
        if (r.scaled_row(0, 0)) return false;
    const Structure c = s.m.get_structure();
    return c == Structure::DENSE || c == Structure::TRIANGULAR || is_symmetric_family(c);
}
inline bool carried_result(Structure st) {
    return st == Structure::DENSE || st == Structure::TRIANGULAR || is_symmetric_family(st);
}

template <typename C, typename Out, typename F>
std::unique_ptr<MatrixBase> map_run(const MatrixBase& a, Structure st, bool has_diagonal, DataType out_dt, const F& f) {
    const uint64_t rows = a.rows(), n = a.cols();
    if constexpr (!rules::Rules<Out>::is_bool && (!rules::Rules<Out>::is_half || std::is_same_v<decltype(f(C{})), float>)) {
        if (rows && n && carried_result(st)) {
            const Sides<C, 1> S{zip::Side<C>(a, rows, n)};
            if (carried(S[0], st)) {
                const MatrixBase* const in[] = {&a};
                const core::Plan plan = entry_plan("map", in, result_bytes_of(rows, n, out_dt, st));
                MatrixOptions opts;
                opts.has_diagonal = st == Structure::TRIANGULAR && has_diagonal;
                work::add(double(pattern::stored_count(st, opts.has_diagonal, rows, n)), work::Route::map);
                const MatrixBase* operand = &a;
                std::unique_ptr<MatrixBase> out = core::Destination::take(rows, n, out_dt, st, opts.has_diagonal, true, {&operand, 1});
                if (!out) {
                    UninitializedStorage u;
                    out = ObjectFactory::create_matrix(rows, n, out_dt, st, "", opts);
                }
                run<MapStep<C, Out, F>, C, 1, 1>({f}, S, {&a}, rows, n, {out.get()}, true, st, opts.has_diagonal);
                return out;
            }
        }
    }
    return map::run<C, Out>(a, st, has_diagonal, out_dt, f);
}
// map::unary with the general loop below it.
template <typename F>
std::unique_ptr<MatrixBase> unary(const MatrixBase& a, pattern::Algebra alg, DataType compute, DataType result, const F& f,
                                  const char* trace) {
    if (a.is_transposed()) return map::unary(a, alg, compute, result, f, trace);
    if (alg.zero)
        if (auto r = pattern::zero_result(a, result)) return debug_trace::set_last(trace), std::move(r);
    const Structure st = pattern::unary_result(a, alg, result);
    std::unique_ptr<MatrixBase> out;
    visit_dtype(compute, [&](auto ct) {
        using C = typename decltype(ct)::type;
        if constexpr (values::is_compute_v<C>) {
            if constexpr (F::template accepts<C>) {
                using R = decltype(f(C{}));
                [&]<typename... Outs>(std::tuple<Outs...>*) {
                    visit_dtype_in<Outs...>(result, [&](auto tag) {
                        out = map_run<C, typename decltype(tag)::type>(a, st, pattern::has_diagonal(a), result, f);
                    });
                }(static_cast<typename map::stored_as<R>::types*>(nullptr));
            }
        }
    });
    if (!out) throw std::logic_error("stream::unary: no loop");
    debug_trace::set_last(trace);
    return out;
}

template <typename C, typename Out, typename F>
void zip_run(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, const F& f) {
    const uint64_t rows = out.rows(), n = out.cols();
    const Structure st = out.get_structure();
    if constexpr (!rules::Rules<Out>::is_bool) {
        if (rows && n && carried_result(st)) {
            const Sides<C, 2> S{zip::Side<C>(a, rows, n), zip::Side<C>(b, rows, n)};
            if (carried(S[0], st) && carried(S[1], st)) {
                pattern::count_loop(out, work::Route::zip);
                using Step = ZipStep<C, Out, F>;
                bool on = false;
                if constexpr (Step::kRange) on = st == Structure::DENSE && derived_cache::ranges_on();
                [[maybe_unused]] const auto range =
                    run<Step, C, 2, 1>({f, on}, S, {&a, &b}, rows, n, {&out}, true, st, st == Structure::TRIANGULAR && cls::stored_diagonal(out));
                if constexpr (Step::kRange) {
                    if (on && range.seen && !range.dropped) {
                        Extremes e;
                        e.lo.kind = e.hi.kind = ReductionValue::Kind::Int;
                        e.lo.i = static_cast<int128>(range.lo), e.hi.i = static_cast<int128>(range.hi);
                        record_extremes(out, e);
                    }
                }
                return;
            }
        }
    }
    zip::run<C, Out>(a, b, out, f);
}
template <typename F>
void binary(const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute, const F& f, const char* trace) {
    zip::dispatch<F>(compute, out, [&]<typename C, typename Out>() { zip_run<C, Out>(a, b, out, f); }, trace);
}

template <typename C, typename Acc>
Acc reduce_run(const MatrixBase& a, const Acc& init) {
    static_assert(!reduce::positions_v<Acc> && Acc::kCounts, "trial: a counting accumulator");
    const uint64_t rows = a.rows(), n = a.cols();
    const auto pending = [&] { return a.shared_mapper() && a.shared_mapper()->is_pending(); };
    if (rows && n && !a.is_transposed() && !a.is_subview() && !pending()) {
        const Sides<C, 1> S{zip::Side<C>(a, rows, n)};
        const reduce::Mirror m = reduce::mirror_of<Acc>(a);
        const bool upper = m != reduce::Mirror::None;
        const bool file = a.is_file_backed() && !S[0].r.contiguous() && !S[0].bits && !upper;  // (FileRows)
        if (!file && !(S[0].bits && S[0].r.bit_triangle()) && carried(S[0], upper ? Structure::SYMMETRIC : Structure::DENSE)) {
            const MatrixBase* const in[] = {&a};
            const core::Plan plan = entry_plan("reduce", in, 0);
            pattern::count_loop(a, work::Route::reduce);
            return run<FoldStep<C, Acc>, C, 1, 0>({init, m}, S, {&a}, rows, n, {}, false, Structure::DENSE, false, upper);
        }
    }
    return reduce::run<C>(a, init);
}

template <typename F>
std::unique_ptr<MatrixBase> scan_run(const MatrixBase& a, scan::Lines lines, DataType compute, DataType result, const F& f,
                                     const char* name) {
    const uint64_t rows = a.rows(), n = a.cols();
    std::unique_ptr<MatrixBase> out;
    if (lines == scan::Lines::Rows && !a.is_transposed() && rows && n) {
        visit_dtype(compute, [&](auto ct) {
            using R = typename decltype(ct)::type;
            if constexpr (values::is_compute_v<R>) {
                const Sides<R, 1> S{zip::Side<R>(a, rows, n)};
                const Structure c = a.get_structure();
                if (S[0].r.closure_bits() || (S[0].r.reads_diagonal() && c != Structure::DENSE) || (c != Structure::DENSE && c != Structure::TRIANGULAR && c != Structure::SYMMETRIC))
                    return;
                Structure st = Structure::DENSE;
                bool diag = false;
                if (S[0].r.patterned() && rows == n && scan::zeros_stay<R>(f, S[0].r.zero()))
                    st = Structure::TRIANGULAR, diag = c == Structure::TRIANGULAR ? pattern::has_diagonal(a) : true;
                const MatrixBase* const in[] = {&a};
                const core::Plan plan = entry_plan(name, in, result_bytes_of(rows, n, result, st));
                [&]<typename... Outs>(std::tuple<Outs...>*) {
                    visit_dtype_in<Outs...>(result, [&](auto tag) {
                        using Out = typename decltype(tag)::type;
                        bool created = false;
                        out = scan::result(a, rows, n, result, st, diag, created);
                        pattern::count_loop(*out, work::Route::scan);
                        run<ScanStep<R, Out, F>, R, 1, 1>({f, name, result}, S, {&a}, rows, n, {out.get()}, created, st, diag);
                    });
                }(static_cast<typename scan::stored_as<R>::types*>(nullptr));
            }
        });
    }
    if (!out) return scan::run(a, lines, compute, result, f, name);
    debug_trace::set_last("scan.rows");
    return out;
}

}  // namespace pycauset::stream
