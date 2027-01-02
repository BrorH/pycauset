#pragma once
// The walk of the steps without a running value (StreamFamily.hpp: elements), compiled here and nowhere else: a unit
// StreamWalks*.cpp per kind of compute type lists the types the map and zip families have (a pair that is missing
// does not link).
#include "StreamFamily.hpp"

namespace pycauset::stream {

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
        typename values::Reader<C>::BitRun run{};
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

// Rows [i0, i1), columns [j0, j1), of a dense result in memory, n columns wide, written in one call (o: the first): each
// row's bytes given to the sink, which counts them and starts a file's writing.
template <typename Sink, typename Out>
void put_rows(Sink& dst, Out* o, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, uint64_t n) {
    for (uint64_t i = i0; i < i1; ++i, o += n) dst.put(o - j0, dst.place(i, j0, j1, 0), i, j0, j1);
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
    const uint64_t band_bytes = as_bits ? std::min(rows, height) * n : 0;
    const core::Plan held = core::Plan::loop(tasks.size(), S.r.piece_scratch_bytes(std::min(rows, height), n, whole ? n : access::kStrip),
                                             band_bytes - std::min(band_bytes, bands.claim.claimed()));
    C* place = nullptr;
    if constexpr (in_place_v<Step>)
        if (plain) place = dst.span(0, rows * n);
    by_pieces(tasks, words, n, as_bits, whole, row_cols, [&](size_t, const access::PieceTask& p, bool* band) {
        const auto row = [&](uint64_t i, uint64_t a, uint64_t b, const C* x) {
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
        };
        const auto rows_at_once = [&](uint64_t i0, uint64_t i1, uint64_t a, uint64_t b, const C* x) {
            Out* o = plain ? dst.span(0, rows * n) + i0 * n + a : nullptr;  // (every column of a dense result)
            if constexpr (rules::Rules<Out>::is_bool)
                if (as_bits && st == Structure::DENSE) o = band + (i0 - p.g.i0) * n + a;
            if (!o) {
                for (uint64_t i = i0; i < i1; ++i) row(i, a, b, x + (i - i0) * (b - a));
                return;
            }
            Args<C, 1> v;
            v.x[0] = x;
            if (!place || x != place + i0 * n + a) step.rows(v, {b - a}, i1 - i0, b - a, o, n);  // (else in place, as above)
            if (plain) put_rows(dst, o, i0, i1, a, b, n);
        };
        S.r.piece(p.g, p.p, access::Overloaded{row, rows_at_once}, place ? place + p.g.i0 * n : nullptr);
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
    const core::Plan held = core::Plan::loop(chunks, kChunk * (2 * N * sizeof(C) + sizeof(Out)),
                                             static_cast<uint64_t>(std::count(bulk.begin(), bulk.end(), true)) * len * sizeof(C));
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
            sc[q].resize(1, 1), spans[q].resize(m);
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
        for (size_t q = 0; q < N; ++q) bytes += scratch_bytes(S[q], width, S[q].r.segments_cheap() ? width : in[q]->cols());
        return bytes;
    };
    const auto reading = [&](uint64_t h, uint64_t w) {  // the bytes the readers of whole blocks take, one after another
        uint64_t most = 0;
        for (size_t q = 0; q < N; ++q)
            if (read[q]) most = std::max(most, S[q].r.scratch_bytes(h, w));
        return most;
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
        // Every operand's block of a piece, or its one value, into whole rows in memory: the piece in one call.
        bool together = st == Structure::DENSE && !L.folded() && (as_bits || stored.direct());
        for (size_t q = 0; q < N; ++q) together = together && (read[q] || constant[q]);
        const access::Bands bands = access::bands(L, as_bits ? 1 : sizeof(Out));  // (held for the pieces)
        stored.hold(bands);
        const auto tasks = access::piece_tasks(L, rows, n, bands.rows, row_cols);
        uint64_t widest = 0;
        for (const access::PieceTask& p : tasks) {
            const access::Region x = access::piece_box(L, p);
            widest = std::max(widest, blocks * (x.i1 - x.i0) * (x.j1 - x.j0) * sizeof(C) + row_scratch(x.j1 - x.j0) +
                                          reading(x.i1 - x.i0, x.j1 - x.j0));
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
            if (together) {
                Args<C, N> v = k;
                std::array<uint64_t, N> gap{};
                for (size_t q = 0; q < N; ++q)
                    if (box[q]) v.x[q] = box[q], gap[q] = w;
                Out* o = nullptr;
                if constexpr (kBool) o = band + (x.i0 - p.g.i0) * n + x.j0;
                else o = dst.span(0, rows * n) + x.i0 * n + x.j0;
                step.rows(v, gap, h, w, o, n);
                for (uint64_t r = 0; r < h; ++r) bounds.add(t, o + r * n, w);
                if constexpr (!kBool) put_rows(dst, o, x.i0, x.i1, x.j0, x.j1, n);
                return;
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
            by[q] = rows_by(S[q]), read[q] = by[q] == Rows::Bulk;
        }
    const uint64_t blocks = narrow ? N : static_cast<uint64_t>(std::count(read.begin(), read.end(), true));
    const core::Plan held = core::Plan::loop(tiles * spans,
                                             blocks * tile * n * sizeof(C) + reading(tile, n) + (narrow ? (kBool ? tile * n : 0) : row_scratch(span)));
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

}  // namespace pycauset::stream

// One walk: compute type, stored type, operands, kMeasured, kOnlyRead, kSame.
#define PYCAUSET_WALK(C, Out, N, M, O, S)                                                                         \
    template void elements_of(const AnyStep<C, Out, N, M, O, S>&, const std::array<const MatrixBase*, N>&, MatrixBase&, bool);
// A bool result: a predicate of one operand, comparisons and logic of two and three.
#define PYCAUSET_WALKS_BOOL(C)            \
    PYCAUSET_WALK(C, bool, 1, false, false, false) \
    PYCAUSET_WALK(C, bool, 2, true, false, false)  \
    PYCAUSET_WALK(C, bool, 3, true, false, false)
// A result of one operand: an operation, a conversion.
#define PYCAUSET_WALKS_ONE(C, Out)        \
    PYCAUSET_WALK(C, Out, 1, false, false, false) \
    PYCAUSET_WALK(C, Out, 1, false, false, true)
// Of one, two and three operands.
#define PYCAUSET_WALKS(C, Out)            \
    PYCAUSET_WALKS_ONE(C, Out)            \
    PYCAUSET_WALK(C, Out, 2, true, false, false) \
    PYCAUSET_WALK(C, Out, 3, true, false, false)
// An integer result: also of an operation whose results are not measured (& | ^).
#define PYCAUSET_WALKS_INT(C, Out)        \
    PYCAUSET_WALKS(C, Out)                \
    PYCAUSET_WALK(C, Out, 2, false, false, false)
