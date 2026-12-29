#pragma once
// The once-through loop (documentation/dev/design/STREAM_FAMILY.md): every element of an operand read
// once, in order along its lines, into a result of the operand's size, with a running value a line.
// It is a family like map, zip and reduce, and the shape those three move onto, one a time.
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
// x and o may be the same storage (out= the operand itself): element k is read before it is written.

#include <algorithm>
#include <cstdint>
#include <memory>

#include "MapFamily.hpp"
#include "Values.hpp"
#include "ZipFamily.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/ParallelUtils.hpp"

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
// Values of whole rows taken together (they stay in the first cache), and the rows short enough for a row at
// a time to cost more than its values.
inline constexpr uint64_t kBlock = uint64_t{1} << 12;
inline constexpr uint64_t kShortRow = 64;

// How whole rows of an operand are had side by side: its storage's own (Stored), the reader's bulk
// read (Bulk: mirror tiles, transposed packed classes, closures' values), or a row at a time.
// Decided by the storage alone.
enum class Rows { Stored, Bulk, Single };
template <typename C>
Rows rows_by(const zip::Side<C>& S) {
    if (S.r.reads_stored()) return Rows::Stored;
    return !S.bits && (S.r.tiles() || S.r.reads_rows()) ? Rows::Bulk : Rows::Single;
}

// Rows [i0, i1), n wide, side by side: the storage itself where it holds them so in C, else in buf.
template <typename C>
const C* rows_block(const zip::Side<C>& S, Rows by, uint64_t i0, uint64_t i1, uint64_t n, C* buf) {
    if (by == Rows::Stored) return S.r.stored_rows(i0, i1, buf);
    if (by == Rows::Bulk) {
        if (S.r.tiles()) return S.r.block(i0, i1, 0, n, buf), buf;
        if (S.r.rows(i0, i1, buf)) return buf;
    }
    zip::Lazy<C> one(1);
    for (uint64_t i = i0; i < i1; ++i)
        for (uint64_t j = 0; j < n;) {
            const zip::Piece<C> p = zip::piece_of(S, i, j, n, one);
            const uint64_t e = std::min(p.end, n);
            C* const to = buf + (i - i0) * n + j;
            if (p.mode == zip::Mode::Const) std::fill(to, to + (e - j), p.value);
            else if (p.mode == zip::Mode::Bits) select_words(p.run.words, p.run.bit0, e - j, p.run.v0, p.run.v1, to);
            else if (const C* x = S.r.segment(i, j, e, to); x != to) std::copy(x, x + (e - j), to);
            j = e;
        }
    return buf;
}

// Rows of a band: a bulk read's page runs, else kBandBytes, at most `most` rows or `values` values,
// and no more than a walk can hold (values::walk_tile).
template <typename C>
uint64_t band_rows(Rows by, uint64_t rows, uint64_t n, uint64_t most, uint64_t values) {
    if (by == Rows::Bulk) return std::clamp<uint64_t>(kPageRun / sizeof(C), std::min<uint64_t>(rows, 32), std::max<uint64_t>(rows, 1));
    return values::walk_tile(rows, std::clamp<uint64_t>(kBandBytes / (n * sizeof(C)), 1, std::max(most, values / n)));
}

// Row i's columns [j0, j1) through the step, cut where the operand's values, bits and constants
// meet; o[j] is the result's (i, j); `row`: the row's values where they were read in bulk.
template <typename Step, typename C, typename Out>
void cut_row(const Step& step, typename Step::State& st, const zip::Side<C>& S, uint64_t i, uint64_t j0, uint64_t j1,
             zip::Scratch<C>& sc, const C* row, Out* o) {
    for (uint64_t j = j0; j < j1;) {
        const zip::Piece<C> p = zip::piece_of(S, i, j, j1, sc.a);
        const uint64_t e = std::min(p.end, j1);
        if (p.mode == zip::Mode::Const) step.repeat(st, p.value, e - j, o + j);
        else step.span(st, zip::values_of(S, p, i, j, e, sc.a, sc.sa, row, 0), e - j, o + j);
        j = e;
    }
}

// Bands of rows in order, body(i0, i1, x) on the calling thread with the band's rows side by side at
// x, read in parallel; the next bands of a file past the memory in flight (values::walk_bands). `beside`:
// the bytes body holds of its own for the whole walk.
template <typename C, typename Body>
void each_band(const zip::Side<C>& S, Rows by, uint64_t rows, uint64_t n, uint64_t beside, const Body& body) {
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
void one_line(const Step& step, const zip::Side<C>& S, Rows by, uint64_t rows, uint64_t n, Sink& dst) {
    typename Step::State st = step.begin();
    if (n > kPiece && by != Rows::Bulk) {  // (long rows: no whole row is held)
        const core::Plan scratch = core::Plan::loop("stream: pieces", 1, zip::scratch_bytes<C>(kPiece, kPiece, 1));
        zip::Scratch<C> sc(kPiece, kPiece, 1);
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
void columns(const Step& step, const zip::Side<C>& S, Rows by, uint64_t rows, uint64_t n, Sink& dst) {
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

// A line along each row: tiles of rows in parallel. A triangular result stores columns [first, n) of
// row i; what lies before them is the operand's structural zero (the caller chose the class for it) and goes
// into the running value only.
template <typename Step, typename C, typename Sink>
void along_rows(const Step& step, const zip::Side<C>& S, Rows by, uint64_t rows, uint64_t n, ResultClass c, Sink& dst) {
    const uint64_t tile = band_rows<C>(by, rows, n, 32, kBlock), piece = std::min(n, kPiece);
    // Whole rows side by side into whole rows side by side, a cache's worth at a time.
    const bool blocks = c.structure == Structure::DENSE && n <= kPiece && !S.r.zeros_known() &&
                        (by != Rows::Single || (n <= kShortRow && !S.r.bit_triangle()));
    const uint64_t some = std::clamp<uint64_t>(kBlock / n, 1, tile);  // rows written at once
    const uint64_t read = by == Rows::Bulk ? tile : blocks && !S.r.contiguous() ? some : 0;  // rows read at once into a buffer
    const auto one_tile = [&](uint64_t t) {
        const uint64_t i0 = t * tile, i1 = std::min(rows, i0 + tile);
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
        zip::Scratch<C> sc(piece, piece, 1);
        for (uint64_t i = i0; i < i1; ++i) {
            typename Step::State state = step.begin();
            const uint64_t first = pattern::stored_columns(c.structure, c.has_diagonal, i, n).j0;
            if (first > 0) step.repeat(state, S.r.zero(), std::min(first, n), nullptr);
            for (uint64_t j0 = first; j0 < n; j0 += kPiece) {
                const uint64_t j1 = std::min(n, j0 + kPiece);
                auto* o = dst.get(i, j0, j1, first);
                cut_row(step, state, S, i, j0, j1, sc, bulk ? bulk + (i - i0) * n : nullptr, o);
                dst.put(o, i, j0, j1, first);
            }
        }
    };
    // (One tile's rows and row buffers for each thread at once.)
    const core::Plan held_scratch = core::Plan::loop("stream: tiles", (rows + tile - 1) / tile,
                                                     read * n * sizeof(C) + zip::scratch_bytes<C>(piece, piece, 1));
    // The tiles in bands the stored-rows source holds (ONE_READ_PATH.md).
    values::walk_bands(rows, tile, [&](uint64_t t0, uint64_t t1) {
        ParallelBlocks(t1 - t0, tile * n, [&](size_t b0, size_t b1) {
            for (size_t t = b0; t < b1; ++t) one_tile(t0 + t);
        });
    }, S.r);
}

// The family's one entry: a's elements through the step, stored as dt (Step::Result) in class c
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
    zip::Side<C> S(a, rows, n);
    const std::unique_ptr<MatrixBase> lower = zip::lower_bits(S);  // (a closure: its lower half from C^T's bits)
    const Rows by = rows_by(S);
    io::Stored stored(*out, created);
    auto dst = stored.template rows<typename Step::Result>();
    if (lines == Lines::One || (lines == Lines::Columns && n == 1)) one_line(step, S, by, rows, n, dst);
    else if (lines == Lines::Columns) columns(step, S, by, rows, n, dst);
    else along_rows(step, S, by, rows, n, c, dst);
    stored.finish();
    return out;
}

}  // namespace pycauset::stream
