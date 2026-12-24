#pragma once
// The map family (documentation/dev/design/OPERATOR_LAYER.md §3.4): out = f(a) element by element. One
// loop for every unary element-wise operation; the operation is the functor `f`, a template
// argument of that loop only. An operation declares its algebra (Pattern.hpp), its result dtype
// and the compute dtype it runs in; the family picks the result's class, reads the operand
// through the value reader (Values.hpp) and runs f over the stored part of the result only (a
// triangle's n(n+1)/2 values, a diagonal's n).
//
// A functor is a struct with
//     template <typename C> static constexpr bool accepts;   // the compute types it has a loop for
//     template <typename C> R operator()(C x) const;          // R is C, or C's real type
// The result is stored as R, or narrowed to half precision when the result dtype asks (float16
// results are computed in float32, as NumPy computes them).

#include <algorithm>
#include <array>
#include <atomic>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "pycauset/math/EntryPlan.hpp"
#include "Pattern.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "Values.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/ViewRead.hpp"

namespace pycauset::map {

// The pieces of a flat span of `total` values cut in parts of `part` values (fixed by the size
// alone): whole parts, at most a panel (ooc::kPanelBytes) of `elem`-byte values and a 32nd of
// the span each (the explicit route's two buffers stay a 16th of it), when `split`; else one piece
// (a mapped span: its threads fault their own parts in; by pieces, the 18.4 GB file's sum took
// 13 s, not 11).
inline io::Pieces flat_pieces(uint64_t total, uint64_t part, uint64_t elem, bool split) {
    io::Pieces pieces{{0}};
    const uint64_t step = std::max<uint64_t>(1, std::min(uint64_t{64} << 20, total * elem / 32) / (part * elem)) * part;
    if (split)
        for (uint64_t k = step; k < total; k += step) pieces.starts.push_back(k);
    pieces.starts.push_back(total);
    return pieces;
}

// An element-wise routine's flat span (map's, zip's): `total` values in tasks of `block` (fixed by the size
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
    for (size_t q = 0; q < N; ++q) split = split || (route[q] = io::explicit_route(m[q], flat[q])).has_value();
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


// Row i of a packed result the family writes: its offset from the planner (Access.hpp), asked
// per row without a whole layout (layout_of reads the backing file's name).
inline char* packed_row(MatrixBase& m, uint64_t i) {
    return static_cast<char*>(m.require_mapper()->get_data()) +
           access::packed_layout(static_cast<const TriangularMatrixBase&>(m), 0, nullptr, 0, false).offset(i);
}

// Row i's stored values in a result the family created (its class is known: no cast is a guess).
template <typename Out>
Out* out_row(MatrixBase& m, uint64_t i) {
    if constexpr (rules::Rules<Out>::is_bool) {  // bit storage but for a diagonal's or a symmetric matrix's bytes
        if (m.get_structure() == Structure::DIAGONAL) return static_cast<DiagonalMatrix<bool>&>(m).data() + i;
        if (m.get_structure() != Structure::SYMMETRIC) throw std::logic_error("out_row: a bool result is bits");
        return reinterpret_cast<bool*>(packed_row(m, i));
    } else {
        switch (m.get_structure()) {
            case Structure::DENSE: return static_cast<DenseMatrix<Out>&>(m).data() + i * m.cols();
            case Structure::DIAGONAL: return static_cast<DiagonalMatrix<Out>&>(m).data() + i;
            default: return reinterpret_cast<Out*>(packed_row(m, i));  // a triangle, the symmetric family
        }
    }
}

// The identity: a conversion is the map of x -> x into the result dtype. Where the result is
// stored in the compute type, the reader writes a dense result's rows itself (one pass, no buffer).
struct Identity {
    template <typename C>
    static constexpr bool accepts = true;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x) const { return x; }
};

// f over the stored part of a result of class st (a triangle with its diagonal or without) and
// dtype out_dt (element type Out), reading a in C, whatever a's class. Rows in tiles, in parallel;
// a few long rows (a vector) split into column spans when the reader reads spans from storage.
template <typename C, typename Out, typename F>
std::unique_ptr<MatrixBase> run(const MatrixBase& a, Structure st, bool has_diagonal, DataType out_dt, const F& f) {
    const uint64_t rows = a.rows(), n = a.cols();
    const MatrixBase* const in[] = {&a};
    const core::Plan plan = entry_plan("map", in, result_bytes_of(rows, n, out_dt, st));
    MatrixOptions opts;
    opts.has_diagonal = st == Structure::TRIANGULAR && has_diagonal;
    values::Reader<C> reader(a);
    constexpr bool kHalf = rules::Rules<Out>::is_half;
    constexpr bool kCopy = std::is_same_v<F, Identity>;
    constexpr bool kDirect = kCopy && std::is_same_v<Out, C>;
    // A bool result stored as bits (dense, a triangle): each row's values computed as bytes, then
    // packed into its words (a predicate: isnan, signbit, ...). A diagonal or the symmetric family
    // stores bytes.
    const bool packed = rules::Rules<Out>::is_bool && (st == Structure::DENSE || st == Structure::TRIANGULAR);
    [[maybe_unused]] const bool same_dtype = kCopy && a.get_data_type() == out_dt;  // (a copy: storage bytes where they are the values)
    // o[k] = f(x[k]) for k < len, as Out.
    auto store = [](const F g, const C* __restrict x, uint64_t len, Out* __restrict o) {
        if constexpr (kHalf) {
            // Half precision: computed a chunk at a time, then narrowed in bulk (F16C; one at a
            // time the conversion was a third of a float16 exp). A double precision result is
            // narrowed to single rounding to odd first, so the half is rounded once (float16_t's
            // own rule).
            using R = decltype(g(C{}));
            constexpr bool wide = std::is_same_v<R, double> || std::is_same_v<R, std::complex<double>>;
            constexpr uint64_t kChunk = 512, per = values::is_complex_v<R> ? 2 : 1;
            R tmp[kChunk];
            float narrow[wide ? per * kChunk : 1];
            for (uint64_t k0 = 0; k0 < len; k0 += kChunk) {
                const uint64_t m = std::min(kChunk, len - k0);
                for (uint64_t k = 0; k < m; ++k) tmp[k] = g(x[k0 + k]);
                const float* fl = reinterpret_cast<const float*>(tmp);
                if constexpr (wide) {
                    const double* d = reinterpret_cast<const double*>(tmp);
                    for (uint64_t k = 0; k < per * m; ++k) narrow[k] = detail::double_to_float_round_odd(d[k]);
                    fl = narrow;
                }
                cpu_detail::floats_to_halves(fl, reinterpret_cast<uint16_t*>(o + k0), per * m);
            }
        } else {
            for (uint64_t k = 0; k < len; ++k) o[k] = static_cast<Out>(g(x[k]));
        }
    };
    auto one = [&](C x) {
        // (Room for a full vector store: GCC 15 sees the 8-wide half conversion of the chunk loop
        // and warns, -Werror=array-bounds, on a one-element buffer, though n = 1 never takes it.)
        Out v[8]{};
        store(f, &x, 1, v);
        return v[0];
    };
    // f of the operand's structural zero, for the columns its pattern does not store (a dense
    // result of a triangle or a diagonal: T + 1, D + 1).
    std::optional<Out> fz;
    if (reader.patterned()) fz = one(reader.zero());
    // A dense result of a diagonal or an identity whose off-diagonal maps to +0: zeroed storage,
    // so only the diagonal is written (uint8 identity(3000) exported in 7.8 ms through its rows,
    // np.eye 0.5).
    const bool zeroed = st == Structure::DENSE && reader.diagonal_pattern() && [&] {
        const Out z{};
        return std::memcmp(&*fz, &z, sizeof(Out)) == 0;
    }();
    // The destination's storage where there is one (A += x, out=), else new storage.
    const MatrixBase* operand = &a;
    std::unique_ptr<MatrixBase> out = core::Destination::take(rows, n, out_dt, st, opts.has_diagonal, !zeroed, {&operand, 1});
    if (!out && zeroed) {
        out = ObjectFactory::create_matrix(rows, n, out_dt, st, "", opts);
    } else if (!out) {
        UninitializedStorage u;  // every stored element is written below
        out = ObjectFactory::create_matrix(rows, n, out_dt, st, "", opts);
    }
    // A two-valued operand (causal bits, k * C, a closure C +- C^T): f of its two values once,
    // selected per bit along each run of a row's bits (Reader::bit_run). A closure under a dense
    // result reads its lower half from C^T's bits (one bit transpose; through the element reader
    // 0.5 (C - C^T) at n = 1024 took 2.8 ms).
    const bool bits = reader.two_valued();
    std::unique_ptr<MatrixBase> lower;
    if (bits && st == Structure::DENSE) lower = values::lower_bits(reader);
    // A copy (the identity into its own type) of a result under 2 MiB on one thread: a 384 x 384
    // float32 symmetric matrix written out took 55 us on one and 140-270 on four (each worker's
    // wake-up, the lines it writes moved to the next reader).
    const bool serial = kDirect && rows * n * sizeof(Out) < (uint64_t{2} << 20);
    auto loop = [&](size_t count, const auto& body) {
        if (!serial) return ParallelFor(0, count, body);
        for (size_t t = 0; t < count; ++t) body(t);
    };
    // Row i's columns [j0, j1) of a two-valued operand, o[j] its (i, j): the bit runs, the
    // diagonal's constant, the pattern's zero, and values only where none is (a shifted k * C's
    // lower half).
    auto bit_row = [&](uint64_t i, uint64_t j0, uint64_t j1, Out* o, C* buf) {
        const F g = f;
        C d{};
        const bool dc = reader.diagonal_constant(d);
        const auto c = reader.columns(i);
        for (uint64_t j = j0; j < j1;) {
            typename values::Reader<C>::BitRun run;
            uint64_t e;
            if (reader.bit_run(i, j, run)) {
                e = std::min(j1, run.end);
                select_words(run.words, run.bit0, e - j, one(run.v0), one(run.v1), o + j);
            } else if (dc && j == i) {
                e = j + 1;
                o[j] = one(d);
            } else if (fz && (j < c.j0 || j >= c.j1)) {
                e = j < c.j0 ? std::min(j1, c.j0) : j1;
                std::fill(o + j, o + e, *fz);
            } else {
                e = std::min(j1, j < i ? i : j + 1);
                store(g, reader.segment(i, j, e, buf), e - j, o + j);
            }
            j = e;
        }
    };
    // Row i's columns [j0, j1) of the stored part; `read` the row's values from column r0 when given
    // (a tile read). Written to `to`: to[j - t0] is (i, j) (the sink's piece, or a bool result's
    // bytes before they are packed).
    auto row = [&](uint64_t i, uint64_t j0, uint64_t j1, C* buf, const C* read, Out* to, uint64_t t0 = 0, uint64_t r0 = 0) {
        // A local copy: an int8 / uint8 store may alias anything, so through the reference every
        // store would reload the functor's fields and the loop would not vectorize.
        const F g = f;
        const auto cols = pattern::stored_columns(st, opts.has_diagonal, i, n);
        j0 = std::max(j0, cols.j0), j1 = std::min(j1, cols.j1);
        if (j0 >= j1) return;
        if (fz) {
            const auto src = reader.columns(i);
            const uint64_t s0 = std::clamp(src.j0, j0, j1), s1 = std::clamp(src.j1, s0, j1);
            std::fill(to + (j0 - t0), to + (s0 - t0), *fz);
            std::fill(to + (s1 - t0), to + (j1 - t0), *fz);
            j0 = s0, j1 = s1;
            if (j0 >= j1) return;
        }
        Out* __restrict o = to + (j0 - t0);
        if constexpr (kCopy && !rules::Rules<Out>::is_bool) {  // (half precision too: no round trip through single precision)
            if (const void* p = same_dtype && !read ? reader.stored_bytes(i, j0, j1) : nullptr) {
                std::memcpy(o, p, (j1 - j0) * sizeof(Out));
                return;
            }
        }
        if constexpr (kDirect) {
            if (!read && st == Structure::DENSE && j0 == 0 && j1 == n) {  // the reader's values, in place
                const C* x = reader.segment(i, 0, n, o);
                if (x != o) std::copy(x, x + n, o);
                return;
            }
        }
        if constexpr (rules::Rules<C>::scaled_reads && !kHalf) {
            // A real factor view applied in this loop (the value logical_span gives).
            if (const C* __restrict y = read ? nullptr : reader.scaled_row(i, j0)) {
                const double k = reader.scale();
                for (uint64_t q = 0, len = j1 - j0; q < len; ++q) o[q] = static_cast<Out>(g(static_cast<C>(static_cast<double>(y[q]) * k)));
                return;
            }
        }
        if constexpr (kDirect)
            if (read && read + (j0 - r0) == o) return;  // (the piece put them in place)
        store(g, read ? read + (j0 - r0) : reader.segment(i, j0, j1, buf), j1 - j0, o);
    };
    // A diagonal result of a diagonal or an identity (Pattern.hpp: no other class gives one): its
    // n values as one span, in chunks, or the identity's one value (its rows read whole: n^2).
    // A dense one: the same values on its diagonal, f(zero) elsewhere.
    C dv{};
    const bool constant = a.get_structure() == Structure::IDENTITY && reader.diagonal_constant(dv);
    const bool diagonal = st == Structure::DIAGONAL || (st == Structure::DENSE && reader.diagonal_pattern());
    const bool scattered = !packed && diagonal && (constant || reader.reads_diagonal());
    // The result's values go through one sink (a bool result's words too: io::Bits; a dense
    // diagonal pattern, filled then written on its diagonal, through the mapping). A destination
    // is written whole too (Destination::take: written_whole); one an operand reads is no longer
    // fresh there, so the sink writes it through the mapping.
    io::Stored result_io(*out, !zeroed && !scattered);
    auto dst = result_io.rows<Out>();
    io::Bits words = result_io.bits();
    // Row i's bytes x (columns [c, c + len) of its stored part, c a multiple of 64 past its first
    // column) packed into its words, through the result's sink (io::Bits: a piece ending the row
    // takes its padding words with it).
    auto pack = [&](uint64_t i, uint64_t c, const Out* x, uint64_t len) {
        if constexpr (rules::Rules<Out>::is_bool) {
            const uint64_t w0 = c / 64, w1 = w0 + (len + 63) / 64;
            uint64_t* w = words.get(i, w0, w1);
            for (uint64_t q = 0; 64 * q < len; ++q) w[w0 + q] = pack_bytes(x + 64 * q, std::min<uint64_t>(64, len - 64 * q));
            words.put(w, i, w0, w1);
        }
    };
    // Row i's stored columns within [j0, j1), written by body(o) (o[j] is (i, j)) into the sink.
    const auto through = [&](uint64_t i, uint64_t j0, uint64_t j1, const auto& body) {
        const auto c = pattern::stored_columns(st, opts.has_diagonal, i, n);
        j0 = std::max(j0, c.j0), j1 = std::min(j1, c.j1);
        if (j0 >= j1) return;
        Out* o = dst.get(i, j0, j1, c.j0);
        body(o);
        dst.put(o, i, j0, j1, c.j0);
    };
    if (scattered) {
        const uint64_t k = std::min(rows, n), step = st == Structure::DIAGONAL ? 1 : n + 1;
        Out* o = dst.span(0, st == Structure::DIAGONAL ? k : rows * n);
        if (st == Structure::DENSE && !zeroed) ParallelForRange(0, rows * n, [&](size_t q0, size_t q1) { std::fill(o + q0, o + q1, *fz); });
        const Out v = one(dv);
        constexpr uint64_t kChunk = uint64_t{1} << 14;
        ParallelFor(0, (k + kChunk - 1) / kChunk, [&](size_t t) {
            const uint64_t i0 = t * kChunk, i1 = std::min(k, i0 + kChunk);
            if (constant) {
                for (uint64_t i = i0; i < i1; ++i) o[i * step] = v;
                return;
            }
            const core::PoolScratch<C> buf(i1 - i0);
            if (step == 1) return store(f, reader.diagonal(i0, i1, buf.get()), i1 - i0, o + i0);
            const core::PoolScratch<Out> vals(i1 - i0);
            store(f, reader.diagonal(i0, i1, buf.get()), i1 - i0, vals.get());
            for (uint64_t i = i0; i < i1; ++i) o[i * step] = vals.get()[i - i0];
        });
        dst.put_span(o, 0, st == Structure::DIAGONAL ? k : rows * n);
    } else if (st == Structure::DIAGONAL) {  // (of another class: pack_as) its diagonal read in bulk
        const uint64_t k = std::min(rows, n);
        const core::PoolScratch<C> buf(k);
        read_diagonal(a, buf.get());
        Out* o = dst.span(0, k);
        store(f, buf.get(), k, o);
        dst.put_span(o, 0, k);
    } else if (const C* flat = st == Structure::DENSE && !packed && !serial ? reader.contiguous() : nullptr) {
        // A dense operand stored in C as one span into a dense result: the flat walk (read on the
        // explicit route past the memory: C + 1 of the 18.4 GB file faulted its pages in through
        // the mapping, tile by tile).
        constexpr uint64_t kBlock = std::max<uint64_t>(32768 / sizeof(Out), 1024);
        flat_walk<C, 1>(rows * n, kBlock, {flat}, {&a}, [&](size_t, uint64_t k0, uint64_t k1, const std::array<const C*, 1>& x) {
            Out* o = dst.flat(k0, k1 - k0);
            store(f, x[0], k1 - k0, o);
            dst.put_flat(o, k0, k1 - k0);
        });
    } else if (rows < 32 && reader.segments_cheap() && rows * n >= (uint64_t{1} << 15)) {
        uint64_t spans = std::clamp<uint64_t>(n >> 14, 1, 64), span = (n + spans - 1) / spans;
        if (packed) span = (span + 63) / 64 * 64, spans = (n + span - 1) / span;  // (tasks own whole words)
        ParallelFor(0, rows * spans, [&](size_t t) {
            const core::PoolScratch<C> buf(span);
            const uint64_t i = t / spans, j0 = (t % spans) * span, j1 = std::min(n, j0 + span);
            if (!packed) return through(i, j0, j1, [&](Out* o) { row(i, j0, j1, buf.get(), nullptr, o); });
            const core::PoolScratch<Out> bytes(span);
            row(i, j0, j1, buf.get(), nullptr, bytes.get(), j0);
            pack(i, j0, bytes.get(), j1 - j0);
        });
    } else if (reader.tiles(st)) {
        // A transposed dense operand, or the symmetric family into a dense result: a band of rows
        // at a time in the planner's pieces (math/Access.hpp), stored rows in order, so each
        // stored page is read about once per band (A.T.copy() past the memory: 494; the
        // antisymmetric family into a dense result read its storage 4-9 times through the read gate).
        // A bool result stored as bits: the band's rows as bytes, packed once the band is read.
        const access::Bands bands = access::bands(reader.layout(), sizeof(Out));  // (held for the loops)
        result_io.hold(bands);
        // A dense result in memory (io::Stored::direct) of a bit storage in memory (Reader::resident)
        // by its mirror pieces (a piece gathers 64 rows' words at a time: its scratch is a word per
        // stored row, whatever its width) takes whole rows: bands of 64-row blocks, about 32 of
        // them, each one piece as wide as the result, on the pool however few (ParallelForFew).
        // Pieces kWide columns wide had the workers write parts of the same fresh rows:
        // B.T.astype(float64) in memory at n = 20,000 670 -> 310 ms, astype(int8) 210 -> 78. Past
        // the memory each band reads a part of every stored page, so the planner's bands stay (a
        // band's height is a pass over B: 16+ passes through the read gate in bands of 64 rows).
        const bool whole = !packed && st == Structure::DENSE && result_io.direct() && reader.layout().elem == 0 && reader.resident();
        const uint64_t h = whole ? std::clamp<uint64_t>(rows / 32 / 64 * 64, 64, std::max<uint64_t>(bands.rows, 64)) : bands.rows;
        const auto region = [&](uint64_t i0) {
            return access::Region{i0, std::min(rows, i0 + h), pattern::stored_columns(st, opts.has_diagonal, i0, n).j0, n};
        };
        if (!packed) {
            // Every band's pieces in one loop, taken in order one at a time (each call takes the
            // next: the loop's chunks would spread the workers over a 16th of the result, its
            // stripes all open): the workers go on into the next band while the sink writes the
            // last one's stripes. A loop per band waited for its last piece, then for its stripes
            // all at once: A.T.copy() of a 51 GB file 19% slower on Windows.
            // A copy into a dense result in memory (its sink's bytes are the storage's: io::Stored::direct)
            // gives the pieces its band as their block, so they put the values in place (row() then
            // has nothing to copy): B.T.astype(float64) in memory wrote each value twice.
            Out* in_place = nullptr;
            if constexpr (kDirect)
                if (st == Structure::DENSE && !fz && result_io.direct()) in_place = dst.span(0, rows * n);
            std::vector<std::pair<uint64_t, access::Piece>> all;
            for (uint64_t i0 = 0; i0 < rows; i0 += h)
                for (const access::Piece& p : access::plan(reader.layout(), region(i0), whole ? n : access::kStrip)) all.emplace_back(i0, p);
            std::atomic<size_t> next{0};
            const auto one_piece = [&](size_t) {
                const size_t t = next.fetch_add(1, std::memory_order_relaxed);
                const uint64_t i0 = all[t].first;
                C* tile = nullptr;
                if constexpr (kDirect) tile = in_place ? in_place + i0 * n : nullptr;
                reader.piece(region(i0), all[t].second, [&](uint64_t i, uint64_t j0, uint64_t j1, const C* x) {
                    through(i, j0, j1, [&](Out* o) { row(i, j0, j1, nullptr, x, o, 0, j0); });
                }, tile);
            };
            if (whole && !serial) ParallelForFew(all.size(), one_piece);
            else loop(all.size(), one_piece);
        }
        const core::PoolScratch<Out> band(packed ? std::min(rows, h) * n : 0);
        for (uint64_t i0 = 0; packed && i0 < rows; i0 += h) {
            const access::Region g = region(i0);
            const auto pieces = access::plan(reader.layout(), g);
            loop(pieces.size(), [&](size_t t) {
                reader.piece(g, pieces[t], [&](uint64_t i, uint64_t j0, uint64_t j1, const C* x) {
                    row(i, j0, j1, nullptr, x, band.get() + (i - i0) * n, 0, j0);
                });
            });
            loop(g.i1 - i0, [&](size_t k) {
                const auto cols = pattern::stored_columns(st, opts.has_diagonal, i0 + k, n);
                if (cols.j0 < cols.j1) pack(i0 + k, 0, band.get() + k * n + cols.j0, cols.j1 - cols.j0);
            });
        }
    } else {
        // Tiles of rows: about 128 KB of values (a row-read block stays in cache: a 32-row block
        // of n = 4096 doubles was 1 MB per thread, C + 1 ran at 0.6x; and many small tiles
        // balance: f64 3 - M was 1.15x with 32-row tiles), at most 32 rows and at least 64 tiles
        // where there are rows for them, and at least 4K stored values each (a diagonal result
        // stores one per row: D / 3 in 1024 tiles of 4 values was 2x).
        constexpr uint64_t kWidth = std::max(sizeof(C), sizeof(Out));
        const uint64_t per_row = st == Structure::DIAGONAL ? 1 : std::max<uint64_t>(n, 1);
        uint64_t tile = std::clamp<uint64_t>((uint64_t{1} << 17) / (kWidth * per_row), 1, std::clamp<uint64_t>(rows / 64, 1, 32));
        tile = std::max<uint64_t>(tile, (uint64_t{1} << 12) / per_row);
        // Whole rows read in bulk gather what lies below the diagonal (the symmetric family's
        // mirror, a transposed class's columns) 32 x 32 at a time: tiles of 32 rows (in tiles of
        // 10, a 384 x 384 float32 symmetric write-out ran at 1.15x the packed copy's time).
        const bool whole = !bits && reader.reads_rows(st);
        if (whole) tile = std::max<uint64_t>(tile, std::min<uint64_t>(32, rows));
        loop((rows + tile - 1) / tile, [&](size_t t) {
            const uint64_t i0 = t * tile, i1 = std::min(rows, i0 + tile);
            // A bool result's row as bytes (bytes[j] is column j), then packed.
            const core::PoolScratch<Out> bytes(packed ? n : 0);
            const auto done = [&](uint64_t i) {
                const auto cols = pattern::stored_columns(st, opts.has_diagonal, i, n);
                if (cols.j0 < cols.j1) pack(i, 0, bytes.get() + cols.j0, cols.j1 - cols.j0);
            };
            if (whole) {
                if constexpr (kDirect) {
                    if (st == Structure::DENSE) {  // the rows straight into the result
                        Out* o = dst.span(i0, (i1 - i0) * n);
                        reader.rows(i0, i1, o);
                        dst.put_span(o, i0, (i1 - i0) * n);
                        return;
                    }
                }
                const core::PoolScratch<C> block((i1 - i0) * n);
                reader.rows(i0, i1, block.get());
                for (uint64_t i = i0; i < i1; ++i) {
                    if (!packed) {
                        through(i, 0, n, [&](Out* o) { row(i, 0, n, nullptr, block.get() + (i - i0) * n, o); });
                        continue;
                    }
                    row(i, 0, n, nullptr, block.get() + (i - i0) * n, bytes.get(), 0);
                    done(i);
                }
                return;
            }
            const core::PoolScratch<C> buf(n);
            if (bits) {
                for (uint64_t i = i0; i < i1; ++i) {
                    const auto cols = pattern::stored_columns(st, opts.has_diagonal, i, n);
                    if (cols.j0 >= cols.j1) continue;
                    if (!packed) {
                        through(i, 0, n, [&](Out* o) { bit_row(i, cols.j0, cols.j1, o, buf.get()); });
                        continue;
                    }
                    bit_row(i, cols.j0, cols.j1, bytes.get(), buf.get());
                    done(i);
                }
                return;
            }
            for (uint64_t i = i0; i < i1; ++i) {
                if (!packed) {
                    through(i, 0, n, [&](Out* o) { row(i, 0, n, buf.get(), nullptr, o); });
                    continue;
                }
                row(i, 0, n, buf.get(), nullptr, bytes.get(), 0);
                done(i);
            }
        });
    }
    result_io.finish();
    return out;
}

// The storage types a result computed as R may be stored in: R itself (bool: a predicate's), half precision for a
// floating R (NumPy computes float16 in single precision; a scalar op in double, whose product
// with an unrounded factor is the view's value), and the unsigned dtypes that
// promotion::compute_dtype_for computes in a wider signed R (the storage tier: uint8 in int16 or
// int32, uint16 in int32, uint32 in int64). Only these pairs: each is a whole kernel, and every
// integer dtype for every integer R (64 kernels for each integer operation, 52 never called) was
// half of the compile time of the element-wise units (Build System.md).
template <typename R> struct stored_as { using types = std::tuple<R>; };
template <> struct stored_as<float> { using types = std::tuple<float, float16_t>; };
template <> struct stored_as<double> { using types = std::tuple<double, float16_t>; };
template <> struct stored_as<int16_t> { using types = std::tuple<int16_t, uint8_t>; };
template <> struct stored_as<int32_t> { using types = std::tuple<int32_t, uint16_t, uint8_t>; };
template <> struct stored_as<int64_t> { using types = std::tuple<int64_t, uint32_t>; };

template <typename C, typename F, typename... Outs>
std::unique_ptr<MatrixBase> run_stored(const MatrixBase& a, Structure st, bool has_diagonal, DataType result, const F& f,
                                       std::tuple<Outs...>*) {
    std::unique_ptr<MatrixBase> out;
    ((result == MatrixTraits<Outs>::data_type ? (out = run<C, Outs>(a, st, has_diagonal, result, f), true) : false) || ...);
    if (!out) throw std::logic_error(std::string("map: no result type ") + dtype_name(result));
    return out;
}

template <typename C, typename F>
std::unique_ptr<MatrixBase> run_in(const MatrixBase& a, Structure st, bool has_diagonal, DataType result, const F& f) {
    if constexpr (!values::is_compute_v<C>) {
        throw std::logic_error(std::string("map: ") + dtype_name(result) + " has no compute type here");
    } else if constexpr (!F::template accepts<C>) {
        throw std::logic_error("map: the operation has no loop for this compute type");
    } else {
        using R = decltype(f(C{}));
        return run_stored<C>(a, st, has_diagonal, result, f, static_cast<typename stored_as<R>::types*>(nullptr));
    }
}

// f(a) as a new matrix of class st (a triangle with its diagonal or without), whatever a's class:
// only the elements st stores are read (pack_as: its caller vouches for the others). A dense
// result is stored in its logical orientation (a conversion's result, which a LAPACK call reads
// as stored).
template <typename F>
std::unique_ptr<MatrixBase> into(const MatrixBase& a, Structure st, bool has_diagonal, DataType compute, DataType result,
                                 const F& f, const char* trace) {
    auto out = visit_dtype(compute, [&](auto ct) { return run_in<typename decltype(ct)::type>(a, st, has_diagonal, result, f); });
    debug_trace::set_last(trace);
    return out;
}

template <typename F>
std::unique_ptr<MatrixBase> dense(const MatrixBase& a, DataType compute, DataType result, const F& f, const char* trace) {
    return into(a, Structure::DENSE, false, compute, result, f, trace);
}

// f(a) in the class the algebra keeps, a read in its own orientation.
template <typename F>
std::unique_ptr<MatrixBase> unary_as_read(const MatrixBase& a, pattern::Algebra alg, DataType compute, DataType result,
                                          const F& f, const char* trace) {
    const Structure st = pattern::unary_result(a, alg, result);  // (a triangle only from a triangle)
    return into(a, st, pattern::has_diagonal(a), compute, result, f, trace);
}

// The family's one entry: f(a) computed in `compute`, stored as `result`, in the class the
// algebra keeps. f(A^T) = f(A)^T: a transposed dense or triangular operand (a lower triangle) is
// mapped as stored (rows of its storage, not strided columns), the result a transposed view.
// The zero matrix (a zero block: cls::zero_identity) under an f with f(0) = 0: the zero matrix of
// the result dtype, O(1) and no storage (the class rule makes an identity a diagonal, a rectangle
// dense: Z.real of a complex zero block wrote m x n zeros). Not a bool result (no bool factor).
template <typename F>
std::unique_ptr<MatrixBase> zero_value(const MatrixBase& a, pattern::Algebra alg, DataType, DataType result, const F&,
                                           const char* trace) {
    if (!alg.zero || !rules::holds_factor(result) || !cls::zero_identity(a)) return nullptr;
    debug_trace::set_last(trace);
    return ObjectFactory::create_zero(a.rows(), a.cols(), result);
}
// A conversion (map::Identity) writes the values out: its callers ask for that (a factor that does
// not fold), and an identity again would ask again.
inline std::unique_ptr<MatrixBase> zero_value(const MatrixBase&, pattern::Algebra, DataType, DataType, const Identity&,
                                                  const char*) {
    return nullptr;
}

template <typename F>
std::unique_ptr<MatrixBase> unary(const MatrixBase& a, pattern::Algebra alg, DataType compute, DataType result,
                                  const F& f, const char* trace) {
    if (auto r = zero_value(a, alg, compute, result, f, trace)) return r;
    if (a.is_transposed() && (a.get_structure() == Structure::DENSE || a.get_structure() == Structure::TRIANGULAR))
        return unary_as_read(*a.transpose(), alg, compute, result, f, trace)->transpose();
    return unary_as_read(a, alg, compute, result, f, trace);
}

// The two-valued rule (OPERATOR_LAYER.md 3.2): an operand whose every value is one of two picked by
// a causal bit (the bits themselves, a cast view k * C, a closure C +- C^T) maps to two values, so
// f(a) is a view over the same bits with f's values, O(1), where the result's cell type has a view
// class and the view is the eager result's class:
//   a triangle of bits: where f keeps structural zeros (alg.zero); a shifted diagonal maps too;
//   a closure C + C^T: always (its lower half holds the same two values);
//   a closure C - C^T: where f takes each mirrored value to the mirror and the diagonal's 0 to 0
//   (x * inf has nan there: no antisymmetry, the eager result is dense).
// Null: not this case (the caller maps the values the usual way).
template <typename C, typename Out, typename F>
std::unique_ptr<MatrixBase> two_valued_as(const MatrixBase& a, const pattern::Algebra& alg, const F& f) {
    if constexpr (!is_bit_closure_cell_v<Out> || !requires(C x) { static_cast<Out>(f(x)); }) {
        return nullptr;
    } else {
        const auto tv = values::two_values_of<C>(a);
        if (!tv) return nullptr;
        const auto g = [&](C x) { return static_cast<Out>(f(x)); };
        const Out one = g(tv->v1), zero = g(tv->v0);
        if (tv->closure_sign != 0) {
            if (tv->closure_sign < 0) {
                const auto mirror = [](Out v) { return SymmetricMatrix<Out>::template mirror_as<Structure::ANTISYMMETRIC>(v); };
                if (!(g(tv->l1) == mirror(one)) || !(g(tv->l0) == mirror(zero)) || !(g(C(0)) == Out(0))) return nullptr;
            }
            return std::make_unique<BitClosure<Out>>(*tv->bits, tv->closure_sign, one, zero);
        }
        if constexpr (!is_bit_scaled_cell_v<Out>) {
            return nullptr;
        } else {
            if (!alg.zero) return nullptr;
            std::optional<Out> shift;
            if (tv->diag) shift = g(*tv->diag);
            auto view = std::make_unique<BitScaledMatrix<Out>>(*tv->bits, one, zero, shift);
            view->set_transposed(a.is_transposed());  // f(A^T) = f(A)^T
            return view;
        }
    }
}
template <typename C, typename F, typename... Outs>
std::unique_ptr<MatrixBase> two_valued_outs(const MatrixBase& a, const pattern::Algebra& alg, DataType result, const F& f,
                                            std::tuple<Outs...>*) {
    std::unique_ptr<MatrixBase> r;
    (void)((result == MatrixTraits<Outs>::data_type ? (r = two_valued_as<C, Outs>(a, alg, f), true) : false) || ...);
    return r;
}
template <typename F>
std::unique_ptr<MatrixBase> two_valued(const MatrixBase& a, const pattern::Algebra& alg, DataType compute, DataType result,
                                       const F& f, const char* trace) {
    if (a.is_subview() || a.rows() != a.cols()) return nullptr;
    if (!is_complex_dtype(a.get_data_type()) && a.get_scalar().imag() != 0.0) return nullptr;  // (no real values)
    std::unique_ptr<MatrixBase> out;
    visit_dtype(compute, [&](auto ct) {
        using C = typename decltype(ct)::type;
        if constexpr (values::is_compute_v<C>) {
            if constexpr (F::template accepts<C>)
                out = two_valued_outs<C>(a, alg, result, f,
                                         static_cast<std::tuple<int8_t, int16_t, int32_t, double, std::complex<double>>*>(nullptr));
        }
    });
    if (out) debug_trace::set_last(trace);
    return out;
}

}  // namespace pycauset::map
