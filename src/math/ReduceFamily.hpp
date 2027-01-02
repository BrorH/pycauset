#pragma once
// The reduce family (documentation/dev/design/OPERATOR_LAYER.md §3.4): one value from every logical element of a
// matrix, or of each line. The reduction is the accumulator `Acc` (ReduceAccumulators.hpp), the running value
// of a step without a result; the once-through loop (StreamFamily.hpp, which has the contract) walks the operand. So a
// causal matrix, a closure C +- C^T or k * C is reduced in O(n^2 / 64), a triangle's empty part in O(1) a row and a
// symmetric matrix from its stored half, by the walks every other step takes.
//
// Notes on the contract for an accumulator:
// - kCounts: it needs how often each value occurs (a sum), or only which values occur (extremes: a mirror adds
//   nothing). kNegates / kConjugates: it may stand a span for its negated / conjugate mirror.
// - Positions (argmax): k is the flat index in C order, or the index along the line; a span's element q is at
//   k + q * step, a repeat's first copy at k. Calls may come in any order of k (a run of bits: its first set
//   and its first clear bit), so it keeps the first of equal values.
// - Lanes: a lane that is not a running sum (Seen's bits: a non-zero seen, a zero seen; the extremes' lo and hi)
//   must offer join: 1 + 1 of Seen's "non-zero seen" bit is its "zero seen" bit (all(M, axis=0) of a matrix of
//   ones was False). Lane{} is an empty lane.

#include <cstdint>
#include <utility>
#include <vector>

#include "StreamFamily.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/EntryPlan.hpp"

namespace pycauset::reduce {

using stream::conjugates_v;
using stream::exact_v;
using stream::join_lane;
using stream::LaneOf;
using stream::lanes_v;
using stream::mirror_blind_v;
using stream::Mirror;
using stream::positions_v;

// An antisymmetric element's mirror (an integer's negation wraps).
template <typename C>
PYCAUSET_SCALAR_INLINE C negated(C v) {
    return stream::mirrored_value(v, Mirror::Negated);
}

// The step of a reduction: line q's accumulator starts as init(q).
template <typename C, typename Acc, typename Init>
struct Totals {
    using Value = C;
    using Result = void;
    using State = Acc;
    Init init;
    Acc begin(uint64_t line) const { return init(line); }
};

// A positional accumulator over a transpose's storage, read in stored order: storage element
// (i, j) of b (nb columns) is the logical (j, i) at j * rows + i. A span along a stored row is a
// logical column (step rows), one down a stored column a logical row; a span crossing stored rows
// is cut at them. Positions come out of C order, so nothing stops early (the accumulator keeps the
// first of equal values by position). Without it argmax(A.T) read A's columns: 16+ reads of its
// storage in the read gate, a pass a line past the memory.
template <typename Acc>
struct Transposed {
    static constexpr bool kCounts = Acc::kCounts, kNegates = Acc::kNegates, kPositions = true;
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

// `init` over n values already read (a diagonal).
template <typename C, typename Acc>
Acc of_values(const C* x, uint64_t n, Acc init) {
    work::add(double(n), work::Route::reduce);
    if (n) init.values(x, n, Mirror::None);
    return init;
}

// acc over each row of a (NumPy's axis 1) or each column (axis 0): one accumulator a line, from init(line), handed to
// put(q0, q1, acc) as stream::LineSink says.
template <typename C, typename Acc, typename Init, typename Put>
void each_line(const MatrixBase& a, bool by_rows, const Init& init, const Put& put) {
    stream::line_totals(Totals<C, Acc, Init>{init}, a, by_rows,
                        stream::LineSink<Acc>{&put, [](const void* f, uint64_t q0, uint64_t q1, const Acc* acc) {
                            (*static_cast<const Put*>(f))(q0, q1, acc);
                        }});
}

// The reduction of every logical element of a, from `init`.
template <typename Acc>
struct Start {
    Acc v;
    Acc operator()(uint64_t) const { return v; }
};
template <typename C, typename Acc>
Acc run(const MatrixBase& a, const Acc& init) {
    if (a.rows() == 0 || a.cols() == 0) return init;
    // A positional reduction of a transposed dense matrix or triangle (or one keeping the first nan by
    // position: complex extremes): its storage in stored order.
    if constexpr (positions_v<Acc> || requires { requires Acc::kFirstByPosition; }) {
        const Structure st = a.get_structure();
        if (a.is_transposed() && (st == Structure::DENSE || st == Structure::TRIANGULAR)) {
            const auto b = a.transpose();
            if (!b->is_transposed()) {
                using T = Transposed<Acc>;
                const MatrixBase* const in[] = {b.get()};
                const core::Plan plan = entry_plan(EntryCost(in, stream::walk_bytes(a), Work::wanted));
                return stream::total(Totals<C, T, Start<T>>{{T{init, b->cols(), b->rows()}}}, *b).acc;
            }
        }
    }
    const MatrixBase* const in[] = {&a};
    const core::Plan plan = entry_plan(EntryCost(in, stream::walk_bytes(a), Work::wanted));
    return stream::total(Totals<C, Acc, Start<Acc>>{{init}}, a);
}

// Whether a's bits are a file's read by pieces (past the memory): the lines below
// read them through the mapping (the same values), the bit product kernels (a sum's route) by the
// explicit reads.
template <typename C>
bool explicit_bits(const MatrixBase& a, const stream::Side<C>& S) {
    if (!S.r.two_valued()) return false;
    const MemoryMapper* mp = S.r.bit_triangle() ? S.r.bit_triangle()->require_mapper() : a.require_mapper();
    return io::path_of(mp, io::bytes_of(*mp), io::Style::Once).by_pieces();
}

// Whether a's line sums are best read by each_row / each_column (not bits read with explicit reads).
template <typename C>
bool reads_lines(const MatrixBase& a) {
    const stream::Side<C> S(a, a.rows(), a.cols());
    return !explicit_bits(a, S);
}

// Whether a is two-valued (bits, and the views and closures over them).
template <typename C>
bool two_valued(const MatrixBase& a) {
    return stream::Side<C>(a, a.rows(), a.cols()).r.two_valued();
}

}  // namespace pycauset::reduce
