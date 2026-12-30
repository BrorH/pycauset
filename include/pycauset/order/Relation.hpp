#pragma once
// The order layer's waist (documentation/internals/Order Layer.md): a relation produces tiles of
// its bits, and every family is one kernel that consumes them. A new representation is one
// producer (a Relation); a new question is one family.
//
// Representations: stored bits (StoredBits.hpp, M2 #9), embedded points (EmbeddedPoints.hpp, M3
// #10), edges (Edges.hpp, M5 #12). Cell tiles come later (#13).
#include <cstdint>
#include "pycauset/core/Doors.hpp"
#include "pycauset/core/BitWords.hpp"
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

class MemoryMapper;

namespace pycauset {
struct TriangularLayout;  // matrix/TriangularMatrix.hpp
}

namespace pycauset::order {

// The row block tile: rows of a bit matrix in the layout stored bits use. Row i holds the bits of
// columns first(i) .. first(i) + nbits(i) - 1, in 64-bit words from words(i) (padding bits are
// masked, never trusted). `base` holds the layout's bytes from byte `origin` on: a block covers
// some rows only, and words(i) is valid for those (an integer origin, never a pointer formed
// before the block). A triangle (offsets set) is the strict upper triangle (first(i) = i + 1) or
// the upper one (diag: first(i) = i), each row at offsets[i] (TriangularMatrix's table, or a
// producer's own); otherwise every row is `cols` bits from column 0, `stride` bytes apart.
struct BitRows {
    const char* base = nullptr;
    uint64_t rows = 0, cols = 0, stride = 0;
    const uint64_t* offsets = nullptr;  // a triangle's row offsets in bytes; null: rectangular
    bool diag = false;                  // a triangle with its diagonal
    uint64_t origin = 0;
    bool triangle() const { return offsets != nullptr; }
    uint64_t offset(uint64_t i) const { return offsets ? offsets[i] : i * stride; }
    uint64_t row_end(uint64_t i) const { return offset(i) + words_of(nbits(i)) * 8; }
    const uint64_t* words(uint64_t i) const {
        return reinterpret_cast<const uint64_t*>(base + (offset(i) - origin));
    }
    uint64_t first(uint64_t i) const { return offsets ? (diag ? i : i + 1) : 0; }
    uint64_t nbits(uint64_t i) const {
        if (!offsets) return cols;
        const uint64_t f = first(i);
        return f < cols ? cols - f : 0;
    }
    // The bits every row stores together (the relation's pairs, set or clear): the sum of nbits.
    uint64_t stored() const {
        if (!offsets) return rows * cols;
        const uint64_t skip = diag ? 0 : 1;  // (row i stores columns [i + skip, cols))
        if (cols <= skip) return 0;
        const uint64_t m = rows < cols - skip ? rows : cols - skip;
        return m * (cols - skip) - m * (m - 1) / 2;  // packed-ok (a pair count: no storage)
    }
};

// Row blocks of rows [i0, i1) in label order, front to back, for one thread (the label-order
// schedule; the any-order schedule runs one source per range of rows).
class RowSource {
public:
    virtual ~RowSource() = default;
    // The next block, rows [r0, r1) readable through `block` until the next call; false at the end.
    virtual bool next(BitRows& block, uint64_t& r0, uint64_t& r1) = 0;
};

// One pass over a relation's rows (stored bits: the read route of this call, chosen once on the
// calling thread). Sources may be made and used on any thread while the pass lives.
class RowPass {
public:
    virtual ~RowPass() = default;
    // Rows [i0, i1) in blocks of at least min_rows rows (the last may be shorter), whole rows.
    virtual std::unique_ptr<RowSource> rows(uint64_t i0, uint64_t i1, uint64_t min_rows) const = 0;
    // Whether rows [i0, i1) come from memory on a pass that reads the rest from a file (the
    // resident part of a file on the explicit read route): a family visiting ranges in any order
    // spreads those among the ranges read from disk, so their compute overlaps the reads.
    virtual bool from_memory(uint64_t i0, uint64_t i1) const {
        (void)i0;
        (void)i1;
        return false;
    }
    // Whether the pass reads a file with explicit reads (stored bits out of core): each range it
    // is asked for is read on its own, rounded out to whole sectors (order::row_ranges).
    virtual bool explicit_reads() const { return false; }
};

// Rows [i0, i1) of a pass asked one at a time in increasing order (a family's in-order walk over its
// range of rows, one per thread): the pass's source underneath, so stored bits are read front to
// back with read-ahead (explicit past the memory) instead of through raw cursor reads. Row i's
// words are valid until a row past the current block is asked for.
class InOrderRows {
public:
    InOrderRows(const RowPass& pass, uint64_t i0, uint64_t i1, uint64_t min_rows = 1)
        : src_(pass.rows(i0, i1, min_rows)), r1_(i0) {}
    const uint64_t* words(uint64_t i) {
        while (i >= r1_)
            if (!src_->next(blk_, r0_, r1_)) throw std::logic_error("order: a row source ended early");
        return blk_.words(i);
    }

private:
    std::unique_ptr<RowSource> src_;
    BitRows blk_;
    uint64_t r0_ = 0, r1_ = 0;
};

// Rows on demand: any row by index (the reduction's schedule). One per thread.
class RowCursor {
public:
    virtual ~RowCursor() = default;
    // Row i's words (first(i), nbits(i) of the relation's layout), valid until the next call.
    virtual const uint64_t* words(uint64_t i) = 0;
};

struct DominanceChart;  // below

// A list of elements tested against one element at a time, for one thread: "does some element of
// the list precede j?", by the pair test (invariant 1), a few at a time. A capability of a
// representation whose rows are made on demand and whose pair test is cheap (embedded points:
// the space's any_precedes over a copy of the listed points). The reduction's walk over points
// asks it instead of ORing rows made on demand (Reduction.cpp).
class PairProbe {
public:
    virtual ~PairProbe() = default;
    virtual void clear() = 0;
    virtual void add(uint64_t k) = 0;  // appends element k to the list
    virtual uint64_t size() const = 0;
    // Whether an element at list positions [p0, p1) precedes j: pair(element, j) for one of them.
    PYCAUSET_DOOR(element) virtual bool any_precedes(uint64_t p0, uint64_t p1, uint64_t j) = 0;
};

// A sparse relation's lists (the edges representation, Edges.hpp): row i's columns are
// cols[ptr[i] .. ptr[i + 1]), strictly increasing. The transposed lists hold, for column j, the
// rows i with bit (i, j) set, increasing. A shortcut capability: a family that reads them does
// O(edges) work where the row blocks cost O(rows x cols / 64).
struct SparseRows {
    uint64_t rows = 0;
    const uint64_t* ptr = nullptr;  // rows + 1 offsets
    const uint32_t* cols = nullptr;
    uint64_t edges() const { return ptr[rows]; }
};

// A relation's bits on rows x cols elements: a causal order or its links in natural labelling
// (a strict upper triangle), or any bit matrix (a DenseMatrix<bool>: the products family serves
// every bit matrix). Immutable while families read it.
class Relation {
public:
    virtual ~Relation() = default;
    uint64_t rows() const { return layout_.rows; }
    uint64_t cols() const { return layout_.cols; }
    // The layout of every row (first, nbits; offsets for a producer). Its base is not data.
    const BitRows& layout() const { return layout_; }
    // The scalar definition: bit (i, j) (invariant 1: every faster form gives exactly this).
    PYCAUSET_DOOR(element) virtual bool pair(uint64_t i, uint64_t j) const = 0;
    // A pass over the rows: call on the calling thread, before the family's parallel loop.
    virtual std::unique_ptr<RowPass> pass() const = 0;
    virtual std::unique_ptr<RowCursor> cursor() const = 0;
    // Every row at once without a copy, where the representation holds them (stored bits in RAM
    // or mapped): the routes that visit rows in no particular order (byte tables, the serial
    // loop) read it directly. Null for a representation that makes rows on demand.
    PYCAUSET_DOOR(order) virtual const BitRows* resident() const { return nullptr; }
    // The representation's dominance chart, where its space has one (2D Minkowski points); null
    // otherwise. Shortcuts only: every family also works without it.
    PYCAUSET_DOOR(order) virtual const DominanceChart* dominance() const { return nullptr; }
    // The relation's lists (and its transposed lists, made on the first call), where the
    // representation holds them (edges); null otherwise. Shortcuts only, like the chart.
    PYCAUSET_DOOR(order) virtual const SparseRows* sparse() const { return nullptr; }
    PYCAUSET_DOOR(order) virtual const SparseRows* sparse_transposed() const { return nullptr; }
    // A probe (above), where the representation makes rows on demand and has a cheap pair test;
    // null otherwise. Shortcuts only.
    virtual std::unique_ptr<PairProbe> probe() const { return nullptr; }
    // The storage the rows are read from, where they are a matrix's storage (stored bits): a
    // family's plan declares it as its operand (family_plan). Null for a representation in RAM.
    virtual const MemoryMapper* storage() const { return nullptr; }

protected:
    // layout_ as the strict upper triangle of n elements in a causal matrix's layout (its table,
    // TriangularMatrix.hpp's triangular_layout: a producer's rows are copied into one as they are).
    void strict_triangle(uint64_t n);
    BitRows layout_;
    std::shared_ptr<const TriangularLayout> table_;  // strict_triangle's
};

// Chosen rows rows[0] < rows[1] < ... of a relation asked in that order (a restriction's rows).
// On a pass with explicit reads (stored bits out of core) the chosen rows are read through the
// pass, a run of them at a time: rows whose stored gap is at most `gap` bytes share one range read
// front to back (the rows between come along), a farther row starts the next range, so the file is
// read only around the chosen rows. Elsewhere (memory, points, lists) a cursor: one row on demand.
// Row rows[t]'s words are valid until a later t is asked for. One per thread.
class ChosenRows {
public:
    ChosenRows(const Relation& r, const RowPass& pass, const uint64_t* rows, size_t count, uint64_t gap = uint64_t{1} << 20)
        : layout_(r.layout()), pass_(pass), rows_(rows), count_(count), gap_(gap) {
        if (!pass.explicit_reads()) cursor_ = r.cursor();
    }
    const uint64_t* words(size_t t) {
        if (cursor_) return cursor_->words(rows_[t]);
        if (!run_ || t >= end_) {
            end_ = t + 1;
            while (end_ < count_ && layout_.offset(rows_[end_]) - layout_.row_end(rows_[end_ - 1]) <= gap_) ++end_;
            run_.emplace(pass_, rows_[t], rows_[end_ - 1] + 1);
        }
        return run_->words(rows_[t]);
    }

private:
    const BitRows& layout_;
    const RowPass& pass_;
    const uint64_t* rows_;
    size_t count_, end_ = 0;
    uint64_t gap_;
    std::unique_ptr<RowCursor> cursor_;
    std::optional<InOrderRows> run_;
};

// A dominance chart (documentation/internals/Order Layer.md, "Spaces"): two coordinates a, b per
// element and a margin delta such that, for every pair, a_j > hi(a_i) and b_j > hi(b_i) decide
// "i precedes j" and a_j < lo(a_i) or b_j < lo(b_i) decide "it does not" (hi(v) = v + delta,
// lo(v) = v - delta, both rounded), exactly as the pair test would; any other pair is near the
// cone and goes to the pair test. Families with a chart shortcut (a sweep over a, a Fenwick tree
// over b: O(n log n)) give the same values as over the bits. Built once with the relation
// (Dominance.cpp: the orders the sweeps read).
struct DominanceChart {
    std::vector<double> a, b;
    double delta = 0;
    std::vector<uint64_t> by_a, by_b;  // the elements by a, by b ascending (ties by label)
    std::vector<double> a_sorted;      // the values of a ascending (a[by_a[k]])
    std::vector<double> b_sorted;      // the values of b ascending (b[by_b[k]])
    std::vector<double> bhi_sorted;    // the values of hi(b) ascending
    double hi(double v) const { return v + delta; }
    double lo(double v) const { return v - delta; }
    // Sorts the orders; a and b and delta set.
    void build();

    // The sweeps' plan (Sweeps.cpp): everything a pass needs that does not depend on x (the keys,
    // queries and insertion ends of both sweeps, the near-cone pairs), made by the first pass and
    // kept with the chart (a chart is immutable; the plan is a function of it and its relation).
    struct SweepPlan;
    mutable std::once_flag plan_once;
    mutable std::shared_ptr<const SweepPlan> plan;
};

// Below ~2^20 bits one thread beats waking the pool.
inline bool parallel_size(const Relation& r) { return r.rows() * r.cols() >= (uint64_t{1} << 20); }

}  // namespace pycauset::order
