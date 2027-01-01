#pragma once
// The elements an index selects, along an axis (Positions: a slice, a run or a list), of a mask (MaskSelection), or
// of a block write into a structured class (Targets).

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pycauset/core/BitWords.hpp"  // for_each_bit

namespace pycauset {

class MatrixBase;

// A slice of one axis: positions first + q step for q < count (step nonzero, negative allowed).
struct StepAxis {
    uint64_t first = 0;
    int64_t step = 1;
    uint64_t count = 0;
};

// The positions an axis selects, in order: a list (the caller keeps it alive) or a slice, of
// which no list is made (one of every position was half of a vector's flatten).
class Positions {
public:
    Positions() = default;
    Positions(const uint64_t* list, uint64_t n) : list_(list), n_(n) {}
    Positions(std::span<const uint64_t> list) : list_(list.data()), n_(list.size()) {}
    Positions(const std::vector<uint64_t>& list) : list_(list.data()), n_(list.size()) {}
    Positions(const StepAxis& s) : first_(s.first), step_(s.step), n_(s.count) {}
    static Positions run(uint64_t first, uint64_t n) { return StepAxis{first, 1, n}; }

    uint64_t size() const { return n_; }
    bool empty() const { return n_ == 0; }
    uint64_t operator[](uint64_t k) const { return list_ ? list_[k] : first_ + k * static_cast<uint64_t>(step_); }
    int64_t step() const { return list_ ? 0 : step_; }  // 0: a list
    std::span<const uint64_t> list() const { return {list_, list_ ? n_ : 0}; }  // (empty: a slice) a loop over it vectorizes
    // One axis of pairs (rows[k], cols[k]): a list, or one position for every pair (then this
    // object's own: keep it alive). Plain, so that no pair asks whether its axis is a slice.
    const uint64_t* pair_axis() const {
        if (!list_ && n_ > 1) throw std::invalid_argument("Positions: an axis of pairs is a list or one position");
        return list_ ? list_ : &first_;
    }
    // p[0], p[0] + 1, ...: one memcpy instead of a gather, no list to read for a slice.
    bool is_run() const {
        if (!list_) return n_ == 1 || (n_ > 0 && step_ == 1);
        for (uint64_t k = 1; k < n_; ++k)
            if (list_[k] != list_[0] + k) return false;
        return n_ > 0;
    }
    Positions from(uint64_t k) const { return part(k, n_ - k); }
    Positions part(uint64_t k, uint64_t n) const { return list_ ? Positions(list_ + k, n) : StepAxis{(*this)[k], step_, n}; }

private:
    const uint64_t* list_ = nullptr;
    uint64_t first_ = 0;
    int64_t step_ = 1;
    uint64_t n_ = 0;
};

// A NumPy bool array as a 2-D mask: one byte per element, rows x cols, `byte_stride` bytes a row.
// The caller keeps it alive.
struct MaskRows {
    const uint8_t* bytes = nullptr;
    uint64_t byte_stride = 0;
    uint64_t rows = 0;
    uint64_t cols = 0;
};

// A 2-D mask as a selection: its set positions in row-major order (NumPy's), read in the mask's own bits and never made
// into a list. The mask is a bool matrix of any class or view, or a NumPy bool array's bytes; it is counted
// once (a popcount), then walked a band of rows at a time (a plain dense or causal matrix in its own storage, any other
// as bit words of the band), each row in pieces of 2^17 columns. Its storage is held: a write that separates the target
// from it (A[A] = False) leaves its bits.
class MaskSelection {
public:
    explicit MaskSelection(const MatrixBase& mask);
    explicit MaskSelection(const MaskRows& mask);
    MaskSelection(MaskSelection&&) noexcept;
    ~MaskSelection();

    uint64_t rows() const;
    uint64_t cols() const;
    uint64_t count() const;  // its set positions

    // A piece of row i: bit b < bits of w is position (i, first + b); its set bits are the k-th position on.
    struct Piece {
        const uint64_t* w;
        uint64_t i, first, bits, k;
    };
    uint64_t pieces() const;
    uint64_t band() const;                  // the pieces readable at a time, from a multiple of it
    void prepare(uint64_t p0, uint64_t p1);  // (the calling thread) makes pieces [p0, p1) readable, from any thread
    Piece piece(uint64_t p) const;
    void hold_whole();                      // the whole mask one band, every piece readable (a mask read in bands: its bits, held)
    // The number k of position (i, j), or none; after hold_whole().
    std::optional<uint64_t> find(uint64_t i, uint64_t j) const;

    // f(k, i, j) for every position, in order.
    template <typename F>
    void each(F&& f) {
        for (uint64_t p0 = 0, n = pieces(), step = band(); p0 < n; p0 += step) {
            const uint64_t p1 = p0 + step < n ? p0 + step : n;
            prepare(p0, p1);
            for (uint64_t p = p0; p < p1; ++p) {
                const Piece x = piece(p);
                uint64_t k = x.k;
                for_each_bit(x.w, x.bits, [&](uint64_t b) { f(k++, x.i, x.first + b); });
            }
        }
    }

    struct Counted;  // (math/Gather.cpp)
    Counted& counted() { return *at_; }

private:
    std::unique_ptr<Counted> at_;
};

// The elements a block write selects, in NumPy's order: every (rows[a], cols[b]) row by row; with `paired` index arrays
// (A[[0, 1], [2, 3]]) the pairs (rows[k], cols[k]), a length-1 side repeated; or a mask's. No list of pairs is
// built (500,000 of them, 8 MB of new pages, were most of `S[0:500, 1000:2000] = 0.5`).
struct Targets {
    Positions rows, cols;
    bool paired = false;
    MaskSelection* mask = nullptr;

    size_t size() const {
        if (mask) return mask->count();
        if (!paired) return rows.size() * cols.size();
        return rows.size() == 1 ? cols.size() : rows.size();
    }
    bool empty() const { return size() == 0; }
    // A grid whose columns are one unit-step run (a slice): each row's targets are columns
    // [cols[0], cols[0] + cols.size()).
    bool column_run() const { return !mask && !paired && cols.is_run(); }
    // f(k, i, j) for every element k = (i, j), in order.
    template <typename F>
    void each(F&& f) const {
        if (mask) return mask->each(f);
        if (paired) {
            for (size_t k = 0, n = size(); k < n; ++k) f(k, rows[rows.size() == 1 ? 0 : k], cols[cols.size() == 1 ? 0 : k]);
            return;
        }
        const size_t w = cols.size();
        for (size_t a = 0; a < rows.size(); ++a) {
            const uint64_t i = rows[a];
            if (const auto list = cols.list(); !list.empty())
                for (size_t b = 0; b < w; ++b) f(a * w + b, i, list[b]);
            else
                for (size_t b = 0; b < w; ++b) f(a * w + b, i, cols[b]);
        }
    }
};

}  // namespace pycauset
