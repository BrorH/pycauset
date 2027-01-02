#pragma once
// An operand held in memory for a routine that works on all of it (core/InMemory.hpp; MEMORY_PLAN.md §3.9): any class,
// dtype and view, read in the routine's type T and in the order the routine wants, each stored value once.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "pycauset/core/InMemory.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/StoredRows.hpp"  // kStreamPieceBytes
#include "pycauset/math/EntryPlan.hpp"  // scratch_plan
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

// Whether `a` is its values in `dt` as they are stored (dense, no view): a load without staging, or none.
bool lies_as(const MatrixBase& a, DataType dt);

// By rows (row-major), or by columns as LAPACK stores a matrix.
enum class Order { Rows, Columns };

// a's values into `out`, of the routine's own: its rows `ld` apart (Rows: at least a's columns), or its columns (at least a's rows).
// Between them, where `ld` is wider than one, zeros.
template <typename T>
void load_into(const MatrixBase& a, Order order, uint64_t ld, T* out);

// a's values in a buffer of the routine's own, to work in and overwrite (the input of a LAPACK routine): the one copy it makes.
template <typename T>
core::PoolScratch<T> load_copy(const MatrixBase& a, Order order) {
    core::PoolScratch<T> buf(a.rows() * a.cols());
    load_into<T>(a, order, order == Order::Rows ? a.cols() : a.rows(), buf.get());
    return buf;
}

// a's rows to read only: its own storage where that is in memory and holds just these values (dense, of T, no view), else a copy.
template <typename T>
core::InMemory<const T> load(const MatrixBase& a);

// A vector's values to read only, as load()'s: pivots, singular values.
template <typename T>
core::Line<const T> load_line(const VectorBase& v) {
    const auto row = as_row_matrix(v);
    if (lies_as(*row, MatrixTraits<T>::data_type))
        if (const auto own = core::Line<const T>::storage(v)) return {own, v.size()};
    core::PoolScratch<T> buf(core::Line<const T>::checked(v.size()));
    read_vector(v, buf.get());
    return {std::move(buf), v.size()};
}

// What a load turned in bands holds besides its copy: a quarter of what a walk over a file holds at once.
inline constexpr uint64_t kLoadBand = io::kStreamPieceBytes / 4;
// The staging a load of `a` in `dt` may hold besides its copy, for the cost of a routine that loads it.
uint64_t load_staging(const MatrixBase& a, DataType dt);

// A result vector beside a matrix read in pieces (OperandPieces, math/ViewRead.hpp, is the operand's half).
// Values [i0, i1) of a result the call made, each written once: at() is where to (not cleared), done() says they are
// written, finish() ends. A result in a file goes through the shared writer.
template <typename T>
class ResultPieces {
public:
    explicit ResultPieces(VectorBase& out) : own_(core::Held<T>::storage(out)), out_(own_ ? nullptr : &out) {}
    explicit ResultPieces(core::Ram<T> own, uint64_t width = 1) : own_(own), width_(width) {}
    // Whether its parts are a buffer: a caller whose parts would be the whole vector then takes smaller ones.
    bool buffered() const { return out_ != nullptr; }
    core::Ram<T> at(uint64_t i0, uint64_t i1) {
        i0 += origin_, i1 += origin_;
        if (!out_) return own_ + static_cast<std::ptrdiff_t>(i0 * width_);
        if (i0 < from_ || i1 > to_) {
            if (i1 - i0 > buf_.size()) buf_ = {}, held_ = scratch_plan<T>(i1 - i0), buf_ = core::PoolScratch<T>(i1 - i0);
            from_ = i0, to_ = i1;
        }
        return core::Ram<T>(buf_) + static_cast<std::ptrdiff_t>(i0 - from_);
    }
    void done(uint64_t i0, uint64_t i1) {
        if (!out_ || i0 == i1) return;
        i0 += origin_, i1 += origin_;
        if (!writer_) writer_ = std::make_unique<io::Stored>(*out_, /*whole=*/true);
        io::put_values(*writer_, buf_.get() + (i0 - from_), i0, i1 - i0);
    }
    void finish() {
        if (writer_) writer_->finish();
    }
    void count_from(uint64_t i) { origin_ = i; }
    // All n values, a part at a time in order (in memory: one): f(i0, i1, p) writes values [i0, i1) from p on.
    template <typename F>
    void write(uint64_t n, const F& f) {
        const uint64_t part = out_ ? std::max<uint64_t>(io::kStreamPieceBytes / 4 / sizeof(T), 1) : n;
        for (uint64_t i0 = 0; i0 < n; i0 += part) {
            const uint64_t i1 = std::min(n, i0 + part);
            f(i0, i1, at(i0, i1).get());
            done(i0, i1);
        }
        finish();
    }

private:
    core::Ram<T> own_;
    uint64_t width_ = 1, origin_ = 0;
    VectorBase* out_ = nullptr;  // (a file)
    core::Plan held_;
    core::PoolScratch<T> buf_;
    uint64_t from_ = 0, to_ = 0;  // the values buf_ stands for
    std::unique_ptr<io::Stored> writer_;
};

// A bool vector's words to read, where they are in memory, else read once into the call's.
class BitsInMemory {
public:
    // Whether v's values are the bits it stores: a bool vector without a factor.
    static bool lie_in(const VectorBase& v);
    explicit BitsInMemory(const VectorBase& v);
    const uint64_t* get() const { return p_; }

private:
    core::Plan held_;
    core::PoolScratch<uint64_t> buf_;
    const uint64_t* p_;
};

// Rows [i0, i1) of dst = src^T (dst cols x rows, row-major; src rows x cols, row-major), row i
// at dst + (i - i0) * ld (ld >= rows): a row-major block copied column-major for
// LAPACK, or a column-major result read back (the eigenvectors of A from those of A^T). 64 x 64
// tiles: the element-by-element loop (writes a column apart) took 4.5 ms of solve's 20 at n = 1024.
template <typename T>
void transpose_rows(const T* src, size_t rows, size_t cols, size_t i0, size_t i1, T* dst, size_t ld) {
    constexpr size_t B = 64;
    for (size_t t0 = i0; t0 < i1; t0 += B) {
        const size_t t1 = std::min(i1, t0 + B);
        for (size_t j0 = 0; j0 < rows; j0 += B) {
            const size_t j1 = std::min(rows, j0 + B);
            for (size_t i = t0; i < t1; ++i)
                for (size_t j = j0; j < j1; ++j) dst[(i - i0) * ld + j] = src[j * cols + i];
        }
    }
}

// All of dst = src^T (rows ld apart), 64-row tiles of dst in parallel (into the kernels' own buffers).
template <typename T>
void transpose_into(const T* src, size_t rows, size_t cols, T* dst, size_t ld) {
    constexpr size_t B = 64;
    ParallelFor(0, (cols + B - 1) / B, [&](size_t bi) {
        const size_t i0 = bi * B;
        transpose_rows<T>(src, rows, cols, i0, std::min(cols, i0 + B), dst + i0 * ld, ld);
    });
}

}  // namespace pycauset
