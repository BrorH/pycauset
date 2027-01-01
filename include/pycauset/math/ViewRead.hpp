#pragma once

#include <algorithm>
#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/Doors.hpp"
#include "pycauset/core/InMemory.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"

namespace pycauset::access {
struct Bands;
}

namespace pycauset {

std::unique_ptr<MatrixBase> as_row_matrix(const VectorBase& v);  // (VectorOps.hpp)

// Typed readers of the logical values (the view rule: math/ViewValue.hpp). The logical value of
// element (i, j) of any matrix is
//
//     conj?(raw(i, j) * factor)
//
// where raw is the stored value at the (transposed, windowed) storage position, factor is
// the scalar view factor and conj the pending conjugation. Integer storage with an integer
// factor wraps like NumPy; real storage with a real factor multiplies in real
// arithmetic (a factor stored as (-1, -0) gives 0.0 * -1 = -0.0, as NumPy scaling a real
// array; a complex product would give +0.0); the diagonal of an antisymmetric matrix is +0.0
// whatever the factor.

// Logical rows [i0, i1) x columns [j0, j1) of a into out (row-major, j1 - j0 wide: a block of whole
// rows, or a part of each, which reads and holds no more than that part), in any compute type
// (values::is_compute_v: int8 .. uint64, float, double, complex64, complex128), typed and
// view-applied: each class's typed reader (values::read_rows_into), in parallel tiles; windows of
// structured classes through the virtual accessor. Compiled with the value reader (Values*.cpp).
template <typename C>
PYCAUSET_DOOR(reader) void read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, C* out);
template <typename C>  // (whole rows)
PYCAUSET_DOOR(reader) void read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, C* out) { read_rows<C>(a, i0, i1, 0, a.cols(), out); }
// A class whose whole rows read its storage's columns (the symmetric family's lower half, a
// transposed dense matrix: values::Reader::tiles) is read in the access planner's pieces where its
// rows would be read down those columns past the memory (math/Access.hpp). read_pieces: logical
// rows [i0, i1) x columns [j0, j1) of such a matrix, only where reads_by_tiles, its pieces in
// stored order and in parallel: f(i, j0', j1', x) for each logical row of each piece, x[j - j0'] the
// view's value of (i, j), from any thread, each element of the region once. piece_band_rows: the
// rows of a band whose stored pages are read about once (access::bands: mirror runs of 32 KB,
// a band's result of `out_bytes` values under 64 MB, or past it on a file what `held`, the band
// memory's plan, holds: the caller keeps it for its band loop).
template <typename C>
struct PieceRows {
    const void* ctx;
    void (*fn)(const void* ctx, uint64_t i, uint64_t j0, uint64_t j1, const C* x);
};
template <typename C>
bool reads_by_tiles(const MatrixBase& a);
template <typename C>
void read_pieces(const MatrixBase& a, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, PieceRows<C> f);
template <typename C>
uint64_t piece_band_rows(const MatrixBase& a, uint64_t out_bytes, access::Bands& held);
// read_pieces with a callable.
template <typename C, typename F>
void for_each_piece_row(const MatrixBase& a, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, const F& f) {
    read_pieces<C>(a, i0, i1, j0, j1, PieceRows<C>{&f, [](const void* c, uint64_t i, uint64_t x0, uint64_t x1, const C* x) {
                                                     (*static_cast<const F*>(c))(i, x0, x1, x);
                                                 }});
}
// The working memory of a parallel loop whose every thread reads blocks of a, at most h rows of w columns, as C into a
// buffer of its own (`own`: further bytes a thread holds): the blocks and what reading them takes, granted while the plan lives.
template <typename C>
core::Plan reading_plan(const MatrixBase& a, uint64_t h, uint64_t w, uint64_t own = 0);
// The diagonal at `offset` (NumPy's: (i, i + offset) above the main one, (i - offset, i) below),
// diagonal_length entries.
inline uint64_t diagonal_length(uint64_t rows, uint64_t cols, int64_t k) {
    if (k >= 0) return static_cast<uint64_t>(k) >= cols ? 0 : std::min(rows, cols - static_cast<uint64_t>(k));
    const uint64_t m = static_cast<uint64_t>(-(k + 1)) + 1;  // |k| without overflow at INT64_MIN
    return m >= rows ? 0 : std::min(rows - m, cols);
}
template <typename C>
PYCAUSET_DOOR(reader) void read_diagonal(const MatrixBase& a, int64_t offset, C* out);
// The main diagonal, min(rows, cols) entries.
template <typename C>
PYCAUSET_DOOR(reader) void read_diagonal(const MatrixBase& a, C* out) { read_diagonal(a, 0, out); }
// The whole main diagonal, in a buffer of its own.
template <typename C>
std::vector<C> diagonal_values(const MatrixBase& a) {
    std::vector<C> d(diagonal_length(a.rows(), a.cols(), 0));
    if (!d.empty()) read_diagonal(a, d.data());
    return d;
}
// All of v's values into out.
template <typename C>
void read_vector(const VectorBase& v, C* out) {
    if (v.size()) read_rows(*as_row_matrix(v), 0, 1, out);
}
// A vector's values in a buffer of their own, as large as the vector: the call's plan counts it, granted whatever the room.
template <typename C>
class VectorValues {
public:
    explicit VectorValues(uint64_t n) : held_(scratch_plan<C>(n)), x_(n) {}
    C* data() const { return x_.data(); }
    size_t size() const { return x_.size(); }
    bool empty() const { return x_.empty(); }
    C* begin() const { return x_.begin(); }
    C* end() const { return x_.end(); }
    C& operator[](size_t i) const { return x_[i]; }

private:
    core::Plan held_;
    core::PoolScratch<C> x_;
};
template <typename C>
VectorValues<C> vector_values(const VectorBase& v) {
    VectorValues<C> x(v.size());
    read_vector(v, x.data());
    return x;
}

// Whether a's rows as C are its stored bytes as they lie (dense, of C, no view).
template <typename C>
bool reads_stored(const MatrixBase& a);

// The vectors beside a matrix read in pieces of stored rows (a matrix-vector product). One of them is as long as a stored
// row, and the routine needs all of it for every piece; the other follows the long side, which nothing bounds (catalog 875:
// a vector of 24 GB), and a piece of rows needs its own part only. So both are asked for by parts, at(i0, i1): a vector in
// memory is used where it is, whole; one in a file has each part read into, or written from, a buffer of the largest part
// asked for, which is in the plan whatever the room (core::Stores::scratch). No routine reads or writes a vector's mapping.

// Values [i0, i1) of an operand in T.
template <typename T>
class OperandPieces {
public:
    // Stored: without the vector's factor, which the caller applies (a BLAS call's alpha). Values: as they read.
    enum class As { Stored, Values };
    OperandPieces(const VectorBase& v, As as) {
        if (as == As::Values) row_ = as_row_matrix(v);
        if (!row_ || reads_stored<T>(*row_)) own_ = core::Held<const T>::storage(v);
        if (own_) return;
        if (!row_) row_ = as_row_matrix(v), row_->set_scalar(1.0);
    }
    // Rows of `width` values each, in memory.
    explicit OperandPieces(core::Ram<const T> own, uint64_t width = 1) : own_(own), width_(width) {}
    // Valid until the next call for values outside [i0, i1).
    core::Ram<const T> at(uint64_t i0, uint64_t i1) {
        i0 += origin_, i1 += origin_;
        if (own_) return own_ + static_cast<std::ptrdiff_t>(i0 * width_);
        if (i0 < from_ || i1 > to_) {
            if (i1 - i0 > buf_.size()) buf_ = {}, held_ = scratch_plan<T>(i1 - i0), buf_ = core::PoolScratch<T>(i1 - i0);
            read_rows(*row_, 0, 1, i0, i1, buf_.get());
            from_ = i0, to_ = i1;
        }
        return core::Ram<const T>(buf_) + static_cast<std::ptrdiff_t>(i0 - from_);
    }
    // at() counts from value `i` on.
    void count_from(uint64_t i) { origin_ = i; }

private:
    core::Ram<const T> own_;
    uint64_t width_ = 1, origin_ = 0;
    std::unique_ptr<MatrixBase> row_;  // (a file's, or values that are not T as they lie)
    core::Plan held_;
    core::PoolScratch<T> buf_;
    uint64_t from_ = 0, to_ = 0;  // what buf_ holds
};

// Rows [r0, r1) of a's columns [j0, j1) into s, column-major (leading dimension r1 - r0), for a BLAS routine (float,
// double, complex64, complex128). Storage read by its rows goes through a buffer of at most `band` bytes.
template <typename C>
void read_columns(const MatrixBase& a, uint64_t r0, uint64_t r1, uint64_t j0, uint64_t j1, C* s, uint64_t band);

#define PYCAUSET_VIEW_READ(C, EXTERN)                                                     \
    EXTERN template void read_rows<C>(const MatrixBase&, uint64_t, uint64_t, uint64_t, uint64_t, C*); \
    EXTERN template bool reads_by_tiles<C>(const MatrixBase&); \
    EXTERN template bool reads_stored<C>(const MatrixBase&); \
    EXTERN template void read_pieces<C>(const MatrixBase&, uint64_t, uint64_t, uint64_t, uint64_t, PieceRows<C>); \
    EXTERN template uint64_t piece_band_rows<C>(const MatrixBase&, uint64_t, access::Bands&); \
    EXTERN template core::Plan reading_plan<C>(const MatrixBase&, uint64_t, uint64_t, uint64_t); \
    EXTERN template void read_diagonal<C>(const MatrixBase&, int64_t, C*);
#ifndef PYCAUSET_LIST_DOORS  // (MSVC drops a mark at an explicit instantiation: core/Doors.hpp)
PYCAUSET_VIEW_READ(int8_t, extern)
PYCAUSET_VIEW_READ(int16_t, extern)
PYCAUSET_VIEW_READ(int32_t, extern)
PYCAUSET_VIEW_READ(int64_t, extern)
PYCAUSET_VIEW_READ(uint8_t, extern)
PYCAUSET_VIEW_READ(uint16_t, extern)
PYCAUSET_VIEW_READ(uint32_t, extern)
PYCAUSET_VIEW_READ(uint64_t, extern)
PYCAUSET_VIEW_READ(float, extern)
PYCAUSET_VIEW_READ(double, extern)
PYCAUSET_VIEW_READ(std::complex<float>, extern)
PYCAUSET_VIEW_READ(std::complex<double>, extern)
#endif

}  // namespace pycauset
