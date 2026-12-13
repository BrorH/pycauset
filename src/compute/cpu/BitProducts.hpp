#pragma once
// Products of stored bit matrices with vectors and blocks, summed exactly (the order layer's
// products family over stored bits; documentation/internals/Order Layer.md, "Compute domains").
//
// Every product here lifts its vectors onto int64 digit lanes (math/ExactSum.hpp), adds the lanes
// selected by the set bits, and rounds each output once. The sums are exact, so the value of
// every output depends on the matrix and the vector only: not on the route (row pass, byte
// tables, a single thread), the tiling, the block width or the thread count. Routes are chosen
// by size for speed alone.
#include <cstdint>
#include <optional>

#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"

namespace pycauset::bitprod {

// Packed bit rows of a DenseMatrix<bool> or TriangularMatrix<bool> in storage orientation: row
// i holds the bits of columns first(i) .. first(i) + nbits(i) - 1, in 64-bit words (padding
// bits are masked, not trusted).
struct BitRows {
    const char* base = nullptr;
    uint64_t rows = 0, cols = 0, stride = 0;
    const TriangularMatrix<bool>* tri = nullptr;
    const MemoryMapper* mapper = nullptr;  // the storage (its read route: core/RangeReader.hpp)
    // base holds the storage bytes from `origin` on (a piece read by a RangeReader: an integer
    // origin, never a pointer formed before the piece).
    uint64_t origin = 0;
    uint64_t offset(uint64_t i) const { return tri ? tri->get_row_offset(i) : i * stride; }
    uint64_t row_end(uint64_t i) const { return offset(i) + (nbits(i) + 63) / 64 * 8; }
    const uint64_t* words(uint64_t i) const {
        return reinterpret_cast<const uint64_t*>(base + (offset(i) - origin));
    }
    uint64_t first(uint64_t i) const { return tri ? tri->first_col(i) : 0; }
    uint64_t nbits(uint64_t i) const { return tri ? tri->row_bits(i) : cols; }
};

// The stored bits of a DenseMatrix<bool> / TriangularMatrix<bool> (views ignored: the caller
// handles orientation); nullopt for any other class.
std::optional<BitRows> bit_rows(const MatrixBase& m);

// Below ~2^20 bits one thread beats waking the pool.
inline bool bit_parallel(const BitRows& b) { return b.rows * b.cols >= (uint64_t{1} << 20); }

// y = M x (transposed = false: the gather over rows) or M^T x (true: the scatter), for w real
// columns x (row-major: x[k * w + c]; nx = M's cols, or its rows when transposed), each output
// the exactly rounded sum of the selected values. Every x is finite (the entries' non-finite rule
// adds those terms; std::invalid_argument otherwise). T: double or float.
template <typename T>
void product(const BitRows& b, bool transposed, const double* x, uint64_t w, T* y);

// y = M x + sign M^T x (a square M; sign +-1) for w real columns, exactly rounded: the closures
// C +- C^T, from one pass over the bits.
void closure_product(const BitRows& b, int sign, const double* x, uint64_t w, double* y);

// y = M x or M^T x for one integer vector, exact; std::overflow_error when an output does not fit
// I (int8 .. int64, uint8 .. uint32).
template <typename I>
void product_int(const BitRows& b, bool transposed, const int64_t* x, I* y);

}  // namespace pycauset::bitprod
