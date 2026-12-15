#include <limits>
#include <stdexcept>
#include <string>
#include <cstddef>
#include "pycauset/matrix/TriangularMatrix.hpp"
#include <cmath>
#include <memory>

namespace pycauset {

uint64_t TriangularMatrixBase::calculate_triangular_offsets(uint64_t element_bits, uint64_t alignment_bits) {
    const uint64_t n = base_rows();
    // Past what a process can address, NumPy's error for an array too big (not the offsets
    // vector's own resize error, e.g. for causal_matrix(2**62, populate=False)).
    const long double bytes = static_cast<long double>(n) * (static_cast<long double>(n) + 1) / 2 * element_bits / 8 +
                              static_cast<long double>(n) * 8;
    if (bytes > static_cast<long double>(std::numeric_limits<std::ptrdiff_t>::max()))
        throw std::invalid_argument("array is too big: a triangle of " + std::to_string(n) +
                                    " rows is larger than the maximum possible size");
    row_offsets_.resize(n);
    // Row i holds n - i elements (n - 1 - i without the diagonal), each row padded to a multiple of
    // alignment_bits (a power of two: a mask, not a division; a division per row was a quarter of
    // a 256 x 256 bit triangle's C & D, made four times per call: result, views).
    if (alignment_bits == 0 || (alignment_bits & (alignment_bits - 1)) != 0)
        throw std::invalid_argument("calculate_triangular_offsets: the alignment must be a power of two");
    const uint64_t round = alignment_bits - 1;
    const uint64_t first = has_diagonal_ ? n : (n > 0 ? n - 1 : 0);  // row 0's elements
    uint64_t current_offset_bits = 0;
    for (uint64_t i = 0; i < n; ++i) {
        row_offsets_[i] = current_offset_bits / 8;
        const uint64_t num_elements = first > i ? first - i : 0;
        current_offset_bits += (num_elements * element_bits + round) & ~round;
    }
    // Return total size in bytes
    return (current_offset_bits + 7) / 8;
}

} // namespace pycauset
