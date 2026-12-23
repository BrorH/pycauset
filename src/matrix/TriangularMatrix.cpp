#include <limits>
#include <stdexcept>
#include <string>
#include <cstddef>
#include "pycauset/matrix/TriangularMatrix.hpp"
#include <cmath>
#include <memory>

namespace pycauset {

std::shared_ptr<const TriangularLayout> triangular_layout(uint64_t n, bool has_diagonal, uint64_t element_bits,
                                                         uint64_t alignment_bits) {
    const uint64_t first = has_diagonal ? n : (n > 0 ? n - 1 : 0);  // row 0's elements
    // Past what a process can address, NumPy's error for an array too big (not the offsets
    // vector's own resize error, e.g. for causal_matrix(2**62, populate=False)).
    const long double bytes = static_cast<long double>(n) * (static_cast<long double>(n) + 1) / 2 * element_bits / 8 +
                              static_cast<long double>(n) * 8;
    if (bytes > static_cast<long double>(std::numeric_limits<std::ptrdiff_t>::max()))
        throw std::invalid_argument("array is too big: a triangle of " + std::to_string(n) +
                                    " rows is larger than the maximum possible size");
    if (alignment_bits == 0 || (alignment_bits & (alignment_bits - 1)) != 0)
        throw std::invalid_argument("triangular_layout: the alignment must be a power of two");
    // Row i holds first - i elements (none past row `first`), each row padded to a multiple of
    // alignment_bits (a power of two: a mask, not a division; a division per row was a quarter of
    // a 256 x 256 bit triangle's C & D).
    auto layout = std::make_shared<TriangularLayout>();
    layout->first = first;
    layout->element_bits = element_bits;
    layout->alignment_bits = alignment_bits;
    layout->row_offsets.resize(n);
    const uint64_t round = alignment_bits - 1;
    uint64_t current_offset_bits = 0;
    for (uint64_t i = 0; i < n; ++i) {
        layout->row_offsets[i] = current_offset_bits / 8;
        const uint64_t num_elements = first > i ? first - i : 0;
        current_offset_bits += (num_elements * element_bits + round) & ~round;
    }
    // The one size of a triangle (the plan's too: ObjectFactory::storage_bytes): the rows above
    // end where it says.
    layout->size_in_bytes = triangular_bytes(n, has_diagonal, element_bits, alignment_bits);
    if (layout->size_in_bytes != (current_offset_bits + 7) / 8)
        throw std::logic_error("triangular_layout: the rows' offsets and triangular_bytes disagree");
    return layout;
}

uint64_t triangular_bytes(uint64_t n, bool has_diagonal, uint64_t element_bits, uint64_t alignment_bits) {
    if (alignment_bits == 0 || (alignment_bits & (alignment_bits - 1)) != 0)
        throw std::invalid_argument("triangular_bytes: the alignment must be a power of two");
    // Rows of first, first - 1, ..., 1 elements, each e * bits rounded up to the alignment: e * bits
    // plus a padding that repeats with e every `period` rows (the alignment over its common power
    // of two with the element's bits).
    const uint64_t first = has_diagonal ? n : (n > 0 ? n - 1 : 0);
    const uint64_t round = alignment_bits - 1;
    uint64_t g = alignment_bits;
    while (element_bits % g) g >>= 1;
    const uint64_t period = alignment_bits / g;
    auto pads = [&](uint64_t rows) {  // the padding of rows of 1 .. rows elements
        uint64_t s = 0;
        for (uint64_t e = 1; e <= rows; ++e) s += ((e * element_bits + round) & ~round) - e * element_bits;
        return s;
    };
    const uint64_t bits = element_bits * (first * (first + 1) / 2) + (first / period) * pads(period) + pads(first % period);
    return (bits + 7) / 8;
}

uint64_t TriangularMatrixBase::init_layout(uint64_t element_bits, uint64_t alignment_bits,
                                          std::shared_ptr<const TriangularLayout> shared) {
    const uint64_t n = base_rows();
    if (shared) {
        const uint64_t first = has_diagonal_ ? n : (n > 0 ? n - 1 : 0);
        if (shared->row_offsets.size() != n || shared->first != first || shared->element_bits != element_bits ||
            shared->alignment_bits != alignment_bits)
            throw std::logic_error("init_layout: the layout handed over is not this triangle's");
        layout_ = std::move(shared);
    } else {
        layout_ = triangular_layout(n, has_diagonal_, element_bits, alignment_bits);
    }
    return layout_->size_in_bytes;
}

} // namespace pycauset
