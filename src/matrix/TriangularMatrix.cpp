#include <limits>
#include <stdexcept>
#include <string>
#include <cstddef>
#include "pycauset/matrix/TriangularMatrix.hpp"
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace pycauset {

namespace {

// Row i holds first - i elements (none past row `first`), each row padded to a multiple of
// alignment_bits (a power of two: a mask, not a division; a division per row was a quarter of
// a 256 x 256 bit triangle's C & D).
std::shared_ptr<const TriangularLayout> make_layout(uint64_t n, uint64_t first, uint64_t element_bits,
                                                    uint64_t alignment_bits) {
    auto layout = std::make_shared<TriangularLayout>();
    layout->row_offsets.resize(n);
    const uint64_t round = alignment_bits - 1;
    uint64_t current_offset_bits = 0;
    for (uint64_t i = 0; i < n; ++i) {
        layout->row_offsets[i] = current_offset_bits / 8;
        const uint64_t num_elements = first > i ? first - i : 0;
        current_offset_bits += (num_elements * element_bits + round) & ~round;
    }
    layout->size_in_bytes = (current_offset_bits + 7) / 8;
    return layout;
}

// The layouts in use, by (rows, row 0's elements, element bits, alignment). An entry does not
// keep its table alive: the objects do, and the table is freed with the last of them.
std::shared_ptr<const TriangularLayout> shared_layout(uint64_t n, uint64_t first, uint64_t element_bits,
                                                      uint64_t alignment_bits) {
    using Key = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t>;
    static std::mutex mutex;
    static std::map<Key, std::weak_ptr<const TriangularLayout>> layouts;
    const Key key{n, first, element_bits, alignment_bits};
    std::lock_guard<std::mutex> lock(mutex);
    auto it = layouts.find(key);
    if (it != layouts.end()) {
        if (auto layout = it->second.lock()) return layout;
    }
    // A new table: the entries of freed ones go first, so the map holds live layouts only.
    std::erase_if(layouts, [](const auto& entry) { return entry.second.expired(); });
    auto layout = make_layout(n, first, element_bits, alignment_bits);
    layouts[key] = layout;
    return layout;
}

}  // namespace

uint64_t TriangularMatrixBase::calculate_triangular_offsets(uint64_t element_bits, uint64_t alignment_bits) {
    const uint64_t n = base_rows();
    // Past what a process can address, NumPy's error for an array too big (not the offsets
    // vector's own resize error, e.g. for causal_matrix(2**62, populate=False)).
    const long double bytes = static_cast<long double>(n) * (static_cast<long double>(n) + 1) / 2 * element_bits / 8 +
                              static_cast<long double>(n) * 8;
    if (bytes > static_cast<long double>(std::numeric_limits<std::ptrdiff_t>::max()))
        throw std::invalid_argument("array is too big: a triangle of " + std::to_string(n) +
                                    " rows is larger than the maximum possible size");
    if (alignment_bits == 0 || (alignment_bits & (alignment_bits - 1)) != 0)
        throw std::invalid_argument("calculate_triangular_offsets: the alignment must be a power of two");
    const uint64_t first = has_diagonal_ ? n : (n > 0 ? n - 1 : 0);  // row 0's elements
    layout_ = shared_layout(n, first, element_bits, alignment_bits);
    return layout_->size_in_bytes;
}

} // namespace pycauset
