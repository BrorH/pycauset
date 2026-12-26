#include "pycauset/core/Operators.hpp"

#include <algorithm>

namespace pycauset::ops {
namespace {

constexpr Tier Core = Tier::Core, Rest = Tier::Rest;
#define ROW(label, tier, reads, routes, exempt) \
    Row{label, tier, static_cast<uint8_t>(reads), static_cast<uint16_t>(routes), exempt},
constexpr Row kRows[] = {
#include "pycauset/core/Operators.inc"
};
#undef ROW

// Sorted and without a repeat: `find` is a binary search, and one label has one answer.
constexpr bool sorted_unique() {
    for (size_t i = 1; i < std::size(kRows); ++i)
        if (!(kRows[i - 1].label < kRows[i].label)) return false;
    return true;
}
static_assert(sorted_unique(), "core/Operators.inc: the rows are sorted by label (byte order), each label once");

}  // namespace

std::span<const Row> table() { return kRows; }

const Row* find(std::string_view label) {
    const auto it = std::lower_bound(std::begin(kRows), std::end(kRows), label,
                                     [](const Row& r, std::string_view l) { return r.label < l; });
    return it != std::end(kRows) && it->label == label ? &*it : nullptr;
}

}  // namespace pycauset::ops
