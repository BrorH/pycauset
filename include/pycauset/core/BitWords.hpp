#pragma once
// The mask of a bit row's word, defined once: shifting a word by 64 is undefined, so
// each hand-written `(1 << n) - 1` needed its own case for a full word.

#include <cstdint>

namespace pycauset {

// The lowest n bits set; all of them from n = 64 on.
inline constexpr uint64_t low_bits(uint64_t n) { return n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1; }

}  // namespace pycauset
