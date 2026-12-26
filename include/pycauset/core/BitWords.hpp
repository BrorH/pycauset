#pragma once
// The masks of a bit row held in 64-bit words, defined once: shifting a word by 64 is undefined, so
// each hand-written `(1 << n) - 1` needed its own case for a full word.

#include <cstdint>

namespace pycauset {

// The lowest n bits set; all of them from n = 64 on.
inline constexpr uint64_t low_bits(uint64_t n) { return n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1; }
// The bits in use of the last word of a row of `nbits` bits (a multiple of 64: the whole word).
inline constexpr uint64_t last_word_mask(uint64_t nbits) { return low_bits((nbits + 63) % 64 + 1); }

}  // namespace pycauset
