#pragma once
// Bits packed LSB first into 64-bit words: the masks, the word count and one bit read or written,
// each defined once (shifting a word by 64 is undefined, so a hand-written `(1 << n) - 1` needs its
// own case for a full word).

#include <cstdint>

namespace pycauset {

// The lowest n bits set; all of them from n = 64 on.
inline constexpr uint64_t low_bits(uint64_t n) { return n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1; }
// The words that hold n bits.
inline constexpr uint64_t words_of(uint64_t n) { return (n + 63) / 64; }
inline bool bit_at(const uint64_t* words, uint64_t k) { return ((words[k / 64] >> (k % 64)) & 1u) != 0; }
inline void set_bit(uint64_t* words, uint64_t k) { words[k / 64] |= uint64_t{1} << (k % 64); }
inline void put_bit(uint64_t* words, uint64_t k, bool on) {
    const uint64_t bit = uint64_t{1} << (k % 64);
    words[k / 64] = on ? words[k / 64] | bit : words[k / 64] & ~bit;
}

}  // namespace pycauset
