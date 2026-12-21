#pragma once
// Set-bit counts: one word inline, spans through the copies of Popcount.cpp (AVX-512 VPOPCNTDQ,
// POPCNT, portable; picked once per process). Every bit kernel counts through these.
#include <bit>
#include <cstdint>

#include "pycauset/core/ScalarUtils.hpp"

namespace pycauset::cpu_detail {

    // Set bits of one word, inline and without a library call: the baseline build (x86-64 v1, no
    // POPCNT) makes std::popcount libgcc's __popcountdi2, which tools/check_isa.py keeps out of
    // the module. For spans use the counts below (Popcount.cpp: VPOPCNTDQ / POPCNT copies).
    PYCAUSET_SCALAR_INLINE uint64_t popcount_word(uint64_t x) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && !defined(__POPCNT__)
        x = x - ((x >> 1) & 0x5555555555555555ull);
        x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
        x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
        return (x * 0x0101010101010101ull) >> 56;
#else
        return static_cast<uint64_t>(std::popcount(x));
#endif
    }
    // Set bits of n words, of (a & b) over n words, of the first nbits bits (the padding past them
    // ignored), and of (a & b) over n words stopping once the count passes limit (checked every
    // 32 words; a result above limit is some count above it). Popcount.cpp.
    uint64_t popcount_words(const uint64_t* w, uint64_t n);
    uint64_t popcount_and(const uint64_t* a, const uint64_t* b, uint64_t n);
    uint64_t popcount_bits(const uint64_t* w, uint64_t nbits);
    uint64_t popcount_and_bits(const uint64_t* a, const uint64_t* b, uint64_t nbits);
    uint64_t popcount_and_until(const uint64_t* a, const uint64_t* b, uint64_t n, uint64_t limit);

}  // namespace pycauset::cpu_detail
