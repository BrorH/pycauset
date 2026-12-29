#pragma once
// Bits packed LSB first into 64-bit words: the masks, the word count and one bit read or written,
// each defined once (shifting a word by 64 is undefined, so a hand-written `(1 << n) - 1` needs its
// own case for a full word); runs of bits turned into bytes or values, and bytes into bits.

#include "pycauset/core/Doors.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace pycauset {

// The lowest n bits set; all of them from n = 64 on.
inline constexpr uint64_t low_bits(uint64_t n) { return n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1; }
// The words that hold n bits.
inline constexpr uint64_t words_of(uint64_t n) { return (n + 63) / 64; }
PYCAUSET_DOOR(element) inline bool bit_at(const uint64_t* words, uint64_t k) { return ((words[k / 64] >> (k % 64)) & 1u) != 0; }
PYCAUSET_DOOR(element) inline void set_bit(uint64_t* words, uint64_t k) { words[k / 64] |= uint64_t{1} << (k % 64); }
PYCAUSET_DOOR(element) inline void put_bit(uint64_t* words, uint64_t k, bool on) {
    const uint64_t bit = uint64_t{1} << (k % 64);
    words[k / 64] = on ? words[k / 64] | bit : words[k / 64] & ~bit;
}

// Bit storage: bits [b0, b0 + len) of a packed row (64 per word, bit k of word w is element
// 64 w + k) into bytes, eight at a time from a byte of the row (one table load: byte -> eight 0 / 1
// bytes; bit by bit is several times slower than NumPy's copy).
inline constexpr auto kSpreadByte = [] {
    std::array<uint64_t, 256> t{};
    for (uint64_t v = 0; v < 256; ++v)
        for (uint64_t k = 0; k < 8; ++k) t[v] |= ((v >> k) & 1u) << (8 * k);
    return t;
}();
static_assert(std::endian::native == std::endian::little, "unpack_bits reads the words' bytes in order");
inline void unpack_bits(const uint64_t* __restrict words, uint64_t b0, uint64_t len, bool* __restrict out) {
    uint64_t k = 0;
    for (; k < len && (b0 + k) % 8; ++k) out[k] = ((words[(b0 + k) / 64] >> ((b0 + k) % 64)) & 1u) != 0;
    const auto* bytes = reinterpret_cast<const uint8_t*>(words);
    for (; k + 8 <= len; k += 8) {
        const uint64_t v = kSpreadByte[bytes[(b0 + k) / 8]];
        std::memcpy(out + k, &v, 8);
    }
    for (; k < len; ++k) out[k] = ((words[(b0 + k) / 64] >> ((b0 + k) % 64)) & 1u) != 0;
}
// m <= 64 0 / 1 bytes packed into a word: eight bytes into eight bits by one multiply (byte i
// lands in bit 56 + i of x * 0x0102040810204080; little-endian).
inline uint64_t pack_bytes(const bool* x, uint64_t m) {
    uint64_t v = 0, t = 0;
#if defined(__x86_64__) || defined(_M_X64)
    const __m128i zero = _mm_setzero_si128();
    for (; t + 16 <= m; t += 16) {
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + t));
        v |= static_cast<uint64_t>(static_cast<uint16_t>(~_mm_movemask_epi8(_mm_cmpeq_epi8(b, zero)))) << t;
    }
#endif
    for (; t + 8 <= m; t += 8) {
        uint64_t bytes;
        std::memcpy(&bytes, x + t, 8);
        v |= ((bytes * 0x0102040810204080ULL) >> 56) << t;
    }
    for (; t < m; ++t) v |= static_cast<uint64_t>(x[t]) << t;
    return v;
}

// The bits in use of the last word of a row of `nbits` bits (a multiple of 64: the whole word).
inline constexpr uint64_t last_word_mask(uint64_t nbits) { return low_bits((nbits + 63) % 64 + 1); }
// The unsigned word a T's bit pattern is masked in: its own width up to 8 bytes (complex128: two words).
template <typename T>
using pattern_word_t = std::conditional_t<sizeof(T) == 1, uint8_t, std::conditional_t<sizeof(T) == 2, uint16_t,
                       std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>>;
// out[k] = x[k] ? one : zero for 0 / 1 bytes, by masks on the two values' bit patterns (all ones
// where x[k] is set): vectorizes, and no arithmetic on the values (exact for every T). A `?:`
// per element, or a value computed from a bit (bit * 2.5), became a branch on random bits that
// mispredicted half the time.
template <typename T>
inline void select_by_bytes(const bool* __restrict x, uint64_t n, T zero, T one, T* __restrict out) {
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) % 8 == 0);
    using U = pattern_word_t<T>;
    constexpr uint64_t P = sizeof(T) / sizeof(U);  // words per value: 2 for complex128
    U z[P], d[P];
    std::memcpy(z, &zero, sizeof(T));
    std::memcpy(d, &one, sizeof(T));
    for (uint64_t p = 0; p < P; ++p) d[p] = static_cast<U>(d[p] ^ z[p]);
    U tmp[256 * P];
    for (uint64_t k0 = 0; k0 < n; k0 += 256) {
        const uint64_t len = std::min<uint64_t>(256, n - k0);
        for (uint64_t k = 0; k < len; ++k) {
            const U m = static_cast<U>(U(0) - static_cast<U>(x[k0 + k]));
            for (uint64_t p = 0; p < P; ++p) tmp[k * P + p] = static_cast<U>(z[p] ^ (m & d[p]));
        }
        std::memcpy(out + k0, tmp, len * sizeof(T));
    }
}
// out[k] = bit ? v1 : v0 over bits from bit b0 of a row's words (one-byte values by byte masks, wider
// ones by a table index per bit).
template <typename T>
void select_words(const uint64_t* w, uint64_t b0, uint64_t len, T v0, T v1, T* __restrict out) {
    uint64_t k = 0;
    if constexpr (sizeof(T) == 1) {
        if (b0 % 8 == 0) {
            uint8_t x0, x1;
            std::memcpy(&x0, &v0, 1), std::memcpy(&x1, &v1, 1);
            const uint64_t t0 = 0x0101010101010101ULL * x0, t1 = 0x0101010101010101ULL * x1;
            const auto* bw = reinterpret_cast<const uint8_t*>(w) + b0 / 8;
            for (; k + 8 <= len; k += 8) {
                const uint64_t m = kSpreadByte[bw[k / 8]] * 0xffu, v = (t0 & ~m) | (t1 & m);
                std::memcpy(out + k, &v, 8);
            }
        }
    } else {
        // Wider values a word of bits at a time, from a table of every group of G bits (G values,
        // 16 bytes or one value, a copy each; no branch). Bit by bit from a two-value table a
        // closure's float64 rows took 1.15x the instructions of the packed write-out; through
        // bytes and masks more.
        constexpr uint64_t G = sizeof(T) >= 16 ? 1 : sizeof(T) >= 8 ? 2 : 4;
        const bool grouped = len >= 4 * G * (uint64_t{1} << G);  // (the table costs G 2^G stores)
        T tab[uint64_t{1} << G][G];
        for (uint64_t p = 0; p < (grouped ? uint64_t{1} << G : 2); ++p)
            for (uint64_t r = 0; r < G; ++r) tab[p][r] = (p >> r) & 1u ? v1 : v0;
        for (; k < len; k += 64) {
            const uint64_t b = b0 + k, q = b / 64, sh = b % 64, m = std::min<uint64_t>(64, len - k);
            uint64_t word = w[q] >> sh;
            if (sh && sh + m > 64) word |= w[q + 1] << (64 - sh);
            if (m == 64 && grouped) {
                for (uint64_t r = 0; r < 64; r += G) std::memcpy(out + k + r, tab[(word >> r) & ((uint64_t{1} << G) - 1)], sizeof(tab[0]));
            } else {
                for (uint64_t r = 0; r < m; ++r) out[k + r] = tab[(word >> r) & 1u][0];
            }
        }
        return;
    }
    bool u[256];
    for (uint64_t k0 = k; k0 < len; k0 += 256) {
        const uint64_t m = std::min<uint64_t>(256, len - k0);
        unpack_bits(w, b0 + k0, m, u);
        select_by_bytes(u, m, v0, v1, out + k0);
    }
}

}  // namespace pycauset
