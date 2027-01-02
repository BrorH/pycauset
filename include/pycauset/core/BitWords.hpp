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
#include <utility>

#include "pycauset/core/ScalarUtils.hpp"  // PYCAUSET_SCALAR_INLINE
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace pycauset {

// The lowest n bits set; all of them from n = 64 on.
inline constexpr uint64_t low_bits(uint64_t n) { return n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1; }
// The word bit k lies in; the words that hold n bits.
inline constexpr uint64_t word_of(uint64_t k) { return k / 64; }
inline constexpr uint64_t words_of(uint64_t n) { return (n + 63) / 64; }
PYCAUSET_DOOR(element) inline bool bit_at(const uint64_t* words, uint64_t k) { return ((words[k / 64] >> (k % 64)) & 1u) != 0; }
PYCAUSET_DOOR(element) inline void set_bit(uint64_t* words, uint64_t k) { words[k / 64] |= uint64_t{1} << (k % 64); }
PYCAUSET_DOOR(element) inline void put_bit(uint64_t* words, uint64_t k, bool on) {
    const uint64_t bit = uint64_t{1} << (k % 64);
    words[k / 64] = on ? words[k / 64] | bit : words[k / 64] & ~bit;
}

// f(k) for each set bit k of words in [from, nbits), in order (the padding past them is not read).
template <typename F>
PYCAUSET_SCALAR_INLINE void for_each_bit(const uint64_t* words, uint64_t from, uint64_t nbits, F&& f) {
    uint64_t skip = ~low_bits(from % 64);
    for (uint64_t q = word_of(from); q * 64 < nbits; ++q, skip = ~uint64_t{0})
        for (uint64_t v = words[q] & skip & low_bits(nbits - q * 64); v; v &= v - 1) f(q * 64 + static_cast<uint64_t>(std::countr_zero(v)));
}
template <typename F>
PYCAUSET_SCALAR_INLINE void for_each_bit(const uint64_t* words, uint64_t nbits, F&& f) {
    for_each_bit(words, 0, nbits, std::forward<F>(f));
}
// Bits [bit, bit + n) of a word array set to x.
inline void fill_bits(uint64_t* w, uint64_t bit, uint64_t n, bool x) {
    while (n > 0) {
        const uint64_t off = bit & 63;
        if (off == 0 && n >= 64) {  // whole words
            std::fill_n(w + word_of(bit), n >> 6, x ? ~uint64_t{0} : uint64_t{0});
            bit += n & ~uint64_t{63}, n &= 63;
            continue;
        }
        const uint64_t take = std::min<uint64_t>(64 - off, n), mask = low_bits(take) << off;
        uint64_t& word = w[word_of(bit)];
        word = x ? (word | mask) : (word & ~mask);
        bit += take;
        n -= take;
    }
}
// Bits [bit, bit + n) of dst set to bits [sbit, sbit + n) of src.
inline void copy_bits(uint64_t* dst, uint64_t bit, const uint64_t* src, uint64_t sbit, uint64_t n) {
    while (n > 0) {
        const uint64_t off = bit & 63, so = sbit & 63;
        if (off == 0 && so == 0 && n >= 64) {  // whole words
            std::memcpy(dst + word_of(bit), src + word_of(sbit), (n >> 6) * 8);
            bit += n & ~uint64_t{63}, sbit += n & ~uint64_t{63}, n &= 63;
            continue;
        }
        const uint64_t take = std::min<uint64_t>(64 - off, n);
        uint64_t x = src[word_of(sbit)] >> so;
        if (so != 0 && so + take > 64) x |= src[word_of(sbit) + 1] << (64 - so);
        const uint64_t low = low_bits(take);
        uint64_t& word = dst[word_of(bit)];
        word = (word & ~(low << off)) | ((x & low) << off);
        bit += take;
        sbit += take;
        n -= take;
    }
}
// Bits at(0), at(1), ... at(n - 1) of dst set to bit(0), bit(1), ... in order (of places that repeat the last wins). The
// current word stays in a register while the places stay in it: a read-modify-write of memory per bit serialised the loop.
template <typename At, typename Bit>
void put_bits(uint64_t* dst, uint64_t n, const At& at, const Bit& bit) {
    if (n == 0) return;
    uint64_t w = word_of(at(0)), acc = dst[w];
    for (uint64_t k = 0; k < n; ++k) {
        const uint64_t j = at(k), v = bit(k) ? 1 : 0;
        if (word_of(j) != w) {
            dst[w] = acc;
            w = word_of(j);
            acc = dst[w];
        }
        acc = (acc & ~(uint64_t{1} << (j % 64))) | (v << (j % 64));
    }
    dst[w] = acc;
}

// The set bits of a mask's first nbits bits, bit b standing for bit `at` + b of dst: the k-th is set to bit x0 + k * step of
// src (step 0 or 1). A word of the mask at a time.
inline void put_masked_bits(uint64_t* dst, uint64_t at, const uint64_t* mask, uint64_t nbits, const uint64_t* src, uint64_t x0, uint64_t step) {
    src += word_of(x0);
    uint64_t next = *src >> (x0 % 64), left = 64 - x0 % 64;  // the values to come of src's word, and how many
    const uint64_t sh = at % 64, one = ~((next & 1) - 1);
    uint64_t* const d = dst + word_of(at);
    for (uint64_t q = 0; q * 64 < nbits; ++q) {
        const uint64_t m = mask[q] & low_bits(nbits - q * 64);
        if (m == 0) continue;
        uint64_t v = step ? 0 : one & m;
        if (step)
            for (uint64_t to = m; to; to &= to - 1, next >>= 1, --left) {  // spread over the mask's set bits
                if (left == 0) next = *++src, left = 64;
                v |= (to & (~to + 1)) & (~(next & 1) + 1);
            }
        d[q] = (d[q] & ~(m << sh)) | (v << sh);
        if (sh && (m >> (64 - sh))) d[q + 1] = (d[q + 1] & ~(m >> (64 - sh))) | (v >> (64 - sh));
    }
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
    for (uint64_t left = (m - t) / 8; left > 0; --left, t += 8) {  // (counted: GCC 15 warned of a read past 64 bytes)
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
// ones by a table index per bit). Inlined: row loops call it for every row.
template <typename T>
PYCAUSET_SCALAR_INLINE void select_words(const uint64_t* w, uint64_t b0, uint64_t len, T v0, T v1, T* __restrict out) {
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

// out[k] = tab[2 x[k] + y[k]] for 0 / 1 bytes: masks on the four values' bit patterns (all ones
// where a bit is set), which vectorize; exact for every type (no arithmetic on the values).
template <typename T>
void pick4(const bool* __restrict x, const bool* __restrict y, uint64_t n, const T* tab, T* __restrict out) {
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) % 8 == 0);
    using U = pattern_word_t<T>;
    constexpr uint64_t P = sizeof(T) / sizeof(U);  // words per value: 2 for complex128
    U t[4][P];
    for (int q = 0; q < 4; ++q) std::memcpy(t[q], tab + q, sizeof(T));
    if constexpr (P == 1) {
        // t0 ^ (a & (t0 ^ t2)) ^ (b & (t0 ^ t1)) ^ (a & b & (t0 ^ t1 ^ t2 ^ t3)), stored through
        // memcpy (no staging buffer: vectorizes as a plain loop).
        const U c0 = t[0][0], c1 = static_cast<U>(t[0][0] ^ t[2][0]), c2 = static_cast<U>(t[0][0] ^ t[1][0]),
                c3 = static_cast<U>(t[0][0] ^ t[1][0] ^ t[2][0] ^ t[3][0]);
        for (uint64_t k = 0; k < n; ++k) {
            const U ma = static_cast<U>(U(0) - static_cast<U>(x[k])), mb = static_cast<U>(U(0) - static_cast<U>(y[k]));
            const U v = static_cast<U>(c0 ^ (ma & c1) ^ (mb & c2) ^ (ma & mb & c3));
            std::memcpy(static_cast<void*>(out + k), &v, sizeof(T));
        }
        return;
    }
    U tmp[256 * P];
    for (uint64_t k0 = 0; k0 < n; k0 += 256) {
        const uint64_t len = std::min<uint64_t>(256, n - k0);
        for (uint64_t k = 0; k < len; ++k) {
            const U ma = static_cast<U>(U(0) - static_cast<U>(x[k0 + k])), mb = static_cast<U>(U(0) - static_cast<U>(y[k0 + k]));
            for (uint64_t p = 0; p < P; ++p)
                tmp[k * P + p] = static_cast<U>((t[0][p] & ~ma & ~mb) | (t[1][p] & ~ma & mb) | (t[2][p] & ma & ~mb) |
                                                (t[3][p] & ma & mb));
        }
        std::memcpy(out + k0, tmp, len * sizeof(T));
    }
}

// pick4 over bits straight from two rows' words (bits a0 / b0 onwards): one-byte values eight at a
// time by masks from a byte of each row (no unpacking: int8 C + D, two closures X + Y), others
// a 256-bit chunk at a time unpacked on the stack.
template <typename T>
void pick4_words(const uint64_t* wa, uint64_t a0, const uint64_t* wb, uint64_t b0, uint64_t len, const T* tab,
                 T* __restrict out) {
    uint64_t k = 0;
    if constexpr (sizeof(T) == 1) {
        if (a0 % 8 == 0 && b0 % 8 == 0) {
            uint64_t t[4];
            for (int q = 0; q < 4; ++q) {
                uint8_t v;
                std::memcpy(&v, tab + q, 1);
                t[q] = 0x0101010101010101ULL * v;
            }
            const auto* ba = reinterpret_cast<const uint8_t*>(wa) + a0 / 8;
            const auto* bb = reinterpret_cast<const uint8_t*>(wb) + b0 / 8;
            for (; k + 8 <= len; k += 8) {
                const uint64_t ma = kSpreadByte[ba[k / 8]] * 0xffu, mb = kSpreadByte[bb[k / 8]] * 0xffu;
                const uint64_t v = (t[0] & ~ma & ~mb) | (t[1] & ~ma & mb) | (t[2] & ma & ~mb) | (t[3] & ma & mb);
                std::memcpy(out + k, &v, 8);
            }
        }
    }
    bool ua[256], ub[256];
    for (uint64_t k0 = k; k0 < len; k0 += 256) {
        const uint64_t m = std::min<uint64_t>(256, len - k0);
        unpack_bits(wa, a0 + k0, m, ua);
        unpack_bits(wb, b0 + k0, m, ub);
        pick4(ua, ub, m, tab, out + k0);
    }
}

// m <= 64 bits of w from bit b, and stored at bit b (b % 64 + m
// <= 64), the other bits of the word kept.
inline uint64_t load_bits(const uint64_t* w, uint64_t b, uint64_t m) {
    const uint64_t q = b / 64, r = b % 64;
    uint64_t v = w[q] >> r;
    if (r && r + m > 64) v |= w[q + 1] << (64 - r);
    return v & low_bits(m);
}
inline void store_bits(uint64_t* w, uint64_t b, uint64_t m, uint64_t v) {
    const uint64_t q = b / 64, r = b % 64;
    const uint64_t mask = low_bits(m) << r;
    w[q] = (w[q] & ~mask) | ((v << r) & mask);
}
// A run of bits as whole words, from any bit (the word-aligned case apart).
struct WordsAt {
    const uint64_t* w = nullptr;
    uint64_t r = 0;
    WordsAt() = default;
    WordsAt(const uint64_t* words, uint64_t b) : w(words + b / 64), r(b % 64) {}
};
template <bool Shifted>
PYCAUSET_SCALAR_INLINE uint64_t word_at(const WordsAt& a, uint64_t q) {
    if constexpr (Shifted) return (a.w[q] >> a.r) | (a.w[q + 1] << (64 - a.r));
    else return a.w[q];
}
// The results of B bits a word at a time, from the 2^B results as masks t (the first operand's bit the highest).
template <size_t B>
PYCAUSET_SCALAR_INLINE uint64_t pick_word(const uint64_t* x, const uint64_t* t) {
    if constexpr (B == 0) {
        return t[0];
    } else {
        const uint64_t lo = pick_word<B - 1>(x + 1, t), hi = pick_word<B - 1>(x + 1, t + (size_t{1} << (B - 1)));
        return lo ^ ((lo ^ hi) & x[0]);
    }
}
// (Words and masks in named locals, not arrays: with arrays A & B of two 1,000 x 1,000 bool matrices took 24 us on
// Windows, 16 as before.)
template <size_t B, unsigned Shifts>
void words_loop(uint64_t* __restrict o, uint64_t words, const std::array<WordsAt, B>& a, const uint64_t* t) {
    static_assert(B >= 1 && B <= 3);
    constexpr bool S0 = (Shifts & 1u) != 0, S1 = (Shifts & 2u) != 0, S2 = (Shifts & 4u) != 0;
    const uint64_t t0 = t[0], d0 = t[0] ^ t[1];  // (dk: what the last operand's bit changes)
    const WordsAt w0 = a[0];
    if constexpr (B == 1) {
        for (uint64_t q = 0; q < words; ++q) {
            const uint64_t x = word_at<S0>(w0, q);
            o[q] = t0 ^ (d0 & x);
        }
    } else if constexpr (B == 2) {
        const uint64_t t2 = t[2], d2 = t[2] ^ t[3];
        const WordsAt w1 = a[1];
        for (uint64_t q = 0; q < words; ++q) {
            const uint64_t x = word_at<S0>(w0, q), y = word_at<S1>(w1, q);
            const uint64_t lo = t0 ^ (d0 & y), hi = t2 ^ (d2 & y);
            o[q] = lo ^ ((lo ^ hi) & x);
        }
    } else {
        const WordsAt w1 = a[1], w2 = a[2];
        const uint64_t t2 = t[2], d2 = t[2] ^ t[3], t4 = t[4], d4 = t[4] ^ t[5], t6 = t[6], d6 = t[6] ^ t[7];
        for (uint64_t q = 0; q < words; ++q) {
            const uint64_t x = word_at<S0>(w0, q), y = word_at<S1>(w1, q), z = word_at<S2>(w2, q);
            const uint64_t v0 = t0 ^ (d0 & z), v2 = t2 ^ (d2 & z), v4 = t4 ^ (d4 & z), v6 = t6 ^ (d6 & z);
            const uint64_t lo = v0 ^ ((v0 ^ v2) & y), hi = v4 ^ ((v4 ^ v6) & y);
            o[q] = lo ^ ((lo ^ hi) & x);
        }
    }
}
template <size_t B, unsigned Shifts = 0>
void words_shifted(unsigned shifts, uint64_t* o, uint64_t words, const std::array<WordsAt, B>& a, const uint64_t* t) {
    if constexpr (Shifts + 1 < (1u << B))
        if (shifts != Shifts) return words_shifted<B, Shifts + 1>(shifts, o, words, a, t);
    words_loop<B, Shifts>(o, words, a, t);
}
// Bits [b, b + len) of w from B operands' bits (words[q] from bit at[q]) and their results t.
template <size_t B>
void pick_bits(uint64_t* w, uint64_t b, uint64_t len, const std::array<const uint64_t*, B>& words, const std::array<uint64_t, B>& at,
               const uint64_t* t) {
    const auto part = [&](uint64_t k, uint64_t m) {
        uint64_t x[B];
        for (size_t q = 0; q < B; ++q) x[q] = load_bits(words[q], at[q] + k, m);
        store_bits(w, b + k, m, pick_word<B>(x, t));
    };
    uint64_t k = std::min(len, (64 - b % 64) % 64);
    if (k) part(0, k);  // (to a word boundary)
    if (const uint64_t whole = (len - k) / 64) {
        std::array<WordsAt, B> a;
        unsigned shifts = 0;
        for (size_t q = 0; q < B; ++q) a[q] = WordsAt(words[q], at[q] + k), shifts |= a[q].r ? 1u << q : 0u;
        words_shifted<B>(shifts, w + (b + k) / 64, whole, a, t);
        k += 64 * whole;
    }
    if (k < len) part(k, len - k);
}
// The same of `bits` operands (at most three), or a fill (none).
inline void pick_bits(size_t bits, uint64_t* w, uint64_t b, uint64_t len, const std::array<const uint64_t*, 3>& words,
                      const std::array<uint64_t, 3>& at, const uint64_t* t) {
    if (bits == 1) return pick_bits<1>(w, b, len, {words[0]}, {at[0]}, t);
    if (bits == 2) return pick_bits<2>(w, b, len, {words[0], words[1]}, {at[0], at[1]}, t);
    if (bits == 3) return pick_bits<3>(w, b, len, words, at, t);
    for (uint64_t k = 0; k < len;) {
        const uint64_t m = std::min(len - k, 64 - (b + k) % 64);
        store_bits(w, b + k, m, t[0]);
        k += m;
    }
}

}  // namespace pycauset
