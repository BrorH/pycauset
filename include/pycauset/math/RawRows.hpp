#pragma once
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#include "pycauset/math/DtypeRules.hpp"
#endif
#include <type_traits>
#include <vector>

// Bulk reads of stored values: rows [i0, i1) of m.get(i, j) (the class's typed accessor:
// transposition applied, view factor and conjugation NOT applied) into a row-major buffer,
// straight from the packed storage. The per-element `get` costs a bounds check, the
// triangle / mirror branches and an offset lookup per element; writing structured operands
// out through it would make every structured element-wise op several times slower than NumPy.
//
// The values are those of m.get(i, j), except that the antisymmetric diagonal reads +0 (the
// logical value; get() returns what is stored): callers apply the view rule
// (math/ViewValue.hpp) to them as before. Returns false for classes without a bulk reader
// (bit storage, complex_float16, identity, closures, windows of structured classes): callers
// then read element by element.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/IOAccelerator.hpp"  // runs_ahead
#include "pycauset/core/Float16.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {

template <typename T, typename Src>
inline constexpr bool has_raw_rows_v =
    (cls::kind_v<Src> == cls::Kind::Closure || cls::kind_v<Src> == cls::Kind::BitScaled)
        ? std::is_same_v<T, typename bit_closure_element<Src>::type>  // views over causal bits
        : std::is_same_v<T, bool>
        ? (std::is_same_v<Src, DenseMatrix<bool>> || std::is_same_v<Src, TriangularMatrix<bool>>)
        : (std::is_same_v<Src, DenseMatrix<T>> || std::is_same_v<Src, TriangularMatrix<T>> ||
           std::is_same_v<Src, SymmetricMatrix<T>> || std::is_same_v<Src, DiagonalMatrix<T>>);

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
    for (; t + 8 <= m; t += 8) {
        uint64_t bytes;
        std::memcpy(&bytes, x + t, 8);
        v |= ((bytes * 0x0102040810204080ULL) >> 56) << t;
    }
    for (; t < m; ++t) v |= static_cast<uint64_t>(x[t]) << t;
    return v;
}

inline bool bit_at(const uint64_t* words, uint64_t b) { return ((words[b / 64] >> (b % 64)) & 1u) != 0; }
// out[k] = x[k] ? one : zero for 0 / 1 bytes, by masks on the two values' bit patterns (all ones
// where x[k] is set): vectorizes, and no arithmetic on the values (exact for every T). A `?:`
// per element, or a value computed from a bit (bit * 2.5), became a branch on random bits that
// mispredicted half the time.
template <typename T>
inline void select_by_bytes(const bool* __restrict x, uint64_t n, T zero, T one, T* __restrict out) {
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) % 8 == 0);
    using U = std::conditional_t<sizeof(T) == 1, uint8_t, std::conditional_t<sizeof(T) == 2, uint16_t,
              std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>>;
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
        const bool grouped = len >= 256;  // (the table costs G 2^G stores)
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
// A 64 x 64 bit block transposed in place (bit c of a[r] is element (r, c)): six rounds of
// masked swaps of ever smaller sub-blocks (Hacker's Delight 7-3).
inline void transpose_bits64(uint64_t* a) {
    uint64_t m = 0x00000000FFFFFFFFULL;
    for (int j = 32; j != 0; j >>= 1, m ^= m << j) {
        for (int k = 0; k < 64; k = ((k | j) + 1) & ~j) {
            const uint64_t t = ((a[k] >> j) ^ a[k | j]) & m;
            a[k | j] ^= t;
            a[k] ^= t << j;
        }
    }
}

// Dense bit rows (n x n, `stride` words per row) whose upper triangle (diagonal included) is set:
// the lower triangle ORed in from the upper's transpose, 64 x 64 bit blocks. Square tiles of
// kMirrorBlocks blocks a side, one after another: a tile's upper part (its rows' runs of 2 KB) is
// copied out first, a row at a time, then its block rows in parallel transpose the copy into
// their own rows (each writes its rows' runs at once). Each page of a result past the memory is
// so read and written about twice; read in place, block row by block row down a column of words,
// a word of every upper row's page, the write-behind had paged them out again between two block
// rows (catalog 586: the mirror of a 1 GB bool result, `S > 10` of a 4.2 GB int8 packed file,
// over 150 s, 134 GB read). Callers include ParallelUtils.hpp.
inline constexpr uint64_t kMirrorBlocks = 256;  // (16,384 columns: a copy of 32 MB at most)
template <typename ParallelForFn>
inline void mirror_upper_bits(uint64_t* words, uint64_t stride, uint64_t n, ParallelForFn&& parallel_for) {
    const uint64_t nb = (n + 63) / 64;
    std::vector<uint64_t> up(std::min(n, 64 * kMirrorBlocks) * std::min(nb, kMirrorBlocks));
    for (uint64_t i0 = 0; i0 < nb; i0 += kMirrorBlocks) {
        const uint64_t i1 = std::min(nb, i0 + kMirrorBlocks), w = i1 - i0;
        for (uint64_t j0 = 0; j0 <= i0; j0 += kMirrorBlocks) {  // tile (j0, i0) of the upper part into (i0, j0)
            const uint64_t j1 = std::min(i1, j0 + kMirrorBlocks), r0 = 64 * j0, r1 = std::min(n, 64 * j1);
            parallel_for((r1 - r0 + 63) / 64, [&](size_t k) {  // rows [r0, r1)'s words [i0, i1)
                for (uint64_t r = r0 + 64 * k; r < std::min(r1, r0 + 64 * (k + 1)); ++r)
                    std::memcpy(up.data() + (r - r0) * w, words + r * stride + i0, w * sizeof(uint64_t));
            });
            parallel_for(w, [&](size_t k) {
                const uint64_t bi = i0 + k;
                uint64_t blk[64];
                for (uint64_t bj = j0; bj < j1 && bj <= bi; ++bj) {  // block (bj, bi) of the upper part into (bi, bj)
                    for (uint64_t r = 0; r < 64; ++r) {
                        const uint64_t sr = 64 * bj + r;
                        blk[r] = sr < n ? up[(sr - r0) * w + k] : 0;
                    }
                    transpose_bits64(blk);
                    for (uint64_t r = 0; r < 64 && 64 * bi + r < n; ++r) words[(64 * bi + r) * stride + bj] |= blk[r];
                }
            });
        }
    }
}

// 64 bits of a packed row of nw words from bit o on (zero past the row; rows are zero-padded).
inline uint64_t bits64_at(const uint64_t* words, uint64_t nw, uint64_t o) {
    const uint64_t q = o / 64, s = o % 64;
    uint64_t v = q < nw ? words[q] >> s : 0;
    if (s && q + 1 < nw) v |= words[q + 1] << (64 - s);
    return v;
}
// 64 bits of a bit row from column c on, its nw words holding the columns from `first` on (a
// triangle's row: its first stored column; dense rows: 0), zero before them and past them.
inline uint64_t bits_from(const uint64_t* words, uint64_t nw, uint64_t first, uint64_t c) {
    if (c >= first) return bits64_at(words, nw, c - first);
    return first - c < 64 ? bits64_at(words, nw, 0) << (first - c) : 0;
}
// Columns [c0, c0 + width) of such a row into `out`, ceil(width / 64) words, every one written
// (the bits past width zero): the one copy between bit rows of different first columns (a
// triangle's rows into dense words and back, a window of either).
inline void row_window(const uint64_t* words, uint64_t nw, uint64_t first, uint64_t c0, uint64_t width, uint64_t* out) {
    const uint64_t n = (width + 63) / 64;
    for (uint64_t q = 0; q < n; ++q) out[q] = bits_from(words, nw, first, c0 + 64 * q);
    if (width % 64) out[n - 1] &= (uint64_t{1} << (width % 64)) - 1;
}

// dst[(i - i0) * cols + j] = f(col(j)[i - first(j)]) for j in [0, jn) and i in
// [max(i0, start(j)), i1), start(j) >= first(j): a
// column gather done 16 columns at a time, so each destination row is written in contiguous
// runs. Writing one column at a time down the rows (stride = a row, 4 KB for 1024 int32)
// mapped every store to the same cache set and ran at memory latency.
// Dense case (every column starts at row 0, no mirror): a branch-free blocked transpose.
// Blocks of 8 columns x the tile's rows; the per-element start test of gather_columns below
// halved its speed.
template <typename T>
void gather_dense_columns(T* __restrict dst, uint64_t cols, uint64_t i0, uint64_t i1, const T* base, uint64_t bc) {
    constexpr uint64_t B = 8;  // 8 source rows a row apart: within L1 associativity (16 thrashed)
    for (uint64_t jb = 0; jb < cols; jb += B) {
        const uint64_t w = std::min(B, cols - jb);
        if (w == B) {
            const T* p[B];
            for (uint64_t q = 0; q < B; ++q) p[q] = base + (jb + q) * bc;
            for (uint64_t i = i0; i < i1; ++i) {
                T* __restrict out = dst + (i - i0) * cols + jb;
                for (uint64_t q = 0; q < B; ++q) out[q] = p[q][i];
            }
        } else {
            for (uint64_t q = 0; q < w; ++q) {
                const T* __restrict p = base + (jb + q) * bc;
                for (uint64_t i = i0; i < i1; ++i) dst[(i - i0) * cols + jb + q] = p[i];
            }
        }
    }
}

#if defined(__SSE2__) || defined(_M_X64)
// SSE2 transposes of 16-byte rows (in[q] -> out[r] = element r of every in[q]): 16 x 16 bytes
// and 8 x 8 int16 by unpack stages. static: this header is compiled into many units (CLAUDE.md).
static inline void transpose_16x16_bytes(const __m128i in[16], __m128i out[16]) {
    __m128i a[16], b[16];
    for (int k = 0; k < 8; ++k) {
        a[2 * k] = _mm_unpacklo_epi8(in[2 * k], in[2 * k + 1]);
        a[2 * k + 1] = _mm_unpackhi_epi8(in[2 * k], in[2 * k + 1]);
    }
    for (int k = 0; k < 4; ++k) {
        b[4 * k + 0] = _mm_unpacklo_epi16(a[4 * k + 0], a[4 * k + 2]);
        b[4 * k + 1] = _mm_unpackhi_epi16(a[4 * k + 0], a[4 * k + 2]);
        b[4 * k + 2] = _mm_unpacklo_epi16(a[4 * k + 1], a[4 * k + 3]);
        b[4 * k + 3] = _mm_unpackhi_epi16(a[4 * k + 1], a[4 * k + 3]);
    }
    for (int k = 0; k < 2; ++k)
        for (int t = 0; t < 4; ++t) {
            a[8 * k + 2 * t] = _mm_unpacklo_epi32(b[8 * k + t], b[8 * k + 4 + t]);
            a[8 * k + 2 * t + 1] = _mm_unpackhi_epi32(b[8 * k + t], b[8 * k + 4 + t]);
        }
    for (int t = 0; t < 8; ++t) {
        out[2 * t] = _mm_unpacklo_epi64(a[t], a[8 + t]);
        out[2 * t + 1] = _mm_unpackhi_epi64(a[t], a[8 + t]);
    }
}
static inline void transpose_8x8_words(const __m128i in[8], __m128i out[8]) {
    __m128i a[8], b[8];
    for (int k = 0; k < 4; ++k) {
        a[2 * k] = _mm_unpacklo_epi16(in[2 * k], in[2 * k + 1]);
        a[2 * k + 1] = _mm_unpackhi_epi16(in[2 * k], in[2 * k + 1]);
    }
    for (int k = 0; k < 2; ++k) {
        b[4 * k + 0] = _mm_unpacklo_epi32(a[4 * k + 0], a[4 * k + 2]);
        b[4 * k + 1] = _mm_unpackhi_epi32(a[4 * k + 0], a[4 * k + 2]);
        b[4 * k + 2] = _mm_unpacklo_epi32(a[4 * k + 1], a[4 * k + 3]);
        b[4 * k + 3] = _mm_unpackhi_epi32(a[4 * k + 1], a[4 * k + 3]);
    }
    for (int t = 0; t < 4; ++t) {
        out[2 * t] = _mm_unpacklo_epi64(b[t], b[4 + t]);
        out[2 * t + 1] = _mm_unpackhi_epi64(b[t], b[4 + t]);
    }
}
#endif

template <typename T, typename Col, typename First, typename Start, typename F>
void gather_columns(T* __restrict dst, uint64_t cols, uint64_t i0, uint64_t i1, uint64_t jn, Col col, First first,
                    Start start, F f) {
    constexpr uint64_t B = 16;
    const T* p[B];
    uint64_t lo[B], f0[B];
    for (uint64_t jb = 0; jb < jn; jb += B) {
        const uint64_t w = std::min(B, jn - jb);
        uint64_t lo_min = i1, lo_max = i0;
        for (uint64_t q = 0; q < w; ++q) {
            p[q] = col(jb + q);
            f0[q] = first(jb + q);
            lo[q] = std::max(i0, start(jb + q));
            lo_min = std::min(lo_min, lo[q]);
            lo_max = std::max(lo_max, lo[q]);
        }
        uint64_t i = lo_min;
#if defined(__SSE2__) || defined(_M_X64)
        // 1- and 2-byte elements of a full block, past the rows where a column starts: K x K tiles
        // transposed in registers, then f over the written rows (element by element, int8 ran at
        // a third of this). 4 / 8-byte elements gained nothing from it (measured).
        constexpr uint64_t S = sizeof(T);
        if constexpr ((S == 1 || S == 2) && std::is_trivially_copyable_v<T>) {
            constexpr uint64_t K = 16 / S;
            if (w == B) {
                for (; i < lo_max && i < i1; ++i) {
                    T* __restrict out = dst + (i - i0) * cols + jb;
                    for (uint64_t q = 0; q < w; ++q)
                        if (i >= lo[q]) out[q] = f(p[q][i - f0[q]]);
                }
                for (; i + K <= i1; i += K) {
                    for (uint64_t qb = 0; qb < B; qb += K) {
                        __m128i in[K], o[K];
                        for (uint64_t q = 0; q < K; ++q)
                            in[q] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p[qb + q] + (i - f0[qb + q])));
                        if constexpr (S == 1) transpose_16x16_bytes(in, o);
                        else transpose_8x8_words(in, o);
                        for (uint64_t r = 0; r < K; ++r)
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (i + r - i0) * cols + jb + qb), o[r]);
                    }
                    for (uint64_t r = 0; r < K; ++r) {
                        T* __restrict out = dst + (i + r - i0) * cols + jb;
                        for (uint64_t q = 0; q < B; ++q) out[q] = f(out[q]);
                    }
                }
            }
        }
#endif
        for (; i < i1; ++i) {
            T* __restrict out = dst + (i - i0) * cols + jb;
            for (uint64_t q = 0; q < w; ++q)
                if (i >= lo[q]) out[q] = f(p[q][i - f0[q]]);
        }
    }
}

// The part of rows [i0, i1) (dst row-major, cols wide) below a packed upper class's diagonal:
// dst[(i - i0) * cols + j] = f(row(j)[i - j - skip]) for j <= i - lo, where packed row j holds
// columns j + skip .. (lo = 1: strictly below; skip = 1: a strict triangle's rows). Each column's
// elements are a run of its packed row: 32 x 32 tiles, each run read whole into a buffer and the
// buffer written out by rows (wider than 2 bytes: gather_columns' 16-column blocks took twice the
// instructions on float32). Either directly walks a row's stride down a column (4 KiB at
// n = 1024 float32, every line of a tile in one L1 set): a 1024 x 1024 float32 symmetric matrix
// written out took 2.4 ms against a 0.3 ms copy.
template <typename T, typename Row, typename F>
void lower_tiles(T* __restrict dst, uint64_t cols, uint64_t i0, uint64_t i1, uint64_t lo, uint64_t skip, Row row, F f) {
#if defined(__SSE2__) || defined(_M_X64)
    // 1- and 2-byte elements: 16 columns at a time, K x K blocks transposed in registers
    // (gather_columns; through the buffer an int8 one took twice the instructions).
    if constexpr ((sizeof(T) == 1 || sizeof(T) == 2) && std::is_trivially_copyable_v<T>) {
        if (i1 > lo)
            gather_columns(dst, cols, i0, i1, std::min(cols, i1 - lo), row, [skip](uint64_t j) { return j + skip; },
                           [lo](uint64_t j) { return j + lo; }, f);
        return;
    }
#endif
    constexpr uint64_t B = 32;
    alignas(64) unsigned char raw[B * (B + 1) * sizeof(T)];
    T* buf = reinterpret_cast<T*>(raw);  // buf[(j - j0) (B + 1) + i - r0]
    for (uint64_t r0 = i0; r0 < i1; r0 += B) {
        const uint64_t r1 = std::min(i1, r0 + B);
        if (r1 <= lo) continue;
        const uint64_t jn = std::min(cols, r1 - lo);  // columns j <= r1 - 1 - lo
        for (uint64_t j0 = 0; j0 < jn; j0 += B) {
            const uint64_t j1 = std::min(jn, j0 + B);
            for (uint64_t j = j0; j < j1; ++j) {
                const uint64_t from = std::max(r0, j + lo);
                if (from >= r1) continue;
                const T* __restrict sp = row(j) + (from - j - skip);
                T* __restrict b = buf + (j - j0) * (B + 1) + (from - r0);
                for (uint64_t k = 0; k < r1 - from; ++k) b[k] = f(sp[k]);
            }
            for (uint64_t i = std::max(r0, j0 + lo); i < r1; ++i) {
                T* __restrict d = dst + (i - i0) * cols;
                const uint64_t jend = std::min(j1, i + 1 - lo);
                for (uint64_t j = j0; j < jend; ++j) d[j] = buf[(j - j0) * (B + 1) + (i - r0)];
            }
        }
    }
}

// Whether raw_rows reads a view over causal bits (k * C, C +- C^T) from its bits: not once a
// write has made it a packed copy (materialized), not a window, and for a closure only over a
// strict, untransposed C. Every other class answers by its class alone. The one test of
// raw_rows below (answering by class promised a written view, K = 3 * C; K[0, 1] = 5, a read
// it could not give).
template <typename Src>
bool bit_view_rows_readable(const Src& m) {
    if constexpr (cls::kind_v<Src> == cls::Kind::BitScaled) return !m.is_materialized() && !m.is_subview();
    else if constexpr (cls::kind_v<Src> == cls::Kind::Closure)
        return !m.is_materialized() && !m.is_subview() && !m.bits().is_transposed() && !m.bits().has_diagonal();
    else return true;
}

template <typename T, typename Src>
bool raw_rows(const Src& m, uint64_t i0, uint64_t i1, T* __restrict dst) {
    if constexpr (!has_raw_rows_v<T, Src>) {
        return false;
    } else {
        const uint64_t cols = m.cols();
        const uint64_t nr = i1 - i0;
        if constexpr (cls::kind_v<Src> == cls::Kind::BitScaled) {
            // k * C: (i, j) in the stored region is one / zero by C's bit, 0 elsewhere (as get()).
            const auto& c = m.bits();
            if (!bit_view_rows_readable(m)) return false;
            const auto* bytes = static_cast<const uint8_t*>(c.require_mapper()->get_data());
            auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(bytes + c.get_row_offset(r)); };
            const T one = m.one(), zero = m.zero();
            const auto shift = m.diag();
            if (m.is_transposed()) std::fill(dst, dst + nr * cols, T(0));
            if (!m.is_transposed()) {
                // Unpacked eight at a time, and only the empty part zeroed first (bit by bit over a
                // zeroed tile: (C * 2) + 1 read at a third of C + 1's speed).
                bool bits[1024];
                for (uint64_t i = i0; i < i1; ++i) {  // row i stores columns [first_col(i), n)
                    const uint64_t len = c.row_bits(i);
                    const uint64_t* w = srow(i);
                    T* row = dst + (i - i0) * cols;
                    std::fill(row, row + std::min<uint64_t>(cols, c.first_col(i)), T(0));
                    std::fill(row + std::min<uint64_t>(cols, c.first_col(i) + len), row + cols, T(0));
                    T* out = row + c.first_col(i);
                    for (uint64_t b0 = 0; b0 < len; b0 += 1024) {
                        const uint64_t nb = std::min<uint64_t>(1024, len - b0);
                        unpack_bits(w, b0, nb, bits);
                        select_by_bytes(bits, nb, zero, one, out + b0);
                    }
                }
            } else {  // (i, j) is stored (j, i) for i >= first_col(j)
                for (uint64_t j = 0; j < std::min(i1, cols); ++j) {
                    const uint64_t f = c.first_col(j);
                    const uint64_t* w = srow(j);
                    for (uint64_t i = std::max(i0, f); i < i1; ++i) dst[(i - i0) * cols + j] = bit_at(w, i - f) ? one : zero;
                }
            }
            if (shift)  // the diagonal shift of a strict C (C + I)
                for (uint64_t i = i0; i < i1 && i < cols; ++i) dst[(i - i0) * cols + i] = *shift;
            return true;
        } else if constexpr (cls::kind_v<Src> == cls::Kind::Closure) {
            // The stored values `one` / `zero` from C's strict upper bits, as get() (no view):
            // upper (i, j) is one where C(i, j) is set; lower (i, j) mirrors (j, i), negated for
            // C - C^T; the diagonal is zero (symmetric) or 0 (antisymmetric).
            const auto& c = m.bits();
            if (!bit_view_rows_readable(m)) return false;
            const auto* bytes = static_cast<const uint8_t*>(c.require_mapper()->get_data());
            auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(bytes + c.get_row_offset(r)); };
            const bool anti = m.sign() < 0;
            const T one = m.one(), zero = m.zero();
            const T lower_one = anti ? static_cast<T>(-one) : one;
            std::fill(dst, dst + nr * cols, anti ? static_cast<T>(-zero) : zero);
            for (uint64_t i = i0; i < i1; ++i) {  // upper part: row i's own bits (columns > i)
                if (i < cols) dst[(i - i0) * cols + i] = anti ? T(0) : zero;
                const uint64_t len = c.row_bits(i);
                if (!len) continue;
                const uint64_t* w = srow(i);
                T* out = dst + (i - i0) * cols + (i + 1);
                for (uint64_t b = 0; b < len; ++b) out[b] = bit_at(w, b) ? one : zero;
            }
            for (uint64_t j = 0; j < std::min(i1, cols); ++j) {  // lower part: column i of row j
                const uint64_t* w = srow(j);
                for (uint64_t i = std::max(i0, j + 1); i < i1; ++i)
                    if (bit_at(w, i - (j + 1))) dst[(i - i0) * cols + j] = lower_one;
            }
            return true;
        } else if constexpr (rules::Rules<T>::is_bool) {
            // Bit storage (no windows: get() of the bit classes does not apply them).
            if (m.is_subview()) return false;
            const auto* bytes = static_cast<const uint8_t*>(m.require_mapper()->get_data());
            if constexpr (cls::kind_v<Src> == cls::Kind::DenseBits) {
                auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(bytes + r * m.stride_bytes()); };
                if (!m.is_transposed()) {
                    for (uint64_t i = i0; i < i1; ++i) unpack_bits(srow(i), 0, cols, dst + (i - i0) * cols);
                } else {  // (i, j) is bit i of storage row j
                    for (uint64_t j = 0; j < cols; ++j) {
                        const uint64_t* w = srow(j);
                        for (uint64_t i = i0; i < i1; ++i) dst[(i - i0) * cols + j] = bit_at(w, i);
                    }
                }
            } else {
                auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(bytes + m.get_row_offset(r)); };
                std::fill(dst, dst + nr * cols, false);
                if (!m.is_transposed()) {  // row i stores columns [first_col(i), n)
                    for (uint64_t i = i0; i < i1; ++i)
                        if (const uint64_t len = m.row_bits(i))
                            unpack_bits(srow(i), 0, len, dst + (i - i0) * cols + m.first_col(i));
                } else {  // (i, j) is stored(j, i) for i >= first_col(j)
                    for (uint64_t j = 0; j < std::min(i1, cols); ++j) {
                        const uint64_t f = m.first_col(j);
                        const uint64_t* w = srow(j);
                        for (uint64_t i = std::max(i0, f); i < i1; ++i) dst[(i - i0) * cols + j] = bit_at(w, i - f);
                    }
                }
            }
            return true;
        } else if constexpr (cls::kind_v<Src> == cls::Kind::Dense) {
            // Windows too: get() reads storage (row_offset + i, col_offset + j), swapped when
            // transposed.
            const uint64_t bc = m.base_cols();
            const T* base = m.data() + m.row_offset() * bc + m.col_offset();
            if (!m.is_transposed()) {
                // A window's runs of a file: their pages only (core::read_soon_runs).
                core::runs_ahead(cols < bc && m.is_file_backed(), base, static_cast<int64_t>(bc * sizeof(T)), cols * sizeof(T),
                                 i0, i1, [&](size_t k0, size_t k1) {
                                     for (uint64_t i = k0; i < k1; ++i)
                                         std::memcpy(dst + (i - i0) * cols, base + i * bc, cols * sizeof(T));
                                 });
            } else {
                // Element (i, j) is base[j * bc + i]: storage row j read contiguously over i.
                gather_dense_columns(dst, cols, i0, i1, base, bc);
            }
            return true;
        } else if constexpr (cls::kind_v<Src> == cls::Kind::Diagonal) {
            if (m.get_structure() != Structure::DIAGONAL || m.is_subview()) return false;
            std::fill(dst, dst + nr * cols, T(0));
            const T* d = m.data();
            for (uint64_t i = i0; i < i1 && i < cols; ++i) dst[(i - i0) * cols + i] = d[i];
            return true;
        } else {
            if (m.is_subview()) return false;
            const auto* bytes = static_cast<const uint8_t*>(m.require_mapper()->get_data());
            auto stored_row = [&](uint64_t i) { return reinterpret_cast<const T*>(bytes + m.get_row_offset(i)); };
            if constexpr (cls::kind_v<Src> == cls::Kind::Triangle) {
                const bool diag = m.has_diagonal();
                std::fill(dst, dst + nr * cols, T(0));
                if (!m.is_transposed()) {
                    // Row i stores columns [first, n).
                    for (uint64_t i = i0; i < i1; ++i) {
                        const uint64_t first = diag ? i : i + 1;
                        if (first < cols) std::memcpy(dst + (i - i0) * cols + first, stored_row(i), (cols - first) * sizeof(T));
                    }
                } else {
                    // Lower triangle: (i, j) = stored(j, i) for j <= i (j < i strict). Stored
                    // row j holds columns from its first; read it contiguously over i.
                    // (stored(j, i) is stored_row(j)[i - first(j)]).
                    lower_tiles(dst, cols, i0, i1, diag ? 0 : 1, diag ? 0 : 1, stored_row, [](T v) { return v; });
                }
                return true;
            } else {
                // Symmetric family: (i, j) = stored(i, j) for j >= i, mirror(stored(j, i))
                // below (transposition is not applied by get() here either).
                for (uint64_t i = i0; i < i1; ++i)
                    std::memcpy(dst + (i - i0) * cols + i, stored_row(i), (cols - i) * sizeof(T));
                // The antisymmetric diagonal is +0 whatever is stored (a packed scalar op can
                // store 0 * -1 = -0.0): the one place this differs from get().
                if (m.kind() == Structure::ANTISYMMETRIC)
                    for (uint64_t i = i0; i < i1; ++i) dst[(i - i0) * cols + i] = T(0);
                // The mirror of each kind chosen once (a loop over many elements).
                auto lower = [&]<Structure K>() {
                    lower_tiles(dst, cols, i0, i1, 1, 0, stored_row, [](T v) { return Src::template mirror_as<K>(v); });
                };
                switch (m.kind()) {
                    case Structure::ANTISYMMETRIC: lower.template operator()<Structure::ANTISYMMETRIC>(); break;
                    case Structure::HERMITIAN: lower.template operator()<Structure::HERMITIAN>(); break;
                    case Structure::SKEW_HERMITIAN: lower.template operator()<Structure::SKEW_HERMITIAN>(); break;
                    default: lower.template operator()<Structure::SYMMETRIC>(); break;
                }
                return true;
            }
        }
    }
}

namespace values {

// A bool matrix's logical values (view applied) as dense bit words: rows `rows` (any order,
// repeats allowed) and columns [c0, c0 + width) into `out` (rows.size() x width, new: zeroed).
// Bit storage is copied a word at a time (row_window; a transpose in 64 x 64 bit blocks, over
// the run of rows the selection spans when it covers enough of it); a bool symmetric matrix's
// bytes packed and mirrored, a diagonal's bits set; values read a row at a time otherwise (a
// factor, a small selection of a transposed or symmetric one). The definition: Gather.cpp.
void bit_words(const MatrixBase& a, std::span<const uint64_t> rows, uint64_t c0, uint64_t width, DenseMatrix<bool>& out);
// The whole matrix (out: rows() x cols()).
void bit_words(const MatrixBase& a, DenseMatrix<bool>& out);

}  // namespace values

}  // namespace pycauset
