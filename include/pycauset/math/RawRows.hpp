#pragma once
#include <type_traits>
#include <utility>
#include <vector>

// Bulk reads of stored values: rows [i0, i1) of m.get(i, j) (the class's typed accessor:
// transposition applied, view factor and conjugation NOT applied) into a row-major buffer,
// straight from the packed storage. The per-element `get` costs a bounds check, the
// triangle / mirror branches and an offset lookup per element; writing structured operands
// out through it would make every structured element-wise op several times slower than NumPy.
//
// The values are those of m.get(i, j), except that the antisymmetric diagonal reads +0 (the
// logical value; get() returns what is stored): callers apply the view rule
// (math/ViewValue.hpp) to them as before. Every matrix class has a bulk reader; false only for a
// window of a structured class or of bits (values::typed_readable keeps those out).

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/BufferPool.hpp"  // PoolScratch: planned_rows
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/core/IOAccelerator.hpp"  // runs_ahead
#include "pycauset/core/Float16.hpp"
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {

// (Every class with a kind of its own: ClassQuestions.hpp. T is the element type its get() returns.)
template <typename T, typename Src>
inline constexpr bool has_raw_rows_v = false;
template <typename T, typename Src>
    requires(cls::kind_v<Src> != cls::Kind::Other)
inline constexpr bool has_raw_rows_v<T, Src> = std::is_same_v<T, std::decay_t<decltype(std::declval<const Src&>().get(0, 0))>>;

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

// The bits in use of the last word of a row of `nbits` bits (a multiple of 64: the whole word).
inline constexpr uint64_t last_word_mask(uint64_t nbits) { return low_bits((nbits + 63) % 64 + 1); }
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
// f(k) for each set bit k of words' first nbits bits, in order (the padding past them is not read).
template <typename F>
PYCAUSET_SCALAR_INLINE void for_each_bit(const uint64_t* words, uint64_t nbits, F&& f) {
    for (uint64_t q = 0; q * 64 < nbits; ++q)
        for (uint64_t v = words[q] & low_bits(nbits - q * 64); v; v &= v - 1) f(q * 64 + static_cast<uint64_t>(std::countr_zero(v)));
}
// src's first nbits bits or-ed into dst from bit `at` on (padding bits of src's last word are not read;
// no word of dst past the last bit is touched).
inline void or_bits(uint64_t* __restrict dst, uint64_t at, const uint64_t* __restrict src, uint64_t nbits) {
    uint64_t* const d = dst + at / 64;
    const uint64_t sh = at % 64, full = nbits / 64, rest = nbits % 64;
    if (sh == 0) {
        for (uint64_t p = 0; p < full; ++p) d[p] |= src[p];
        if (rest) d[full] |= src[full] & low_bits(rest);
        return;
    }
    for (uint64_t p = 0; p < full; ++p) {
        d[p] |= src[p] << sh;
        d[p + 1] |= src[p] >> (64 - sh);
    }
    if (rest) {
        const uint64_t w = src[full] & low_bits(rest);
        d[full] |= w << sh;
        if (sh + rest > 64) d[full + 1] |= w >> (64 - sh);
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
    const uint64_t nb = words_of(n);
    std::vector<uint64_t> up(std::min(n, 64 * kMirrorBlocks) * std::min(nb, kMirrorBlocks));
    for (uint64_t i0 = 0; i0 < nb; i0 += kMirrorBlocks) {
        const uint64_t i1 = std::min(nb, i0 + kMirrorBlocks), w = i1 - i0;
        for (uint64_t j0 = 0; j0 <= i0; j0 += kMirrorBlocks) {  // tile (j0, i0) of the upper part into (i0, j0)
            const uint64_t j1 = std::min(i1, j0 + kMirrorBlocks), r0 = 64 * j0, r1 = std::min(n, 64 * j1);
            parallel_for(words_of(r1 - r0), [&](size_t k) {  // rows [r0, r1)'s words [i0, i1)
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
    const uint64_t n = words_of(width);
    for (uint64_t q = 0; q < n; ++q) out[q] = bits_from(words, nw, first, c0 + 64 * q);
    if (n) out[n - 1] &= last_word_mask(width);
}

// Rows [i0, i1) of a byte storage whose logical rows read its stored columns (a transposed
// dense or triangle, the symmetric family's part below the diagonal) into dst (row-major, the
// layout's cols wide): the planner's pieces (math/Access.hpp plan / read), mirrored values through
// `mirror` (the symmetric family's value rule), a triangle's structural zeros 0.
template <typename T, typename F>
void planned_rows(const access::Layout& L, uint64_t i0, uint64_t i1, T* __restrict dst, F mirror) {
    const uint64_t cols = L.cols;
    const access::Region g{i0, i1, 0, cols};
    const std::vector<access::Piece> pieces = access::plan(L, g);
    uint64_t most = 0;
    for (const access::Piece& p : pieces) most = std::max(most, access::scratch_values(L, g, p));
    const core::PoolScratch<T> scratch(most);
    for (const access::Piece& p : pieces)
        access::read<T>(L, g, p, scratch.get(), [&](uint64_t i, uint64_t j0, uint64_t j1, const T* run, bool mirrored) {
            T* __restrict out = dst + (i - i0) * cols + j0;
            if (!run) std::fill(out, out + (j1 - j0), T(0));
            else if (!mirrored) std::memcpy(out, run, (j1 - j0) * sizeof(T));
            else for (uint64_t k = 0; k < j1 - j0; ++k) out[k] = mirror(run[k]);
        }, false, false);  // (a tile of a parallel read: its pages not asked for, read())
}

// Whether raw_rows reads a view over causal bits (k * C, C +- C^T) from its bits: not once a
// write has made it a packed copy (materialized), not a window, and for a closure only over a
// strict, untransposed C. Every other class answers by its class alone. (A
// written view's packed copy is read by raw_rows as any other packed storage.)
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
        constexpr cls::Kind kKind = cls::kind_v<Src>;
        const uint64_t cols = m.cols();
        const uint64_t nr = i1 - i0;
        if constexpr (kKind == cls::Kind::BitScaled) {
            // Written since (K = 3 * C; K[0, 1] = 5): its packed copy, stored untransposed.
            if (const auto* w = m.written(); w && !m.is_subview()) {
                access::Layout L = access::layout_of(*w);
                L.transposed = m.is_transposed();
                planned_rows(L, i0, i1, dst, [](T v) { return v; });
                return true;
            }
            // k * C: (i, j) in the stored region is one / zero by C's bit, 0 elsewhere (as get()).
            const auto& c = m.bits();
            if (!bit_view_rows_readable(m)) return false;
            const access::Layout L = access::layout_of(c);
            auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(L.stored_row(r).ptr); };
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
        } else if constexpr (kKind == cls::Kind::Closure) {
            // The stored values `one` / `zero` from C's strict upper bits, as get() (no view):
            // upper (i, j) is one where C(i, j) is set; lower (i, j) mirrors (j, i), negated for
            // C - C^T; the diagonal is zero (symmetric) or 0 (antisymmetric).
            if (const auto* w = m.written(); w && !m.is_subview()) return raw_rows<T>(*w, i0, i1, dst);
            const auto& c = m.bits();
            if (!bit_view_rows_readable(m)) return false;
            const access::Layout L = access::layout_of(c);
            auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(L.stored_row(r).ptr); };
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
                select_words(w, 0, len, zero, one, out);
            }
            for (uint64_t j = 0; j < std::min(i1, cols); ++j) {  // lower part: column i of row j
                const uint64_t* w = srow(j);
                for (uint64_t i = std::max(i0, j + 1); i < i1; ++i)
                    if (bit_at(w, i - (j + 1))) dst[(i - i0) * cols + j] = lower_one;
            }
            return true;
        } else if constexpr (kKind == cls::Kind::DenseBits || kKind == cls::Kind::TriangleBits) {
            // Bit storage (no windows: get() of the bit classes does not apply them).
            if (m.is_subview()) return false;
            const auto* bytes = static_cast<const uint8_t*>(m.require_mapper()->get_data(PYCAUSET_READ));
            if constexpr (kKind == cls::Kind::DenseBits) {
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
                const access::Layout L = access::layout_of(m);
                auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(L.stored_row(r).ptr); };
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
        } else if constexpr (kKind == cls::Kind::Dense) {
            // Windows too: get() reads storage (row_offset + i, col_offset + j), swapped when
            // transposed.
            const uint64_t bc = m.base_cols();
            const T* base = m.data(PYCAUSET_READ) + m.row_offset() * bc + m.col_offset();
            if (!m.is_transposed()) {
                // A window's runs of a file: their pages only (core::read_soon_runs).
                core::runs_ahead(cols < bc ? &m : nullptr, base, static_cast<int64_t>(bc * sizeof(T)), cols * sizeof(T),
                                 i0, i1, [&](size_t k0, size_t k1) {
                                     for (uint64_t i = k0; i < k1; ++i)
                                         std::memcpy(dst + (i - i0) * cols, base + i * bc, cols * sizeof(T));
                                 });
            } else {  // element (i, j) is stored (j, i)
                planned_rows(access::layout_of(m), i0, i1, dst, [](T v) { return v; });
            }
            return true;
        } else if constexpr (kKind == cls::Kind::Identity) {
            if (m.is_subview()) return false;
            std::fill(dst, dst + nr * cols, T(0));
            for (uint64_t i = i0; i < i1 && i < cols; ++i) dst[(i - i0) * cols + i] = T(1);
            return true;
        } else if constexpr (kKind == cls::Kind::Diagonal) {
            if (m.get_structure() != Structure::DIAGONAL || m.is_subview()) return false;
            std::fill(dst, dst + nr * cols, T(0));
            const T* d = m.data(PYCAUSET_READ);
            for (uint64_t i = i0; i < i1 && i < cols; ++i) dst[(i - i0) * cols + i] = d[i];
            return true;
        } else {
            if (m.is_subview()) return false;
            if constexpr (kKind == cls::Kind::Triangle) {
                planned_rows(access::layout_of(m), i0, i1, dst, [](T v) { return v; });
            } else {
                // Symmetric family: (i, j) = stored(i, j) for j >= i, mirror(stored(j, i)) below
                // (transposition is not applied by get() here either), the mirror of each kind
                // chosen once (a loop over many elements).
                const access::Layout L = access::layout_of(m);
                auto rows = [&]<Structure K>() {
                    planned_rows(L, i0, i1, dst, [](T v) { return Src::template mirror_as<K>(v); });
                };
                switch (m.kind()) {
                    case Structure::ANTISYMMETRIC: rows.template operator()<Structure::ANTISYMMETRIC>(); break;
                    case Structure::HERMITIAN: rows.template operator()<Structure::HERMITIAN>(); break;
                    case Structure::SKEW_HERMITIAN: rows.template operator()<Structure::SKEW_HERMITIAN>(); break;
                    default: rows.template operator()<Structure::SYMMETRIC>(); break;
                }
                // The antisymmetric diagonal is +0 whatever is stored (a packed scalar op can
                // store 0 * -1 = -0.0): the one place this differs from get().
                if (m.kind() == Structure::ANTISYMMETRIC)
                    for (uint64_t i = i0; i < i1 && i < cols; ++i) dst[(i - i0) * cols + i] = T(0);
            }
            return true;
        }
    }
}

namespace values {

// A bool matrix's logical values (view applied) as dense bit words: rows `rows` (any order,
// repeats allowed) and columns [c0, c0 + width) into `out`, zeroed words, `stride` of them a row
// (rows.size() rows of `width` bits: a result's storage or a kernel's scratch).
// Bit storage is copied a word at a time (row_window; a transpose in 64 x 64 bit blocks, over
// the run of rows the selection spans when it covers enough of it); a bool symmetric matrix's
// bytes packed and mirrored, a diagonal's bits set; values read a row at a time otherwise (a
// factor, a small selection of a transposed or symmetric one). The definition: Gather.cpp.
void bit_words(const MatrixBase& a, std::span<const uint64_t> rows, uint64_t c0, uint64_t width, uint64_t* out,
               uint64_t stride);
// The whole matrix (rows() rows of cols() bits).
void bit_words(const MatrixBase& a, uint64_t* out, uint64_t stride);
void bit_words(const MatrixBase& a, DenseMatrix<bool>& out);  // (a new one: zeroed)

}  // namespace values

}  // namespace pycauset
