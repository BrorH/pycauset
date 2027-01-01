#pragma once
#include <type_traits>
#include <utility>
#include <vector>

// Bulk reads of stored values: rows [i0, i1) x columns [j0, j1) of m.get(i, j) (the class's typed accessor:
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
#include "pycauset/math/EntryPlan.hpp"  // scratch_plan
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

// (Every class with a kind of its own: ClassQuestions.hpp. T is its element type.)
template <typename T, typename Src>
inline constexpr bool has_raw_rows_v = false;
template <typename T, typename Src>
    requires(cls::kind_v<Src> != cls::Kind::Other)
inline constexpr bool has_raw_rows_v<T, Src> = std::is_same_v<T, element_t<Src>>;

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
    const uint64_t tile = std::min(n, 64 * kMirrorBlocks) * std::min(nb, kMirrorBlocks);
    const core::Plan held = scratch_plan<uint64_t>(tile);
    const core::PoolScratch<uint64_t> up(tile);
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

// Rows [i0, i1) x columns [c0, c1) of a byte storage whose logical rows read its stored columns (a
// transposed dense or triangle, the symmetric family's part below the diagonal) into dst (row-major,
// c1 - c0 wide): the planner's pieces (math/Access.hpp plan / read), mirrored values through
// `mirror` (the symmetric family's value rule), a triangle's structural zeros 0.
template <typename T, typename F>
void planned_rows(const access::Layout& L, uint64_t i0, uint64_t i1, uint64_t c0, uint64_t c1, T* __restrict dst, F mirror) {
    const uint64_t w = c1 - c0;
    const access::Region g{i0, i1, c0, c1};
    const std::vector<access::Piece> pieces = access::plan(L, g);
    uint64_t most = 0;
    for (const access::Piece& p : pieces) most = std::max(most, access::scratch_values(L, g, p));
    const core::PoolScratch<T> scratch(most);
    for (const access::Piece& p : pieces)
        access::read<T>(L, g, p, scratch.get(), [&](uint64_t i, uint64_t j0, uint64_t j1, const T* run, bool mirrored) {
            T* __restrict out = dst + (i - i0) * w + (j0 - c0);
            if (!run) std::fill(out, out + (j1 - j0), T(0));
            else if (!mirrored) std::memcpy(out, run, (j1 - j0) * sizeof(T));
            else for (uint64_t k = 0; k < j1 - j0; ++k) out[k] = mirror(run[k]);
        }, false, false);  // (a tile of a parallel read: its pages not asked for, read())
}

// The most values planned_rows holds for h rows of w columns of m (0 for a class that is not read by it).
template <typename Src>
uint64_t raw_rows_scratch(const Src& m, uint64_t h, uint64_t w) {
    if constexpr (requires { access::layout_of(m); }) {
        const access::Layout L = access::layout_of(m);
        return L.elem ? access::most_scratch_values(L, h, w) : 0;
    } else {
        return 0;
    }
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

// Rows [i0, i1) x columns [j0, j1) of m into dst (row-major, j1 - j0 wide): only their part of each
// stored row is read, and no more than they are is held (a part of a long row is read as a part).
template <typename T, typename Src>
bool raw_rows(const Src& m, uint64_t i0, uint64_t i1, uint64_t j0, uint64_t j1, T* __restrict dst) {
    if constexpr (!has_raw_rows_v<T, Src>) {
        return false;
    } else {
        constexpr cls::Kind kKind = cls::kind_v<Src>;
        const uint64_t w = j1 - j0;
        const uint64_t nr = i1 - i0;
        // The diagonal's cells among them: d(i) at (i, i).
        const auto diagonal = [&](auto&& d) {
            for (uint64_t i = std::max(i0, j0); i < std::min(i1, j1); ++i) dst[(i - i0) * w + (i - j0)] = d(i);
        };
        // The columns among them that a stored row holding [f, f + len) has: [first, second), as columns.
        const auto stored_part = [&](uint64_t f, uint64_t len) {
            const uint64_t b = std::clamp(f, j0, j1);
            return std::pair{b, std::clamp(f + len, b, j1)};
        };
        if constexpr (kKind == cls::Kind::BitScaled) {
            // Written since (K = 3 * C; K[0, 1] = 5): its packed copy, stored untransposed.
            if (const auto* p = m.written(); p && !m.is_subview()) {
                access::Layout L = access::layout_of(*p);
                L.transposed = m.is_transposed();
                planned_rows(L, i0, i1, j0, j1, dst, [](T v) { return v; });
                return true;
            }
            // k * C: (i, j) in the stored region is one / zero by C's bit, 0 elsewhere (as get()).
            const auto& c = m.bits();
            if (!bit_view_rows_readable(m)) return false;
            const access::Layout L = access::layout_of(c);
            auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(L.stored_row(r).ptr); };
            const T one = m.one(), zero = m.zero();
            const auto shift = m.diag();
            if (m.is_transposed()) std::fill(dst, dst + nr * w, T(0));
            if (!m.is_transposed()) {
                // Unpacked eight at a time, and only the empty part zeroed first (bit by bit over a
                // zeroed tile: (C * 2) + 1 read at a third of C + 1's speed).
                bool bits[1024];
                for (uint64_t i = i0; i < i1; ++i) {  // row i stores columns [first_col(i), n)
                    const uint64_t f = c.first_col(i);
                    const auto [a, e] = stored_part(f, c.row_bits(i));
                    T* row = dst + (i - i0) * w;
                    std::fill(row, row + (a - j0), T(0));
                    std::fill(row + (e - j0), row + w, T(0));
                    for (uint64_t b0 = a; b0 < e; b0 += 1024) {
                        const uint64_t nb = std::min<uint64_t>(1024, e - b0);
                        unpack_bits(srow(i), b0 - f, nb, bits);
                        select_by_bytes(bits, nb, zero, one, row + (b0 - j0));
                    }
                }
            } else {  // (i, j) is stored (j, i) for i >= first_col(j)
                for (uint64_t j = j0; j < std::min(i1, j1); ++j) {
                    const uint64_t f = c.first_col(j);
                    const uint64_t* x = srow(j);
                    for (uint64_t i = std::max(i0, f); i < i1; ++i) dst[(i - i0) * w + (j - j0)] = bit_at(x, i - f) ? one : zero;
                }
            }
            if (shift) diagonal([&](uint64_t) { return *shift; });  // the diagonal shift of a strict C (C + I)
            return true;
        } else if constexpr (kKind == cls::Kind::Closure) {
            // The stored values `one` / `zero` from C's strict upper bits, as get() (no view):
            // upper (i, j) is one where C(i, j) is set; lower (i, j) mirrors (j, i), negated for
            // C - C^T; the diagonal is zero (symmetric) or 0 (antisymmetric).
            if (const auto* p = m.written(); p && !m.is_subview()) return raw_rows<T>(*p, i0, i1, j0, j1, dst);
            const auto& c = m.bits();
            if (!bit_view_rows_readable(m)) return false;
            const access::Layout L = access::layout_of(c);
            auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(L.stored_row(r).ptr); };
            const bool anti = m.sign() < 0;
            const T one = m.one(), zero = m.zero();
            const T lower_one = anti ? static_cast<T>(-one) : one;
            std::fill(dst, dst + nr * w, anti ? static_cast<T>(-zero) : zero);
            diagonal([&](uint64_t) { return anti ? T(0) : zero; });
            for (uint64_t i = i0; i < i1; ++i)  // upper part: row i's own bits (columns > i)
                if (const auto [a, e] = stored_part(i + 1, c.row_bits(i)); a < e)
                    select_words(srow(i), a - (i + 1), e - a, zero, one, dst + (i - i0) * w + (a - j0));
            for (uint64_t j = j0; j < std::min(i1, j1); ++j) {  // lower part: column i of row j
                const uint64_t* x = srow(j);
                for (uint64_t i = std::max(i0, j + 1); i < i1; ++i)
                    if (bit_at(x, i - (j + 1))) dst[(i - i0) * w + (j - j0)] = lower_one;
            }
            return true;
        } else if constexpr (kKind == cls::Kind::DenseBits || kKind == cls::Kind::TriangleBits) {
            // Bit storage (no windows: get() of the bit classes does not apply them).
            if (m.is_subview()) return false;
            const auto* bytes = static_cast<const uint8_t*>(m.require_mapper()->get_data(PYCAUSET_READ));
            if constexpr (kKind == cls::Kind::DenseBits) {
                auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(bytes + r * m.stride_bytes()); };
                if (!m.is_transposed()) {
                    for (uint64_t i = i0; i < i1; ++i) unpack_bits(srow(i), j0, w, dst + (i - i0) * w);
                } else {  // (i, j) is bit i of storage row j
                    for (uint64_t j = j0; j < j1; ++j) {
                        const uint64_t* x = srow(j);
                        for (uint64_t i = i0; i < i1; ++i) dst[(i - i0) * w + (j - j0)] = bit_at(x, i);
                    }
                }
            } else {
                const access::Layout L = access::layout_of(m);
                auto srow = [&](uint64_t r) { return reinterpret_cast<const uint64_t*>(L.stored_row(r).ptr); };
                std::fill(dst, dst + nr * w, false);
                if (!m.is_transposed()) {  // row i stores columns [first_col(i), n)
                    for (uint64_t i = i0; i < i1; ++i)
                        if (const auto [a, e] = stored_part(m.first_col(i), m.row_bits(i)); a < e)
                            unpack_bits(srow(i), a - m.first_col(i), e - a, dst + (i - i0) * w + (a - j0));
                } else {  // (i, j) is stored(j, i) for i >= first_col(j)
                    for (uint64_t j = j0; j < std::min(i1, j1); ++j) {
                        const uint64_t f = m.first_col(j);
                        const uint64_t* x = srow(j);
                        for (uint64_t i = std::max(i0, f); i < i1; ++i) dst[(i - i0) * w + (j - j0)] = bit_at(x, i - f);
                    }
                }
            }
            return true;
        } else if constexpr (kKind == cls::Kind::Dense) {
            // Windows too: get() reads storage (row_offset + i, col_offset + j), swapped when
            // transposed.
            if (m.is_transposed()) {  // element (i, j) is stored (j, i)
                planned_rows(access::layout_of(m), i0, i1, j0, j1, dst, [](T v) { return v; });
                return true;
            }
            const uint64_t bc = m.base_cols();
            const T* base = m.data(PYCAUSET_READ) + m.row_offset() * bc + m.col_offset() + j0;
            if (w == bc) {  // whole stored rows lie side by side: one copy, however short they are
                std::memcpy(dst, base + i0 * bc, nr * w * sizeof(T));
                return true;
            }
            // Runs of a file (a window's, a part of the rows'): their pages only (core::read_soon_runs).
            core::runs_ahead(&m, base, static_cast<int64_t>(bc * sizeof(T)), w * sizeof(T), i0, i1, [&](size_t k0, size_t k1) {
                for (uint64_t i = k0; i < k1; ++i) std::memcpy(dst + (i - i0) * w, base + i * bc, w * sizeof(T));
            });
            return true;
        } else if constexpr (kKind == cls::Kind::Identity) {
            if (m.is_subview()) return false;
            std::fill(dst, dst + nr * w, T(0));
            diagonal([](uint64_t) { return T(1); });
            return true;
        } else if constexpr (kKind == cls::Kind::Diagonal) {
            if (m.get_structure() != Structure::DIAGONAL || m.is_subview()) return false;
            std::fill(dst, dst + nr * w, T(0));
            diagonal([d = m.data(PYCAUSET_READ)](uint64_t i) { return d[i]; });
            return true;
        } else {
            if (m.is_subview()) return false;
            if constexpr (kKind == cls::Kind::Triangle) {
                planned_rows(access::layout_of(m), i0, i1, j0, j1, dst, [](T v) { return v; });
            } else {
                // Symmetric family: (i, j) = stored(i, j) for j >= i, mirror(stored(j, i)) below
                // (transposition is not applied by get() here either), the mirror of each kind
                // chosen once (a loop over many elements).
                const access::Layout L = access::layout_of(m);
                auto rows = [&]<Structure K>() {
                    planned_rows(L, i0, i1, j0, j1, dst, [](T v) { return Src::template mirror_as<K>(v); });
                };
                switch (m.kind()) {
                    case Structure::ANTISYMMETRIC: rows.template operator()<Structure::ANTISYMMETRIC>(); break;
                    case Structure::HERMITIAN: rows.template operator()<Structure::HERMITIAN>(); break;
                    case Structure::SKEW_HERMITIAN: rows.template operator()<Structure::SKEW_HERMITIAN>(); break;
                    default: rows.template operator()<Structure::SYMMETRIC>(); break;
                }
                // The antisymmetric diagonal is +0 whatever is stored (a packed scalar op can
                // store 0 * -1 = -0.0): the one place this differs from get().
                if (m.kind() == Structure::ANTISYMMETRIC) diagonal([](uint64_t) { return T(0); });
            }
            return true;
        }
    }
}

namespace values {

// A bool matrix's logical values (view applied) as dense bit words, rows() rows of cols() bits,
// into `out`, zeroed words, `stride` of them a row (a result's storage or a kernel's scratch).
// Bit storage is copied a word at a time (row_window; a transpose in 64 x 64 bit blocks, over
// the run of rows the selection spans when it covers enough of it); a bool symmetric matrix's
// bytes packed and mirrored, a diagonal's bits set; values read a row at a time otherwise (a
// factor, a small selection of a transposed or symmetric one). The definition: Gather.cpp.
void bit_words(const MatrixBase& a, uint64_t* out, uint64_t stride);
void bit_words(const MatrixBase& a, DenseMatrix<bool>& out);  // (a new one: zeroed)

}  // namespace values

}  // namespace pycauset
