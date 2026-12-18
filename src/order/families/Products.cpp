// The products family (documentation/internals/Order Layer.md, "Families"): C X, C^T X and
// (C +- C^T) X over a Relation's row blocks, summed exactly (Families.hpp).
//
// The kernels add int64 digit lanes (math/ExactSum.hpp): a vector of w real columns becomes an
// n x L block of int64 (L the columns' digits, padded to a lane width below). Integer adds are
// exact and associative, so the routes below (a row pass in label order, byte tables, a serial
// loop) and every tiling, block width and thread count give the same sums. The routes are chosen
// by size, for speed only.
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/ExactSum.hpp"
#include "pycauset/order/Families.hpp"
#include "Sweeps.hpp"
#include "../../compute/cpu/CpuKernelsCommon.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define PYCAUSET_BITPROD_SSE2 1
#endif
#if defined(PYCAUSET_BITPROD_SSE2) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#define PYCAUSET_BITPROD_AVX2 1
#endif

namespace pycauset::order {

namespace {

using cpu_detail::cpu_has_avx2;
using cpu_detail::cpu_has_avx512f;

// ---- lanes: W int64 values added at once -------------------------------------------------------
// The kernels' only arithmetic. SSE2 (every x64 CPU, every compiler) two lanes an instruction;
// the AVX2 copies of the row kernels (GCC / Clang `target`, chosen at run time) four.
struct ScalarLanes {
    template <int W>
    static inline void add(int64_t* __restrict a, const int64_t* __restrict b) {
        for (int c = 0; c < W; ++c) a[c] += b[c];
    }
};
#ifdef PYCAUSET_BITPROD_SSE2
struct Sse2Lanes {
    template <int W>
    static inline void add(int64_t* __restrict a, const int64_t* __restrict b) {
        if constexpr (W == 1) {
            a[0] += b[0];
        } else {
            for (int c = 0; c < W; c += 2) {
                const __m128i s = _mm_add_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + c)),
                                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + c)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(a + c), s);
            }
        }
    }
};
using BaseLanes = Sse2Lanes;
#else
using BaseLanes = ScalarLanes;
#endif
#ifdef PYCAUSET_BITPROD_AVX2
#define PYCAUSET_TARGET_AVX512 __attribute__((target("avx512f")))
struct Avx2Lanes {
    template <int W>
    __attribute__((target("avx2"))) static inline void add(int64_t* __restrict a, const int64_t* __restrict b) {
        if constexpr (W < 4) {
            Sse2Lanes::add<W>(a, b);
        } else {
            for (int c = 0; c < W; c += 4) {
                const __m256i s = _mm256_add_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + c)),
                                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + c)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + c), s);
            }
        }
    }
};
// Eight lanes an instruction, for W >= 8 (one operation a set bit where AVX2 takes W / 4; 2-9%
// a pass at W = 8 and 16: the loop is bound by its instructions per set bit, not their width).
struct Avx512Lanes {
    template <int W>
    PYCAUSET_TARGET_AVX512 static inline void add(int64_t* __restrict a, const int64_t* __restrict b) {
        static_assert(W >= 8);
        for (int c = 0; c < W; c += 8)
            _mm512_storeu_si512(a + c, _mm512_add_epi64(_mm512_loadu_si512(a + c), _mm512_loadu_si512(b + c)));
    }
};
#endif

// The lane widths the kernels are compiled for; a block of L lanes is padded with zero lanes to
// the next one.
constexpr uint64_t kWidths[] = {1, 2, 4, 8, 16, 32, 64};
uint64_t padded_width(uint64_t lanes) {
    for (uint64_t w : kWidths)
        if (lanes <= w) return w;
    throw std::invalid_argument("bit products: more than 64 lanes (21 columns of 3 digits)");
}

// The 8 bits of each byte value as 0 / -1 masks (bit k of b is masks[b][k]): a dense word's 64
// lanes y += x & mask vectorize.
const std::array<std::array<int64_t, 8>, 256>& byte_masks() {
    static const auto table = [] {
        std::array<std::array<int64_t, 8>, 256> t{};
        for (int b = 0; b < 256; ++b)
            for (int k = 0; k < 8; ++k) t[b][k] = ((b >> k) & 1) ? -1 : 0;
        return t;
    }();
    return table;
}

// The compiler keeps a pointer as computed (GCC otherwise folds a word's base back into every set
// bit's address: 4 more instructions a bit in the kernels' innermost loop).
#if defined(__GNUC__) || defined(__clang__)
#define PYCAUSET_OPAQUE(p) __asm__("" : "+r"(p))
#else
#define PYCAUSET_OPAQUE(p) ((void)0)
#endif

// ---- the row tile: rows [s0, s1) of one block over the column tile [c0, c1) --------------------
// acc holds the block's gathered sums (W per row); yb is the range's scatter buffer, which starts
// at column lo. A macro so that the AVX2 copy compiles the same text for another target.
#define PYCAUSET_BITPROD_TILE_BODY                                                                     \
    for (uint64_t i = s0; i < s1; ++i) {                                                               \
        const uint64_t f = bp.first(i), nb = bp.nbits(i);                                             \
        const uint64_t j_lo = std::max(c0, f), j_hi = std::min(c1, f + nb);                            \
        if (j_lo >= j_hi) continue;                                                                    \
        const uint64_t* w = bp.words(i);                                                               \
        const uint64_t b_lo = j_lo - f, b_hi = j_hi - f;                                               \
        alignas(32) int64_t xi[W], a[W];                                                               \
        bool xz = true;                                                                                \
        for (int c = 0; c < W; ++c) {                                                                  \
            xi[c] = S ? x[i * W + c] : 0;                                                              \
            xz = xz && xi[c] == 0;                                                                     \
            a[c] = G ? acc[(i - s0) * W + c] : 0;                                                      \
        }                                                                                              \
        if (!G && xz) continue;                                                                        \
        for (uint64_t q = b_lo / 64; q * 64 < b_hi; ++q) {                                             \
            uint64_t bits = w[q];                                                                      \
            const uint64_t q0 = q * 64;                                                                \
            if (b_lo > q0) bits &= ~uint64_t{0} << (b_lo - q0);                                        \
            if (b_hi < q0 + 64) bits &= (uint64_t{1} << (b_hi - q0)) - 1;                              \
            if (!bits) continue;                                                                       \
            if constexpr (S && W <= 2) {                                                               \
                if (!xz && b_lo <= q0 && q0 + 64 <= b_hi && cpu_detail::popcount_word(bits) >= 12) {               \
                    /* a dense word: all 64 columns y += x & mask (vectorizes) */                      \
                    static const auto& masks = byte_masks();                                           \
                    int64_t* __restrict yq = yb + (f + q0 - lo) * W;                                   \
                    for (int byte = 0; byte < 8; ++byte) {                                             \
                        const int64_t* __restrict mk = masks[(bits >> (8 * byte)) & 0xFF].data();      \
                        int64_t* __restrict yy = yq + 8 * byte * W;                                    \
                        for (int k = 0; k < 8; ++k)                                                    \
                            for (int c = 0; c < W; ++c) yy[k * W + c] += xi[c] & mk[k];                \
                    }                                                                                  \
                    if constexpr (G)                                                                   \
                        for (uint64_t t = bits; t; t &= t - 1)                                         \
                            Lanes::template add<W>(a, x + (f + q0 + std::countr_zero(t)) * W);         \
                    continue;                                                                          \
                }                                                                                      \
            }                                                                                          \
            /* the word's rows of x and of the buffer, then one offset a set bit */                   \
            const int64_t* __restrict xq = x + (f + q0) * W;                                           \
            int64_t* __restrict yq = S ? yb + (f + q0 - lo) * W : nullptr;                             \
            PYCAUSET_OPAQUE(xq);                                                                       \
            PYCAUSET_OPAQUE(yq);                                                                       \
            while (bits) {                                                                             \
                const uint64_t t = uint64_t{static_cast<unsigned>(std::countr_zero(bits))} * W;        \
                if constexpr (G) Lanes::template add<W>(a, xq + t);                                    \
                if constexpr (S) Lanes::template add<W>(yq + t, xi);                                   \
                bits &= bits - 1;                                                                      \
            }                                                                                          \
        }                                                                                              \
        if constexpr (G)                                                                               \
            for (int c = 0; c < W; ++c) acc[(i - s0) * W + c] = a[c];                                  \
    }

using TileFn = void (*)(const BitRows&, uint64_t, uint64_t, uint64_t, uint64_t, const int64_t*, int64_t*, uint64_t,
                        int64_t*);

template <bool G, bool S, int W>
void tile_base(const BitRows& bp, uint64_t s0, uint64_t s1, uint64_t c0, uint64_t c1, const int64_t* x, int64_t* yb,
               uint64_t lo, int64_t* acc) {
    using Lanes = BaseLanes;
    PYCAUSET_BITPROD_TILE_BODY
}
#ifdef PYCAUSET_BITPROD_AVX2
template <bool G, bool S, int W>
PYCAUSET_TARGET_AVX512 void tile_avx512(const BitRows& bp, uint64_t s0, uint64_t s1, uint64_t c0, uint64_t c1,
                                        const int64_t* x, int64_t* yb, uint64_t lo, int64_t* acc) {
    using Lanes = Avx512Lanes;
    PYCAUSET_BITPROD_TILE_BODY
}
template <bool G, bool S, int W>
__attribute__((target("avx2"))) void tile_avx2(const BitRows& bp, uint64_t s0, uint64_t s1, uint64_t c0, uint64_t c1,
                                               const int64_t* x, int64_t* yb, uint64_t lo, int64_t* acc) {
    using Lanes = Avx2Lanes;
    PYCAUSET_BITPROD_TILE_BODY
}
#endif

template <bool G, bool S>
TileFn pick_tile(uint64_t w) {
    auto pick = [](auto wc) -> TileFn {
        constexpr int W = decltype(wc)::value;
#ifdef PYCAUSET_BITPROD_AVX2
        if constexpr (W >= 8)  // (W = 4 is one AVX2 operation a set bit already)
            if (cpu_has_avx512f()) return &tile_avx512<G, S, W>;
        if (W >= 4 && cpu_has_avx2()) return &tile_avx2<G, S, W>;
#endif
        return &tile_base<G, S, W>;
    };
    switch (w) {
        case 1: return pick(std::integral_constant<int, 1>{});
        case 2: return pick(std::integral_constant<int, 2>{});
        case 4: return pick(std::integral_constant<int, 4>{});
        case 8: return pick(std::integral_constant<int, 8>{});
        case 16: return pick(std::integral_constant<int, 16>{});
        case 32: return pick(std::integral_constant<int, 32>{});
        case 64: return pick(std::integral_constant<int, 64>{});
        default: throw std::logic_error("bit products: lane width not in kWidths");
    }
}

// Up to `parts` contiguous row ranges of about equal bit counts (a triangle's rows shorten).
std::vector<uint64_t> row_ranges(const BitRows& b, uint64_t parts) {
    uint64_t total = 0;
    for (uint64_t i = 0; i < b.rows; ++i) total += b.nbits(i);
    std::vector<uint64_t> cut{0};
    uint64_t acc = 0, k = 1;
    for (uint64_t i = 0; i < b.rows && k < parts; ++i) {
        acc += b.nbits(i);
        if (acc * parts >= total * k) {
            cut.push_back(i + 1);
            while (k < parts && acc * parts >= total * k) ++k;
        }
    }
    if (cut.back() != b.rows) cut.push_back(b.rows);
    return cut;
}


// ---- the row pass -------------------------------------------------------------------------------
// One pass over the rows in storage order: down_j = sum_i bit(i, j) x_i (the scatter, M^T x) and,
// with G, up_i = sum of x over the set bits of row i (M x), from the same reads, for W lanes.
// Contiguous row ranges (up to 64 with the scatter) each scatter into their own buffer, added
// into `down` afterwards; each range is read front to back with read-ahead, so a file-backed
// matrix (out of core) is streamed once per pass. Exact sums: the ranges, waves and tiles are
// chosen for memory and speed only.
template <bool G, bool S>
void rows_pass(const Relation& rel, const int64_t* x, uint64_t w, int64_t* up, int64_t* down) {
    const BitRows& b = rel.layout();
    const TileFn tile = pick_tile<G, S>(w);
    const uint64_t cols = b.cols;
    // Range boundaries: one lane's buffers at most 1 GiB together (no buffers without the scatter).
    uint64_t parts = S ? 64 : 256;
    while (parts > 1 && double(parts) * double(cols) * 8.0 > double(uint64_t{1} << 30)) parts /= 2;
    const std::vector<uint64_t> cut = row_ranges(b, parts);
    const uint64_t P = cut.size() - 1;
    std::vector<uint64_t> lo(P, 0);
    if (S && b.triangle()) {
        for (uint64_t p = 0; p < P; ++p) {
            uint64_t l = cols;
            for (uint64_t i = cut[p]; i < cut[p + 1]; ++i)
                if (b.nbits(i)) l = std::min(l, b.first(i));
            lo[p] = std::min(l, cols);
        }
    }
    // Waves of consecutive ranges whose buffers fit the claim, at least one range per thread: 1 GiB
    // for one lane (a single wave, by the boundaries above), else up to 4 GiB of the memory budget
    // (each wave ends with the disk idle while its last ranges compute, so out of core fewer waves
    // are faster: n = 10^6, 4 lanes, 21.8 s in two waves, 19.0 s in one). The claim is held while
    // the buffers live; a tight budget gives smaller waves (one range per thread), never other values.
    std::vector<uint64_t> wave{0};
    std::optional<pycauset::core::budget::Claim> claim;
    if (S) {
        const uint64_t threads = std::max<uint64_t>(ThreadPool::get_num_threads(), 1);
        claim.emplace(0, w == 1 ? uint64_t{1} << 30 : uint64_t{4} << 30, "the order layer's product");
        const double budget = double(claim->bytes());
        double bytes = 0.0;
        for (uint64_t p = 0; p < P; ++p) {
            const double sz = double(cols - lo[p]) * double(w) * 8.0;
            if (p > wave.back() && bytes + sz > budget && p - wave.back() >= threads) {
                wave.push_back(p);
                bytes = 0.0;
            }
            bytes += sz;
        }
    }
    if (wave.back() != P) wave.push_back(P);
    uint64_t wave_max = 0;
    for (size_t v = 0; v + 1 < wave.size(); ++v) {
        uint64_t sz = 0;
        for (uint64_t p = wave[v]; p < wave[v + 1]; ++p) sz += S ? (cols - lo[p]) * w : 0;
        wave_max = std::max(wave_max, sz);
    }
    std::unique_ptr<int64_t[]> buf(S ? new int64_t[wave_max] : nullptr);
    if constexpr (S) std::fill(down, down + cols * w, int64_t(0));
    const std::unique_ptr<RowPass> pass = rel.pass();  // on the calling thread (stored bits: the read route)
    // Blocks of kRB rows, each by column tiles whose slices of x and of the buffer stay in L1 / L2.
    constexpr uint64_t kRB = 128;
    const uint64_t tile_cols = std::max<uint64_t>(64, (w > 1 ? uint64_t{2048} : uint64_t{8192}) / w) / 64 * 64;
    for (size_t v = 0; v + 1 < wave.size(); ++v) {
        const uint64_t p0 = wave[v], p1 = wave[v + 1];
        std::vector<uint64_t> start(p1 - p0 + 1, 0);
        for (uint64_t p = p0; p < p1; ++p) start[p - p0 + 1] = start[p - p0] + (S ? (cols - lo[p]) * w : 0);
        // The ranges read from memory (a file's resident part) spread among those read from disk,
        // so their compute runs while the disk reads.
        std::vector<uint64_t> order;
        order.reserve(p1 - p0);
        {
            std::vector<uint64_t> disk, mem;
            for (uint64_t p = p0; p < p1; ++p)
                (pass->from_memory(cut[p], cut[p + 1]) ? mem : disk).push_back(p);
            for (uint64_t d = 0, m = 0; d < disk.size() || m < mem.size();) {
                if (m < mem.size() && (d == disk.size() || m * disk.size() <= d * mem.size())) order.push_back(mem[m++]);
                else order.push_back(disk[d++]);
            }
        }
        ParallelForFew(p1 - p0, [&](size_t k) {
            const uint64_t p = order[k];
            int64_t* yb = S ? buf.get() + start[p - p0] : nullptr;
            if (S) std::fill(yb, yb + (cols - lo[p]) * w, int64_t(0));
            const uint64_t i0 = cut[p], i1 = cut[p + 1];
            const std::unique_ptr<RowSource> src = pass->rows(i0, i1, kRB);  // the range front to back
            BitRows bp;
            uint64_t piece_begin = i0, piece_end = i0;
            core::PoolScratch<int64_t> acc_buf(kRB * w);
            int64_t* acc = acc_buf.get();
            for (uint64_t s0 = i0; s0 < i1;) {
                if (s0 >= piece_end && !src->next(bp, piece_begin, piece_end))
                    throw std::logic_error("products: a row source ended early");
                const uint64_t s1 = std::min({i1, s0 + kRB, piece_end});
                uint64_t c_lo = cols, c_hi = 0;
                for (uint64_t i = s0; i < s1; ++i) {
                    if (b.nbits(i)) { c_lo = std::min(c_lo, b.first(i)); c_hi = std::max(c_hi, b.first(i) + b.nbits(i)); }
                }
                std::fill(acc, acc + (s1 - s0) * w, int64_t(0));
                for (uint64_t c0 = c_lo / tile_cols * tile_cols; c0 < c_hi; c0 += tile_cols)
                    tile(bp, s0, s1, c0, std::min(cols, c0 + tile_cols), x, yb, lo[p], acc);
                if constexpr (G) std::memcpy(up + s0 * w, acc, (s1 - s0) * w * sizeof(int64_t));
                s0 = s1;
            }
        });
        if constexpr (S) {
            ParallelForRange(0, cols, [&](size_t j0, size_t j1) {
                for (uint64_t p = p0; p < p1; ++p) {
                    const int64_t* __restrict bb = buf.get() + start[p - p0];
                    for (size_t j = std::max<size_t>(j0, lo[p]); j < j1; ++j)
                        for (uint64_t c = 0; c < w; ++c) down[j * w + c] += bb[(j - lo[p]) * w + c];
                }
            }, 1024);
        }
    }
}

// ---- small matrices: one thread, a set bit at a time --------------------------------------------
void serial_product(const BitRows& b, bool gather, bool scatter, const int64_t* x, uint64_t w, int64_t* up,
                    int64_t* down) {
    if (gather) std::fill(up, up + b.rows * w, int64_t(0));
    if (scatter) std::fill(down, down + b.cols * w, int64_t(0));
    for (uint64_t i = 0; i < b.rows; ++i) {
        const uint64_t* wd = b.words(i);
        const uint64_t f = b.first(i), nb = b.nbits(i);
        for (uint64_t q = 0; q * 64 < nb; ++q) {
            uint64_t bits = wd[q];
            if (nb - q * 64 < 64) bits &= (uint64_t{1} << (nb - q * 64)) - 1;
            while (bits) {
                const uint64_t j = f + q * 64 + static_cast<uint64_t>(std::countr_zero(bits));
                for (uint64_t c = 0; c < w; ++c) {
                    if (gather) up[i * w + c] += x[j * w + c];
                    if (scatter) down[j * w + c] += x[i * w + c];
                }
                bits &= bits - 1;
            }
        }
    }
}

// ---- byte tables (dense rows, medium sizes) -------------------------------------------------------
// A row read as 64-bit chunks at absolute columns 64 q .. 64 q + 63, zero outside its stored
// columns [first, first + nbits).
struct ChunkReader {
    const uint64_t* w;
    uint64_t f, end, sw, q0, q1;
    unsigned s;
    ChunkReader(const BitRows& b, uint64_t i) {
        f = b.first(i);
        const uint64_t nb = b.nbits(i);
        end = f + nb;
        w = b.words(i);
        sw = (nb + 63) / 64;
        q0 = f / 64;
        q1 = nb ? (end + 63) / 64 : q0;
        s = static_cast<unsigned>(f % 64);
    }
    uint64_t at(uint64_t q) const {
        const uint64_t k = q - q0;
        const uint64_t hi = k < sw ? w[k] : 0;
        uint64_t v = s ? (hi << s) | (k > 0 && k - 1 < sw ? w[k - 1] >> (64 - s) : 0) : hi;
        if (q * 64 + 64 > end) v &= (uint64_t{1} << (end - q * 64)) - 1;
        return v;
    }
};

// up_i = sum of x over the set bits of row i, by byte: per 8-column group a table of the 256
// subset sums of its x (W lanes each), then one lookup per byte of a row.
template <int W>
void gather_tables(const BitRows& b, const int64_t* x, int64_t* up) {
    const uint64_t chunks = (b.cols + 63) / 64, groups = chunks * 8;
    std::vector<int64_t> t(groups * 256 * W);
    ParallelForRange(0, groups, [&](size_t g0, size_t g1) {
        for (size_t g = g0; g < g1; ++g) {
            int64_t* tg = t.data() + g * 256 * W;
            const uint64_t lanes = 8 * g < b.cols ? std::min<uint64_t>(8, b.cols - 8 * g) : 0;
            for (int c = 0; c < W; ++c) tg[c] = 0;
            for (unsigned v = 1; v < 256; ++v) {
                const unsigned k = static_cast<unsigned>(std::countr_zero(v));
                const int64_t* prev = tg + (v & (v - 1)) * W;
                for (int c = 0; c < W; ++c) tg[v * W + c] = prev[c] + (k < lanes ? x[(8 * g + k) * W + c] : 0);
            }
        }
    }, 16);
    constexpr uint64_t kRB = 32;
    ParallelFor(0, (b.rows + kRB - 1) / kRB, [&](size_t blk) {
        const uint64_t i0 = blk * kRB, i1 = std::min<uint64_t>(b.rows, i0 + kRB);
        std::vector<ChunkReader> rows;
        rows.reserve(i1 - i0);
        uint64_t qa = ~uint64_t{0}, qb = 0;
        for (uint64_t i = i0; i < i1; ++i) {
            rows.emplace_back(b, i);
            if (rows.back().q0 < rows.back().q1) {
                qa = std::min(qa, rows.back().q0);
                qb = std::max(qb, rows.back().q1);
            }
        }
        int64_t acc[kRB][W] = {};
        for (uint64_t q = qa; q < qb; ++q) {
            const int64_t* tq = t.data() + q * 8 * 256 * W;
            for (uint64_t r = 0; r < i1 - i0; ++r) {
                const ChunkReader& cr = rows[r];
                if (q < cr.q0 || q >= cr.q1) continue;
                const uint64_t v = cr.at(q);
                for (unsigned k = 0; k < 8; ++k) BaseLanes::add<W>(acc[r], tq + (k * 256 + ((v >> (8 * k)) & 0xFF)) * W);
            }
        }
        for (uint64_t r = 0; r < i1 - i0; ++r)
            for (int c = 0; c < W; ++c) up[(i0 + r) * W + c] = acc[r][c];
    });
}

// down_j = sum_i bit(i, j) x_i by byte: each task owns one 64-column chunk; per 8-column group it
// adds x_i into the bucket of row i's byte there, then each bucket into the columns of its bits.
template <int W>
void scatter_tables(const BitRows& b, const int64_t* x, int64_t* down) {
    const uint64_t chunks = (b.cols + 63) / 64;
    std::vector<ChunkReader> rows;
    rows.reserve(b.rows);
    for (uint64_t i = 0; i < b.rows; ++i) rows.emplace_back(b, i);
    ParallelFor(0, chunks, [&](size_t q) {
        core::PoolScratch<int64_t> bucket_buf(8 * 256 * W);
        int64_t* const buckets_p = bucket_buf.get();
        std::fill(buckets_p, buckets_p + 8 * 256 * W, int64_t(0));
        for (uint64_t i = 0; i < b.rows; ++i) {
            const ChunkReader& cr = rows[i];
            if (b.triangle() && cr.f >= (q + 1) * 64) break;
            if (q < cr.q0 || q >= cr.q1) continue;
            const uint64_t v = cr.at(q);
            // branch-free: a zero byte adds into bucket 0, which is never read
            for (unsigned k = 0; k < 8; ++k) BaseLanes::add<W>(buckets_p + (k * 256 + ((v >> (8 * k)) & 0xFF)) * W, x + i * W);
        }
        const uint64_t c0 = q * 64, c1 = std::min<uint64_t>(b.cols, c0 + 64);
        for (uint64_t c = c0; c < c1; ++c)
            for (int l = 0; l < W; ++l) down[c * W + l] = 0;
        for (unsigned k = 0; k < 8; ++k) {
            for (unsigned byte = 1; byte < 256; ++byte) {
                const int64_t* s = buckets_p + (k * 256 + byte) * W;
                bool zero = true;
                for (int l = 0; l < W; ++l) zero = zero && s[l] == 0;
                if (zero) continue;
                for (unsigned bits = byte; bits; bits &= bits - 1) {
                    const uint64_t c = c0 + 8 * k + static_cast<unsigned>(std::countr_zero(bits));
                    if (c < c1) BaseLanes::add<W>(down + c * W, s);
                }
            }
        }
    });
}

// The set-bit fraction above which the byte tables win (one lookup per byte against one add per
// set bit). A sample of rows: it picks a route, never a value (the sums are exact).
bool tables_pay(const BitRows& b) {
    uint64_t set = 0, total = 0;
    for (uint64_t i = 0; i < b.rows; i += 16) {
        const uint64_t* w = b.words(i);
        const uint64_t nb = b.nbits(i);
        for (uint64_t q = 0; q * 64 < nb; ++q) {
            uint64_t bits = w[q];
            if (nb - q * 64 < 64) bits &= (uint64_t{1} << (nb - q * 64)) - 1;
            set += cpu_detail::popcount_word(bits);
        }
        total += nb;
    }
    return total > 0 && double(set) >= 0.05 * double(total);
}

constexpr uint64_t kRowPassCols = 32768;

// The lists' sums (an edges relation): up_i = the sum of x_j over row i's list, down_j = the sum of
// x_i over column j's (transposed) list, each output by one task: O(edges w), the same integers.
void sparse_sums(const SparseRows& s, const SparseRows* t, const int64_t* x, uint64_t w, int64_t* up, int64_t* down) {
    const uint64_t n = s.rows;
    const uint64_t per_row = std::max<uint64_t>(1, s.edges() / std::max<uint64_t>(n, 1)) * w;
    auto sums = [&](const SparseRows& l, int64_t* y) {
        ParallelBlocks(n, per_row, [&](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; ++i) {
                int64_t* __restrict yi = y + i * w;
                std::fill(yi, yi + w, int64_t{0});
                for (uint64_t k = l.ptr[i]; k < l.ptr[i + 1]; ++k) {
                    const int64_t* __restrict xj = x + uint64_t{l.cols[k]} * w;
                    for (uint64_t c = 0; c < w; ++c) yi[c] += xj[c];
                }
            }
        });
    };
    if (up) sums(s, up);
    if (down) sums(*t, down);
}

// The lanes product: up = M x (gather) and / or down = M^T x (scatter), x and the results n x w
// int64 lanes, w one of kWidths. The route by size and density: exact sums, so only speed differs.
// A relation with a dominance chart takes its sweeps (Sweeps.cpp), one with lists (edges) sums
// them. The serial loop and the byte
// tables visit rows in no particular order: they read a
// representation that holds every row (resident(): stored bits), else the row pass serves.
void lanes_product(const Relation& rel, bool gather, bool scatter, const int64_t* x, uint64_t w, int64_t* up,
                   int64_t* down) {
    if (const DominanceChart* ch = rel.dominance())  // the sweeps: O(n w log n), the same sums
        if (dominance_sums(rel, *ch, x, w, gather ? up : nullptr, scatter ? down : nullptr)) return;
    if (const SparseRows* s = rel.sparse())  // the lists: O(edges w)
        return sparse_sums(*s, scatter ? rel.sparse_transposed() : nullptr, x, w, gather ? up : nullptr,
                           scatter ? down : nullptr);
    if (const BitRows* b = rel.resident()) {
        if (!parallel_size(rel)) return serial_product(*b, gather, scatter, x, w, up, down);
        if (gather != scatter && w <= 2 && b->cols < kRowPassCols && tables_pay(*b)) {
            if (gather) return w == 1 ? gather_tables<1>(*b, x, up) : gather_tables<2>(*b, x, up);
            return w == 1 ? scatter_tables<1>(*b, x, down) : scatter_tables<2>(*b, x, down);
        }
    }
    if (gather && scatter) return rows_pass<true, true>(rel, x, w, up, down);
    if (gather) return rows_pass<true, false>(rel, x, w, up, down);
    return rows_pass<false, true>(rel, x, w, up, down);
}

// ---- lifting and lowering ------------------------------------------------------------------------
// w real columns lifted onto their grids: the lanes block (n x L, L padded) and each column's grid
// and first lane.
struct Lifted {
    std::vector<exact::Grid> grids;
    std::vector<uint64_t> first;  // the first lane of each column
    uint64_t L = 0;               // padded lane count
    std::vector<int64_t> lanes;   // n x L
};

template <typename T>
Lifted lift_block(const T* x, uint64_t n, uint64_t w, uint64_t max_terms, int max_parts) {
    Lifted f;
    f.grids.resize(w);
    f.first.resize(w);
    uint64_t used = 0;
    for (uint64_t c = 0; c < w; ++c) {
        f.grids[c] = exact::grid_of(x + c, n, w, max_terms, max_parts);
        f.first[c] = used;
        used += static_cast<uint64_t>(f.grids[c].parts);
    }
    f.L = padded_width(std::max<uint64_t>(used, 1));
    f.lanes.assign(n * f.L, 0);
    ParallelBlocks(n, f.L * 4, [&](size_t k0, size_t k1) {
        for (size_t k = k0; k < k1; ++k)
            for (uint64_t c = 0; c < w; ++c) exact::lift(x[k * w + c], f.grids[c], f.lanes.data() + k * f.L + f.first[c]);
    });
    return f;
}

}  // namespace

template <typename T>
void product(const Relation& rel, bool transposed, const double* x, uint64_t w, T* y, int max_parts) {
    const uint64_t nx = transposed ? rel.rows() : rel.cols(), ny = transposed ? rel.cols() : rel.rows();
    const Lifted f = lift_block(x, nx, w, std::max<uint64_t>(rel.rows(), rel.cols()), max_parts);
    std::vector<int64_t> out(ny * f.L);
    lanes_product(rel, !transposed, transposed, f.lanes.data(), f.L, transposed ? nullptr : out.data(),
                  transposed ? out.data() : nullptr);
    ParallelBlocks(ny, f.L * 16, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i)
            for (uint64_t c = 0; c < w; ++c) y[i * w + c] = exact::lower<T>(out.data() + i * f.L + f.first[c], f.grids[c]);
    });
}
template void product<double>(const Relation&, bool, const double*, uint64_t, double*, int);
template void product<float>(const Relation&, bool, const double*, uint64_t, float*, int);

void closure_product(const Relation& rel, int sign, const double* x, uint64_t w, double* y, int max_parts) {
    if (rel.rows() != rel.cols()) throw std::logic_error("closure_product: the matrix must be square");
    const uint64_t n = rel.rows();
    // up - down digit by digit: sums of up to 2 n terms
    const Lifted f = lift_block(x, n, w, 2 * n, max_parts);
    std::vector<int64_t> up(n * f.L), down(n * f.L);
    lanes_product(rel, true, true, f.lanes.data(), f.L, up.data(), down.data());
    ParallelBlocks(n, f.L * 16, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            int64_t* u = up.data() + i * f.L;
            const int64_t* d = down.data() + i * f.L;
            for (uint64_t c = 0; c < w; ++c) {
                const exact::Grid& g = f.grids[c];
                int64_t* uc = u + f.first[c];
                const int64_t* dc = d + f.first[c];
                for (int p = 0; p < g.parts; ++p) uc[p] = sign > 0 ? uc[p] + dc[p] : uc[p] - dc[p];
                y[i * w + c] = exact::lower<double>(uc, g);
            }
        }
    });
}

template <typename I>
void product_int(const Relation& rel, bool transposed, const int64_t* x, I* y) {
    const uint64_t nx = transposed ? rel.rows() : rel.cols(), ny = transposed ? rel.cols() : rel.rows();
    const Lifted f = lift_block(x, nx, 1, std::max<uint64_t>(rel.rows(), rel.cols()), exact::kMaxParts);
    std::vector<int64_t> out(ny * f.L);
    lanes_product(rel, !transposed, transposed, f.lanes.data(), f.L, transposed ? nullptr : out.data(),
                  transposed ? out.data() : nullptr);
    const exact::Grid& g = f.grids[0];
    for (uint64_t i = 0; i < ny; ++i)
        y[i] = g.parts == 0 ? I(0) : exact::to_integer<I>(exact::combine(out.data() + i * f.L, g));
}
template void product_int<int64_t>(const Relation&, bool, const int64_t*, int64_t*);
template void product_int<int32_t>(const Relation&, bool, const int64_t*, int32_t*);
template void product_int<int16_t>(const Relation&, bool, const int64_t*, int16_t*);
template void product_int<int8_t>(const Relation&, bool, const int64_t*, int8_t*);
template void product_int<uint32_t>(const Relation&, bool, const int64_t*, uint32_t*);
template void product_int<uint16_t>(const Relation&, bool, const int64_t*, uint16_t*);
template void product_int<uint8_t>(const Relation&, bool, const int64_t*, uint8_t*);

}  // namespace pycauset::order
