// The sprinkler's bulk causality kernel for the Minkowski diamond (Spacetime.hpp).
#include "pycauset/causet/Spacetime.hpp"

#include "../compute/cpu/CpuKernelsCommon.hpp"

#include <bit>
#include <cstring>

namespace pycauset {

namespace {

// One row, per pair exactly MinkowskiDiamond::causality(). Three or more dimensions: dt = t_j - t_i, dx2 summed over
// x_1 .. x_{d-1} in that order (-ffp-contract=off: no fused multiply-add), u < v iff dt > 0 and
// dt^2 > dx2. A full word: 64 results as 0 / 1 bytes (loops the compiler vectorises), packed
// eight bytes at a time by one multiply (byte k lands in bit 56 + k of v * 0x0102040810204080).
// D is the dimension, or 0 for any (then `dim`).
static_assert(std::endian::native == std::endian::little, "minkowski_row packs little-endian bytes");

#if defined(__GNUC__) || defined(__clang__)
#define PYCAUSET_FORCE_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define PYCAUSET_FORCE_INLINE __forceinline
#else
#define PYCAUSET_FORCE_INLINE inline
#endif

// The one body; inlined into each entry below, so each is compiled for its own target.
template <int D>
PYCAUSET_FORCE_INLINE void row_body(const double* __restrict coords, uint64_t n, uint64_t i, uint64_t* __restrict row,
                                    int dim) {
    const int d = D ? D : dim;
    const uint64_t len = n - i - 1;
    const double ti = coords[i];
    if constexpr (D == 2) {
        // Two dimensions: MinkowskiDiamond::causality()'s light-cone form, u = t - x and
        // v = t + x per point, i < j iff u_i < u_j and v_i < v_j (the coordinate operator's
        // test, CoordinateOperator.hpp, so both give the same relations).
        const double* __restrict x = coords + n;
        const double ui = ti - x[i], vi = ti + x[i];
        for (uint64_t w = 0, k0 = 0; k0 < len; ++w, k0 += 64) {
            const uint64_t j0 = i + 1 + k0;
            const uint64_t m = len - k0 < 64 ? len - k0 : 64;
            alignas(8) uint8_t hit[64] = {};
            for (uint64_t b = 0; b < m; ++b) {
                const double tj = coords[j0 + b], xj = x[j0 + b];
                hit[b] = static_cast<uint8_t>((tj - xj > ui) & (tj + xj > vi));
            }
            uint64_t word = 0;
            for (int k = 0; k < 8; ++k) {
                uint64_t v;
                std::memcpy(&v, hit + 8 * k, 8);
                word |= ((v * 0x0102040810204080ULL) >> 56) << (8 * k);
            }
            row[w] = word;
        }
        return;
    }
    for (uint64_t w = 0, k0 = 0; k0 < len; ++w, k0 += 64) {
        const uint64_t j0 = i + 1 + k0;
        const uint64_t m = len - k0 < 64 ? len - k0 : 64;
        alignas(32) double dx2[64];
        alignas(8) uint8_t hit[64];
        if (m == 64) {
            const double* __restrict t = coords + j0;
            for (int b = 0; b < 64; ++b) dx2[b] = 0.0;
            for (int c = 1; c < d; ++c) {
                const double* __restrict x = coords + c * n + j0;
                const double xi = coords[c * n + i];
                for (int b = 0; b < 64; ++b) {
                    const double e = x[b] - xi;
                    dx2[b] += e * e;
                }
            }
            for (int b = 0; b < 64; ++b) {
                const double dt = t[b] - ti;
                hit[b] = static_cast<uint8_t>((dt > 0.0) & (dt * dt > dx2[b]));
            }
            uint64_t word = 0;
            for (int k = 0; k < 8; ++k) {
                uint64_t v;
                std::memcpy(&v, hit + 8 * k, 8);
                word |= ((v * 0x0102040810204080ULL) >> 56) << (8 * k);
            }
            row[w] = word;
        } else {
            uint64_t word = 0;
            for (uint64_t b = 0; b < m; ++b) {
                double s = 0.0;
                for (int c = 1; c < d; ++c) {
                    const double e = coords[c * n + j0 + b] - coords[c * n + i];
                    s += e * e;
                }
                const double dt = coords[j0 + b] - ti;
                word |= static_cast<uint64_t>((dt > 0.0) & (dt * dt > s)) << b;
            }
            row[w] = word;
        }
    }
}

template <int D>
void minkowski_row(const double* __restrict coords, uint64_t n, uint64_t i, uint64_t* __restrict row, int dim) {
    row_body<D>(coords, n, i, row, dim);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
// The same loops compiled for AVX2 (four doubles a lane), chosen at run time.
template <int D>
__attribute__((target("avx2"))) void minkowski_row_avx2(const double* __restrict coords, uint64_t n, uint64_t i,
                                                        uint64_t* __restrict row, int dim) {
    row_body<D>(coords, n, i, row, dim);
}
#define PYCAUSET_HAVE_AVX2_ROW 1
#endif
#undef PYCAUSET_FORCE_INLINE

using RowKernel = void (*)(const double*, uint64_t, uint64_t, uint64_t*, int);

template <int D>
RowKernel pick() {
#ifdef PYCAUSET_HAVE_AVX2_ROW
    if (cpu_detail::cpu_has_avx2()) return minkowski_row_avx2<D>;
#endif
    return minkowski_row<D>;
}

}  // namespace

void MinkowskiDiamond::causal_row(const double* coords, uint64_t n, uint64_t i, uint64_t* row) const {
    // The common dimensions get their own loops (the coordinate loop unrolled).
    static const RowKernel k2 = pick<2>(), k3 = pick<3>(), k4 = pick<4>(), kd = pick<0>();
    const RowKernel k = dim_ == 2 ? k2 : dim_ == 3 ? k3 : dim_ == 4 ? k4 : kd;
    k(coords, n, i, row, dim_);
}

}  // namespace pycauset
