// CpuSolver: matrix-vector products (dense_gemv, matrix_vector_multiply) and their kernels: the bit
// kernels, the packed / structured and half-precision ones (split from CpuSolver.cpp for compile
// memory: the file took 3.3 GB).
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/Int128.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include <complex>
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/UnitVector.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/math/Eigen.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/RangeReader.hpp"
#include "pycauset/core/MemoryHints.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/core/Nvtx.hpp"
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <bit>
#include <filesystem>
#include <vector>
#include <array>
#include <cstring>
#include <atomic>
#include <optional>
#include <functional>
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include <iostream>
#include <limits>
#include <random>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#ifdef _WIN32
#include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

#include "CpuKernelsCommon.hpp"

namespace pycauset {
using namespace cpu_detail;

namespace {
// The packed matrix-vector kernel's inner loop (matrix_vector_multiply's `packed`): four stored
// rows at once, each element read once for the gather (a[q] += row_q . x) and the scatter
// (ds += sum_q m(row_q) x_q). Complex: on the interleaved parts, m conjugates when cs = -1. The
// baseline build is SSE2; the AVX2 copy is the same body compiled for AVX2 (GCC / Clang
// `target`, chosen at run time): the SSE2 loop read the packed storage at half NumPy's gemv rate.
#define PYCAUSET_FUSED4_REAL_BODY                                                                              \
    W a0 = 0, a1 = 0, a2 = 0, a3 = 0;                                                                          \
    const W x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];                                                    \
    _Pragma("omp simd reduction(+ : a0, a1, a2, a3)")                                                         \
    for (uint64_t k = 0; k < len; ++k) {                                                                       \
        const W v0 = p0[k], v1 = p1[k], v2 = p2[k], v3 = p3[k];                                                \
        if constexpr (G) {                                                                                     \
            const W xk = xs[k];                                                                                \
            a0 += v0 * xk;                                                                                     \
            a1 += v1 * xk;                                                                                     \
            a2 += v2 * xk;                                                                                     \
            a3 += v3 * xk;                                                                                     \
        }                                                                                                      \
        if constexpr (S) ds[k] += v0 * x0 + v1 * x1 + v2 * x2 + v3 * x3;                                       \
    }                                                                                                          \
    a[0] += a0; a[1] += a1; a[2] += a2; a[3] += a3;
#define PYCAUSET_FUSED4_COMPLEX_BODY                                                                           \
    const R x0r = xr4[0], x0i = xi4[0], x1r = xr4[1], x1i = xi4[1];                                            \
    const R x2r = xr4[2], x2i = xi4[2], x3r = xr4[3], x3i = xi4[3];                                            \
    R a0r = 0, a0i = 0, a1r = 0, a1i = 0, a2r = 0, a2i = 0, a3r = 0, a3i = 0;                                  \
    _Pragma("omp simd reduction(+ : a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i)")                                 \
    for (uint64_t k2 = 0; k2 < len; ++k2) {                                                                    \
        const R v0r = p0[2 * k2], v0i = p0[2 * k2 + 1], v1r = p1[2 * k2], v1i = p1[2 * k2 + 1];                \
        const R v2r = p2[2 * k2], v2i = p2[2 * k2 + 1], v3r = p3[2 * k2], v3i = p3[2 * k2 + 1];                \
        if constexpr (G) {                                                                                     \
            const R xr = xs[2 * k2], xi = xs[2 * k2 + 1];                                                      \
            a0r += v0r * xr - v0i * xi;                                                                        \
            a0i += v0r * xi + v0i * xr;                                                                        \
            a1r += v1r * xr - v1i * xi;                                                                        \
            a1i += v1r * xi + v1i * xr;                                                                        \
            a2r += v2r * xr - v2i * xi;                                                                        \
            a2i += v2r * xi + v2i * xr;                                                                        \
            a3r += v3r * xr - v3i * xi;                                                                        \
            a3i += v3r * xi + v3i * xr;                                                                        \
        }                                                                                                      \
        if constexpr (S) {                                                                                     \
            const R w0i = cs * v0i, w1i = cs * v1i, w2i = cs * v2i, w3i = cs * v3i;                            \
            ds[2 * k2] += ((v0r * x0r - w0i * x0i) + (v1r * x1r - w1i * x1i)) +                                \
                          ((v2r * x2r - w2i * x2i) + (v3r * x3r - w3i * x3i));                                 \
            ds[2 * k2 + 1] += ((v0r * x0i + w0i * x0r) + (v1r * x1i + w1i * x1r)) +                            \
                              ((v2r * x2i + w2i * x2r) + (v3r * x3i + w3i * x3r));                             \
        }                                                                                                      \
    }                                                                                                          \
    ar[0] += a0r; ai[0] += a0i; ar[1] += a1r; ai[1] += a1i;                                                    \
    ar[2] += a2r; ai[2] += a2i; ar[3] += a3r; ai[3] += a3i;

template <typename W> struct real_part_of { using type = W; };
template <typename V> struct real_part_of<std::complex<V>> { using type = V; };

// G: the gather (a[q] += row_q . x); S: the scatter (ds += sum_q m(row_q) x_q).
template <typename W, bool G, bool S>
void fused4_real(const W* __restrict p0, const W* __restrict p1, const W* __restrict p2, const W* __restrict p3,
                 const W* __restrict xs, W* __restrict ds, uint64_t len, const W* xq, W* a) {
    PYCAUSET_FUSED4_REAL_BODY
}
template <typename R, bool G, bool S>
void fused4_complex(const R* __restrict p0, const R* __restrict p1, const R* __restrict p2, const R* __restrict p3,
                    const R* __restrict xs, R* __restrict ds, uint64_t len, const R* xr4, const R* xi4, R cs, R* ar, R* ai) {
    PYCAUSET_FUSED4_COMPLEX_BODY
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define PYCAUSET_HAS_AVX2_FUSED4 1
template <typename W, bool G, bool S>
__attribute__((target("avx2"))) void fused4_real_avx2(const W* __restrict p0, const W* __restrict p1, const W* __restrict p2,
                                                      const W* __restrict p3, const W* __restrict xs, W* __restrict ds,
                                                      uint64_t len, const W* xq, W* a) {
    PYCAUSET_FUSED4_REAL_BODY
}
template <typename R, bool G, bool S>
__attribute__((target("avx2"))) void fused4_complex_avx2(const R* __restrict p0, const R* __restrict p1, const R* __restrict p2,
                                                         const R* __restrict p3, const R* __restrict xs, R* __restrict ds,
                                                         uint64_t len, const R* xr4, const R* xi4, R cs, R* ar, R* ai) {
    PYCAUSET_FUSED4_COMPLEX_BODY
}
#endif
#undef PYCAUSET_FUSED4_REAL_BODY
#undef PYCAUSET_FUSED4_COMPLEX_BODY
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
#define PYCAUSET_HAS_LANE_FUSED4 1
// MSVC leaves the complex loop scalar (it neither reassociates the sums nor vectorizes the
// interleaved parts: a complex64 Hermitian matrix times a vector at n = 1024 took 0.20 ms,
// NumPy's gemv 0.10, the real kernel 0.07), so there the same sums are written over SSE2 or AVX
// lanes with the parts left interleaved (MSVC compiles AVX intrinsics without an /arch switch;
// chosen at run time). With V = (vr, vi, ...) a row's values and V' = (vi, vr, ...) its pairs
// swapped:
//   gather:  P += V * X and Q += V * X', X = (xr, xi, ...) of x: row . x is
//            (sum of P's even lanes - sum of its odd ones, sum of Q's even lanes + its odd ones);
//   scatter: ds += V * (xq_r, cs xq_r, ...) + V' * (-cs xq_i, xq_i, ...) per row, the four rows
//            added in the scalar loop's order: the scalar loop's values, bit for bit.
// Multiplications and additions only (no fused multiply-add). The tail is the scalar loop.
namespace fused_lanes {
struct Sse2F {
    using T = float; using V = __m128; static constexpr uint64_t n = 4;
    static V load(const T* p) { return _mm_loadu_ps(p); }
    static void store(T* p, V a) { _mm_storeu_ps(p, a); }
    static V zero() { return _mm_setzero_ps(); }
    static V pairs(T even, T odd) { return _mm_setr_ps(even, odd, even, odd); }
    static V swap(V a) { return _mm_shuffle_ps(a, a, 0xB1); }
    static V add(V a, V b) { return _mm_add_ps(a, b); }
    static V mul(V a, V b) { return _mm_mul_ps(a, b); }
};
struct Sse2D {
    using T = double; using V = __m128d; static constexpr uint64_t n = 2;
    static V load(const T* p) { return _mm_loadu_pd(p); }
    static void store(T* p, V a) { _mm_storeu_pd(p, a); }
    static V zero() { return _mm_setzero_pd(); }
    static V pairs(T even, T odd) { return _mm_setr_pd(even, odd); }
    static V swap(V a) { return _mm_shuffle_pd(a, a, 1); }
    static V add(V a, V b) { return _mm_add_pd(a, b); }
    static V mul(V a, V b) { return _mm_mul_pd(a, b); }
};
struct AvxF {
    using T = float; using V = __m256; static constexpr uint64_t n = 8;
    static V load(const T* p) { return _mm256_loadu_ps(p); }
    static void store(T* p, V a) { _mm256_storeu_ps(p, a); }
    static V zero() { return _mm256_setzero_ps(); }
    static V pairs(T even, T odd) { return _mm256_setr_ps(even, odd, even, odd, even, odd, even, odd); }
    static V swap(V a) { return _mm256_permute_ps(a, 0xB1); }
    static V add(V a, V b) { return _mm256_add_ps(a, b); }
    static V mul(V a, V b) { return _mm256_mul_ps(a, b); }
};
struct AvxD {
    using T = double; using V = __m256d; static constexpr uint64_t n = 4;
    static V load(const T* p) { return _mm256_loadu_pd(p); }
    static void store(T* p, V a) { _mm256_storeu_pd(p, a); }
    static V zero() { return _mm256_setzero_pd(); }
    static V pairs(T even, T odd) { return _mm256_setr_pd(even, odd, even, odd); }
    static V swap(V a) { return _mm256_permute_pd(a, 0x5); }
    static V add(V a, V b) { return _mm256_add_pd(a, b); }
    static V mul(V a, V b) { return _mm256_mul_pd(a, b); }
};
}  // namespace fused_lanes

// fused4_complex over the lanes of L (L::n reals, L::n / 2 complex values a step).
template <typename L, bool G, bool S>
void fused4_complex_lanes(const typename L::T* __restrict p0, const typename L::T* __restrict p1,
                          const typename L::T* __restrict p2, const typename L::T* __restrict p3,
                          const typename L::T* __restrict xs, typename L::T* __restrict ds, uint64_t len,
                          const typename L::T* xr4, const typename L::T* xi4, typename L::T cs, typename L::T* ar,
                          typename L::T* ai) {
    using R = typename L::T;
    using V = typename L::V;
    const uint64_t reals = 2 * len;
    uint64_t k = 0;
    if (reals >= L::n) {
        V gp0 = L::zero(), gp1 = gp0, gp2 = gp0, gp3 = gp0, gq0 = gp0, gq1 = gp0, gq2 = gp0, gq3 = gp0;
        const V c0 = L::pairs(xr4[0], cs * xr4[0]), d0 = L::pairs(-(cs * xi4[0]), xi4[0]);
        const V c1 = L::pairs(xr4[1], cs * xr4[1]), d1 = L::pairs(-(cs * xi4[1]), xi4[1]);
        const V c2 = L::pairs(xr4[2], cs * xr4[2]), d2 = L::pairs(-(cs * xi4[2]), xi4[2]);
        const V c3 = L::pairs(xr4[3], cs * xr4[3]), d3 = L::pairs(-(cs * xi4[3]), xi4[3]);
        for (; k + L::n <= reals; k += L::n) {
            const V v0 = L::load(p0 + k), v1 = L::load(p1 + k), v2 = L::load(p2 + k), v3 = L::load(p3 + k);
            if constexpr (G) {
                const V x = L::load(xs + k), xw = L::swap(x);
                gp0 = L::add(gp0, L::mul(v0, x));
                gq0 = L::add(gq0, L::mul(v0, xw));
                gp1 = L::add(gp1, L::mul(v1, x));
                gq1 = L::add(gq1, L::mul(v1, xw));
                gp2 = L::add(gp2, L::mul(v2, x));
                gq2 = L::add(gq2, L::mul(v2, xw));
                gp3 = L::add(gp3, L::mul(v3, x));
                gq3 = L::add(gq3, L::mul(v3, xw));
            }
            if constexpr (S) {
                const V t0 = L::add(L::mul(v0, c0), L::mul(L::swap(v0), d0));
                const V t1 = L::add(L::mul(v1, c1), L::mul(L::swap(v1), d1));
                const V t2 = L::add(L::mul(v2, c2), L::mul(L::swap(v2), d2));
                const V t3 = L::add(L::mul(v3, c3), L::mul(L::swap(v3), d3));
                L::store(ds + k, L::add(L::load(ds + k), L::add(L::add(t0, t1), L::add(t2, t3))));
            }
        }
        if constexpr (G) {
            R tp[8], tq[8];
            const V gp[4] = {gp0, gp1, gp2, gp3}, gq[4] = {gq0, gq1, gq2, gq3};
            for (int q = 0; q < 4; ++q) {
                L::store(tp, gp[q]);
                L::store(tq, gq[q]);
                for (uint64_t j = 0; j < L::n; j += 2) {
                    ar[q] += tp[j] - tp[j + 1];
                    ai[q] += tq[j] + tq[j + 1];
                }
            }
        }
    }
    if (k < reals)
        fused4_complex<R, G, S>(p0 + k, p1 + k, p2 + k, p3 + k, xs + k, S ? ds + k : nullptr, len - k / 2, xr4, xi4, cs, ar, ai);
}
#endif
template <typename W, bool G, bool S>
auto pick_fused4_real() -> decltype(&fused4_real<W, G, S>) {
#ifdef PYCAUSET_HAS_AVX2_FUSED4
    if (cpu_has_avx2()) return fused4_real_avx2<W, G, S>;
#endif
    return fused4_real<W, G, S>;
}
template <typename R, bool G, bool S>
auto pick_fused4_complex() -> decltype(&fused4_complex<R, G, S>) {
#ifdef PYCAUSET_HAS_AVX2_FUSED4
    if (cpu_has_avx2()) return fused4_complex_avx2<R, G, S>;
#endif
#ifdef PYCAUSET_HAS_LANE_FUSED4
    if constexpr (std::is_same_v<R, float>) {
        return cpu_has_avx2() ? fused4_complex_lanes<fused_lanes::AvxF, G, S> : fused4_complex_lanes<fused_lanes::Sse2F, G, S>;
    } else if constexpr (std::is_same_v<R, double>) {
        return cpu_has_avx2() ? fused4_complex_lanes<fused_lanes::AvxD, G, S> : fused4_complex_lanes<fused_lanes::Sse2D, G, S>;
    }
#endif
    return fused4_complex<R, G, S>;
}

// Packed bit rows of a DenseMatrix<bool> or TriangularMatrix<bool> in storage orientation: row
// i holds the bits of columns first(i) .. first(i) + nbits(i) - 1, in 64-bit words (padding
// bits are masked, not trusted).
struct BitRows {
    const char* base = nullptr;
    uint64_t rows = 0, cols = 0, stride = 0;
    const TriangularMatrix<bool>* tri = nullptr;
    const MemoryMapper* mapper = nullptr;  // the storage (its read route: core/RangeReader.hpp)
    // base holds the storage bytes from `origin` on (a piece read by a RangeReader: an integer
    // origin, never a pointer formed before the piece).
    uint64_t origin = 0;
    uint64_t offset(uint64_t i) const { return tri ? tri->get_row_offset(i) : i * stride; }
    uint64_t row_end(uint64_t i) const { return offset(i) + (nbits(i) + 63) / 64 * 8; }
    const uint64_t* words(uint64_t i) const {
        return reinterpret_cast<const uint64_t*>(base + (offset(i) - origin));
    }
    uint64_t first(uint64_t i) const { return tri ? tri->first_col(i) : 0; }
    uint64_t nbits(uint64_t i) const { return tri ? tri->row_bits(i) : cols; }
};

std::optional<BitRows> bit_rows(const MatrixBase& m) {
    BitRows b;
    b.rows = m.base_rows();
    b.cols = m.base_cols();
    if (auto* t = dynamic_cast<const TriangularMatrix<bool>*>(&m)) {
        b.tri = t;
    } else if (auto* d = dynamic_cast<const DenseMatrix<bool>*>(&m)) {
        b.stride = d->stride_bytes();
    } else {
        return std::nullopt;
    }
    b.mapper = m.require_mapper();
    b.base = static_cast<const char*>(b.mapper->get_data());
    return b;
}

// Checked = false: plain sums (floating point, or integers whose largest possible sum fits).
template <bool Checked, typename Acc>
inline Acc bit_add(Acc a, Acc b) {
    if constexpr (Checked) {
        if ((b > 0 && a > (std::numeric_limits<Acc>::max)() - b) || (b < 0 && a < (std::numeric_limits<Acc>::min)() - b)) {
            throw std::overflow_error("Integer matmul overflow: accumulator overflow");
        }
    }
    return a + b;
}

// Below ~2^20 bits one thread beats waking the pool.
inline bool bit_parallel(const BitRows& b) { return b.rows * b.cols >= (uint64_t{1} << 20); }
// bit_tables_pay's threshold: the byte tables win from about 3-5% set bits (n = 4000 and 8000,
// four threads). At n = 8000 and 10%, C @ v 1.8 ms and v @ C 2.2 against NumPy's
// float32 gemv 3.8 / 3.6; below the threshold the set bits are visited one by one.
constexpr double kBitTableDensity = 0.05;

// y_i = sum of x over the set bits of row i (y has b.rows entries): visits set bits only.
template <bool Checked, typename Acc>
void bit_gather(const BitRows& b, const Acc* x, Acc* y) {
    auto one_row = [&](size_t i) {
        const uint64_t* w = b.words(i);
        const uint64_t nb = b.nbits(i);
        const Acc* xs = x + b.first(i);
        Acc acc = 0;
        for (uint64_t q = 0; q * 64 < nb; ++q) {
            uint64_t bits = w[q];
            if (nb - q * 64 < 64) bits &= (uint64_t{1} << (nb - q * 64)) - 1;
            const Acc* xq = xs + q * 64;
            while (bits) {
                acc = bit_add<Checked>(acc, xq[std::countr_zero(bits)]);
                bits &= bits - 1;
            }
        }
        y[i] = acc;
    };
    if (bit_parallel(b)) ParallelFor(0, b.rows, one_row);
    else for (uint64_t i = 0; i < b.rows; ++i) one_row(i);
}

// The 8 bits of each byte value as 0 / 1 of Acc (bit k of b is lanes[b][k]): a vectorizable
// expansion of a bit word (SSE2 has no 64-bit integer to double conversion).
template <typename Acc>
const std::array<std::array<Acc, 8>, 256>& bit_lanes() {
    static const auto table = [] {
        std::array<std::array<Acc, 8>, 256> t{};
        for (int b = 0; b < 256; ++b)
            for (int k = 0; k < 8; ++k) t[b][k] = static_cast<Acc>((b >> k) & 1);
        return t;
    }();
    return table;
}

template <bool Checked, typename Acc, bool Gather, bool Scatter = true>
void bit_rows_pass(const BitRows& b, const Acc* x, Acc* up, Acc* y, uint64_t w = 1);
// From this many columns the row pass (bit_rows_pass) serves every bit matrix-vector product.
constexpr uint64_t kRowPassCols = 32768;

// y_j = sum_i bit(i, j) x_i (y has b.cols entries): a scatter, parallel over disjoint column
// blocks so no two tasks write the same y_j.
template <bool Checked, typename Acc>
void bit_scatter(const BitRows& b, const Acc* x, Acc* y) {
    std::fill(y, y + b.cols, Acc(0));
    // At least 64 blocks when parallel (ParallelFor runs fewer than 32 inline), 64-column
    // aligned; each block scans the rows that reach it (a triangle's rows start later and later).
    const bool par = bit_parallel(b);
    // Rows i0, i0 + step, ... scattered into yout's columns [c0, c1).
    auto scatter_rows = [&](Acc* yout, uint64_t c0, uint64_t c1, uint64_t i0, uint64_t step) {
        for (uint64_t i = i0; i < b.rows; i += step) {
            const uint64_t f = b.first(i), nb = b.nbits(i);
            if (b.tri && f >= c1) break;
            const uint64_t j_lo = std::max(c0, f), j_hi = std::min(c1, f + nb);
            if (j_lo >= j_hi || x[i] == Acc(0)) continue;
            const uint64_t* w = b.words(i);
            const Acc xi = x[i];
            const uint64_t b_lo = j_lo - f, b_hi = j_hi - f;  // bit range [b_lo, b_hi)
            // A word with many set bits (a dense causal set): all 64 lanes y += x * bit, which
            // vectorizes (one dependent add per set bit ran v @ C at 0.42x NumPy's float32 gemv,
            // n = 4000 at 10% density). Only whole words inside this task's columns
            // (the zero lanes write too) and a finite x (inf * 0 would be nan); exact for floats
            // and unchecked integers alike.
            bool finite = true;
            if constexpr (std::is_floating_point_v<Acc>) finite = std::isfinite(xi);
            for (uint64_t q = b_lo / 64; q * 64 < b_hi; ++q) {
                uint64_t bits = w[q];
                const uint64_t q0 = q * 64;
                if (b_lo > q0) bits &= ~uint64_t{0} << (b_lo - q0);
                if (b_hi < q0 + 64) bits &= (uint64_t{1} << (b_hi - q0)) - 1;
                Acc* yq = yout + f + q0;
                if constexpr (!Checked) {
                    if (finite && f + q0 >= c0 && f + q0 + 64 <= c1 && std::popcount(bits) >= 12) {
                        static const auto& lanes = bit_lanes<Acc>();  // byte -> its 8 bits as 0 / 1
                        for (int byte = 0; byte < 8; ++byte) {
                            const Acc* __restrict l = lanes[(bits >> (8 * byte)) & 0xFF].data();
                            Acc* __restrict yb = yq + 8 * byte;
                            for (int k = 0; k < 8; ++k) yb[k] += xi * l[k];
                        }
                        continue;
                    }
                }
                while (bits) {
                    const int t = std::countr_zero(bits);
                    yq[t] = bit_add<Checked>(yq[t], xi);
                    bits &= bits - 1;
                }
            }
        }
    };
    // Parallel: 32 tasks, each scattering every 32nd row's whole bit rows into a private buffer,
    // summed in task order (deterministic) while the buffers stay small (<= 8 MB). Column blocks
    // (each scanning every row's header for its few words) ran v @ C at 0.42x NumPy's float32
    // gemv (n = 4000). Larger: the column blocks (no scratch).
    constexpr uint64_t kTasks = 32;
    if (par && double(b.cols) * kTasks * sizeof(Acc) <= double(uint64_t{8} << 20)) {
        std::vector<Acc> buf(kTasks * b.cols, Acc(0));
        ParallelFor(0, kTasks, [&](size_t t) { scatter_rows(buf.data() + t * b.cols, 0, b.cols, t, kTasks); });
        ParallelForRange(0, b.cols, [&](size_t j0, size_t j1) {
            for (size_t j = j0; j < j1; ++j) {
                Acc acc = Acc(0);
                for (uint64_t t = 0; t < kTasks; ++t) acc = bit_add<Checked>(acc, buf[t * b.cols + j]);
                y[j] = acc;
            }
        }, 1024);
        return;
    }
    // Larger: contiguous row ranges, each read once in storage order (bit_rows_pass).
    if (par) {
        bit_rows_pass<Checked, Acc, false>(b, x, nullptr, y);
        return;
    }
    scatter_rows(y, 0, b.cols, 0, 1);
}

// Up to `parts` contiguous row ranges of about equal bit counts (a triangle's rows shorten):
// boundaries fixed by the matrix, not the thread count, so a float sum over them is the same
// on every machine.
inline std::vector<uint64_t> bit_row_ranges(const BitRows& b, uint64_t parts) {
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

// f(k) for k in [0, count), each item on the pool even when there are fewer than ParallelFor's
// 32 (it runs those inline): for a few items of seconds each, such as a wave of row ranges.
template <typename Func>
void heavy_items(size_t count, const Func& f) {
    const size_t threads = std::max<size_t>(ThreadPool::get_num_threads(), 1);
    if (count >= 32 || count < 2 || threads == 1 || ThreadPool::on_worker_thread()) {
        ParallelFor(0, count, f);
        return;
    }
    detail::parallel_for_chunks(0, count, std::min(threads, count), &detail::run_chunk<Func>, &f);
}

// The innermost loop of bit_rows_pass: rows [s0, s1) of one block over the column tile [c0, c1),
// for W vectors at once (x, up and the buffer row-major, W values per index; W = 1 is the single
// product). acc holds the block's gathered sums (W per row); yb is the range's scatter buffer,
// which starts at column lo. Every up_i and y_j adds its terms in column and row order, whatever
// W, so column c of a W-wide pass is the single pass of column c, bit for bit: the single pass
// skips an x_i of 0 and adds x_i * 0 for the clear bits of a dense word, where a W-wide pass adds
// x_i for the set bits only, and adding a zero leaves a sum unchanged (a sum that starts at +0 is
// never -0).
// A W-wide row (W > 1, doubles, the gather and the scatter): row i's values and gathered sums in
// registers (the scatter's adds pair into vector adds only from locals). A macro, as the fused4
// bodies: the AVX2 copy (bit_rows_tile_wide) compiles the same text for another target.
#define PYCAUSET_BIT_BLOCK_ROW_BODY                                                                            \
    Acc xi[W], a[W];                                                                                           \
    for (int c = 0; c < W; ++c) xi[c] = x[i * W + c];                                                          \
    for (int c = 0; c < W; ++c) a[c] = acc[(i - s0) * W + c];                                                  \
    for (uint64_t q = b_lo / 64; q * 64 < b_hi; ++q) {                                                         \
        uint64_t bits = w[q];                                                                                  \
        const uint64_t q0 = q * 64;                                                                            \
        if (b_lo > q0) bits &= ~uint64_t{0} << (b_lo - q0);                                                    \
        if (b_hi < q0 + 64) bits &= (uint64_t{1} << (b_hi - q0)) - 1;                                          \
        while (bits) {                                                                                         \
            const uint64_t j = f + q0 + static_cast<uint64_t>(std::countr_zero(bits));                         \
            const Acc* __restrict xj = x + j * W;                                                              \
            for (int c = 0; c < W; ++c) a[c] += xj[c];                                                         \
            Acc* __restrict yj = yb + (j - lo) * W;                                                            \
            for (int c = 0; c < W; ++c) yj[c] += xi[c];                                                        \
            bits &= bits - 1;                                                                                  \
        }                                                                                                      \
    }                                                                                                          \
    for (int c = 0; c < W; ++c) acc[(i - s0) * W + c] = a[c];

template <bool Checked, typename Acc, bool Gather, bool Scatter, int W>
void bit_rows_tile(const BitRows& bp, uint64_t s0, uint64_t s1, uint64_t c0, uint64_t c1, const Acc* x, Acc* yb,
                   uint64_t lo, Acc* acc) {
    for (uint64_t i = s0; i < s1; ++i) {
        const uint64_t f = bp.first(i), nb = bp.nbits(i);
        const uint64_t j_lo = std::max(c0, f), j_hi = std::min(c1, f + nb);
        if (j_lo >= j_hi) continue;
        const uint64_t* w = bp.words(i);
        const uint64_t b_lo = j_lo - f, b_hi = j_hi - f;  // row bits [b_lo, b_hi)
        if constexpr (W == 1) {
            const Acc xi = x[i];
            bool dense_ok = !Checked;
            if constexpr (std::is_floating_point_v<Acc>) dense_ok = dense_ok && std::isfinite(xi);
            const bool scatter = Scatter && xi != Acc(0);
            if (!scatter && !Gather) continue;
            Acc a = acc[i - s0];
            for (uint64_t q = b_lo / 64; q * 64 < b_hi; ++q) {
                uint64_t bits = w[q];
                const uint64_t q0 = q * 64;
                if (b_lo > q0) bits &= ~uint64_t{0} << (b_lo - q0);
                if (b_hi < q0 + 64) bits &= (uint64_t{1} << (b_hi - q0)) - 1;
                if (!bits) continue;
                const Acc* xq = x + f + q0;
                Acc* yq = Scatter ? yb + (f + q0 - lo) : nullptr;
                if constexpr (!Checked) {
                    if (Scatter && dense_ok && scatter && b_lo <= q0 && q0 + 64 <= b_hi && std::popcount(bits) >= 12) {
                        // A word with many set bits: all 64 lanes y += x * bit (vectorizes;
                        // adding x * 0 leaves a sum unchanged).
                        static const auto& lanes = bit_lanes<Acc>();
                        for (int byte = 0; byte < 8; ++byte) {
                            const Acc* __restrict l = lanes[(bits >> (8 * byte)) & 0xFF].data();
                            Acc* __restrict yy = yq + 8 * byte;
                            for (int k = 0; k < 8; ++k) yy[k] += xi * l[k];
                        }
                        if constexpr (Gather)
                            for (uint64_t t = bits; t; t &= t - 1) a += xq[std::countr_zero(t)];
                        continue;
                    }
                }
                while (bits) {
                    const int t = std::countr_zero(bits);
                    if constexpr (Gather) a = bit_add<Checked>(a, xq[t]);
                    if (scatter) yq[t] = bit_add<Checked>(yq[t], xi);
                    bits &= bits - 1;
                }
            }
            acc[i - s0] = a;
        } else {
            static_assert(!Checked && std::is_same_v<Acc, double> && Gather && Scatter,
                          "a block pass sums doubles, with the gather and the scatter");
            PYCAUSET_BIT_BLOCK_ROW_BODY
        }
    }
}

// The W-wide pass's rows (bit_rows_tile, W > 1) on wider lanes, chosen once per call
// (bit_rows_pass): the same adds in the same order, so the same values bit for bit. Each set bit
// costs 2 W loads, 2 W adds and W stores; on the SSE2 baseline an 8-wide pass cost 3.5-3.7
// single passes in RAM on a 10-core i9 (MSVC; 2.2 on a 4-core Linux VM), above the disk's time
// out of core at n = 10^6. GCC / Clang: the same body compiled for AVX2 (`target`); MSVC: the body
// over SSE2 or AVX lanes (fused_lanes).
#if defined(PYCAUSET_HAS_AVX2_FUSED4)
#define PYCAUSET_HAS_WIDE_BIT_TILE 1
template <int W>
__attribute__((target("avx2"))) void bit_rows_tile_wide(const BitRows& bp, uint64_t s0, uint64_t s1, uint64_t c0,
                                                       uint64_t c1, const double* x, double* yb, uint64_t lo,
                                                       double* acc) {
    using Acc = double;
    for (uint64_t i = s0; i < s1; ++i) {
        const uint64_t f = bp.first(i), nb = bp.nbits(i);
        const uint64_t j_lo = std::max(c0, f), j_hi = std::min(c1, f + nb);
        if (j_lo >= j_hi) continue;
        const uint64_t* w = bp.words(i);
        const uint64_t b_lo = j_lo - f, b_hi = j_hi - f;
        PYCAUSET_BIT_BLOCK_ROW_BODY
    }
}
template <int W>
auto pick_bit_rows_tile_wide() -> decltype(&bit_rows_tile<false, double, true, true, W>) {
    return cpu_has_avx2() ? &bit_rows_tile_wide<W> : &bit_rows_tile<false, double, true, true, W>;
}
#elif defined(PYCAUSET_HAS_LANE_FUSED4)
#define PYCAUSET_HAS_WIDE_BIT_TILE 1
template <typename L, int W>
void bit_rows_tile_lanes(const BitRows& bp, uint64_t s0, uint64_t s1, uint64_t c0, uint64_t c1, const double* x,
                         double* yb, uint64_t lo, double* acc) {
    using V = typename L::V;
    constexpr int kN = static_cast<int>(L::n), kV = W / kN;
    static_assert(W % kN == 0, "a block width is whole vectors");
    for (uint64_t i = s0; i < s1; ++i) {
        const uint64_t f = bp.first(i), nb = bp.nbits(i);
        const uint64_t j_lo = std::max(c0, f), j_hi = std::min(c1, f + nb);
        if (j_lo >= j_hi) continue;
        const uint64_t* w = bp.words(i);
        const uint64_t b_lo = j_lo - f, b_hi = j_hi - f;
        V xi[kV], a[kV];
        for (int v = 0; v < kV; ++v) xi[v] = L::load(x + i * W + v * kN);
        for (int v = 0; v < kV; ++v) a[v] = L::load(acc + (i - s0) * W + v * kN);
        for (uint64_t q = b_lo / 64; q * 64 < b_hi; ++q) {
            uint64_t bits = w[q];
            const uint64_t q0 = q * 64;
            if (b_lo > q0) bits &= ~uint64_t{0} << (b_lo - q0);
            if (b_hi < q0 + 64) bits &= (uint64_t{1} << (b_hi - q0)) - 1;
            while (bits) {
                const uint64_t j = f + q0 + static_cast<uint64_t>(std::countr_zero(bits));
                const double* xj = x + j * W;
                double* yj = yb + (j - lo) * W;
                for (int v = 0; v < kV; ++v) a[v] = L::add(a[v], L::load(xj + v * kN));
                for (int v = 0; v < kV; ++v) L::store(yj + v * kN, L::add(L::load(yj + v * kN), xi[v]));
                bits &= bits - 1;
            }
        }
        for (int v = 0; v < kV; ++v) L::store(acc + (i - s0) * W + v * kN, a[v]);
    }
}
template <int W>
auto pick_bit_rows_tile_wide() -> decltype(&bit_rows_tile<false, double, true, true, W>) {
    return cpu_has_avx2() ? &bit_rows_tile_lanes<fused_lanes::AvxD, W> : &bit_rows_tile_lanes<fused_lanes::Sse2D, W>;
}
#endif

// The block widths a pass takes (bit_rows_pass's w): a caller with another count pads with zero
// vectors.
inline constexpr uint64_t kBitBlockWidths[] = {1, 4, 8, 16};

// One pass over the rows in storage order: y_j = sum_i bit(i, j) x_i (the scatter, M^T x) and,
// with Gather, up_i = sum of x over the set bits of row i (M x) from the same reads, for w
// vectors at once (x, up and y row-major n x w: index j's w values together; w one of
// kBitBlockWidths, more than 1 only for unchecked float sums with the gather and the scatter, the
// Pauli-Jordan block product). Each of up to 64 contiguous row ranges scatters into its own
// buffer (from the range's first column on), summed in range order (deterministic). The ranges'
// boundaries depend on the matrix alone, never on w or the thread count, so column c of a w-wide
// pass is the single pass of x's column c, bit for bit. Each range is read front to back with
// read-ahead, so a file-backed matrix (out of core) is streamed once per pass, for all w
// vectors. The column blocks it replaces each scanned every row for a strip of it: v @ C at
// n = 200,000 took 4.6x C @ v in RAM, and out of core the threads jumped through the file and
// re-read pages.
template <bool Checked, typename Acc, bool Gather, bool Scatter>
void bit_rows_pass(const BitRows& b, const Acc* x, Acc* up, Acc* y, uint64_t w) {
    using TileFn = void (*)(const BitRows&, uint64_t, uint64_t, uint64_t, uint64_t, const Acc*, Acc*, uint64_t, Acc*);
    TileFn tile = &bit_rows_tile<Checked, Acc, Gather, Scatter, 1>;
    if constexpr (!Checked && std::is_same_v<Acc, double> && Gather && Scatter) {
#ifdef PYCAUSET_HAS_WIDE_BIT_TILE
        if (w == 4) tile = pick_bit_rows_tile_wide<4>();
        else if (w == 8) tile = pick_bit_rows_tile_wide<8>();
        else if (w == 16) tile = pick_bit_rows_tile_wide<16>();
#else
        if (w == 4) tile = &bit_rows_tile<false, double, true, true, 4>;
        else if (w == 8) tile = &bit_rows_tile<false, double, true, true, 8>;
        else if (w == 16) tile = &bit_rows_tile<false, double, true, true, 16>;
#endif
        else if (w != 1) throw std::logic_error("bit_rows_pass: block width not in kBitBlockWidths");
    } else if (w != 1) {
        throw std::logic_error("bit_rows_pass: a block pass is for unchecked double sums with the gather and the scatter");
    }
    const uint64_t cols = b.cols;
    // The range boundaries: the buffers of a single pass at most 1 GiB together (no buffers
    // without the scatter). Never from w: they fix the summation order.
    uint64_t parts = Scatter ? 64 : 256;
    while (parts > 1 && double(parts) * double(cols) * sizeof(Acc) > double(uint64_t{1} << 30)) parts /= 2;
    const std::vector<uint64_t> cut = bit_row_ranges(b, parts);
    const uint64_t P = cut.size() - 1;
    // Range p's rows reach columns lo[p] .. cols - 1 only (a triangle's rows start later and
    // later): its buffer holds those.
    std::vector<uint64_t> lo(P, 0);
    if (Scatter && b.tri) {
        for (uint64_t p = 0; p < P; ++p) {
            uint64_t l = cols;
            for (uint64_t i = cut[p]; i < cut[p + 1]; ++i)
                if (b.nbits(i)) l = std::min(l, b.first(i));
            lo[p] = std::min(l, cols);
        }
    }
    // Waves of consecutive ranges whose buffers fit the budget (at least one range per thread; a
    // wave of fewer than 32 runs on the pool all the same, heavy_items): all of them for a single
    // pass (the boundaries above), maybe several for a wide one (n = 10^6, w = 8: 64 MB a range,
    // ~2.7 GB in all). Each wave's buffers are added into y in range order, so the sums are the
    // single pass's whatever the waves. Each wave ends with the disk idle while its last ranges
    // compute: n = 10^6 out of core, a 4-wide pass in two waves took 21.8 s and in one 19.0 s (a
    // single pass's time), an 8-wide one in three 33-34 s and in one 26-27 s. So the budget is a
    // quarter of the available memory, between 1 and 4 GiB (never below the single pass's 1 GiB).
    std::vector<uint64_t> wave{0};
    if (Scatter) {
        const uint64_t threads = std::max<uint64_t>(ThreadPool::get_num_threads(), 1);
        const double wave_budget =
            w == 1 ? double(uint64_t{1} << 30)
                   : std::clamp(double(pycauset::core::MemoryGovernor::instance().get_available_system_ram()) / 4.0,
                                double(uint64_t{1} << 30), double(uint64_t{4} << 30));
        double bytes = 0.0;
        for (uint64_t p = 0; p < P; ++p) {
            const double sz = double(cols - lo[p]) * double(w) * sizeof(Acc);
            if (p > wave.back() && bytes + sz > wave_budget && p - wave.back() >= threads) {
                wave.push_back(p);
                bytes = 0.0;
            }
            bytes += sz;
        }
    }
    if (wave.back() != P) wave.push_back(P);
    uint64_t wave_max = 0;  // the largest wave's buffers (values)
    for (size_t v = 0; v + 1 < wave.size(); ++v) {
        uint64_t sz = 0;
        for (uint64_t p = wave[v]; p < wave[v + 1]; ++p) sz += Scatter ? (cols - lo[p]) * w : 0;
        wave_max = std::max(wave_max, sz);
    }
    std::unique_ptr<Acc[]> buf(Scatter ? new Acc[wave_max] : nullptr);
    if constexpr (Scatter) std::fill(y, y + cols * w, Acc(0));
    // Each range reads its rows in pieces of whole rows of about kPiece bytes through a
    // RangeReader (out of core: explicit reads, ~20 in flight; documentation/internals/Out of
    // Core.md). The route is chosen once, here, for every range; the values never depend on it.
    const pycauset::core::ReadRoute route = b.mapper ? pycauset::core::choose_read_route(*b.mapper)
                                                     : pycauset::core::ReadRoute{b.base, ~uint64_t{0} / 2};
    constexpr uint64_t kPiece = uint64_t{4} << 20;
    // Within a range: blocks of kRB rows, read in storage order; each block by column tiles of
    // kTile / w columns, so the x and buffer slices it touches stay in L2 (a row at a time
    // scattered over the whole buffer: 1.4x slower in RAM at n = 200,000 than the column blocks).
    // Every y_j and up_i still adds its terms in row and column order: the same sums as untiled.
    constexpr uint64_t kRB = 128, kTile = 8192, kTileWide = 2048;
    // A wide pass's tiles are narrower (2,048 values of x and of the buffer: 16 KB each, L1): an
    // 8-wide pass in RAM 5% faster than with 8,192 (n = 200,000; 16,384: 25% slower).
    const uint64_t tile_cols = std::max<uint64_t>(64, (w > 1 ? kTileWide : kTile) / w);
    for (size_t v = 0; v + 1 < wave.size(); ++v) {
        const uint64_t p0 = wave[v], p1 = wave[v + 1];
        std::vector<uint64_t> start(p1 - p0 + 1, 0);
        for (uint64_t p = p0; p < p1; ++p) start[p - p0 + 1] = start[p - p0] + (Scatter ? (cols - lo[p]) * w : 0);
        // The ranges in memory (the resident part) spread evenly among those read from disk: their
        // compute then runs while the disk reads (all at the end, the disk sat idle while they
        // were computed: ~0.7 GB/s for the last seconds of each pass at n = 10^6). Each range
        // writes only its own buffer, added in range order below, so the order of work changes
        // no value.
        std::vector<uint64_t> order;
        order.reserve(p1 - p0);
        {
            std::vector<uint64_t> disk, mem;
            for (uint64_t p = p0; p < p1; ++p)
                (route.explicit_route() && b.offset(cut[p + 1] - 1) < route.resident ? mem : disk).push_back(p);
            for (uint64_t d = 0, m = 0; d < disk.size() || m < mem.size();) {
                // the next from whichever list is behind its share of the order
                if (m < mem.size() && (d == disk.size() || m * disk.size() <= d * mem.size())) order.push_back(mem[m++]);
                else order.push_back(disk[d++]);
            }
        }
        heavy_items(p1 - p0, [&](size_t k) {
            const uint64_t p = order[k];
            Acc* yb = Scatter ? buf.get() + start[p - p0] : nullptr;
            if (Scatter) std::fill(yb, yb + (cols - lo[p]) * w, Acc(0));
            const uint64_t i0 = cut[p], i1 = cut[p + 1];
            pycauset::core::RangeReader reader(route);
            BitRows bp = b;  // rows [s0, piece_end) at bp.base
            uint64_t piece_end = i0;
            Acc acc[kRB * 16];
            for (uint64_t s0 = i0; s0 < i1;) {
                if (s0 >= piece_end) {  // the next piece: whole rows, at least kRB of them
                    // (full kRB-row blocks: a block reloads its column tiles of the scatter buffer,
                    // so pieces of ~32 rows at the top of a 10^6 triangle made the pass CPU-bound)
                    auto end_of = [&](uint64_t r0) {
                        uint64_t r1 = r0 + 1;
                        while (r1 < i1 && (r1 - r0 < kRB || b.row_end(r1) - b.offset(r0) <= kPiece)) ++r1;
                        return r1;
                    };
                    const uint64_t o0 = b.offset(s0), r1 = end_of(s0);
                    bp.base = reader.get(o0, b.row_end(r1 - 1) - o0);
                    bp.origin = o0;
                    piece_end = r1;
                    if (r1 < i1) {  // the piece after it is read while this one is computed
                        const uint64_t r2 = end_of(r1);
                        reader.prefetch(b.offset(r1), b.row_end(r2 - 1) - b.offset(r1));
                    }
                }
                const uint64_t s1 = std::min({i1, s0 + kRB, piece_end});  // (blocks never cross a piece)
                uint64_t c_lo = cols, c_hi = 0;  // the block's columns
                for (uint64_t i = s0; i < s1; ++i) {
                    if (b.nbits(i)) { c_lo = std::min(c_lo, b.first(i)); c_hi = std::max(c_hi, b.first(i) + b.nbits(i)); }
                }
                std::fill(acc, acc + (s1 - s0) * w, Acc(0));
                for (uint64_t c0 = c_lo / tile_cols * tile_cols; c0 < c_hi; c0 += tile_cols)
                    tile(bp, s0, s1, c0, std::min(cols, c0 + tile_cols), x, yb, lo[p], acc);
                if constexpr (Gather)
                    for (uint64_t i = s0; i < s1; ++i)
                        for (uint64_t c = 0; c < w; ++c) up[i * w + c] = acc[(i - s0) * w + c];
                s0 = s1;
            }
        });
        if constexpr (Scatter) {
            ParallelForRange(0, cols, [&](size_t j0, size_t j1) {
                for (uint64_t p = p0; p < p1; ++p) {
                    const Acc* __restrict bb = buf.get() + start[p - p0];
                    for (size_t j = std::max<size_t>(j0, lo[p]); j < j1; ++j)
                        for (uint64_t c = 0; c < w; ++c)
                            y[j * w + c] = bit_add<Checked>(y[j * w + c], bb[(j - lo[p]) * w + c]);
                }
            }, 1024);
        }
    }
}

// Byte tables (the "four Russians" method) for unchecked sums. A row read as 64-bit chunks at
// absolute columns 64 q .. 64 q + 63, zero outside its stored columns [first, first + nbits):
// the row's header resolved once (its words, the shift of its first column within a chunk).
struct ChunkReader {
    const uint64_t* w;
    uint64_t f, end, sw, q0, q1;  // chunks q0 .. q1 - 1 hold its bits
    unsigned s;                   // f mod 64: chunk q starts at bit 64 (q - q0) - s of the row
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
        // Row bits [64 (q - q0) - s, + 64): word k = q - q0 shifted, plus the word below it.
        const uint64_t k = q - q0;
        const uint64_t hi = k < sw ? w[k] : 0;
        uint64_t v = s ? (hi << s) | (k > 0 && k - 1 < sw ? w[k - 1] >> (64 - s) : 0) : hi;
        if (q * 64 + 64 > end) v &= (uint64_t{1} << (end - q * 64)) - 1;  // the row's end (padding is not trusted)
        return v;
    }
};

// y_i = sum of x over the set bits of row i, by byte: per 8-column group a table of the 256
// subset sums of its x (each the sum without its lowest member plus that member), then one lookup
// per byte of a row. A set bit at a time (a dependent add each) ran C @ v at 0.68x NumPy's float32
// gemv at n = 4000, 10% density.
template <typename Acc>
void bit_gather_tables(const BitRows& b, const Acc* x, Acc* y) {
    const uint64_t chunks = (b.cols + 63) / 64, groups = chunks * 8;
    std::vector<Acc> t(groups * 256);
    ParallelForRange(0, groups, [&](size_t g0, size_t g1) {
        for (size_t g = g0; g < g1; ++g) {
            Acc* tg = t.data() + g * 256;
            const uint64_t lanes = 8 * g < b.cols ? std::min<uint64_t>(8, b.cols - 8 * g) : 0;
            tg[0] = Acc(0);
            for (unsigned v = 1; v < 256; ++v) {
                const unsigned k = static_cast<unsigned>(std::countr_zero(v));
                tg[v] = k < lanes ? tg[v & (v - 1)] + x[8 * g + k] : tg[v & (v - 1)];
            }
        }
    }, 16);
    // Blocks of 32 rows, chunk by chunk: a chunk's 8 tables (16 KB of double) stay in L1 while
    // the block's rows use them (a row at a time swept the whole table, 1 MB at n = 4000).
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
        Acc acc[kRB][8] = {};
        for (uint64_t q = qa; q < qb; ++q) {
            const Acc* tq = t.data() + q * 8 * 256;
            for (uint64_t r = 0; r < i1 - i0; ++r) {
                const ChunkReader& cr = rows[r];
                if (q < cr.q0 || q >= cr.q1) continue;
                const uint64_t v = cr.at(q);
                for (unsigned k = 0; k < 8; ++k) acc[r][k] += tq[k * 256 + ((v >> (8 * k)) & 0xFF)];
            }
        }
        // (Lanes summed in a fixed order: deterministic.)
        for (uint64_t r = 0; r < i1 - i0; ++r)
            y[i0 + r] = ((acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3])) + ((acc[r][4] + acc[r][5]) + (acc[r][6] + acc[r][7]));
    });
}

// y_j = sum_i bit(i, j) x_i by byte: each task owns one 64-column chunk; per 8-column group it
// adds x_i into the bucket of row i's byte there (rows in order), then each bucket into the
// columns of its set bits. No two tasks write one y_j. A set bit at a time ran v @ C at
// 0.23-0.5x NumPy's float32 gemv at n = 4000.
template <typename Acc>
void bit_scatter_tables(const BitRows& b, const Acc* x, Acc* y) {
    const uint64_t chunks = (b.cols + 63) / 64;
    std::vector<ChunkReader> rows;  // each row's header once, shared by the tasks
    rows.reserve(b.rows);
    for (uint64_t i = 0; i < b.rows; ++i) rows.emplace_back(b, i);
    ParallelFor(0, chunks, [&](size_t q) {
        std::vector<Acc> buckets(8 * 256, Acc(0));
        for (uint64_t i = 0; i < b.rows; ++i) {
            const ChunkReader& cr = rows[i];
            if (b.tri && cr.f >= (q + 1) * 64) break;  // a triangle's rows start later and later
            if (q < cr.q0 || q >= cr.q1) continue;
            const Acc xi = x[i];
            const uint64_t v = cr.at(q);
            // Branch-free: a zero byte adds into bucket 0, which is never read (a branch on the
            // byte mispredicted half the time at 10% density: 6 ms on one thread).
            for (unsigned k = 0; k < 8; ++k) buckets[k * 256 + ((v >> (8 * k)) & 0xFF)] += xi;
        }
        const uint64_t c0 = q * 64, c1 = std::min<uint64_t>(b.cols, c0 + 64);
        for (uint64_t c = c0; c < c1; ++c) y[c] = Acc(0);
        for (unsigned k = 0; k < 8; ++k) {
            for (unsigned byte = 1; byte < 256; ++byte) {
                const Acc s = buckets[k * 256 + byte];
                if (s == Acc(0)) continue;  // (adding +-0 to a sum that started at +0 changes nothing)
                for (unsigned bits = byte; bits; bits &= bits - 1) {
                    const uint64_t c = c0 + 8 * k + static_cast<unsigned>(std::countr_zero(bits));
                    if (c < c1) y[c] += s;
                }
            }
        }
    });
}

// The set-bit fraction above which the byte tables win (one lookup per byte against one add
// per set bit; measured at n = 4000).
inline bool bit_tables_pay(const BitRows& b) {
    if (!bit_parallel(b)) return false;
    // Every 16th row's bits: an estimate; the choice is speed only (exact sums either way; a
    // float sum's order differs, deterministically for the same data).
    uint64_t set = 0, total = 0;
    for (uint64_t i = 0; i < b.rows; i += 16) {
        const uint64_t* w = b.words(i);
        const uint64_t nb = b.nbits(i);
        for (uint64_t q = 0; q * 64 < nb; ++q) {
            uint64_t bits = w[q];
            if (nb - q * 64 < 64) bits &= (uint64_t{1} << (nb - q * 64)) - 1;
            set += static_cast<uint64_t>(std::popcount(bits));
        }
        total += nb;
    }
    return total > 0 && double(set) >= kBitTableDensity * double(total);
}

// M x for a bit matrix in either orientation: the gather over its rows, or the scatter for M^T.
template <bool Checked, typename Acc>
void bit_times(const BitRows& b, bool transposed, const Acc* x, Acc* y) {
    // Large: one pass over the rows in storage order, tiled by columns (bit_rows_pass), for either
    // orientation; a file-backed matrix is streamed once. n = 200,000 in RAM: v @ C 1.9 s by the
    // byte tables. The choice is by size only (the sums' order is fixed by the matrix).
    if (bit_parallel(b) && b.cols >= kRowPassCols) {
        if (transposed) bit_rows_pass<Checked, Acc, false, true>(b, x, nullptr, y);
        else bit_rows_pass<Checked, Acc, true, false>(b, x, y, nullptr);
        return;
    }
    if constexpr (!Checked) {
        if (bit_tables_pay(b)) {
            if (transposed) bit_scatter_tables(b, x, y);
            else bit_gather_tables(b, x, y);
            return;
        }
    }
    if (transposed) bit_scatter<Checked>(b, x, y);
    else bit_gather<Checked>(b, x, y);
}

// A bool vector times a bit matrix: the vector's bits against the rows' bits. M x counts
// popcount(row_i & x) per row; M^T x adds the rows selected by x into bit-sliced column counters
// (plane k holds bit k of every column's count; adding a row is a carry chain, about two word
// operations). n = 1024: ~10 us, against 0.18 / 0.26 ms through the byte tables over x as int64.
// x: nx bits, LSB first (DenseVector<bool>); y: ny counts.
inline uint64_t bits_at(const uint64_t* x, uint64_t nwords, uint64_t pos) {  // 64 bits from bit pos
    const uint64_t k = pos / 64, s = pos % 64;
    if (k >= nwords) return 0;
    uint64_t w = x[k] >> s;
    if (s && k + 1 < nwords) w |= x[k + 1] << (64 - s);
    return w;
}
// popcount(r & x) over a row of nb bits, x aligned with the row; the POPCNT copy where the CPU
// has it (the baseline build's std::popcount is a libgcc call per word).
inline int64_t and_count_sw(const uint64_t* r, const uint64_t* x, uint64_t nb) {
    const uint64_t full = nb / 64, rest = nb % 64;
    int64_t c = 0;
    for (uint64_t q = 0; q < full; ++q) c += std::popcount(r[q] & x[q]);
    if (rest) c += std::popcount(r[full] & x[full] & ((uint64_t{1} << rest) - 1));
    return c;
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("popcnt"))) int64_t and_count_hw(const uint64_t* r, const uint64_t* x, uint64_t nb) {
    const uint64_t full = nb / 64, rest = nb % 64;
    int64_t c = 0;
    for (uint64_t q = 0; q < full; ++q) c += __builtin_popcountll(r[q] & x[q]);
    if (rest) c += __builtin_popcountll(r[full] & x[full] & ((uint64_t{1} << rest) - 1));
    return c;
}
#endif
// Worth the thread pool from n ~ 4096 (a pass is ~n^2 / 64 word operations).
inline bool bit_count_parallel(const BitRows& b) { return b.rows * b.cols >= (uint64_t{1} << 24); }

void bit_count_times(const BitRows& b, bool transposed, const uint64_t* x, uint64_t nx, int64_t* y) {
    const uint64_t xwords = (nx + 63) / 64;
    if (!transposed) {
        // Rows of a triangle start at column first(i): x shifted by each of the 64 offsets
        // (n words in all), so every row reads aligned words.
        std::vector<uint64_t> shifted;
        if (b.tri) {
            shifted.resize(64 * xwords);
            for (uint64_t k = 0; k < 64; ++k)
                for (uint64_t w = 0; w < xwords; ++w) shifted[k * xwords + w] = bits_at(x, xwords, w * 64 + k);
        }
        auto count = and_count_sw;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (cpu_has_popcnt()) count = and_count_hw;
#endif
        auto one_row = [&](size_t i) {
            const uint64_t f = b.first(i);
            const uint64_t* xs = b.tri ? shifted.data() + (f % 64) * xwords + f / 64 : x;
            y[i] = count(b.words(i), xs, b.nbits(i));
        };
        if (bit_count_parallel(b)) ParallelFor(0, b.rows, one_row);
        else for (uint64_t i = 0; i < b.rows; ++i) one_row(i);
        return;
    }
    // Output words [c0, c1) (columns 64 c0 ..): the selected rows' words that reach them added into
    // bit-sliced counters (plane k holds bit k of every column's count; adding is a carry chain,
    // about two word operations), rows in order. Blocks of words are independent (parallel
    // without a merge).
    const uint64_t ny = b.cols, ywords = (ny + 63) / 64, rows = std::min<uint64_t>(b.rows, nx);
    const uint64_t planes = std::max<uint64_t>(4, static_cast<uint64_t>(std::bit_width(rows)));
    std::vector<uint64_t> sel;  // the selected rows
    for (uint64_t i = 0; i < rows; ++i)
        if ((x[i / 64] >> (i % 64)) & 1) sel.push_back(i);
    const bool par = bit_count_parallel(b) && ywords >= 32;
    const uint64_t block = par ? (ywords + 31) / 32 : ywords;
    // Rows are taken eight at a time through a carry-save adder tree (Harley-Seal: ones, twos,
    // fours per word; only the eights ripple into the counters), since a ripple per row runs as
    // deep as the deepest of 64 lanes (~7 levels).
    auto one_block = [&](size_t blk) {
        const uint64_t c0 = blk * block, c1 = std::min(ywords, c0 + block), width = c1 - c0;
        if (width == 0) return;
        std::vector<uint64_t> p(planes * width, 0);  // plane k of word c at p[(c - c0) * planes + k]
        std::vector<uint64_t> ones(width, 0), twos(width, 0), fours(width, 0);
        auto ripple = [&](uint64_t c, uint64_t w, uint64_t k) {  // add w at level k
            uint64_t* pc = p.data() + (c - c0) * planes;
            for (; w && k < planes; ++k) {
                const uint64_t carry = pc[k] & w;
                pc[k] ^= w;
                w = carry;
            }
        };
        // Row i's word reaching output word c: its word c - first / 64 shifted up by first % 64,
        // with the top bits of the word before (disjoint bits: one word).
        auto reach = [&](uint64_t i, uint64_t c) -> uint64_t {
            const uint64_t nb = b.nbits(i), f = b.first(i), s = f % 64, rc = f / 64;
            if (c < rc) return 0;
            const uint64_t q = c - rc, nw = (nb + 63) / 64;
            const uint64_t* r = b.words(i);
            auto word = [&](uint64_t t) {
                uint64_t w = r[t];
                if (nb - t * 64 < 64) w &= (uint64_t{1} << (nb - t * 64)) - 1;
                return w;
            };
            uint64_t w = q < nw ? word(q) << s : 0;
            if (s && q >= 1 && q - 1 < nw) w |= word(q - 1) >> (64 - s);
            return w;
        };
        auto csa = [](uint64_t& h, uint64_t& l, uint64_t a, uint64_t b2, uint64_t c) {
            const uint64_t u = a ^ b2;
            h = (a & b2) | (u & c);
            l = u ^ c;
        };
        const size_t groups = sel.size() / 8;
        for (size_t g = 0; g < groups; ++g) {
            const uint64_t* rows8 = sel.data() + 8 * g;
            for (uint64_t c = c0; c < c1; ++c) {
                const uint64_t k = c - c0;
                uint64_t d[8];
                for (int t = 0; t < 8; ++t) d[t] = reach(rows8[t], c);
                uint64_t twosA, twosB, foursA, foursB, eights;
                csa(twosA, ones[k], ones[k], d[0], d[1]);
                csa(twosB, ones[k], ones[k], d[2], d[3]);
                csa(foursA, twos[k], twos[k], twosA, twosB);
                csa(twosA, ones[k], ones[k], d[4], d[5]);
                csa(twosB, ones[k], ones[k], d[6], d[7]);
                csa(foursB, twos[k], twos[k], twosA, twosB);
                csa(eights, fours[k], fours[k], foursA, foursB);
                ripple(c, eights, 3);
            }
        }
        for (size_t t = 8 * groups; t < sel.size(); ++t)
            for (uint64_t c = c0; c < c1; ++c) ripple(c, reach(sel[t], c), 0);
        for (uint64_t c = c0; c < c1; ++c) {
            const uint64_t k = c - c0;
            ripple(c, ones[k], 0);
            ripple(c, twos[k], 1);
            ripple(c, fours[k], 2);
            const uint64_t j0 = c * 64, j1 = std::min(ny, j0 + 64);
            for (uint64_t j = j0; j < j1; ++j) y[j] = 0;
            const uint64_t* pc = p.data() + k * planes;
            for (uint64_t lv = 0; lv < planes; ++lv)
                for (uint64_t w = pc[lv]; w; w &= w - 1) {
                    const uint64_t j = j0 + static_cast<uint64_t>(std::countr_zero(w));
                    if (j < j1) y[j] += int64_t{1} << lv;
                }
        }
    };
    const uint64_t blocks = (ywords + block - 1) / std::max<uint64_t>(block, 1);
    if (par) ParallelFor(0, blocks, one_block);
    else for (uint64_t blk = 0; blk < blocks; ++blk) one_block(blk);
}

// bit_times for int64 x summed exactly in 128 bits, one thread, set bits visited one by one; raises
// when a result does not fit int64. For the rare product whose checked int64 partial sums left
// int64 (bit_matvec).
void bit_times_exact(const BitRows& b, bool transposed, const int64_t* x, int64_t* y) {
    const uint64_t ny = transposed ? b.cols : b.rows;
    std::vector<int128> sums(ny, int128(0));
    for (uint64_t i = 0; i < b.rows; ++i) {
        const uint64_t* w = b.words(i);
        const uint64_t nb = b.nbits(i), f = b.first(i);
        for (uint64_t q = 0; q * 64 < nb; ++q) {
            uint64_t bits = w[q];
            if (nb - q * 64 < 64) bits &= (uint64_t{1} << (nb - q * 64)) - 1;
            while (bits) {
                const uint64_t j = f + q * 64 + static_cast<uint64_t>(std::countr_zero(bits));
                if (transposed) sums[j] += int128(x[i]);
                else sums[i] += int128(x[j]);
                bits &= bits - 1;
            }
        }
    }
    for (uint64_t k = 0; k < ny; ++k) {
        if (sums[k] < int128((std::numeric_limits<int64_t>::min)()) || sums[k] > int128((std::numeric_limits<int64_t>::max)())) {
            throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
        }
        y[k] = static_cast<int64_t>(sums[k]);
    }
}

// Kernel contract: a bit matrix (DenseMatrix<bool> / TriangularMatrix<bool>, either
// orientation, not a window, view scalar 1), a real vector, and a DenseVector<R> result with R
// int8..int64, uint8..uint32, float32 or float64. Integers sum exactly in int64 and raise when
// the sum does not fit R; floats sum in double.
template <typename R>
bool bit_matvec(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    auto* out = dynamic_cast<DenseVector<R>*>(&result);
    if (!out || m.is_subview() || m.get_scalar() != std::complex<double>(1.0, 0.0)) return false;
    const auto b = bit_rows(m);
    if (!b) return false;
    const bool tr = m.is_transposed();
    const uint64_t nx = tr ? b->rows : b->cols, ny = tr ? b->cols : b->rows;
    R* y = out->data();
    if constexpr (std::is_integral_v<R>) {
        std::vector<int64_t> acc(ny);
        const auto* xb = dynamic_cast<const DenseVector<bool>*>(&v);
        if (xb && v.get_scalar() == std::complex<double>(1.0, 0.0) && v.size() == nx) {
            bit_count_times(*b, tr, xb->data(), nx, acc.data());  // counts: at most nx, no overflow
        } else {
            std::vector<int64_t> x(nx);
            if (!read_rows(*as_row_matrix(v), 0, 1, x.data())) return false;
            uint64_t maxabs = 0;
            for (int64_t e : x) maxabs = std::max<uint64_t>(maxabs, e < 0 ? uint64_t(0) - uint64_t(e) : uint64_t(e));
            const bool exact = nx == 0 || maxabs <= static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) / nx;
            if (exact) {
                bit_times<false>(*b, tr, x.data(), acc.data());
            } else {
                // Checked int64 sums; a partial sum past int64 does not mean the result is (VERIFY
                // 65: [0, M, M, -M] gives M), so that product is summed again in 128 bits.
                try {
                    bit_times<true>(*b, tr, x.data(), acc.data());
                } catch (const std::overflow_error&) {
                    bit_times_exact(*b, tr, x.data(), acc.data());
                }
            }
        }
        for (uint64_t i = 0; i < ny; ++i) {
            if (acc[i] < static_cast<int64_t>((std::numeric_limits<R>::min)()) ||
                acc[i] > static_cast<int64_t>((std::numeric_limits<R>::max)())) {
                throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
            }
            y[i] = static_cast<R>(acc[i]);
        }
    } else {
        std::vector<double> x(nx), acc(ny);
        if (!read_rows(*as_row_matrix(v), 0, 1, x.data())) return false;
        bit_times<false>(*b, tr, x.data(), acc.data());
        for (uint64_t i = 0; i < ny; ++i) y[i] = static_cast<R>(acc[i]);
    }
    out->set_scalar(1.0);
    debug_trace::set_last("cpu.matvec.bit");
    return true;
}
}  // namespace

// Kernel contracts: (1) a lazy closure C +- C^T over causal bits (LAZY.md L2b), a real factor
// below 2^30, a real vector, a DenseVector<double> result: a gather and a scatter over the
// bits, nothing materialized. (2) A bit matrix with a real vector (bit_matvec). (3) A
// structured float64 / complex128 product (below). Every other matrix-vector product is matmul
// (the matvec entry, math/LinearAlgebra.cpp).
namespace {
// One ?gemv for a dense float / complex matrix view (CpuSolver::dense_gemv). The storage S is
// row-major base_rows x base_cols; the logical matrix is factor * op(S) with op one of S, S^T,
// conj(S) (the column-major reading of S is S^T, whose conjugate transpose is conj(S)), S^H.
template <typename T>
bool gemv_t(const MatrixBase& m, const VectorBase& v, VectorBase& out) {
    auto* M = dynamic_cast<const DenseMatrix<T>*>(&m);
    auto* X = dynamic_cast<const DenseVector<T>*>(&v);
    auto* Y = dynamic_cast<DenseVector<T>*>(&out);
    if (!M || !X || !Y) return false;
    constexpr bool kComplex = is_std_complex_v<T>;
    const bool conj = kComplex && m.is_conjugated();
    if (m.is_subview() || (kComplex && v.is_conjugated()) || Y->size() != m.rows() || X->size() != m.cols())
        throw std::logic_error("dense_gemv: contract violated (window, conjugated vector or sizes)");
    // The one view rule (ViewValue.hpp): value = conj?(raw * s), so conj(raw) * conj(s).
    std::complex<double> alpha = m.get_scalar();
    if (conj) alpha = std::conj(alpha);
    alpha *= v.get_scalar();
    if (!kComplex && alpha.imag() != 0.0) throw std::logic_error("dense_gemv: complex factor on real storage");
    const blas_int r = static_cast<blas_int>(m.base_rows()), c = static_cast<blas_int>(m.base_cols());
    const T* a = M->data();
    const T* x = X->data();
    T* y = Y->data();
    const bool tr = m.is_transposed();
    const CBLAS_ORDER order = (conj && !tr) ? CblasColMajor : CblasRowMajor;
    const CBLAS_TRANSPOSE op = conj ? CblasConjTrans : (tr ? CblasTrans : CblasNoTrans);
    const blas_int rows = (conj && !tr) ? c : r, cols = (conj && !tr) ? r : c;  // of the stored matrix in `order`
    // The leading dimension is at least 1: a matrix of no columns (lda 0) made OpenBLAS print
    // "On entry to DGEMV parameter number 6 had an illegal value" (VERIFY 72); y is then 0.
    const blas_int ld = std::max<blas_int>(c, 1);
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemv(order, op, rows, cols, alpha.real(), a, ld, x, 1, 0.0, y, 1);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemv(order, op, rows, cols, static_cast<float>(alpha.real()), a, ld, x, 1, 0.0f, y, 1);
    } else {
        const T al(alpha), zero(0);
        if constexpr (std::is_same_v<T, std::complex<double>>) cblas_zgemv(order, op, rows, cols, &al, a, ld, x, 1, &zero, y, 1);
        else cblas_cgemv(order, op, rows, cols, &al, a, ld, x, 1, &zero, y, 1);
    }
    Y->set_scalar(1.0);
    debug_trace::set_last("cpu.matvec.gemv");
    return true;
}
}  // namespace

bool CpuSolver::dense_gemv(const MatrixBase& m, const VectorBase& v, VectorBase& out) {
    require_blas_dims({m.rows(), m.cols()}, "matrix-vector product");
    return gemv_t<double>(m, v, out) || gemv_t<float>(m, v, out) || gemv_t<std::complex<double>>(m, v, out) ||
           gemv_t<std::complex<float>>(m, v, out);
}

// One stored row of half precision values (float16, or complex32 as re / im pairs) times x
// (planar xr / xi; xi unused when real): the row converted 256 elements at a time into an L1
// buffer and dotted at once, accumulated in float (the float32 / complex64 gemv this replaced,
// over a converted copy). The AVX2 copy converts with F16C (vcvtph2ps), chosen at run time.
template <bool kC>
void half_row_dot(const uint16_t* h, uint64_t cols, const float* xr, const float* xi, float* out) {
    constexpr uint64_t kW = kC ? 2 : 1, kChunk = 256;
    float buf[kChunk * kW];
    float sr = 0.0f, si = 0.0f;
    for (uint64_t j0 = 0; j0 < cols; j0 += kChunk) {
        const uint64_t len = std::min(kChunk, cols - j0);
        for (uint64_t k = 0; k < len * kW; ++k) buf[k] = detail::half_bits_to_float(h[j0 * kW + k]);
        if constexpr (kC) {
#pragma omp simd reduction(+ : sr, si)
            for (uint64_t k = 0; k < len; ++k) {
                const float ar = buf[2 * k], ai = buf[2 * k + 1], br = xr[j0 + k], bi = xi[j0 + k];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
        } else {
#pragma omp simd reduction(+ : sr)
            for (uint64_t k = 0; k < len; ++k) sr += buf[k] * xr[j0 + k];
        }
    }
    out[0] = sr;
    out[1] = si;
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define PYCAUSET_HAS_F16C_ROWS 1
template <bool kC>
__attribute__((target("avx2,fma,f16c"))) void half_row_dot_f16c(const uint16_t* h, uint64_t cols, const float* xr,
                                                                  const float* xi, float* out) {
    constexpr uint64_t kW = kC ? 2 : 1, kChunk = 256;
    alignas(32) float buf[kChunk * kW];
    float sr = 0.0f, si = 0.0f;
    for (uint64_t j0 = 0; j0 < cols; j0 += kChunk) {
        const uint64_t len = std::min(kChunk, cols - j0), n = len * kW;
        uint64_t k = 0;
        for (; k + 8 <= n; k += 8)
            _mm256_store_ps(buf + k, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + j0 * kW + k))));
        for (; k < n; ++k) buf[k] = detail::half_bits_to_float(h[j0 * kW + k]);
        if constexpr (kC) {
#pragma omp simd reduction(+ : sr, si)
            for (uint64_t q = 0; q < len; ++q) {
                const float ar = buf[2 * q], ai = buf[2 * q + 1], br = xr[j0 + q], bi = xi[j0 + q];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
        } else {
#pragma omp simd reduction(+ : sr)
            for (uint64_t q = 0; q < len; ++q) sr += buf[q] * xr[j0 + q];
        }
    }
    out[0] = sr;
    out[1] = si;
}
// complex32 row times x with the halves left interleaved: xrr / xii hold each x_k's real /
// imaginary part twice (re, re), so one product per 8 floats per stream, no de-interleaving
// (the planar loop above permuted every step: 0.45 ns an element on one thread). With
// A = sum h * xrr = (ar br, ai br, ...) and B = sum h * xii = (ar bi, ai bi, ...): the real part
// is A's even lanes minus B's odd lanes, the imaginary part A's odd plus B's even.
__attribute__((target("avx2,fma,f16c"))) void half_row_dot_c_f16c(const uint16_t* h, uint64_t cols, const float* xrr,
                                                                    const float* xii, float* out) {
    const uint64_t n = 2 * cols;
    __m256 a1 = _mm256_setzero_ps(), a2 = a1, b1 = a1, b2 = a1;
    uint64_t k = 0;
    for (; k + 16 <= n; k += 16) {
        const __m256 h0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + k)));
        const __m256 h1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + k + 8)));
        a1 = _mm256_fmadd_ps(h0, _mm256_loadu_ps(xrr + k), a1);
        b1 = _mm256_fmadd_ps(h0, _mm256_loadu_ps(xii + k), b1);
        a2 = _mm256_fmadd_ps(h1, _mm256_loadu_ps(xrr + k + 8), a2);
        b2 = _mm256_fmadd_ps(h1, _mm256_loadu_ps(xii + k + 8), b2);
    }
    alignas(32) float A[8], B[8];
    _mm256_store_ps(A, _mm256_add_ps(a1, a2));
    _mm256_store_ps(B, _mm256_add_ps(b1, b2));
    float sr = 0.0f, si = 0.0f;
    for (int q = 0; q < 8; q += 2) {
        sr += A[q] - B[q + 1];
        si += A[q + 1] + B[q];
    }
    for (; k < n; k += 2) {
        const float ar = detail::half_bits_to_float(h[k]), ai = detail::half_bits_to_float(h[k + 1]);
        sr += ar * xrr[k] - ai * xii[k];
        si += ar * xii[k] + ai * xrr[k];
    }
    out[0] = sr;
    out[1] = si;
}
// y[j] = sum_i S[i][j] x_i over stored rows i in [0, srows) and columns [j0, j1) of a dense
// half-precision storage S (row stride scols elements), accumulated in float into y (kW floats
// per element, complex interleaved). The transposed product (v @ A of a plain dense A) by
// column blocks: each block's accumulator stays in L1, every stored row is read once over the
// blocks, and no reduction across tasks (it gathered columns through a transposing copy: v @ A
// of complex32 at n = 1024 0.59 ms, NumPy's complex64 0.10). x: planar xr / xi.
template <bool kC>
__attribute__((target("avx2,fma,f16c"))) void half_columns_f16c(const uint16_t* S, uint64_t srows, uint64_t scols,
                                                                 uint64_t j0, uint64_t j1, const float* xr,
                                                                 const float* xi, float* y) {
    constexpr uint64_t kW = kC ? 2 : 1;
    const uint64_t n = (j1 - j0) * kW;
    for (uint64_t k = 0; k < n; ++k) y[k] = 0.0f;
    for (uint64_t i = 0; i < srows; ++i) {
        const uint16_t* h = S + (i * scols + j0) * kW;
        const __m256 vr = _mm256_set1_ps(xr[i]);
        const __m256 vi = kC ? _mm256_setr_ps(-xi[i], xi[i], -xi[i], xi[i], -xi[i], xi[i], -xi[i], xi[i]) : vr;
        uint64_t k = 0;
        for (; k + 8 <= n; k += 8) {
            const __m256 a = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + k)));
            __m256 acc = _mm256_fmadd_ps(a, vr, _mm256_loadu_ps(y + k));
            if constexpr (kC) acc = _mm256_fmadd_ps(_mm256_permute_ps(a, 0xB1), vi, acc);  // (ai, ar) * (-bi, bi)
            _mm256_storeu_ps(y + k, acc);
        }
        for (; k < n; k += kW) {
            const float ar = detail::half_bits_to_float(h[k]);
            if constexpr (kC) {
                const float ai = detail::half_bits_to_float(h[k + 1]);
                y[k] += ar * xr[i] - ai * xi[i];
                y[k + 1] += ai * xr[i] + ar * xi[i];
            } else {
                y[k] += ar * xr[i];
            }
        }
    }
}
#endif
template <bool kC>
auto pick_half_row_dot() -> void (*)(const uint16_t*, uint64_t, const float*, const float*, float*) {
#ifdef PYCAUSET_HAS_F16C_ROWS
    if (cpu_has_avx2_f16c()) return half_row_dot_f16c<kC>;
#endif
    return half_row_dot<kC>;
}

// Half-precision storage (float16 / complex32; the entry's half rule), any class the bulk
// reader reads: tiles of stored rows (transposition and mirror applied: raw_rows), each row
// converted and dotted with x in L1 (half_row_dot), then the view. An element is conj(raw * s)
// when conjugated, else raw * s (ViewValue.hpp): y = conj(s) conj(R conj(x)), or s (R x). Tiles
// of at most 8K elements: their buffers come back from the heap, not fresh pages. The blocked
// complex128 reader ran complex32 at n = 1024 in 5-14 ms (NumPy's complex64 0.08).
// (Function templates, not lambdas nested in generic lambdas: CLAUDE.md's MSVC rule.)
template <typename In, typename M>
bool half_matvec_rows(const M& typed, uint64_t rows, uint64_t cols, const std::vector<float>& xr,
                      const std::vector<float>& xi, std::complex<double> sv, bool cj,
                      std::conditional_t<std::is_same_v<In, complex_half>, std::complex<double>, double>* y) {
    constexpr bool kC = std::is_same_v<In, complex_half>;
    auto dot = pick_half_row_dot<kC>();
    // complex32 on F16C: the interleaved kernel over x duplicated per part (above).
    std::vector<float> xrr, xii;
#ifdef PYCAUSET_HAS_F16C_ROWS
    if (kC && cpu_has_avx2_f16c()) {
        xrr.resize(2 * cols);
        xii.resize(2 * cols);
        for (uint64_t k = 0; k < cols; ++k) {
            xrr[2 * k] = xrr[2 * k + 1] = xr[k];
            xii[2 * k] = xii[2 * k + 1] = xi[k];
        }
        dot = half_row_dot_c_f16c;
    }
#endif
    const float* dx = xrr.empty() ? xr.data() : xrr.data();
    const float* dy = xii.empty() ? xi.data() : xii.data();
    const uint64_t tr = std::clamp<uint64_t>((uint64_t{1} << 13) / std::max<uint64_t>(cols, 1), 1, 64);
    const uint64_t blocks = (rows + tr - 1) / tr;
    std::atomic<bool> ok{true};
    // A plain dense matrix (no window: the entry's rule) is dotted in place, row by row; other
    // classes copy a tile of stored rows first (raw_rows applies transposition and mirrors).
    const In* in_place = nullptr;
    if constexpr (std::is_same_v<M, DenseMatrix<In>>) {
        if (!typed.is_transposed()) in_place = typed.data();
#ifdef PYCAUSET_HAS_F16C_ROWS
        // Transposed (v @ A): the stored rows scaled into column blocks (half_columns_f16c), at
        // least 32 blocks (ParallelFor runs fewer inline) of whole AVX vectors where it can.
        if (typed.is_transposed() && cpu_has_avx2_f16c()) {
            constexpr uint64_t kW = kC ? 2 : 1;
            const auto* S = reinterpret_cast<const uint16_t*>(typed.data());
            const uint64_t w = std::max<uint64_t>(8, ((rows + 31) / 32 + 7) / 8 * 8);
            ParallelForRange(0, rows, [&](size_t j0, size_t j1) {
                std::vector<float> acc((j1 - j0) * kW);
                half_columns_f16c<kC>(S, cols, rows, j0, j1, xr.data(), kC ? xi.data() : xr.data(), acc.data());
                for (uint64_t j = j0; j < j1; ++j) {
                    if constexpr (kC) {
                        const std::complex<double> raw_y(acc[2 * (j - j0)], acc[2 * (j - j0) + 1]);
                        y[j] = cj ? std::conj(sv) * std::conj(raw_y) : sv * raw_y;
                    } else {
                        y[j] = sv.real() * static_cast<double>(acc[j - j0]);
                    }
                }
            }, w);
            return true;
        }
#endif
    }
    ParallelFor(0, blocks, [&](size_t blk) {
        const uint64_t i0 = blk * tr, i1 = std::min(rows, i0 + tr);
        std::unique_ptr<In[]> raw;
        const uint16_t* hb;
        if (in_place) {
            hb = reinterpret_cast<const uint16_t*>(in_place + i0 * cols);
        } else {
            raw.reset(new In[(i1 - i0) * cols]);
            if (!raw_rows<In>(typed, i0, i1, raw.get())) {
                ok = false;
                return;
            }
            hb = reinterpret_cast<const uint16_t*>(raw.get());
        }
        for (uint64_t i = i0; i < i1; ++i) {
            float d[2];
            dot(hb + (i - i0) * cols * (kC ? 2 : 1), cols, dx, dy, d);
            if constexpr (kC) {
                const std::complex<double> raw_y(d[0], d[1]);
                y[i] = cj ? std::conj(sv) * std::conj(raw_y) : sv * raw_y;
            } else {
                y[i] = sv.real() * static_cast<double>(d[0]);
            }
        }
    });
    return ok;
}

template <typename In>
bool half_matvec(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    constexpr bool kC = std::is_same_v<In, complex_half>;
    using Wd = std::conditional_t<kC, std::complex<double>, double>;
    auto* out = dynamic_cast<DenseVector<Wd>*>(&result);
    if (!out || m.is_subview() || m.get_data_type() != (kC ? DataType::COMPLEX_FLOAT16 : DataType::FLOAT16)) return false;
    // The rows are dotted in float: right for a half-precision result (a vector of bool, 8-bit
    // integers or half precision). A wider vector (float64, 32 / 64-bit integers) makes the result
    // float64 / complex128, and its values float would round (2^24 + 1 became 2^24): the blocked
    // reader below computes those in double.
    const DataType vt = v.get_data_type();
    if (vt != DataType::BIT && vt != DataType::INT8 && vt != DataType::UINT8 && vt != DataType::FLOAT16 &&
        vt != DataType::COMPLEX_FLOAT16)
        return false;
    const std::complex<double> sv = m.get_scalar();
    const bool cj = kC && m.is_conjugated();
    if (!kC && sv.imag() != 0.0) return false;
    const uint64_t rows = m.rows(), cols = m.cols();
    std::vector<Wd> xw(cols);
    if (!read_rows(*as_row_matrix(v), 0, 1, xw.data())) return false;
    std::vector<float> xr(cols), xi(kC ? cols : 0);
    for (uint64_t k = 0; k < cols; ++k) {
        if constexpr (kC) {
            const std::complex<float> z(cj ? std::conj(xw[k]) : xw[k]);
            xr[k] = z.real();
            xi[k] = z.imag();
        } else {
            xr[k] = static_cast<float>(xw[k]);
        }
    }
    bool readable = false, ok = true;
    visit_matrix(m, [&](const auto& typed) {
        if constexpr (has_raw_rows_v<In, std::decay_t<decltype(typed)>>) {
            readable = true;
            ok = half_matvec_rows<In>(typed, rows, cols, xr, xi, sv, cj, out->data());
        }
    });
    if (!readable) return false;
    if (!ok) throw std::logic_error("matrix_vector_multiply: half storage the bulk reader reads, not a tile");
    out->set_scalar(1.0);
    debug_trace::set_last(kC ? "cpu.matvec.half_c32" : "cpu.matvec.half_f16");
    return true;
}

// Kernel contract (the block product of the iterative eigensolver, matrix_block_multiply): an
// unmaterialized BitClosureMatrix k (C +- C^T) with no window, a real bit_unit k below 2^30 and at
// least kRowPassCols columns (from there matrix_vector_multiply runs the row pass), x n x w
// row-major float64 with every value finite, w one of 4, 8, 16. Writes y (n x w, row-major) =
// k (C x +- C^T x) from one pass over the bits: column c of y is the closure's
// matrix_vector_multiply of x's column c, bit for bit (the same row pass, its range boundaries
// fixed by the matrix). False outside the contract (the caller multiplies column by column).
bool CpuSolver::closure_block_ok(const MatrixBase& m) {
    const auto* cl = dynamic_cast<const BitClosureMatrix*>(&m);
    if (!cl || cl->is_materialized() || m.is_subview() || m.rows() != m.cols()) return false;
    const std::optional<double> unit = cl->bit_unit();
    if (!unit || !(std::abs(*unit) < 1073741824.0)) return false;
    const auto b = bit_rows(cl->bits());
    return b && bit_parallel(*b) && b->cols >= kRowPassCols && b->rows == m.rows();
}

bool CpuSolver::closure_block_multiply(const MatrixBase& m, const double* x, uint64_t w, double* y) {
    if ((w != 4 && w != 8 && w != 16) || !closure_block_ok(m)) return false;
    const auto* cl = dynamic_cast<const BitClosureMatrix*>(&m);
    const std::optional<double> unit = cl->bit_unit();
    const auto b = bit_rows(cl->bits());
    const uint64_t n = m.rows();
    for (uint64_t i = 0; i < n * w; ++i)
        if (!std::isfinite(x[i])) return false;
    const double k = *unit, sg = static_cast<double>(cl->sign());
    std::vector<double> up(n * w), down(n * w);
    bit_rows_pass<false, double, true, true>(*b, x, up.data(), down.data(), w);
    ParallelForRange(0, n * w, [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) y[i] = k * (up[i] + sg * down[i]);
    });
    debug_trace::set_last("cpu.matvec.bit_closure_block");
    return true;
}

namespace {
// A diagonal matrix of any dtype and view times x into a float64 / complex128 result: d_i x_i from
// the diagonal's values (read_diagonal applies the view) and x's, O(n). Mixed dtypes (an int64,
// bool or float16 diagonal times a float64 vector, a real one times a complex vector) missed the
// typed diagonal route and read n rows of n elements each (16000: 150-450 ms, NumPy's d * x
// 0.02). A real diagonal scales a complex x's parts, as a structural zero leaves the other rows:
// the complex product added 0 * inf from the diagonal's imaginary zero. False when the reader
// does not read the operand (a window): the caller goes on to the general routes.
template <typename W>
bool diagonal_matvec_wide(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    auto* out = dynamic_cast<DenseVector<W>*>(&result);
    const uint64_t n = m.rows();
    if (!out || m.get_structure() != Structure::DIAGONAL || n != m.cols() || out->size() != n) return false;
    const core::PoolScratch<W> xs(n);
    if (!read_rows(*as_row_matrix(v), 0, 1, xs.get())) return false;
    const W* x = xs.get();
    W* y = out->data();
    const bool real_d = !is_complex_dtype(m.get_data_type()) && m.get_scalar().imag() == 0.0;
    if (real_d || !is_std_complex_v<W>) {
        const core::PoolScratch<double> ds(n);
        if (!read_diagonal(m, ds.get())) return false;
        const double* d = ds.get();
        for (uint64_t i = 0; i < n; ++i) y[i] = d[i] * x[i];
    } else {
        const core::PoolScratch<std::complex<double>> ds(n);
        if (!read_diagonal(m, ds.get())) return false;
        const std::complex<double>* d = ds.get();
        if constexpr (is_std_complex_v<W>)
            for (uint64_t i = 0; i < n; ++i) y[i] = d[i] * x[i];
    }
    out->set_scalar(1.0);
    debug_trace::set_last(is_std_complex_v<W> ? "cpu.matvec.diagonal_c128" : "cpu.matvec.diagonal_f64");
    return true;
}
}  // namespace

void CpuSolver::matrix_vector_multiply(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    const uint64_t rows = m.rows();
    require_blas_dims({m.rows(), m.cols()}, "matrix-vector product");
    if (auto* cl = dynamic_cast<const BitClosureMatrix*>(&m); cl && !cl->is_materialized()) {
        auto* out = dynamic_cast<DenseVector<double>*>(&result);
        const std::optional<double> unit = cl->bit_unit();
        const double k = unit.value_or(0.0);
        if (out && unit && std::abs(k) < 1073741824.0 &&
            v.get_data_type() != DataType::COMPLEX_FLOAT16 && v.get_data_type() != DataType::COMPLEX_FLOAT32 &&
            v.get_data_type() != DataType::COMPLEX_FLOAT64) {
            debug_trace::set_last("cpu.matvec.bit_closure");
            const auto b = bit_rows(cl->bits());
            const double sg = static_cast<double>(cl->sign());
            const uint64_t n = rows;
            std::vector<double> x(n);
            // The typed reader (the atlas flagged the per-element accessor as a generic path).
            if (!read_rows(*as_row_matrix(v), 0, 1, x.data()))
                for (uint64_t j = 0; j < n; ++j) x[j] = v.get_element_as_double(j);
            std::vector<double> up(n), down(n);
            // C x and C^T x from one pass over the bits (two passes read a file-backed C twice).
            if (bit_parallel(*b) && b->cols >= kRowPassCols) {
                bit_rows_pass<false, double, true, true>(*b, x.data(), up.data(), down.data(), 1);
            } else {
                bit_gather<false>(*b, x.data(), up.data());
                bit_scatter<false>(*b, x.data(), down.data());
            }
            double* y = out->data();
            for (uint64_t i = 0; i < n; ++i) y[i] = k * (up[i] + sg * down[i]);
            out->set_scalar(1.0);
            return;
        }
    }
    // A cast view k * C (either orientation): L * (C x) or L * (C^T x) over the bits, L the
    // value of a set bit, when a clear bit reads 0, plus D x for a diagonal shift D (C + I;
    // LAZY.md L1 / L2; through the structured block reader it unpacked every bit and ran 14x
    // slower than the eager packed product).
    if (auto* out = dynamic_cast<DenseVector<double>*>(&result)) {
        struct Unit { double L, D; const TriangularMatrix<bool>* bits; };
        auto unit = [&]() -> std::optional<Unit> {
            auto from = [&](const auto* k) -> std::optional<Unit> {
                if (!k || k->is_materialized() || k->is_subview() || m.get_scalar().imag() != 0.0 || k->zero() != 0) return std::nullopt;
                const double L = view_value(k->one(), m.get_scalar(), false).real();
                const double D = k->diag() ? view_value(*k->diag(), m.get_scalar(), false).real() : 0.0;
                if (!std::isfinite(L) || !std::isfinite(D)) return std::nullopt;
                return Unit{L, D, &k->bits()};
            };
            if (auto r = from(dynamic_cast<const BitScaledMatrix<double>*>(&m))) return r;
            return with_int_cells<BitScaledMatrix>(m, from);
        };
        const DataType vt = v.get_data_type();
        const bool real_v = vt != DataType::COMPLEX_FLOAT16 && vt != DataType::COMPLEX_FLOAT32 && vt != DataType::COMPLEX_FLOAT64;
        if (const auto u = real_v ? unit() : std::nullopt) {
            const auto b = bit_rows(*u->bits);
            const bool tr = m.is_transposed();
            const uint64_t nx = tr ? b->rows : b->cols, ny = tr ? b->cols : b->rows;
            std::vector<double> x(nx), acc(ny);
            if (read_rows(*as_row_matrix(v), 0, 1, x.data())) {
                debug_trace::set_last("cpu.matvec.bit_scaled");
                bit_times<false>(*b, tr, x.data(), acc.data());
                double* y = out->data();
                if (u->D != 0.0) for (uint64_t i = 0; i < ny; ++i) y[i] = u->L * acc[i] + u->D * x[i];
                else for (uint64_t i = 0; i < ny; ++i) y[i] = u->L * acc[i];
                out->set_scalar(1.0);
                return;
            }
        }
    }
    if (bit_matvec<double>(m, v, result) || bit_matvec<float>(m, v, result) || bit_matvec<int64_t>(m, v, result) ||
        bit_matvec<int32_t>(m, v, result) || bit_matvec<int16_t>(m, v, result) || bit_matvec<int8_t>(m, v, result) ||
        bit_matvec<uint32_t>(m, v, result) || bit_matvec<uint16_t>(m, v, result) || bit_matvec<uint8_t>(m, v, result)) {
        return;
    }
    // A structured (non-dense) matrix with a float64 / complex128 result: a block of rows at a
    // time through the typed row reader (every view rule), each block times x with BLAS gemv.
    // The general path wrote the whole n x n matrix out first (2-4 ms at n = 1024).
    auto blocked = [&](auto zero) -> bool {
        using W = decltype(zero);
        auto* out = dynamic_cast<DenseVector<W>*>(&result);
        if (!out) return false;
        const uint64_t cols = m.cols();
        std::vector<W> x(cols);
        if (!read_rows(*as_row_matrix(v), 0, 1, x.data())) return false;
        // Blocks of at most 8K elements: their buffers come back from the heap (a 32-row block of
        // a 1024-column float64 matrix is 256 KB, past malloc's mmap threshold: fresh pages, 8 MB
        // of page faults per product), and at least 32 of them where there are rows
        // (ParallelFor runs fewer inline).
        const uint64_t kRows = std::clamp<uint64_t>(std::min<uint64_t>(rows / 32, (uint64_t{1} << 13) / std::max<uint64_t>(cols, 1)), 1, 64);
        std::vector<W> probe(std::min<uint64_t>(rows, 1) * cols);
        if (rows > 0 && !read_rows(m, 0, 1, probe.data())) return false;  // readable at all?
        W* y = out->data();
        const uint64_t blocks = (rows + kRows - 1) / kRows;
        std::atomic<bool> ok{true};
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kRows, i1 = std::min(rows, i0 + kRows);
            std::vector<W> buf((i1 - i0) * cols);
            if (!read_rows(m, i0, i1, buf.data())) { ok = false; return; }
            const int r = static_cast<int>(i1 - i0), c = static_cast<int>(cols), ld = std::max(c, 1);  // VERIFY 72
            if constexpr (std::is_same_v<W, double>) {
                cblas_dgemv(CblasRowMajor, CblasNoTrans, r, c, 1.0, buf.data(), ld, x.data(), 1, 0.0, y + i0, 1);
            } else {
                const W one(1.0), zero_c(0.0);
                cblas_zgemv(CblasRowMajor, CblasNoTrans, r, c, &one, buf.data(), ld, x.data(), 1, &zero_c, y + i0, 1);
            }
        });
        if (!ok) throw std::logic_error("matrix_vector_multiply: typed rows readable for the probe, not a block");
        out->set_scalar(1.0);
        debug_trace::set_last(std::is_same_v<W, double> ? "cpu.matvec.rows_f64" : "cpu.matvec.rows_c128");
        return true;
    };
    // Packed storage directly (float64 / complex128 elements, no scale, no conjugation, not a
    // window): a gather over each stored row (the upper triangle) and, for the mirrored
    // classes, a scatter of the same rows (the lower one, A_ji = mirror(A_ij)). Reads the n^2/2
    // stored elements once each; a transposed triangle is the scatter alone.
    auto packed = [&](auto zero) -> bool {
        using W = decltype(zero);
        auto* out = dynamic_cast<DenseVector<W>*>(&result);
        // The view: element = conj(raw * s) when conjugated, else raw * s (ViewValue.hpp), so
        // y = s * (A_raw x), or conj(s) * conj(A_raw conj(x)). Transposed mirrored classes are
        // often such views (A^T = -A, A^H = A), so they take this path too.
        const std::complex<double> sv = m.get_scalar();
        const bool cj = m.is_conjugated() && is_std_complex_v<W>;
        if (!out || m.is_subview() || (!is_std_complex_v<W> && sv.imag() != 0.0)) return false;
        const Structure st = m.get_structure();
        // Square packed classes only (x is read n long below; dense operands come here for the
        // blocked reader: a 4 x 6 one overran it).
        if (st == Structure::DENSE || rows != m.cols()) return false;
        const uint64_t n = rows;
        // x read in the wide type (the row reader's), then in W (float32 / complex64 results come
        // from operands float32 holds exactly: promotion widens anything else to 64 bits).
        using Wide = std::conditional_t<is_std_complex_v<W>, std::complex<double>, double>;
        auto finish = [&](W raw) -> W {  // the view applied to (A_raw x)_i
            if constexpr (is_std_complex_v<W>) return cj ? std::conj(W(sv)) * std::conj(raw) : W(sv) * raw;
            else return static_cast<W>(sv.real() * raw);
        };
        if (st == Structure::DIAGONAL) {
            // x read once into pooled scratch and the stored diagonal by pointer (two vector
            // copies of x and an accessor per element: 12-15 ms at n = 10^6, NumPy's d * x 1.1).
            auto* d = dynamic_cast<const DiagonalMatrix<W>*>(&m);
            if (!d) return false;
            const core::PoolScratch<Wide> xs(n);
            if (!read_rows(*as_row_matrix(v), 0, 1, xs.get())) return false;
            const Wide* xp = xs.get();
            const W* dd = d->data();
            W* y = out->data();
            for (uint64_t i = 0; i < n; ++i) {
                W xi = static_cast<W>(xp[i]);
                if constexpr (is_std_complex_v<W>) if (cj) xi = std::conj(xi);
                y[i] = finish(dd[i] * xi);
            }
            out->set_scalar(1.0);
            debug_trace::set_last("cpu.matvec.diagonal");
            return true;
        }
        std::vector<Wide> xw(n);
        if (!read_rows(*as_row_matrix(v), 0, 1, xw.data())) return false;
        std::vector<W> x(n);
        for (uint64_t k = 0; k < n; ++k) x[k] = static_cast<W>(xw[k]);
        if constexpr (is_std_complex_v<W>) if (cj) for (auto& e : x) e = std::conj(e);
        W* y = out->data();
        const TriangularMatrixBase* tri = nullptr;
        bool diag = true;
        if (auto* t = dynamic_cast<const TriangularMatrix<W>*>(&m)) { tri = t; diag = t->has_diagonal(); }
        else if (auto* sm = dynamic_cast<const SymmetricMatrix<W>*>(&m)) tri = sm;
        if (!tri) return false;
        const bool transposed = m.is_transposed();
        // Which parts: gather (A's upper rows times x), scatter (rows scattered into y), and the
        // mirror applied to the scattered values.
        bool gather = true, scatter = false, scatter_diag = false;
        int sign = 1;
        bool conj_scatter = false;
        if (st == Structure::TRIANGULAR) {
            if (transposed) { gather = false; scatter = true; scatter_diag = true; }
        } else if (st == Structure::SYMMETRIC) {
            scatter = true;
        } else if (st == Structure::ANTISYMMETRIC) {
            scatter = true; sign = -1;
        } else if constexpr (is_std_complex_v<W>) {
            if (transposed) return false;  // A^T is conj(A): the typed path
            if (st == Structure::HERMITIAN) { scatter = true; conj_scatter = true; }
            else if (st == Structure::SKEW_HERMITIAN) { scatter = true; conj_scatter = true; sign = -1; }
            else return false;
        } else {
            return false;
        }
        const char* base = static_cast<const char*>(m.require_mapper()->get_data());
        auto row = [&](uint64_t i) { return reinterpret_cast<const W*>(base + tri->get_row_offset(i)); };
        auto first = [&](uint64_t i) { return diag ? i : i + 1; };  // first stored column of row i
        // One pass over the stored rows: each chunk takes rows c, c + chunks, ... (rows shrink
        // with i, so interleaving balances the work), gathers row . x into acc[i] and scatters
        // the row into its own buffer; the buffers are summed at the end (no shared writes).
        std::vector<W> acc(n, W(0));
        std::vector<std::vector<W>> part;
        // One pass over the stored rows, four at a time (every packed layout: the symmetric family
        // gathers and scatters, an upper triangle gathers, a transposed one scatters with its
        // diagonal): each stored element read once for both halves, the reductions vectorized
        // with reassociation (omp simd), the inner loop's AVX2 copy chosen at run time; complex
        // in real arithmetic on the interleaved parts (std::complex's * is slow), the scatter
        // conjugated for the Hermitian kinds. Before: a BLAS dot per row and a separate scatter
        // (0.3x NumPy's gemv for real symmetric; complex Hermitian 0.62-0.73x at n = 4000).
        // Each chunk scatters into its own n-wide buffer, and the buffers are added in chunk
        // order, so the sums do not depend on which thread ran which chunk (tasks claiming any
        // free one of as many buffers as threads gave repeated products that differed in their
        // last bits, and eigvals_arnoldi results that differed from call to call). The chunk
        // count depends on n only: 32, the fewest ParallelFor runs in parallel (64 buffers cost
        // cache: n = 1024 float64 1.6x the time), the buffers at most 256 MB together; below
        // 4 MB of storage one chunk, as one thread is faster than waking the pool.
        auto fused_pass = [&](auto g_c, auto s_c) {
            constexpr bool G = decltype(g_c)::value, S = decltype(s_c)::value;
            const uint64_t quads = (n + 3) / 4;
            uint64_t qchunks = 1;
            if (double(n) * double(n) * sizeof(W) >= double(uint64_t{1} << 22)) {
                qchunks = std::min<uint64_t>(quads, 32);
                while (S && qchunks > 1 && double(qchunks) * double(n) * sizeof(W) > double(uint64_t{1} << 28)) qchunks /= 2;
            }
            part.assign(S ? qchunks : 0, {});
            using R = typename real_part_of<W>::type;
            const R cs = conj_scatter ? R(-1) : R(1);  // conj(a) flips a's imaginary part
            // (Parameters `auto`: MSVC mis-resolves a type of the enclosing generic lambdas in
            // nested ones.)
            auto cmul = [](auto a, auto b) {  // NumPy's plain product
                using V = decltype(a);
                if constexpr (is_std_complex_v<V>)
                    return V(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
                else return a * b;
            };
            auto mconj = [&](auto v) {
                using V = decltype(v);
                if constexpr (is_std_complex_v<V>) return V(v.real(), cs * v.imag());
                else return v;
            };
            ParallelFor(0, qchunks, [&](size_t c) {
                W* dq = nullptr;
                if constexpr (S) {
                    part[c].assign(n, W(0));
                    dq = part[c].data();
                }
                for (uint64_t q = c; q < quads; q += qchunks) {
                    const uint64_t i0 = 4 * q, i1 = std::min(n, i0 + 4);
                    // The corner among the group's own columns [i0, i1).
                    for (uint64_t r = i0; r < i1; ++r) {
                        const uint64_t c0 = first(r);
                        const W* rr = row(r);
                        for (uint64_t j = c0; j < i1; ++j) {
                            const W v = rr[j - c0];
                            if constexpr (G) acc[r] += cmul(v, x[j]);
                            if constexpr (S) if (j > r || (scatter_diag && j == r)) dq[j] += cmul(mconj(v), x[r]);
                        }
                    }
                    if (i1 >= n) continue;  // (only the last group can be short)
                    const uint64_t len = n - i1;
                    const W* pr[4];
                    W xq[4];
                    for (uint64_t q4 = 0; q4 < 4; ++q4) {
                        const uint64_t r = i0 + q4;
                        pr[q4] = row(r) + (i1 - first(r));  // its stored columns from i1 on
                        xq[q4] = x[r];
                    }
                    W a[4] = {W(0), W(0), W(0), W(0)};
                    if constexpr (is_std_complex_v<W>) {
                        static const auto f4 = pick_fused4_complex<R, G, S>();
                        const R xr4[4] = {xq[0].real(), xq[1].real(), xq[2].real(), xq[3].real()};
                        const R xi4[4] = {xq[0].imag(), xq[1].imag(), xq[2].imag(), xq[3].imag()};
                        R ar[4] = {0, 0, 0, 0}, ai[4] = {0, 0, 0, 0};
                        f4(reinterpret_cast<const R*>(pr[0]), reinterpret_cast<const R*>(pr[1]), reinterpret_cast<const R*>(pr[2]),
                           reinterpret_cast<const R*>(pr[3]), reinterpret_cast<const R*>(x.data() + i1),
                           S ? reinterpret_cast<R*>(dq + i1) : nullptr, len, xr4, xi4, cs, ar, ai);
                        for (int q4 = 0; q4 < 4; ++q4) a[q4] = W(ar[q4], ai[q4]);
                    } else {
                        static const auto f4 = pick_fused4_real<W, G, S>();
                        f4(pr[0], pr[1], pr[2], pr[3], x.data() + i1, S ? dq + i1 : nullptr, len, xq, a);
                    }
                    if constexpr (G) for (uint64_t q4 = 0; q4 < 4; ++q4) acc[i0 + q4] += a[q4];
                }
            });
        };
        if (gather && scatter) fused_pass(std::true_type{}, std::true_type{});
        else if (gather) fused_pass(std::true_type{}, std::false_type{});
        else fused_pass(std::false_type{}, std::true_type{});
        if (scatter) {  // each y_j adds the chunks' buffers in chunk order
            const W sg = static_cast<W>(sign);
            ParallelForRange(0, n, [&](size_t j0, size_t j1) {
                for (const auto& d : part)
                    for (size_t j = j0; j < j1; ++j) acc[j] += sg * d[j];
            }, 4096);
        }
        const W t_sign = (st == Structure::ANTISYMMETRIC && transposed) ? W(-1) : W(1);  // A^T = -A
        for (uint64_t i = 0; i < n; ++i) y[i] = finish(t_sign * acc[i]);
        out->set_scalar(1.0);
        debug_trace::set_last(std::is_same_v<W, double> ? "cpu.matvec.packed_f64"
                              : std::is_same_v<W, float> ? "cpu.matvec.packed_f32"
                              : std::is_same_v<W, std::complex<double>> ? "cpu.matvec.packed_c128" : "cpu.matvec.packed_c64");
        return true;
    };
    if (diagonal_matvec_wide<double>(m, v, result) || diagonal_matvec_wide<std::complex<double>>(m, v, result)) return;
    if (half_matvec<float16_t>(m, v, result) || half_matvec<complex_half>(m, v, result)) return;
    auto is_half = [](DataType d) { return d == DataType::FLOAT16 || d == DataType::COMPLEX_FLOAT16; };
    const bool int_m = is_int_dtype(m.get_data_type()) || m.get_data_type() == DataType::BIT;
    if (m.get_structure() != Structure::DENSE || is_half(m.get_data_type()) || is_half(v.get_data_type()) ||
        (int_m && dynamic_cast<DenseVector<double>*>(&result))) {
        // (Dense integer storage into float64 too: the entry's exact integer rule.)
        // (Dense operands of a half-precision result too: the entry's half rule. Half storage
        // took `half` above; other storage takes the blocked reader.)
        // float32 / complex64 results (the entry routes them here only for storage the packed
        // kernel reads; they were written out to an n x n dense matrix first).
        if (packed(0.0f) || packed(std::complex<float>(0.0f, 0.0f))) return;
        if (packed(0.0) || packed(std::complex<double>(0.0, 0.0))) return;
        if (blocked(0.0) || blocked(std::complex<double>(0.0, 0.0))) return;
    }
    throw std::invalid_argument("CpuSolver::matrix_vector_multiply: kernel contract is a bit closure, a bit matrix, a "
                                "structured matrix or half-precision storage");
}

}  // namespace pycauset
