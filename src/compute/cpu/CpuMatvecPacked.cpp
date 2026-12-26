// The packed matrix-vector kernel (cpu::matrix_vector_multiply's square triangular,
// diagonal and mirrored classes in their stored dtype): one pass over the stored rows, gathering
// and scattering, four rows at a time.
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/LinearAlgebra.hpp"  // (elementwise_rows)
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/Reductions.hpp"  // (MeasuredReads)
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"

#include <algorithm>
#include <complex>
#include <cstring>
#include <optional>
#include <type_traits>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "CpuKernelsCommon.hpp"
#include "../ooc/Panels.hpp"

namespace pycauset::cpu_detail {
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
// The w-wide inner loop (the block product: X and the scatter buffer n x WD row-major, WD
// columns a stored element): the four rows' gathers a[q * WD + c] += row_q . X[:, c] and the
// scatter ds[k * WD + c] += sum_q row_q[k] X[r_q, c], each stored element read once for all WD
// columns. WD is the block width (4, 8 or 16), a template argument of this loop only. Real W.
// GCC and Clang compile it for the baseline and as an AVX2 copy chosen at run time (the same
// sums: each column's in the same order, no fused multiply-add); the baseline alone is SSE2, and
// S @ X with X 16 wide of the 8.5 GB packed n = 46,000 took 1.7 s in RAM, 1.1 with the copy
// (eigvalsh(S, k=4) 209 s, 169). MSVC: the lanes below.
#define PYCAUSET_FUSED4_WIDE_BODY                                                                                           \
    W g[4][WD] = {};                                                                                                        \
    for (uint64_t k = 0; k < len; ++k) {                                                                                    \
        const W v0 = p0[k], v1 = p1[k], v2 = p2[k], v3 = p3[k];                                                             \
        const W* xk = xs + k * WD;                                                                                          \
        if constexpr (G) {                                                                                                  \
            _Pragma("omp simd")                                                                                             \
            for (int c = 0; c < WD; ++c) {                                                                                  \
                g[0][c] += v0 * xk[c];                                                                                      \
                g[1][c] += v1 * xk[c];                                                                                      \
                g[2][c] += v2 * xk[c];                                                                                      \
                g[3][c] += v3 * xk[c];                                                                                      \
            }                                                                                                               \
        }                                                                                                                   \
        if constexpr (S) {                                                                                                  \
            W* dk = ds + k * WD;                                                                                            \
            _Pragma("omp simd")                                                                                             \
            for (int c = 0; c < WD; ++c) dk[c] += v0 * xq[c] + v1 * xq[WD + c] + v2 * xq[2 * WD + c] + v3 * xq[3 * WD + c]; \
        }                                                                                                                   \
    }                                                                                                                       \
    if constexpr (G)                                                                                                        \
        for (int q = 0; q < 4; ++q)                                                                                         \
            for (int c = 0; c < WD; ++c) a[q * WD + c] += g[q][c];
template <typename W, bool G, bool S, int WD>
void fused4_wide(const W* __restrict p0, const W* __restrict p1, const W* __restrict p2, const W* __restrict p3,
                 const W* __restrict xs, W* __restrict ds, uint64_t len, const W* xq, W* a) {
    PYCAUSET_FUSED4_WIDE_BODY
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
template <typename W, bool G, bool S, int WD>
__attribute__((target("avx2"))) void fused4_wide_avx2(const W* __restrict p0, const W* __restrict p1, const W* __restrict p2,
                                                      const W* __restrict p3, const W* __restrict xs, W* __restrict ds,
                                                      uint64_t len, const W* xq, W* a) {
    PYCAUSET_FUSED4_WIDE_BODY
}
#endif
#undef PYCAUSET_FUSED4_WIDE_BODY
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
    static V all(T a) { return _mm_set1_ps(a); }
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
    static V all(T a) { return _mm_set1_pd(a); }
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
    static V all(T a) { return _mm256_set1_ps(a); }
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
    static V all(T a) { return _mm256_set1_pd(a); }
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

// fused4_wide over the lanes of L, across the WD columns (MSVC left that loop scalar: the
// eigensolvers' 4-column block product of a 23 GB symmetric matrix in RAM made eigvalsh(k=4)
// take 348 s on Windows, against 173 s with single products before memory plan step 4). Each
// column's sums are the scalar loop's, in its order: the same values, bit for bit.
template <typename L, bool G, bool S, int WD>
void fused4_wide_lanes(const typename L::T* __restrict p0, const typename L::T* __restrict p1,
                       const typename L::T* __restrict p2, const typename L::T* __restrict p3,
                       const typename L::T* __restrict xs, typename L::T* __restrict ds, uint64_t len,
                       const typename L::T* xq, typename L::T* a) {
    using V = typename L::V;
    constexpr int NV = WD / static_cast<int>(L::n);
    V g[4][NV], xv[4][NV];
    for (int q = 0; q < 4; ++q)
        for (int v = 0; v < NV; ++v) g[q][v] = L::zero(), xv[q][v] = L::load(xq + q * WD + v * L::n);
    for (uint64_t k = 0; k < len; ++k) {
        const V v0 = L::all(p0[k]), v1 = L::all(p1[k]), v2 = L::all(p2[k]), v3 = L::all(p3[k]);
        for (int v = 0; v < NV; ++v) {
            if constexpr (G) {
                const V x = L::load(xs + k * WD + v * L::n);
                g[0][v] = L::add(g[0][v], L::mul(v0, x));
                g[1][v] = L::add(g[1][v], L::mul(v1, x));
                g[2][v] = L::add(g[2][v], L::mul(v2, x));
                g[3][v] = L::add(g[3][v], L::mul(v3, x));
            }
            if constexpr (S) {
                typename L::T* dk = ds + k * WD + v * L::n;
                const V t = L::add(L::add(L::add(L::mul(v0, xv[0][v]), L::mul(v1, xv[1][v])), L::mul(v2, xv[2][v])),
                                   L::mul(v3, xv[3][v]));
                L::store(dk, L::add(L::load(dk), t));
            }
        }
    }
    if constexpr (G) {
        typename L::T t[L::n];
        for (int q = 0; q < 4; ++q)
            for (int v = 0; v < NV; ++v) {
                L::store(t, g[q][v]);
                for (uint64_t c = 0; c < L::n; ++c) a[q * WD + v * L::n + c] += t[c];
            }
    }
}
#endif
template <typename W, bool G, bool S>
auto pick_fused4_real() -> decltype(&fused4_real<W, G, S>) {
#ifdef PYCAUSET_HAS_AVX2_FUSED4
    if (cpu_has_avx2()) return fused4_real_avx2<W, G, S>;
#endif
    return fused4_real<W, G, S>;
}
#ifdef PYCAUSET_HAS_LANE_FUSED4
// The SSE2 and AVX lanes of a real W (declarations only: named in decltype).
fused_lanes::Sse2F sse_lanes_of(float);
fused_lanes::Sse2D sse_lanes_of(double);
fused_lanes::AvxF avx_lanes_of(float);
fused_lanes::AvxD avx_lanes_of(double);
#endif
template <typename W, bool G, bool S, int WD>
auto pick_fused4_wide() -> decltype(&fused4_wide<W, G, S, WD>) {
#ifdef PYCAUSET_HAS_LANE_FUSED4
    using Sse = decltype(sse_lanes_of(W{}));
    using Avx = decltype(avx_lanes_of(W{}));
    if constexpr (WD % Avx::n == 0)
        if (cpu_has_avx2()) return fused4_wide_lanes<Avx, G, S, WD>;
    return fused4_wide_lanes<Sse, G, S, WD>;
#else
#ifdef PYCAUSET_HAS_AVX2_FUSED4
    if (cpu_has_avx2()) return fused4_wide_avx2<W, G, S, WD>;
#endif
    return fused4_wide<W, G, S, WD>;
#endif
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

// One call of the four-row loop (w = 1): rows pr[0..3] over `len` columns, x's values xs there,
// the rows' own x values xq[0..3]; the gathers into a, the scatter into ds (G, S as fused4_real's).
template <typename W, bool G, bool S>
void fused4_call(const W* const* pr, const W* xs, W* ds, uint64_t len, const W* xq, typename real_part_of<W>::type cs,
                 W* a) {
    if constexpr (rules::Rules<W>::is_complex) {
        using R = typename real_part_of<W>::type;
        static const auto f4 = pick_fused4_complex<R, G, S>();
        const R xr4[4] = {xq[0].real(), xq[1].real(), xq[2].real(), xq[3].real()};
        const R xi4[4] = {xq[0].imag(), xq[1].imag(), xq[2].imag(), xq[3].imag()};
        R ar[4] = {0, 0, 0, 0}, ai[4] = {0, 0, 0, 0};
        f4(reinterpret_cast<const R*>(pr[0]), reinterpret_cast<const R*>(pr[1]), reinterpret_cast<const R*>(pr[2]),
           reinterpret_cast<const R*>(pr[3]), reinterpret_cast<const R*>(xs), reinterpret_cast<R*>(ds), len, xr4, xi4, cs,
           ar, ai);
        for (int q4 = 0; q4 < 4; ++q4) a[q4] = W(ar[q4], ai[q4]);
    } else {
        (void)cs;
        static const auto f4 = pick_fused4_real<W, G, S>();
        f4(pr[0], pr[1], pr[2], pr[3], xs, ds, len, xq, a);
    }
}

// A stored row's run of T in W (packed_t's converted rows): half precision through floats, eight
// per instruction (F16C; the scalar conversion made a float16 product at n = 1024 1.2x slower than
// the half rows' reader it replaced), integers and bool bytes element by element. f: 2 * len floats of scratch.
// Storage packed_t reads converted to W: integers, half precision, bool bytes.
template <typename T>
constexpr bool kConverted = rules::Rules<T>::is_int || rules::Rules<T>::is_half || rules::Rules<T>::is_bool;

template <typename W, typename T>
void stored_in_wide(const T* t, uint64_t len, W* d, float* f) {
    if constexpr (rules::Rules<T>::is_half) {
        constexpr uint64_t kParts = rules::Rules<T>::parts;
        using R = typename real_part_of<W>::type;
        halves_to_floats(reinterpret_cast<const uint16_t*>(t), f, len * kParts);
        R* dr = reinterpret_cast<R*>(d);
        for (uint64_t k = 0; k < len * kParts; ++k) dr[k] = static_cast<R>(f[k]);
    } else {
        for (uint64_t k = 0; k < len; ++k) d[k] = static_cast<W>(t[k]);
    }
}

// The packed product over the storage directly (W elements, not a window or a view over bits):
// Y = M X for X of w columns (n x w row-major, in W), the stored elements of type T (W itself, or
// integers or half precision read in W: each group's rows converted as they are read, w = 1;
// integers exact while the partial sums are below 2^53, which the integer product rule bounds). A gather over each stored row (the upper
// triangle) and, for the mirrored classes, a scatter of the same rows (the lower one, A_ji =
// mirror(A_ij)), each of the n^2/2 stored elements read once for all w columns; a transposed
// triangle is the scatter alone. The rows are taken a panel at a time (ooc/Panels.hpp: about
// 64 MB of stored rows, the next one's bytes asked for first), so a file is read front to back
// once. The view: element = conj(raw * s) when conjugated, else raw * s (ViewValue.hpp), so
// Y = s * (A_raw X), or conj(s) * conj(A_raw conj(X)). Transposed mirrored classes are often
// such views (A^T = -A, A^H = A), so they take this path too. w > 1: real W only.
// `win` (w = 1 only): the window rows [r0, r1), columns [c0, c1) of M times x, x zero outside the
// columns: y's rows in the window are the window's product (its others are not). Only the stored
// rows the window reaches are read, each over the columns it needs, and no term outside the window
// is formed (a stored inf times x's zero would be nan): catalog 571.
// `mags` (storage of W, w = 1, no window): the stored values' magnitudes on the same read (a
// scaled view whose range test would scan the storage first: catalog 574).
template <typename W, typename T = W>
bool packed_t(const MatrixBase& m, const W* xin, uint64_t w, W* y, const PackedWindow* win = nullptr,
              StoredMagnitudes* mags = nullptr) {
    constexpr bool kConvert = kConverted<T>;
    const uint64_t n = m.rows();
    const Structure st = m.get_structure();
    // A transposed Hermitian kind is its conjugate (A^T = conj(A), -conj(A) skew): the stored rows
    // under the view's conjugation flipped and its factor conjugated, conj(s A^T x) = s' conj(A x).
    const bool herm_t = rules::Rules<W>::is_complex && m.is_transposed() &&
                        (st == Structure::HERMITIAN || st == Structure::SKEW_HERMITIAN);
    const std::complex<double> sv = herm_t ? std::conj(m.get_scalar()) : m.get_scalar();
    const bool cj = (m.is_conjugated() != herm_t) && rules::Rules<W>::is_complex;
    if constexpr (rules::Rules<T>::is_bool)  // (bool bytes: the symmetric class; a bool triangle is bits)
        if (st != Structure::SYMMETRIC) return false;
    if (m.is_subview() || (!rules::Rules<W>::is_complex && sv.imag() != 0.0) || n != m.cols() ||
        m.get_data_type() != MatrixTraits<T>::data_type || cls::bit_view(m) ||
        (st != Structure::TRIANGULAR && !is_symmetric_family(st)) || w < 1 ||
        (w > 1 && (rules::Rules<W>::is_complex || (w != 4 && w != 8 && w != 16))) || (win && (w != 1 || kConvert)) ||
        (mags && (kConvert || win || w != 1)))
        return false;
    // The window's bounds (the whole matrix without one): rows [wr0, wr1), columns [wc0, wc1).
    const uint64_t wr0 = win ? win->r0 : 0, wr1 = win ? win->r1 : n, wc0 = win ? win->c0 : 0, wc1 = win ? win->c1 : n;
    if (wr0 > wr1 || wr1 > n || wc0 > wc1 || wc1 > n) throw std::logic_error("packed_t: the window is outside the matrix");
    auto finish = [&](W raw) -> W {  // the view applied to (A_raw X)_ic
        if constexpr (rules::Rules<W>::is_complex) return cj ? std::conj(W(sv)) * std::conj(raw) : W(sv) * raw;
        else return static_cast<W>(sv.real() * raw);
    };
    std::vector<W> xc;
    if (cj) {
        xc.assign(xin, xin + n * w);
        for (auto& e : xc) e = rules::Rules<W>::conj(e);
    }
    const W* x = cj ? xc.data() : xin;
    const TriangularMatrixBase* tri = &cls::expect<TriangularMatrixBase>(m);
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
    } else if constexpr (rules::Rules<W>::is_complex) {
        if (st == Structure::HERMITIAN) { scatter = true; conj_scatter = true; }
        else if (st == Structure::SKEW_HERMITIAN) { scatter = true; conj_scatter = true; sign = -1; }
        else return false;
    } else {
        return false;
    }
    // A pending element-wise result whose rows its operands give: each panel's rows made into
    // scratch (the layout rebased to them), the operands read once (catalog 574).
    const std::optional<ElementwiseRows> src = m.shared_mapper()->is_pending() ? elementwise_rows(m) : std::nullopt;
    if (src && src->dtype != MatrixTraits<T>::data_type) return false;
    // The application's work (core/WorkCount.hpp, kernels): each stored value of the window's rows
    // times w vectors, twice where the mirror is scattered too.
    {
        const double wr = double(wr1 - wr0), wc = double(wc1 - wc0);
        const double stored = std::min(wr * wc, (wr * wc + std::min(wr, wc)) / 2);
        work::add(blas::units<W>(stored * double(w) * (gather && scatter ? 2.0 : 1.0)), work::Kind::kernels);
    }
    const MemoryMapper* mp = src ? nullptr : m.require_mapper();
    // The stored rows (math/Access.hpp; made rows: each panel's L is the layout rebased to them).
    const access::Layout rows_at = access::packed_layout(*tri, sizeof(T), mp ? mp->get_data(PYCAUSET_READ) : nullptr,
                                                         src ? src->bytes : mp->get_data_size(), false);
    access::Layout L = rows_at;
    auto row = [&](uint64_t i) { return reinterpret_cast<const T*>(L.stored_row(i).ptr); };  // its column first(i) on
    auto first = [&](uint64_t i) { return L.first(i); };
    auto offset = [&](uint64_t i) { return rows_at.offset(i); };
    // One pass over the stored rows, four at a time (every packed layout: the symmetric family
    // gathers and scatters, an upper triangle gathers, a transposed one scatters with its
    // diagonal): each stored element read once for both halves, the reductions vectorized
    // with reassociation (omp simd), the inner loop's AVX2 copy chosen at run time (w = 1); complex
    // in real arithmetic on the interleaved parts (std::complex's * is slow), the scatter
    // conjugated for the Hermitian kinds. Before: a BLAS dot per row and a separate scatter
    // (0.3x NumPy's gemv for real symmetric; complex Hermitian 0.62-0.73x at n = 4000).
    // Chunk c takes the row groups q = c, c + chunks, ... (rows shrink with i, so interleaving
    // balances the work) and scatters into its own n x w buffer; the buffers are added in chunk
    // order, so the sums do not depend on which thread ran which chunk (tasks claiming any
    // free one of as many buffers as threads gave repeated products that differed in their
    // last bits, and eigvals_arnoldi results that differed from call to call), nor on the panels
    // (a chunk takes its groups in the same order across them). The chunk count depends on n
    // and w only: 32, the fewest ParallelFor runs in parallel (64 buffers cost cache: n = 1024
    // float64 1.6x the time), the buffers (n x w each) at most 256 MB together; below 4 MB of
    // storage one chunk, as one thread is faster than waking the pool.
    std::vector<W> acc(n * w, W(0));
    std::vector<std::vector<W>> part;
    // Integer storage under a MeasuredReads scope (math/Reductions.hpp): the stored values'
    // extremes on the product's own read (every stored row: no window), the logical ones below.
    constexpr bool kMeasures = rules::Rules<T>::is_int;
    ReadProbe* const probe = kMeasures && !win ? MeasuredReads::of(m) : nullptr;
    ReadProbe stored;
    std::vector<StoredMagnitudes> mags_c;  // (storage of W with `mags`: each chunk's)
    auto fused_pass = [&](auto g_c, auto s_c, auto wd_c) {
        constexpr bool G = decltype(g_c)::value, S = decltype(s_c)::value;
        constexpr int WD = decltype(wd_c)::value;  // the width w as a constant
        const uint64_t quads = (n + 3) / 4;
        uint64_t qchunks = 1;
        if (double(n) * double(n) * sizeof(W) >= double(uint64_t{1} << 22)) {
            qchunks = std::min<uint64_t>(quads, 32);
            while (S && qchunks > 1 && double(qchunks) * double(n) * WD * sizeof(W) > double(uint64_t{1} << 28))
                qchunks /= 2;
        }
        part.assign(S ? qchunks : 0, {});
        if (mags) mags_c.assign(qchunks, {});
        using R = typename real_part_of<W>::type;
        const R cs = conj_scatter ? R(-1) : R(1);  // conj(a) flips a's imaginary part
        // (Parameters `auto`: MSVC mis-resolves a type of the enclosing generic lambdas in
        // nested ones.)
        auto cmul = [](auto a, auto b) { return scalar::multiply(a, b); };  // NumPy's plain product
        auto mconj = [&](auto v) {
            using V = decltype(v);
            if constexpr (rules::Rules<V>::is_complex) return V(v.real(), cs * v.imag());
            else return v;
        };
        // The sums do not depend on the panels (above): one unless the file is read by panels.
        // A window reads the stored rows [lo, hi) only: the rows in it up to its last column
        // (their gathers) and those among its columns up to its last row (their scatters).
        const uint64_t lo = std::min(wr0, wc0) / 4 * 4, hi = std::max(lo, std::min(wr1, wc1));
        // By panels when the rows are made (each panel's into scratch) or the walk reads by pieces
        // (io::walk_of: a file past the memory, each panel read into the walk's buffer on the
        // explicit route); L is the walk's piece (made, read, or in the mapping).
        const char* first_row = reinterpret_cast<const char*>(L.stored_row(lo).ptr);
        const std::optional<io::Walk> walk =
            mp ? io::walk_of(m, mp->get_data(PYCAUSET_READ), first_row - static_cast<const char*>(mp->get_data(PYCAUSET_READ)), offset(hi) - offset(lo)) : std::nullopt;
        std::vector<uint64_t> starts{lo, hi};
        if (src || walk) {
            starts = ooc::panel_starts(hi - lo, 4, [&](uint64_t i) { return offset(lo + i); });
            for (auto& i : starts) i += lo;
        }
        auto panels = [&](auto&& body) {
            io::StoredRows(rows_at, {starts}, io::Passes::again, src ? made_rows(*src) : io::MadeRows{}, walk ? walk->explicit_route() : nullptr)
                .for_each([&](const io::RowPiece& q) {
                    L = rows_at.rebased(q.data, q.r0);
                    body(q.index, q.r0, q.r1);
                });
        };
        panels([&](size_t p, uint64_t r0, uint64_t r1) {
            const uint64_t qa = r0 / 4, qb = (r1 + 3) / 4;
            ParallelFor(0, qchunks, [&](size_t c) {
                W* dq = nullptr;
                if constexpr (S) {
                    if (p == 0) part[c].assign(n * WD, W(0));
                    dq = part[c].data();
                }
                // The corner of group q: its rows among its own columns [i0, i1).
                ReadProbe* sc = probe ? &stored : nullptr;
                StoredMagnitudes* mc = mags ? &mags_c[c] : nullptr;
                auto corner = [&](uint64_t q) {
                    const uint64_t i0 = 4 * q, i1 = std::min(n, i0 + 4);
                    for (uint64_t r = i0; r < i1; ++r) {
                        const uint64_t c0 = first(r);
                        const T* rr = row(r);
                        if constexpr (kMeasures) if (sc) sc->add(rr, i1 - c0);
                        if constexpr (!kConvert) if (mc) span_magnitudes(*mc, rr, i1 - c0);
                        for (uint64_t j = c0; j < i1; ++j) {
                            const W v = static_cast<W>(rr[j - c0]);
                            for (int t = 0; t < WD; ++t) {
                                if constexpr (G)
                                    if (j >= wc0 && j < wc1) acc[r * WD + t] += cmul(v, x[j * WD + t]);
                                if constexpr (S)
                                    if ((j > r || (scatter_diag && j == r)) && r >= wc0 && r < wc1)
                                        dq[j * WD + t] += cmul(mconj(v), x[r * WD + t]);
                            }
                        }
                    }
                };
                // A window's group past its corner: the gather over the window's columns (rows in
                // it), the scatter over its rows (rows among its columns), both in one call where
                // they overlap; a group across the columns' edge scatters its rows in them one by one.
                auto window_group = [&](uint64_t q, W* dsc) {
                    if constexpr (kConvert) {
                        throw std::logic_error("packed_t: a window of converted storage");  // (floats only: lazy_selection)
                    } else {
                    const uint64_t i0 = 4 * q, i1 = i0 + 4;
                    const bool any_r = i0 < wr1 && i1 > wr0, any_c = i0 < wc1 && i1 > wc0;
                    uint64_t g0 = std::max(i1, wc0), g1 = std::max(g0, wc1);
                    uint64_t s0 = std::max(i1, wr0), s1 = std::max(s0, wr1);
                    if (!G || !any_r) g1 = g0;
                    if (!S || !any_c) s1 = s0;
                    if (s1 > s0 && (i0 < wc0 || i1 > wc1)) {
                        for (uint64_t r = std::max(i0, wc0); r < std::min(i1, wc1); ++r) {
                            const W* rr = row(r) - first(r);
                            for (uint64_t j = s0; j < s1; ++j) dsc[j] += cmul(mconj(rr[j]), x[r]);
                        }
                        s1 = s0;
                    }
                    auto run = [&](auto g_on, auto s_on, uint64_t lo, uint64_t hi) {
                        constexpr bool GG = decltype(g_on)::value, SS = decltype(s_on)::value;
                        if (lo >= hi) return;
                        const W* pr[4];
                        for (uint64_t q4 = 0; q4 < 4; ++q4) pr[q4] = row(i0 + q4) + (lo - first(i0 + q4));
                        W a[4] = {W(0), W(0), W(0), W(0)};
                        fused4_call<W, GG, SS>(pr, x + lo, SS ? dsc + lo : nullptr, hi - lo, x + i0, cs, a);
                        if constexpr (GG) for (uint64_t q4 = 0; q4 < 4; ++q4) acc[i0 + q4] += a[q4];
                    };
                    const uint64_t o0 = std::max(g0, s0), o1 = std::min(g1, s1);
                    if (o0 < o1) {
                        run(std::true_type{}, std::true_type{}, o0, o1);
                        run(std::true_type{}, std::false_type{}, g0, o0);
                        run(std::true_type{}, std::false_type{}, o1, g1);
                        run(std::false_type{}, std::true_type{}, s0, o0);
                        run(std::false_type{}, std::true_type{}, o1, s1);
                    } else {
                        run(std::true_type{}, std::false_type{}, g0, g1);
                        run(std::false_type{}, std::true_type{}, s0, s1);
                    }
                    }
                };
                const uint64_t q_first = qa + (c + qchunks - qa % qchunks) % qchunks;
                const core::PoolScratch<W> cvt(kConvert ? 4 * n : 0);  // (T rows in W)
                const core::PoolScratch<float> halves(kConvert ? 2 * n : 0);
                if constexpr (WD == 1)
                for (uint64_t q = q_first; q < qb; q += qchunks) {
                    const uint64_t i0 = 4 * q, i1 = std::min(n, i0 + 4);
                    corner(q);
                    if (i1 >= n) continue;  // (only the last group can be short)
                    if (win) {
                        window_group(q, dq);
                        continue;
                    }
                    const uint64_t len = n - i1;
                    const W* pr[4];
                    for (uint64_t q4 = 0; q4 < 4; ++q4) {  // columns i1 on
                        const T* t = row(i0 + q4) + (i1 - first(i0 + q4));
                        if constexpr (kConvert) {
                            W* d = cvt.get() + q4 * n;
                            stored_in_wide(t, len, d, halves.get());
                            if constexpr (kMeasures) if (sc) sc->add(t, len);
                            pr[q4] = d;
                        } else {
                            if (mc) span_magnitudes(*mc, t, len);
                            pr[q4] = t;
                        }
                    }
                    W a[4] = {W(0), W(0), W(0), W(0)};
                    fused4_call<W, G, S>(pr, x + i1, S ? dq + i1 : nullptr, len, x + i0, cs, a);
                    if constexpr (G) for (uint64_t q4 = 0; q4 < 4; ++q4) acc[i0 + q4] += a[q4];
                }
                // w > 1: the columns past the corners a tile at a time, all of the chunk's groups
                // through each tile, so X's and the scatter buffer's rows of the tile (2 x 64 KB)
                // stay in the core's cache while the stored rows stream past. Group by group over
                // all columns, they were reread from memory for every group: at n = 54,000 a
                // 16-wide product took 2.3 s, four 4-wide ones 2.2. The tiles are a function of n
                // and w only, so the sums still do not depend on the panels.
                // Each scatter element still takes its terms in the groups' order (a group's corner
                // where its tile comes: a tile is a multiple of 4 columns), so panels change nothing.
                if constexpr (WD > 1) {
                    constexpr uint64_t kTile = 8192 / WD;
                    static const auto f4 = pick_fused4_wide<W, G, S, WD>();
                    for (uint64_t k0 = q_first < qb ? 4 * q_first / kTile * kTile : n; k0 < n; k0 += kTile) {
                        const uint64_t k1 = std::min(n, k0 + kTile);
                        for (uint64_t q = q_first; q < qb; q += qchunks) {
                            const uint64_t i0 = 4 * q, i1 = i0 + 4;
                            if (i0 >= k1) break;  // the groups' first columns only grow
                            if (i0 >= k0) corner(q);
                            if (i1 >= k1) continue;  // (the corner was the group's part of this tile)
                            const uint64_t lo = std::max(i1, k0);
                            const W* pr[4];
                            for (uint64_t q4 = 0; q4 < 4; ++q4) {
                                const T* t = row(i0 + q4) + (lo - first(i0 + q4));
                                if constexpr (kConvert) {  // (the tile's run of the row in W)
                                    W* d = cvt.get() + q4 * n;
                                    stored_in_wide(t, k1 - lo, d, halves.get());
                                    if constexpr (kMeasures) if (sc) sc->add(t, k1 - lo);
                                    pr[q4] = d;
                                } else {
                                    pr[q4] = t;
                                }
                            }
                            W a[4 * WD] = {};
                            f4(pr[0], pr[1], pr[2], pr[3], x + lo * WD, S ? dq + lo * WD : nullptr, k1 - lo, x + i0 * WD, a);
                            if constexpr (G)
                                for (int t = 0; t < 4 * WD; ++t) acc[i0 * WD + t] += a[t];
                        }
                    }
                }
            });
        });
    };
    auto pass = [&](auto wd_c) {
        if (gather && scatter) fused_pass(std::true_type{}, std::true_type{}, wd_c);
        else if (gather) fused_pass(std::true_type{}, std::false_type{}, wd_c);
        else fused_pass(std::false_type{}, std::true_type{}, wd_c);
    };
    if (w == 1) pass(std::integral_constant<int, 1>{});
    else if constexpr (!rules::Rules<W>::is_complex) {
        if (w == 4) pass(std::integral_constant<int, 4>{});
        else if (w == 8) pass(std::integral_constant<int, 8>{});
        else pass(std::integral_constant<int, 16>{});
    }
    if (scatter) {  // each y_j adds the chunks' buffers in chunk order
        const W sg = static_cast<W>(sign);
        ParallelForRange(0, n * w, [&](size_t j0, size_t j1) {
            for (const auto& d : part)
                for (size_t j = j0; j < j1; ++j) acc[j] += sg * d[j];
        }, 4096);
    }
    // A^T = -A; a skew-Hermitian A^T = -conj(A)
    if constexpr (kMeasures) {
        if (probe && stored.count.load() > 0 && (sv == 1.0 || sv == -1.0)) {
            // The logical values' extremes from the stored ones: a triangle's zeros below (n > 1),
            // or diagonal; an antisymmetric matrix's negated mirror; the view's factor
            // (measures_extremes asks 1 or -1).
            int64_t lo = stored.lo.load(), hi = stored.hi.load();
            if (st == Structure::TRIANGULAR && n > 1) lo = std::min<int64_t>(lo, 0), hi = std::max<int64_t>(hi, 0);
            if (st == Structure::ANTISYMMETRIC) {
                const int64_t l = lo;
                lo = std::min({l, -hi, int64_t{0}}), hi = std::max({hi, -l, int64_t{0}});
            }
            if (sv == -1.0) std::swap(lo, hi), lo = -lo, hi = -hi;
            probe->add_range(lo, hi, n * n);
        }
    }
    for (const auto& s : mags_c) merge_magnitudes(*mags, s);  // (every logical value's magnitude is a stored one's)
    const W t_sign = ((st == Structure::ANTISYMMETRIC || st == Structure::SKEW_HERMITIAN) && transposed) ? W(-1) : W(1);
    for (uint64_t i = 0; i < n * w; ++i) y[i] = finish(t_sign * acc[i]);
    return true;
}

// x in W at [at, at + x.size()) of n values, zeros elsewhere (read in the wide type, the row
// reader's; float32 / complex64 results come from operands float32 holds exactly: promotion widens
// anything else to 64 bits).
template <typename W>
std::vector<W> read_x(const VectorBase& v, uint64_t n, uint64_t at) {
    using Wide = std::conditional_t<rules::Rules<W>::is_complex, std::complex<double>, double>;
    std::vector<Wide> xw(v.size());
    read_rows(*as_row_matrix(v), 0, 1, xw.data());
    std::vector<W> x(n, W(0));
    for (uint64_t k = 0; k < xw.size(); ++k) x[at + k] = static_cast<W>(xw[k]);
    return x;
}

template <typename W>
bool packed_window_t(const MatrixBase& m, const PackedWindow& w, const VectorBase& v, VectorBase& result) {
    const uint64_t n = m.rows();
    if (result.get_data_type() != MatrixTraits<W>::data_type || m.get_data_type() != MatrixTraits<W>::data_type ||
        m.get_structure() == Structure::DIAGONAL || n != m.cols() || v.size() != w.c1 - w.c0 ||
        result.size() != w.r1 - w.r0)
        return false;
    std::vector<W> y(n);
    if (!packed_t<W>(m, read_x<W>(v, n, w.c0).data(), 1, y.data(), &w)) return false;
    W* out = cls::expect<DenseVector<W>>(result).data(PYCAUSET_RAW);
    std::copy(y.begin() + w.r0, y.begin() + w.r1, out);
    result.set_scalar(1.0);
    debug_trace::set_last("cpu.matvec.packed_window");
    return true;
}

// The matrix-vector product: a diagonal by its stored diagonal, every other packed class by
// packed_t with one column.
template <typename W, typename T = W>
bool packed_matvec_t(const MatrixBase& m, const VectorBase& v, VectorBase& result, StoredMagnitudes* mags = nullptr) {
    const uint64_t n = m.rows();
    auto* out = result.get_data_type() == MatrixTraits<W>::data_type ? &cls::expect<DenseVector<W>>(result) : nullptr;
    const std::complex<double> sv = m.get_scalar();
    const bool cj = m.is_conjugated() && rules::Rules<W>::is_complex;
    if (!out || m.is_subview() || (!rules::Rules<W>::is_complex && sv.imag() != 0.0)) return false;
    const Structure st = m.get_structure();
    // Square packed classes only (x is read n long below; dense operands come here for the
    // blocked reader: a 4 x 6 one overran it).
    if (st == Structure::DENSE || n != m.cols()) return false;
    // Stored elements of W (diagonal, triangular or mirrored), not a view over bits.
    if (m.get_data_type() != MatrixTraits<T>::data_type || cls::bit_view(m)) return false;
    using Wide = std::conditional_t<rules::Rules<W>::is_complex, std::complex<double>, double>;  // (read_x's)
    W* y = out->data(PYCAUSET_RAW);
    if (st == Structure::DIAGONAL) {
        if (kConverted<T> || mags) return false;  // (their rules' own)
        // x read once into pooled scratch and the stored diagonal by pointer (two vector
        // copies of x and an accessor per element: 12-15 ms at n = 10^6, NumPy's d * x 1.1).
        const auto* d = &cls::expect<DiagonalMatrix<W>>(m);
        const core::PoolScratch<Wide> xs(n);
        read_rows(*as_row_matrix(v), 0, 1, xs.get());
        const Wide* xp = xs.get();
        const W* dd = d->data(PYCAUSET_READ);
        for (uint64_t i = 0; i < n; ++i) {
            W xi = static_cast<W>(xp[i]);
            if (cj) xi = rules::Rules<W>::conj(xi);
            const W raw = dd[i] * xi;  // the view applied as packed_t's finish
            if constexpr (rules::Rules<W>::is_complex) y[i] = cj ? std::conj(W(sv)) * std::conj(raw) : W(sv) * raw;
            else y[i] = static_cast<W>(sv.real() * raw);
        }
        out->set_scalar(1.0);
        debug_trace::set_last("cpu.matvec.diagonal");
        return true;
    }
    if (!packed_t<W, T>(m, read_x<W>(v, n, 0).data(), 1, y, nullptr, mags)) return false;
    out->set_scalar(1.0);
    debug_trace::set_last(rules::Rules<T>::is_int ? "cpu.matvec.packed_int_f64"
                          : rules::Rules<T>::is_half ? "cpu.matvec.packed_half"
                          : rules::Rules<T>::is_bool ? "cpu.matvec.packed_bool"
                          : std::is_same_v<W, double> ? "cpu.matvec.packed_f64"
                          : std::is_same_v<W, float> ? "cpu.matvec.packed_f32"
                          : std::is_same_v<W, std::complex<double>> ? "cpu.matvec.packed_c128" : "cpu.matvec.packed_c64");
    return true;
}
}  // namespace

bool packed_matvec(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    bool done = false;
    // Integer storage read in double (a float64 result); half precision and bool bytes in the
    // result's type.
    visit_dtype(m.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_int) done = packed_matvec_t<double, T>(m, v, result);
        else if constexpr ((rules::Rules<T>::is_half && rules::Rules<T>::is_real) || rules::Rules<T>::is_bool)
            done = packed_matvec_t<double, T>(m, v, result) || packed_matvec_t<float, T>(m, v, result);
        else if constexpr (rules::Rules<T>::is_half)
            done = packed_matvec_t<std::complex<double>, T>(m, v, result) ||
                   packed_matvec_t<std::complex<float>, T>(m, v, result);
    });
    return done || packed_matvec_t<float>(m, v, result) || packed_matvec_t<std::complex<float>>(m, v, result) ||
           packed_matvec_t<double>(m, v, result) || packed_matvec_t<std::complex<double>>(m, v, result);
}

bool packed_window_matvec(const MatrixBase& m, const PackedWindow& w, const VectorBase& x, VectorBase& y) {
    return packed_window_t<float>(m, w, x, y) || packed_window_t<std::complex<float>>(m, w, x, y) ||
           packed_window_t<double>(m, w, x, y) || packed_window_t<std::complex<double>>(m, w, x, y);
}

template <typename W>
bool packed_product(const MatrixBase& m, const W* x, uint64_t w, W* y) {
    bool done = false;
    visit_dtype(m.get_data_type(), [&](auto tag) {  // storage of W, or read in W (packed_t's kConverted)
        using T = typename decltype(tag)::type;
        if constexpr (MatrixTraits<T>::data_type == MatrixTraits<W>::data_type || (kConverted<T> && !rules::Rules<T>::is_complex))
            done = packed_t<W, T>(m, x, w, y);
    });
    return done;
}
template bool packed_product<double>(const MatrixBase&, const double*, uint64_t, double*);
template bool packed_product<float>(const MatrixBase&, const float*, uint64_t, float*);

namespace {
// A X = B by substitution over a packed triangle's stored rows (row i: columns i .. n - 1), X and
// B n x k row-major. An upper A (the triangle as stored) is solved bottom-up, rows last to first;
// its transpose (lower) top-down, each stored row a column of A. Blocks of kSolveBlock rows: the
// part of each row past its block in parallel (an upper A's rows dotted with the solved unknowns;
// a lower A's columns into the unknowns still to come, by ranges of them), the block's own
// triangle in order on one thread. Every sum is taken in one fixed order, so the bits depend on
// neither the threads nor the panels. The rows are read once, a panel at a time past the memory
// (backwards for an upper A), never written out: the dense ?trsm route wrote the triangle out
// whole (twice its bytes) and read that a block of columns at a time (catalog 593: a 4.2 GB
// float32 triangle at 1.2x, 181 s and 133 GB read). A zero on the diagonal: NumPy's error.
constexpr uint64_t kSolveBlock = 256;

template <typename T>
void packed_solve_t(const access::Layout& L, const T* b, uint64_t k, T* x, const std::optional<io::Walk>& walk) {
    const uint64_t n = L.rows;
    const bool lower = L.transposed;
    access::Layout P = L;  // the walk's piece (read on the walk's explicit route, or mapped)
    auto row = [&](uint64_t i) { return reinterpret_cast<const T*>(P.stored_row(i).ptr) - i; };  // [j] = A_ij (stored)
    auto offset = [&](uint64_t i) { return L.offset(i); };
    auto pivot = [](T d) {
        if (d == T(0)) throw pycauset::linalg_error("Singular matrix");
        return d;
    };
    std::copy(b, b + n * k, x);  // (updated in place, then divided)
    const std::vector<uint64_t> starts = walk ? ooc::panel_starts(n, kSolveBlock, offset) : std::vector<uint64_t>{0, n};
    const uint64_t threads = std::max<uint64_t>(1, ThreadPool::get_num_threads());
    io::StoredRows(L, {starts, 0, !lower}, io::Passes::again, io::MadeRows{}, walk ? walk->explicit_route() : nullptr).for_each([&](const io::RowPiece& q) {
        const uint64_t p0 = q.r0, p1 = q.r1;
        P = L.rebased(q.data, p0);  // (a block's rows read only their own stored rows)
        const uint64_t nb = (p1 - p0 + kSolveBlock - 1) / kSolveBlock;
        for (uint64_t q = 0; q < nb; ++q) {
            const uint64_t r0 = p0 + (lower ? q : nb - 1 - q) * kSolveBlock, r1 = std::min(p1, r0 + kSolveBlock);
            if (!lower) {
                // x_i -= sum_{j >= r1} A_ij x_j, the block's rows in parallel ...
                ParallelFor(r0, r1, [&](size_t i) {
                    const T* a = row(i);
                    for (uint64_t c = 0; c < k; ++c) {
                        T sum(0);
                        for (uint64_t j = r1; j < n; ++j) sum += a[j] * x[j * k + c];
                        x[i * k + c] -= sum;
                    }
                });
                // ... then the block's triangle, last row first.
                for (uint64_t i = r1; i-- > r0;) {
                    const T* a = row(i);
                    for (uint64_t c = 0; c < k; ++c) {
                        T sum(0);
                        for (uint64_t j = i + 1; j < r1; ++j) sum += a[j] * x[j * k + c];
                        x[i * k + c] = (x[i * k + c] - sum) / pivot(a[i]);
                    }
                }
                continue;
            }
            // The block's triangle first (A_ji is stored row i's column j) ...
            for (uint64_t i = r0; i < r1; ++i) {
                const T* a = row(i);
                const T d = pivot(a[i]);
                for (uint64_t c = 0; c < k; ++c) x[i * k + c] /= d;
                for (uint64_t j = i + 1; j < r1; ++j)
                    for (uint64_t c = 0; c < k; ++c) x[j * k + c] -= a[j] * x[i * k + c];
            }
            // ... then x_j -= sum_{i in the block} A_ji x_i for the unknowns past it, by ranges of
            // them in parallel (each range's sums in the block's row order).
            const uint64_t len = n - r1, parts = std::min<uint64_t>(threads, (len + 1023) / 1024);
            if (parts == 0) continue;
            // (At most one range a thread: ParallelFor ran them inline, on one thread, with no
            // Ctrl-C check: the lower solve at n = 12,000 used one core and ran 10 s past Ctrl-C.)
            ParallelForFew(parts, [&](size_t t) {
                const uint64_t j0 = r1 + len * t / parts, j1 = r1 + len * (t + 1) / parts;
                for (uint64_t i = r0; i < r1; ++i) {
                    const T* a = row(i);
                    for (uint64_t c = 0; c < k; ++c) {
                        const T xi = x[i * k + c];
                        for (uint64_t j = j0; j < j1; ++j) x[j * k + c] -= a[j] * xi;
                    }
                }
            });
        }
    });
}
}  // namespace

}  // namespace pycauset::cpu_detail

namespace pycauset::cpu {
// Kernel contract: m a square triangle or symmetric-family class stored in y's dtype (float32 /
// float64 / complex64 / complex128; any factor and conjugation, not a window, not over bits), x any
// vector of n values, y a DenseVector of n; m's storage stored, or a pending element-wise result's
// rows (elementwise_rows). y = m x by the packed kernel, the stored values' magnitudes measured on
// its read into `seen` where given (merged). False outside the contract.
bool packed_gemv(const MatrixBase& m, const VectorBase& x, VectorBase& y, StoredMagnitudes* seen) {
    using namespace cpu_detail;
    return packed_matvec_t<float>(m, x, y, seen) || packed_matvec_t<std::complex<float>>(m, x, y, seen) ||
           packed_matvec_t<double>(m, x, y, seen) || packed_matvec_t<std::complex<double>>(m, x, y, seen);
}

// Kernel contract: a square TriangularMatrix with its diagonal stored, plain (no factor, no
// conjugation, not a window, not over bits), stored in float32 / float64 / complex64 / complex128,
// as stored (upper) or transposed (lower); B and X dense, plain, n x k, of its dtype. False outside
// it (the caller writes the triangle out for ?trsm).
bool solve_triangular_packed(const MatrixBase& a, const MatrixBase& b, MatrixBase& x) {
    const uint64_t n = a.rows();
    const DataType dt = a.get_data_type();
    auto plain_dense = [&](const MatrixBase& m) {
        return m.get_structure() == Structure::DENSE && m.get_data_type() == dt && !m.is_subview() && !m.is_transposed() &&
               !m.is_conjugated() && m.get_scalar() == std::complex<double>(1.0, 0.0) && m.rows() == n;
    };
    if (a.get_structure() != Structure::TRIANGULAR || a.is_subview() || n != a.cols() || n == 0 ||
        a.get_scalar() != std::complex<double>(1.0, 0.0) || a.is_conjugated() || cls::bit_view(a) ||
        !cls::stored_diagonal(a) || !plain_dense(b) || !plain_dense(x) || x.cols() != b.cols())
        return false;
    bool done = false;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_float && !rules::Rules<T>::is_half) {
            const MemoryMapper* mp = a.require_mapper();
            const access::Layout L = access::packed_layout(cls::expect<TriangularMatrixBase>(a), sizeof(T), mp->get_data(PYCAUSET_READ),
                                                           mp->get_data_size(), a.is_transposed());
            cpu_detail::packed_solve_t<T>(L, cls::expect<DenseMatrix<T>>(b).data(PYCAUSET_READ), b.cols(), cls::expect<DenseMatrix<T>>(x).data(PYCAUSET_RAW),
                                          io::walk_of(a, mp->get_data(PYCAUSET_READ), L.offset(0), L.offset(n) - L.offset(0)));
            done = true;
        }
    });
    if (done) debug_trace::set_last("cpu.solve.packed_triangular");
    return done;
}
}  // namespace pycauset::cpu
