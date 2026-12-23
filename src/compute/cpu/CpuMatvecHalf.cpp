// Half-precision matrix-vector products (cpu::matrix_vector_multiply's float16 and
// complex32 storage): stored rows converted to float in L1-sized pieces and dotted at once.
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/RawRows.hpp"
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
#include <type_traits>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "CpuKernelsCommon.hpp"

namespace pycauset::cpu_detail {
namespace {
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
// half-precision storage S (row stride scols elements), added in float to y (kW floats per
// element, complex interleaved). The transposed product (v @ A of a plain dense A) by
// column blocks: each block's accumulator stays in L1, every stored row is read once over the
// blocks, and no reduction across tasks (it gathered columns through a transposing copy: v @ A
// of complex32 at n = 1024 0.59 ms, NumPy's complex64 0.10). x: planar xr / xi.
template <bool kC>
__attribute__((target("avx2,fma,f16c"))) void half_columns_f16c(const uint16_t* S, uint64_t srows, uint64_t scols,
                                                                 uint64_t j0, uint64_t j1, const float* xr,
                                                                 const float* xi, float* y) {
    constexpr uint64_t kW = kC ? 2 : 1;
    const uint64_t n = (j1 - j0) * kW;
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
// scaled_halves' loop over 8 values at a time: each widened to double, times s, rounded to float
// by round-to-odd (double_to_float_round_odd: then F16C's rounding to half is the correct one).
__attribute__((target("avx2,fma,f16c"))) inline __m128 round_odd_f16c(__m256d d) {
    const __m128 f = _mm256_cvtpd_ps(d);
    const __m256d back = _mm256_cvtps_pd(f);
    const __m256d abs = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    const __m256i lanes = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);  // (a 64-bit mask's low halves)
    const __m128i away = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
        _mm256_castpd_si256(_mm256_cmp_pd(_mm256_and_pd(back, abs), _mm256_and_pd(d, abs), _CMP_GT_OQ)), lanes));
    const __m128i inexact =
        _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(_mm256_cmp_pd(back, d, _CMP_NEQ_UQ)), lanes));
    __m128i u = _mm_add_epi32(_mm_castps_si128(f), away);  // (away: -1, one step back)
    u = _mm_or_si128(u, _mm_srli_epi32(inexact, 31));
    return _mm_castsi128_ps(u);
}
__attribute__((target("avx2,fma,f16c"))) void scaled_halves_f16c(const uint16_t* h, uint64_t n, double s, bool conj_odd,
                                                                   uint16_t* out) {
    const __m256d sv = _mm256_set1_pd(s);
    const __m128i flip = conj_odd ? _mm_set1_epi32(int32_t(0x80000000u)) : _mm_setzero_si128();  // (odd 16-bit lanes)
    uint64_t k = 0;
    for (; k + 8 <= n; k += 8) {
        const __m256 f = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + k)));
        const __m128 lo = round_odd_f16c(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(f)), sv));
        const __m128 hi = round_odd_f16c(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(f, 1)), sv));
        const __m128i o = _mm256_cvtps_ph(_mm256_set_m128(hi, lo), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + k), _mm_xor_si128(o, flip));
    }
    for (; k < n; ++k) {
        const uint16_t r = float16_t(static_cast<double>(detail::half_bits_to_float(h[k])) * s).bits;
        out[k] = conj_odd && (k & 1) ? uint16_t(r ^ 0x8000u) : r;
    }
}
__attribute__((target("avx2,fma,f16c"))) void halves_of_doubles_f16c(const double* d, uint64_t n, uint16_t* out) {
    uint64_t k = 0;
    for (; k + 8 <= n; k += 8) {
        const __m128 lo = round_odd_f16c(_mm256_loadu_pd(d + k)), hi = round_odd_f16c(_mm256_loadu_pd(d + k + 4));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + k), _mm256_cvtps_ph(_mm256_set_m128(hi, lo), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; k < n; ++k) out[k] = float16_t(d[k]).bits;
}
#endif
template <bool kC>
auto pick_half_row_dot() -> void (*)(const uint16_t*, uint64_t, const float*, const float*, float*) {
#ifdef PYCAUSET_HAS_F16C_ROWS
    if (cpu_has_avx2_f16c()) return half_row_dot_f16c<kC>;
#endif
    return half_row_dot<kC>;
}
// half_columns_f16c's loop where F16C is not there (or not compiled: MSVC).
template <bool kC>
void half_columns(const uint16_t* S, uint64_t srows, uint64_t scols, uint64_t j0, uint64_t j1, const float* xr,
                  const float* xi, float* y) {
    constexpr uint64_t kW = kC ? 2 : 1;
    const uint64_t n = (j1 - j0) * kW;
    for (uint64_t i = 0; i < srows; ++i) {
        const uint16_t* h = S + (i * scols + j0) * kW;
        for (uint64_t k = 0; k < n; k += kW) {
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
template <bool kC>
auto pick_half_columns() -> void (*)(const uint16_t*, uint64_t, uint64_t, uint64_t, uint64_t, const float*, const float*, float*) {
#ifdef PYCAUSET_HAS_F16C_ROWS
    if (cpu_has_avx2_f16c()) return half_columns_f16c<kC>;
#endif
    return half_columns<kC>;
}

// n stored half values (a complex32 one's parts: n even) times a real factor s, each rounded once
// to half (the view rule: half(double(x) * s)); conj_odd negates the odd ones (a conjugated
// complex32 view's imaginary parts). The values of a rounded view of half storage.
inline void scaled_halves(const uint16_t* h, uint64_t n, double s, bool conj_odd, uint16_t* out) {
#ifdef PYCAUSET_HAS_F16C_ROWS
    if (cpu_has_avx2_f16c()) return scaled_halves_f16c(h, n, s, conj_odd, out);
#endif
    for (uint64_t k = 0; k < n; ++k) {
        const uint16_t r = float16_t(static_cast<double>(detail::half_bits_to_float(h[k])) * s).bits;
        out[k] = conj_odd && (k & 1) ? uint16_t(r ^ 0x8000u) : r;
    }
}

// Rows [i0, i1) of m's view as their values in half precision: read in Wd (the exact product of
// a stored value and the factor, conjugated) and rounded once, as the written-out view holds them.
template <typename In, typename Wd>
void rounded_rows(const MatrixBase& m, uint64_t i0, uint64_t i1, In* out) {
    const uint64_t k = (i1 - i0) * m.cols();
    const core::PoolScratch<Wd> wide(k);
    read_rows(m, i0, i1, wide.get());
    // (Each double, a complex value's parts in order, to its half: the layouts match.)
    const auto* d = reinterpret_cast<const double*>(wide.get());
    auto* o = reinterpret_cast<uint16_t*>(out);
    const uint64_t n = k * (sizeof(Wd) / sizeof(double));
#ifdef PYCAUSET_HAS_F16C_ROWS
    if (cpu_has_avx2_f16c()) return halves_of_doubles_f16c(d, n, o);
#endif
    for (uint64_t q = 0; q < n; ++q) o[q] = float16_t(d[q]).bits;
}

// Half-precision storage (float16 / complex32; the entry's half rule), any class the bulk
// reader reads: tiles of stored rows (transposition and mirror applied: raw_rows), each row
// converted and dotted with x in L1 (half_row_dot), then the view. An element is conj(raw * s)
// when conjugated, else raw * s (ViewValue.hpp): y = conj(s) conj(R conj(x)), or s (R x). Tiles
// of at most 8K elements: their buffers come back from the heap, not fresh pages. The blocked
// complex128 reader ran complex32 at n = 1024 in 5-14 ms (NumPy's complex64 0.08).
// `rounded`: a dense view whose values are rounded products (view_rounds_values), read by its
// values (rounded_rows; sv 1, cj false) instead of its storage.
// (Function templates, not lambdas nested in generic lambdas: CLAUDE.md's MSVC rule.)
template <typename In, typename M>
bool half_matvec_rows(const M& typed, uint64_t rows, uint64_t cols, const std::vector<float>& xr,
                      const std::vector<float>& xi, std::complex<double> sv, bool cj,
                      std::conditional_t<std::is_same_v<In, complex_half>, std::complex<double>, double>* y,
                      const MatrixBase* rounded) {
    constexpr bool kC = std::is_same_v<In, complex_half>;
    using Wd = std::conditional_t<kC, std::complex<double>, double>;
    constexpr uint64_t kHalves = kC ? 2 : 1;
    // A rounded view under a real factor: its stored values scaled and rounded in bulk
    // (scaled_halves); under another factor read by the value reader (rounded_rows).
    const bool real_factor = rounded && rounded->get_scalar().imag() == 0.0;
    const double rs = rounded ? rounded->get_scalar().real() : 1.0;
    const bool conj_odd = kC && rounded && rounded->is_conjugated();
    const uint16_t* stored_halves = nullptr;  // (a dense storage's)
    if constexpr (cls::kind_v<M> == cls::Kind::Dense) stored_halves = reinterpret_cast<const uint16_t*>(typed.data());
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
    std::atomic<bool> ok{true};
    // A plain dense matrix (no window: the entry's rule) is dotted in place; other classes copy a
    // tile of stored rows first (tiles, below).
    if constexpr (cls::kind_v<M> == cls::Kind::Dense) {
        // Transposed (v @ A, A.T @ v): the storage a panel of stored rows at a time, its columns in
        // blocks (half_columns: a block's accumulator stays in L1), at least 32 blocks of whole AVX
        // vectors where it can, each block's sums kept from panel to panel. Blocks over the whole
        // storage walked every stored row per block, together a few pages of each row at a time: a
        // 4.2 GB float16 file at 1.2x the memory read 32 GB, 45 s against `H @ v` 2.0 s (catalog
        // 583); RAM storage 16 times through the read gate's window (ACCESS_PLANNER.md §2). Storage
        // read in place: 256 KB panels in one round of the pool, each worker its share of the
        // blocks through every panel in order, so the workers go down the stored rows together and
        // each panel's pages are read once (a round of the pool per panel cost 20-40 us each: 1.5-2x
        // the time). A copied panel (a file's, a rounded view's values: 16 MB) is copied across the
        // pool, then its blocks.
        if (typed.is_transposed()) {
            constexpr uint64_t kW = kC ? 2 : 1;
            const auto columns = pick_half_columns<kC>();
            const auto* S = reinterpret_cast<const uint16_t*>(typed.data());
            const uint64_t w = std::max<uint64_t>(8, ((rows + 31) / 32 + 7) / 8 * 8);
            const uint64_t nb = (rows + w - 1) / w;
            // A file's panel is copied out first, in contiguous pieces across the pool: read where
            // the blocks walk it, its pages came in at 0.7 GB/s, copied 1.2 (v @ H, 4.2 GB at 1.1x).
            const bool copied = rounded || typed.is_file_backed();
            const uint64_t panel_bytes = copied ? uint64_t{16} << 20 : uint64_t{256} << 10;
            const uint64_t pr = std::max<uint64_t>(1, panel_bytes / std::max<uint64_t>(rows * sizeof(In), 1));
            // (Each block's sums in a vector of its own: blocks of one array side by side shared
            // cache lines, v @ H at n = 4,000 2.6x the time.)
            std::vector<std::vector<float>> part(nb);
            for (uint64_t b = 0; b < nb; ++b) part[b].assign((std::min(rows, (b + 1) * w) - b * w) * kW, 0.0f);
            const auto stored = rounded ? rounded->transposed_clone() : nullptr;  // (its rows: the stored rows' values)
            auto block = [&](const uint16_t* panel, uint64_t p0, uint64_t p1, uint64_t b) {
                const uint64_t j0 = b * w, j1 = std::min(rows, j0 + w);
                columns(panel, p1 - p0, rows, j0, j1, xr.data() + p0, kC ? xi.data() + p0 : xr.data() + p0, part[b].data());
            };
            if (!copied) {
                const uint64_t workers = std::min<uint64_t>(nb, std::max<size_t>(1, ThreadPool::get_num_threads()));
                ParallelForFew(workers, [&](size_t t) {
                    for (uint64_t p0 = 0; p0 < cols; p0 += pr) {
                        const uint64_t p1 = std::min(cols, p0 + pr);
                        for (uint64_t b = nb * t / workers; b < nb * (t + 1) / workers; ++b) block(S + p0 * rows * kW, p0, p1, b);
                    }
                });
            }
            const core::PoolScratch<In> values(copied ? std::min(pr, cols) * rows : 0);
            // (A file's panels by the stored-rows source: the next one asked for ahead of its use,
            // a used one let go past what stays resident; on the explicit route, a file past the
            // memory, read into the walk's buffer: its values are the panel's, or scaled from it.
            // The value reader's rounded rows read no stored bytes: no route.)
            std::vector<uint64_t> starts;
            for (uint64_t p0 = 0; copied && p0 < cols; p0 += pr) starts.push_back(p0);
            starts.push_back(cols);
            const std::optional<core::ReadRoute> route =
                copied && (!rounded || real_factor) ? io::explicit_route(&typed, S) : std::nullopt;
            if (copied)
                io::StoredRows(io::pitched_rows(S, cols, rows * sizeof(In), typed.is_file_backed()), {std::move(starts)},
                               io::Passes::again, {}, route ? &*route : nullptr).for_each([&](const io::RowPiece& q) {
                const uint64_t p0 = q.r0, p1 = q.r1;
                const auto* at = reinterpret_cast<const uint16_t*>(q.data);  // (row p0's stored values)
                if (route && !rounded) {
                    ParallelFor(0, nb, [&](size_t b) { block(at, p0, p1, b); });
                    return;
                }
                const uint64_t step = std::max<uint64_t>(1, (uint64_t{1} << 15) / std::max<uint64_t>(rows, 1));
                ParallelFor(0, (p1 - p0 + step - 1) / step, [&](size_t t) {
                    const uint64_t r0 = p0 + t * step, r1 = std::min(p1, r0 + step);
                    In* o = values.get() + (r0 - p0) * rows;
                    if (!rounded)
                        std::memcpy(static_cast<void*>(o), at + (r0 - p0) * rows * kW, (r1 - r0) * rows * sizeof(In));
                    else if (real_factor)
                        scaled_halves(at + (r0 - p0) * rows * kW, (r1 - r0) * rows * kW, rs, conj_odd, reinterpret_cast<uint16_t*>(o));
                    else
                        rounded_rows<In, Wd>(*stored, r0, r1, o);
                });
                ParallelFor(0, nb, [&](size_t b) { block(reinterpret_cast<const uint16_t*>(values.get()), p0, p1, b); });
            });
            for (uint64_t j = 0; j < rows; ++j) {
                const float* acc = part[j / w].data() + (j % w) * kW;
                if constexpr (kC) {
                    const std::complex<double> raw_y(acc[0], acc[1]);
                    y[j] = cj ? std::conj(sv) * std::conj(raw_y) : sv * raw_y;
                } else {
                    y[j] = sv.real() * static_cast<double>(acc[0]);
                }
            }
            return true;
        }
    }
    // Tiles of rows [r0, r1), row r0's stored halves at `src` (a dense storage's: dotted there in
    // place, or scaled from there); other classes copy their stored rows (raw_rows: transposition and
    // mirrors applied), a rounded view under another factor reads its values.
    auto tiles = [&](const uint16_t* src, uint64_t r0, uint64_t r1) {
        ParallelFor(0, (r1 - r0 + tr - 1) / tr, [&](size_t blk) {
            const uint64_t i0 = r0 + blk * tr, i1 = std::min(r1, i0 + tr);
            const uint16_t* at = src ? src + (i0 - r0) * cols * kHalves : nullptr;
            std::unique_ptr<In[]> raw;
            const uint16_t* hb = at;
            if (!at || rounded) {
                raw.reset(new In[(i1 - i0) * cols]);
                if (real_factor && at) {
                    scaled_halves(at, (i1 - i0) * cols * kHalves, rs, conj_odd, reinterpret_cast<uint16_t*>(raw.get()));
                } else if (rounded) {
                    rounded_rows<In, Wd>(*rounded, i0, i1, raw.get());
                } else if (!raw_rows<In>(typed, i0, i1, raw.get())) {
                    ok = false;
                    return;
                }
                hb = reinterpret_cast<const uint16_t*>(raw.get());
            }
            for (uint64_t i = i0; i < i1; ++i) {
                float d[2];
                dot(hb + (i - i0) * cols * kHalves, cols, dx, dy, d);
                if constexpr (kC) {
                    const std::complex<double> raw_y(d[0], d[1]);
                    y[i] = cj ? std::conj(sv) * std::conj(raw_y) : sv * raw_y;
                } else {
                    y[i] = sv.real() * static_cast<double>(d[0]);
                }
            }
        });
    };
    // A file's stored rows (dense, read as stored) by the stored-rows source in 16 MB pieces: the
    // next one asked for while this one is dotted, or on the explicit route (a file past the memory)
    // read into the walk's buffer. They were dotted where the mapping has them, its pages faulted
    // in row by row (catalog 583's other half). The rows' sums do not depend on the pieces. RAM, or
    // a file that stays in memory: dotted in place at once (read_by_pieces).
    const bool as_stored = stored_halves && (!rounded || real_factor);
    const std::optional<core::ReadRoute> route = as_stored ? io::explicit_route(&typed, stored_halves) : std::nullopt;
    if (route || (as_stored && io::read_by_pieces(typed.is_file_backed(), stored_halves, rows * cols * sizeof(In)))) {
        const access::Layout L = io::pitched_rows(stored_halves, rows, cols * sizeof(In), true);
        io::StoredRows(L, io::pieces_by_bytes(L, 0, rows, 1, uint64_t{16} << 20), io::Passes::again, {},
                       route ? &*route : nullptr).for_each([&](const io::RowPiece& q) {
            tiles(reinterpret_cast<const uint16_t*>(q.data), q.r0, q.r1);
        });
    } else {
        tiles(stored_halves, 0, rows);
    }
    return ok;
}

template <typename In>
bool half_matvec_t(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    constexpr bool kC = std::is_same_v<In, complex_half>;
    using Wd = std::conditional_t<kC, std::complex<double>, double>;

    auto* out = result.get_data_type() == MatrixTraits<Wd>::data_type ? &cls::expect<DenseVector<Wd>>(result) : nullptr;
    if (!out || m.is_subview() || m.get_data_type() != (kC ? DataType::COMPLEX_FLOAT16 : DataType::FLOAT16)) return false;
    // The rows are dotted in float: right for a half-precision result (a vector of bool, 8-bit
    // integers or half precision). A wider vector (float64, 32 / 64-bit integers) makes the result
    // float64 / complex128, and its values float would round (2^24 + 1 became 2^24): the blocked
    // reader below computes those in double.
    const DataType vt = v.get_data_type();
    if (vt != DataType::BIT && vt != DataType::INT8 && vt != DataType::UINT8 && vt != DataType::FLOAT16 &&
        vt != DataType::COMPLEX_FLOAT16)
        return false;
    if (!kC && m.get_scalar().imag() != 0.0) return false;
    // A view whose values are rounded products (2 * H: each rounded to half, 2 * 40000 is inf) is
    // read by its values, the factor and conjugation in them (it was written out whole first:
    // `(H * 2) @ v` of a 4.2 GB float16 file wrote 4 GB, catalog 584).
    const bool rounded = view_rounds_values(m);
    if (rounded && m.get_structure() != Structure::DENSE) return false;
    const std::complex<double> sv = rounded ? std::complex<double>(1.0, 0.0) : m.get_scalar();
    const bool cj = kC && !rounded && m.is_conjugated();
    const uint64_t rows = m.rows(), cols = m.cols();
    std::vector<Wd> xw(cols);
    read_rows(*as_row_matrix(v), 0, 1, xw.data());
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
            ok = half_matvec_rows<In>(typed, rows, cols, xr, xi, sv, cj, out->data(), rounded ? &m : nullptr);
        }
    });
    if (!readable) return false;
    if (!ok) throw std::logic_error("matrix_vector_multiply: half storage the bulk reader reads, not a tile");
    out->set_scalar(1.0);
    debug_trace::set_last(kC ? "cpu.matvec.half_c32" : "cpu.matvec.half_f16");
    return true;
}
}  // namespace

bool half_matvec(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    return half_matvec_t<float16_t>(m, v, result) || half_matvec_t<complex_half>(m, v, result);
}

}  // namespace pycauset::cpu_detail
