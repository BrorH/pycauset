// Half-precision matrix-vector products (CpuSolver::matrix_vector_multiply's float16 and
// complex32 storage): stored rows converted to float in L1-sized pieces and dotted at once.
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/ParallelUtils.hpp"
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
    const std::complex<double> sv = m.get_scalar();
    const bool cj = kC && m.is_conjugated();
    if (!kC && sv.imag() != 0.0) return false;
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
            ok = half_matvec_rows<In>(typed, rows, cols, xr, xi, sv, cj, out->data());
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
