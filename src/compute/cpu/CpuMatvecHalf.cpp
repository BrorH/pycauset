// Half-precision matrix-vector products (cpu::matrix_vector_multiply's float16 storage): stored
// rows converted to float in L1-sized pieces and dotted at once.
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/LongRun.hpp"
#include <optional>
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/WorkCount.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/Load.hpp"  // ResultPieces
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/math/EntryPlan.hpp"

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
// One stored row of float16 values times x: the row converted 256 elements at a time into an L1
// buffer and dotted at once, accumulated in float (the float32 gemv this replaced, over a
// converted copy). The AVX2 copy converts with F16C (vcvtph2ps), chosen at run time.
float half_row_dot(const uint16_t* h, uint64_t cols, const float* x) {
    constexpr uint64_t kChunk = 256;
    float buf[kChunk];
    float sr = 0.0f;
    for (uint64_t j0 = 0; j0 < cols; j0 += kChunk) {
        const uint64_t len = std::min(kChunk, cols - j0);
        for (uint64_t k = 0; k < len; ++k) buf[k] = detail::half_bits_to_float(h[j0 + k]);
#pragma omp simd reduction(+ : sr)
        for (uint64_t k = 0; k < len; ++k) sr += buf[k] * x[j0 + k];
    }
    return sr;
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define PYCAUSET_HAS_F16C_ROWS 1
__attribute__((target("avx2,fma,f16c"))) float half_row_dot_f16c(const uint16_t* h, uint64_t cols, const float* x) {
    constexpr uint64_t kChunk = 256;
    alignas(32) float buf[kChunk];
    float sr = 0.0f;
    for (uint64_t j0 = 0; j0 < cols; j0 += kChunk) {
        const uint64_t len = std::min(kChunk, cols - j0);
        uint64_t k = 0;
        for (; k + 8 <= len; k += 8)
            _mm256_store_ps(buf + k, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + j0 + k))));
        for (; k < len; ++k) buf[k] = detail::half_bits_to_float(h[j0 + k]);
#pragma omp simd reduction(+ : sr)
        for (uint64_t q = 0; q < len; ++q) sr += buf[q] * x[j0 + q];
    }
    return sr;
}
// y[j] = sum_i S[i][j] x_i over stored rows i in [0, srows) and columns [j0, j1) of a dense
// half-precision storage S (row stride scols elements), added in float to y. The transposed
// product (v @ A of a plain dense A) by column blocks: each block's accumulator stays in L1,
// every stored row is read once over the blocks, and no reduction across tasks (it gathered
// columns through a transposing copy).
__attribute__((target("avx2,fma,f16c"))) void half_columns_f16c(const uint16_t* S, uint64_t srows, uint64_t scols,
                                                                 uint64_t j0, uint64_t j1, const float* x, float* y) {
    const uint64_t n = j1 - j0;
    for (uint64_t i = 0; i < srows; ++i) {
        const uint16_t* h = S + i * scols + j0;
        const __m256 vr = _mm256_set1_ps(x[i]);
        uint64_t k = 0;
        for (; k + 8 <= n; k += 8) {
            const __m256 a = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + k)));
            _mm256_storeu_ps(y + k, _mm256_fmadd_ps(a, vr, _mm256_loadu_ps(y + k)));
        }
        for (; k < n; ++k) y[k] += detail::half_bits_to_float(h[k]) * x[i];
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
__attribute__((target("avx2,fma,f16c"))) void scaled_halves_f16c(const uint16_t* h, uint64_t n, double s, uint16_t* out) {
    const __m256d sv = _mm256_set1_pd(s);
    uint64_t k = 0;
    for (; k + 8 <= n; k += 8) {
        const __m256 f = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + k)));
        const __m128 lo = round_odd_f16c(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(f)), sv));
        const __m128 hi = round_odd_f16c(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(f, 1)), sv));
        const __m128i o = _mm256_cvtps_ph(_mm256_set_m128(hi, lo), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + k), o);
    }
    for (; k < n; ++k) out[k] = float16_t(static_cast<double>(detail::half_bits_to_float(h[k])) * s).bits;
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
auto pick_half_row_dot() -> float (*)(const uint16_t*, uint64_t, const float*) {
#ifdef PYCAUSET_HAS_F16C_ROWS
    if (cpu_has_avx2_f16c()) return half_row_dot_f16c;
#endif
    return half_row_dot;
}
// half_columns_f16c's loop where F16C is not there (or not compiled: MSVC).
void half_columns(const uint16_t* S, uint64_t srows, uint64_t scols, uint64_t j0, uint64_t j1, const float* x, float* y) {
    for (uint64_t i = 0; i < srows; ++i) {
        const uint16_t* h = S + i * scols + j0;
        for (uint64_t k = 0; k < j1 - j0; ++k) y[k] += detail::half_bits_to_float(h[k]) * x[i];
    }
}
auto pick_half_columns() -> void (*)(const uint16_t*, uint64_t, uint64_t, uint64_t, uint64_t, const float*, float*) {
#ifdef PYCAUSET_HAS_F16C_ROWS
    if (cpu_has_avx2_f16c()) return half_columns_f16c;
#endif
    return half_columns;
}

// n stored half values times a real factor s, each rounded once to half (the view rule:
// half(double(x) * s)). The values of a rounded view of half storage.
inline void scaled_halves(const uint16_t* h, uint64_t n, double s, uint16_t* out) {
#ifdef PYCAUSET_HAS_F16C_ROWS
    if (cpu_has_avx2_f16c()) return scaled_halves_f16c(h, n, s, out);
#endif
    for (uint64_t k = 0; k < n; ++k) out[k] = float16_t(static_cast<double>(detail::half_bits_to_float(h[k])) * s).bits;
}

// Rows [i0, i1) of m's view as their values in half precision: read in double (the exact product
// of a stored value and the factor) and rounded once, as the written-out view holds them.
void rounded_rows(const MatrixBase& m, uint64_t i0, uint64_t i1, float16_t* out) {
    const uint64_t n = (i1 - i0) * m.cols();
    const core::Plan held = scratch_plan<double>(n);
    const core::PoolScratch<double> wide(n);
    read_rows(m, i0, i1, wide.get());
    const double* d = wide.get();
    auto* o = reinterpret_cast<uint16_t*>(out);
#ifdef PYCAUSET_HAS_F16C_ROWS
    if (cpu_has_avx2_f16c()) return halves_of_doubles_f16c(d, n, o);
#endif
    for (uint64_t q = 0; q < n; ++q) o[q] = float16_t(d[q]).bits;
}

// float16 storage (the entry's half rule), any class the bulk reader reads: tiles of stored rows
// (transposition and mirror applied: raw_rows), each row converted and dotted with x in L1
// (half_row_dot), then the factor. Tiles of at most 8K elements: their buffers come back from the
// heap, not fresh pages. `rounded`: a dense view whose values are rounded products
// (view_rounds_values), read by its values (rounded_rows; s 1) instead of its storage.
// (Function templates, not lambdas nested in generic lambdas: CLAUDE.md's MSVC rule.)
template <typename M>
bool half_matvec_rows(const M& typed, uint64_t rows, uint64_t cols, const std::vector<float>& x, double s, ResultPieces<double>& y,
                      const MatrixBase* rounded) {
    // A rounded view under a real factor: its stored values scaled and rounded in bulk
    // (scaled_halves); under another factor read by the value reader (rounded_rows).
    const bool real_factor = rounded && rounded->get_scalar().imag() == 0.0;
    const double rs = rounded ? rounded->get_scalar().real() : 1.0;
    const uint16_t* stored_halves = nullptr;  // (a dense storage's)
    if constexpr (cls::kind_v<M> == cls::Kind::Dense) stored_halves = reinterpret_cast<const uint16_t*>(typed.data(PYCAUSET_READ));
    const auto dot = pick_half_row_dot();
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
            const auto columns = pick_half_columns();
            const auto* S = reinterpret_cast<const uint16_t*>(typed.data(PYCAUSET_READ));
            const uint64_t w = std::max<uint64_t>(8, ((rows + 31) / 32 + 7) / 8 * 8);
            const uint64_t nb = (rows + w - 1) / w;
            // A file's panel is copied out first, in contiguous pieces across the pool: read where
            // the blocks walk it, its pages came in at 0.7 GB/s, copied 1.2 (v @ H, 4.2 GB at 1.1x).
            const bool copied = rounded || typed.is_file_backed();
            const uint64_t panel_bytes = copied ? uint64_t{16} << 20 : uint64_t{256} << 10;
            const uint64_t pr = std::max<uint64_t>(1, panel_bytes / std::max<uint64_t>(rows * sizeof(float16_t), 1));
            // (Each block's sums in a vector of its own: blocks of one array side by side shared
            // cache lines, v @ H at n = 4,000 2.6x the time.)
            const core::Plan sums = scratch_plan<float>(rows);
            std::vector<core::PoolScratch<float>> part(nb);
            for (uint64_t b = 0; b < nb; ++b) part[b] = core::PoolScratch<float>(std::min(rows, (b + 1) * w) - b * w, /*zeroed=*/true);
            const auto stored = rounded ? rounded->transposed_clone() : nullptr;  // (its rows: the stored rows' values)
            auto block = [&](const uint16_t* panel, uint64_t p0, uint64_t p1, uint64_t b) {
                const uint64_t j0 = b * w, j1 = std::min(rows, j0 + w);
                columns(panel, p1 - p0, rows, j0, j1, x.data() + p0, part[b].data());
            };
            if (!copied) {
                const uint64_t workers = std::min<uint64_t>(nb, std::max<size_t>(1, ThreadPool::get_num_threads()));
                ParallelForFew(workers, [&](size_t t) {
                    for (uint64_t p0 = 0; p0 < cols; p0 += pr) {
                        core::check_interrupt();
                        const uint64_t p1 = std::min(cols, p0 + pr);
                        for (uint64_t b = nb * t / workers; b < nb * (t + 1) / workers; ++b) block(S + p0 * rows, p0, p1, b);
                    }
                });
            }
            const core::Plan held = scratch_plan<float16_t>(copied ? std::min(pr, cols) * rows : 0);
            const core::PoolScratch<float16_t> values(copied ? std::min(pr, cols) * rows : 0);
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
                io::StoredRows(io::pitched_rows(S, cols, rows * sizeof(float16_t), &typed), {std::move(starts)},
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
                    float16_t* o = values.get() + (r0 - p0) * rows;
                    if (!rounded)
                        std::memcpy(static_cast<void*>(o), at + (r0 - p0) * rows, (r1 - r0) * rows * sizeof(float16_t));
                    else if (real_factor)
                        scaled_halves(at + (r0 - p0) * rows, (r1 - r0) * rows, rs, reinterpret_cast<uint16_t*>(o));
                    else
                        rounded_rows(*stored, r0, r1, o);
                });
                ParallelFor(0, nb, [&](size_t b) { block(reinterpret_cast<const uint16_t*>(values.get()), p0, p1, b); });
            });
            y.write(rows, [&](uint64_t j0, uint64_t j1, double* p) {
                for (uint64_t j = j0; j < j1; ++j) p[j - j0] = s * static_cast<double>(part[j / w][j % w]);
            });
            return true;
        }
    }
    // Tiles of rows [r0, r1), row r0's stored halves at `src` (a dense storage's: dotted there in
    // place, or scaled from there); other classes copy their stored rows (raw_rows: transposition and
    // mirrors applied), a rounded view under another factor reads its values.
    auto tiles = [&](const uint16_t* src, uint64_t r0, uint64_t r1, double* y0) {
        const uint64_t most = std::min(tr, r1 - r0);
        const core::Plan held = scratch_plan<float16_t>(src && !rounded ? 0 : most * cols + raw_rows_scratch(typed, most, cols), core::Per::Thread);
        ParallelFor(0, (r1 - r0 + tr - 1) / tr, [&](size_t blk) {
            const uint64_t i0 = r0 + blk * tr, i1 = std::min(r1, i0 + tr);
            const uint16_t* at = src ? src + (i0 - r0) * cols : nullptr;
            std::optional<core::PoolScratch<float16_t>> raw;  // (the pool's: a tile past 128 KiB from new[]
                                                               // gave its pages back on Windows each time)
            const uint16_t* hb = at;
            if (!at || rounded) {
                raw.emplace((i1 - i0) * cols);
                if (real_factor && at) {
                    scaled_halves(at, (i1 - i0) * cols, rs, reinterpret_cast<uint16_t*>(raw->get()));
                } else if (rounded) {
                    rounded_rows(*rounded, i0, i1, raw->get());
                } else if (!raw_rows<float16_t>(typed, i0, i1, 0, cols, raw->get())) {
                    ok = false;
                    return;
                }
                hb = reinterpret_cast<const uint16_t*>(raw->get());
            }
            for (uint64_t i = i0; i < i1; ++i) y0[i - r0] = s * static_cast<double>(dot(hb + (i - i0) * cols, cols, x.data()));
        });
    };
    // A file's stored rows (dense, read as stored) by the stored-rows source in 16 MB pieces: the
    // next one asked for while this one is dotted, or on the explicit route (a file past the memory)
    // read into the walk's buffer. They were dotted where the mapping has them, its pages faulted
    // in row by row (catalog 583's other half). The rows' sums do not depend on the pieces. RAM, or
    // a file that stays in memory: dotted in place at once (io::walk_of).
    const bool as_stored = stored_halves && (!rounded || real_factor);
    const std::optional<io::Walk> walk = as_stored ? io::walk_of(typed, stored_halves, 0, rows * cols * sizeof(float16_t)) : std::nullopt;
    if (walk) {
        const access::Layout L = io::pitched_rows(stored_halves, rows, cols * sizeof(float16_t), true);
        io::StoredRows(L, io::pieces_by_bytes(L, 0, rows, 1, uint64_t{16} << 20), io::Passes::again, {},
                       walk->explicit_route()).for_each([&](const io::RowPiece& q) {
            tiles(reinterpret_cast<const uint16_t*>(q.data), q.r0, q.r1, y.at(q.r0, q.r1).get());
            y.done(q.r0, q.r1);
        });
        y.finish();
    } else {
        y.write(rows, [&](uint64_t r0, uint64_t r1, double* y0) { tiles(stored_halves ? stored_halves + r0 * cols : nullptr, r0, r1, y0); });
    }
    return ok;
}

// In: the half storage type (float16_t), as raw_rows takes it.
template <typename In>
bool half_matvec_t(const MatrixBase& m, const VectorBase& v, DenseVector<double>& out) {
    if (m.is_subview() || m.get_data_type() != MatrixTraits<In>::data_type) return false;
    // The rows are dotted in float: right for a half-precision result (a vector of bool, 8-bit
    // integers or half precision). A wider vector (float64, 32 / 64-bit integers) makes the result
    // float64, and its values float would round (2^24 + 1 became 2^24): the blocked reader below
    // computes those in double.
    const DataType vt = v.get_data_type();
    if (vt != DataType::BIT && vt != DataType::INT8 && vt != DataType::UINT8 && vt != DataType::FLOAT16)
        return false;
    if (m.get_scalar().imag() != 0.0) return false;
    // A view whose values are rounded products (2 * H: each rounded to half, 2 * 40000 is inf) is
    // read by its values, the factor in them (it was written out whole first: `(H * 2) @ v` of a
    // 4.2 GB float16 file wrote 4 GB, catalog 584).
    const bool rounded = view_rounds_values(m);
    if (rounded && m.get_structure() != Structure::DENSE) return false;
    const double s = rounded ? 1.0 : m.get_scalar().real();
    const uint64_t rows = m.rows(), cols = m.cols();
    auto xw = vector_values<double>(v);
    std::vector<float> x(cols);
    for (uint64_t k = 0; k < cols; ++k) x[k] = static_cast<float>(xw[k]);
    bool readable = false, ok = true;
    visit_matrix(m, [&](const auto& typed) {
        if constexpr (has_raw_rows_v<In, std::decay_t<decltype(typed)>>) {
            readable = true;
            ResultPieces<double> y(out);
            ok = half_matvec_rows(typed, rows, cols, x, s, y, rounded ? &m : nullptr);
        }
    });
    if (!readable) return false;
    if (!ok) throw std::logic_error("matrix_vector_multiply: half storage the bulk reader reads, not a tile");
    work::add(double(rows) * double(cols), work::Route::product);  // (each row's dot: core/WorkCount.hpp)
    out.set_scalar(1.0);
    debug_trace::set_last("cpu.matvec.half_f16");
    return true;
}
}  // namespace

bool half_matvec(const MatrixBase& m, const VectorBase& v, VectorBase& result) {
    bool done = false;
    visit_dtype_in<double>(result.get_data_type(), [&](auto) {
        done = half_matvec_t<float16_t>(m, v, cls::expect<DenseVector<double>>(result));
    });
    return done;
}

}  // namespace pycauset::cpu_detail
