// CpuSolver: element-wise add / subtract / multiply / divide (split from CpuSolver.cpp, review 4.2):
// the kernels, internal to src/compute/cpu. Compiled per operator and per kind of result dtype
// (CpuElementwise{Add,Subtract,Multiply}{Int,Float}.cpp, CpuElementwiseDivide.cpp; the entry
// points, routing by result dtype, in CpuElementwise.cpp). Each unit defines `kIntegerUnit` and
// `kIntegerWidth` (integer units: 1 for 8 / 16-bit results, 2 for 32 / 64-bit, the *IntWide.cpp
// units; 0 for float units) before including this file and instantiates only its own dtypes: one
// file for all four operators and twelve dtypes took 6 minutes and 7.1 GB to compile (session
// 11), one integer unit for every width 3.6 GB (session 12).
#pragma once
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include <complex>
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64 (PLAN 6.0); never <cblas.h> / <lapacke.h>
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
#include <cstring>
#include <atomic>
#include <functional>
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include <iostream>
#include <limits>
#include <random>
#include "CpuKernelsCommon.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/core/Int128.hpp"

namespace pycauset {
using namespace cpu_detail;

namespace {
    // out[k] = tab[2 ua[k] + ub[k]] for unpacked bits (0 / 1 bytes): masks on the cells' bit
    // patterns (all ones where a bit is set), which vectorize; an index into tab is a gather per
    // element, and `?:` on floats became branches (random bits: X / Y of two closures 0.77 ->
    // 2.2 ms at n = 1024; session 12). Exact for every T (no arithmetic on the values).
    template <typename T>
    void pick4(const bool* __restrict ua, const bool* __restrict ub, uint64_t m, const T* tab, T* __restrict out) {
        static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);
        using U = std::conditional_t<sizeof(T) == 1, uint8_t, std::conditional_t<sizeof(T) == 2, uint16_t,
                  std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>>;
        U t[4];
        std::memcpy(t, tab, sizeof t);
        U tmp[256];
        for (uint64_t k0 = 0; k0 < m; k0 += 256) {
            const uint64_t len = std::min<uint64_t>(256, m - k0);
            for (uint64_t k = 0; k < len; ++k) {
                const U ma = static_cast<U>(U(0) - static_cast<U>(ua[k0 + k])), mb = static_cast<U>(U(0) - static_cast<U>(ub[k0 + k]));
                tmp[k] = static_cast<U>((t[0] & ~ma & ~mb) | (t[1] & ~ma & mb) | (t[2] & ma & ~mb) | (t[3] & ma & mb));
            }
            std::memcpy(out + k0, tmp, len * sizeof(T));
        }
    }

    // pick4 over two bit rows of `len` bits from bit 0 of each. 1-byte cells: eight at a time by
    // masks from one byte of each row (kSpreadByte * 0xff: 0xff where the bit is set), no
    // unpacking (int8 X + Y of two closures 0.37 -> 0.1 ms of row work at n = 1024; session 12).
    template <typename T>
    void pick4_bits(const uint64_t* wa, const uint64_t* wb, uint64_t len, const T* tab, T* __restrict out) {
        uint64_t k = 0;
        if constexpr (sizeof(T) == 1) {
            uint64_t t[4];
            for (int q = 0; q < 4; ++q) {
                uint8_t b;
                std::memcpy(&b, tab + q, 1);
                t[q] = 0x0101010101010101ULL * b;
            }
            const auto* ba = reinterpret_cast<const uint8_t*>(wa);
            const auto* bb = reinterpret_cast<const uint8_t*>(wb);
            for (; k + 8 <= len; k += 8) {
                const uint64_t ma = kSpreadByte[ba[k / 8]] * 0xffu, mb = kSpreadByte[bb[k / 8]] * 0xffu;
                const uint64_t v = (t[0] & ~ma & ~mb) | (t[1] & ~ma & mb) | (t[2] & ma & ~mb) | (t[3] & ma & mb);
                std::memcpy(out + k, &v, 8);
            }
        }
        bool ua[256], ub[256];
        for (uint64_t k0 = k; k0 < len; k0 += 256) {
            const uint64_t m = std::min<uint64_t>(256, len - k0);
            unpack_bits(wa, k0, m, ua);
            unpack_bits(wb, k0, m, ub);
            pick4(ua, ub, m, tab, out + k0);
        }
    }

    // --- SIMD Infrastructure for Phase 4 ---
    
    bool has_avx2() { return cpu_has_avx2(); }  // CpuKernelsCommon.hpp (CPU and OS state)

    template<typename T>
    using SimdKernel = void(*)(T* dst, const T* a, const T* b, size_t n);

    // Scalar fallbacks (Auto-vectorizable)
    template<typename T> void scalar_add(T* dst, const T* a, const T* b, size_t n) {
        for(size_t i=0; i<n; ++i) dst[i] = static_cast<T>(scalar::WrapPlus{}(a[i], b[i]));
    }
    template<typename T> void scalar_sub(T* dst, const T* a, const T* b, size_t n) {
        for(size_t i=0; i<n; ++i) dst[i] = static_cast<T>(scalar::WrapMinus{}(a[i], b[i]));
    }
    template<typename T> void scalar_mul(T* dst, const T* a, const T* b, size_t n) {
        for(size_t i=0; i<n; ++i) dst[i] = static_cast<T>(scalar::WrapMultiplies{}(a[i], b[i]));
    }
    template<typename T> void scalar_div(T* dst, const T* a, const T* b, size_t n) { 
        for(size_t i=0; i<n; ++i) dst[i] = a[i] / b[i]; 
    }

    // The AVX2 variant: the same loop, compiled for AVX2 (GCC / Clang `target`; the compiler
    // vectorises it) and chosen at run time by has_avx2(). It replaces eight hand-written
    // intrinsic copies of `+ - * /` (review 3.4 C-15). Under MSVC the attribute is empty and this
    // is the plain loop.
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    #define PYCAUSET_AVX2_TARGET __attribute__((target("avx2")))
#else
    #define PYCAUSET_AVX2_TARGET
#endif
    template <typename T, typename Op>
    PYCAUSET_AVX2_TARGET void avx2_binary(T* __restrict dst, const T* __restrict a, const T* __restrict b, size_t n) {
        for (size_t i = 0; i < n; ++i) dst[i] = Op{}(a[i], b[i]);
    }
#undef PYCAUSET_AVX2_TARGET

    // Discriminators
    template<typename T> SimdKernel<T> get_add_kernel() { return scalar_add<T>; }
    template<typename T> SimdKernel<T> get_sub_kernel() { return scalar_sub<T>; }
    template<typename T> SimdKernel<T> get_mul_kernel() { return scalar_mul<T>; }
    template<typename T> SimdKernel<T> get_div_kernel() { return scalar_div<T>; }

    // Explicit specializations for runtime dispatch
#if defined(__x86_64__) || defined(_M_X64)
    template<> inline SimdKernel<float> get_add_kernel<float>() { return has_avx2() ? avx2_binary<float, std::plus<>> : scalar_add<float>; }
    template<> inline SimdKernel<float> get_sub_kernel<float>() { return has_avx2() ? avx2_binary<float, std::minus<>> : scalar_sub<float>; }
    template<> inline SimdKernel<float> get_mul_kernel<float>() { return has_avx2() ? avx2_binary<float, std::multiplies<>> : scalar_mul<float>; }
    template<> inline SimdKernel<float> get_div_kernel<float>() { return has_avx2() ? avx2_binary<float, std::divides<>> : scalar_div<float>; }
    
    template<> inline SimdKernel<double> get_add_kernel<double>() { return has_avx2() ? avx2_binary<double, std::plus<>> : scalar_add<double>; }
    template<> inline SimdKernel<double> get_sub_kernel<double>() { return has_avx2() ? avx2_binary<double, std::minus<>> : scalar_sub<double>; }
    template<> inline SimdKernel<double> get_mul_kernel<double>() { return has_avx2() ? avx2_binary<double, std::multiplies<>> : scalar_mul<double>; }
    template<> inline SimdKernel<double> get_div_kernel<double>() { return has_avx2() ? avx2_binary<double, std::divides<>> : scalar_div<double>; }
#endif

    // Value bounds, measured while writing (PLAN F1.2): an integer result's exact extremes, one
// min / max per written block while it is in cache, kept with the result (derived-value cache) so
// the next integer operation needs no scan. Only when the cache is on (nothing would keep them).
template <typename T>
struct BlockExtremes {
    std::vector<T> lo, hi;
    bool on = false;
    explicit BlockExtremes(size_t blocks) {
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            on = derived_cache::enabled().load(std::memory_order_relaxed) && blocks > 0;
            if (on) { lo.resize(blocks); hi.resize(blocks); }
        }
    }
    void measure(size_t blk, const T* __restrict p, size_t n) {
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            if (!on || n == 0) return;
            T l = p[0], h = p[0];
            for (size_t k = 0; k < n; ++k) {
                const T v = p[k];
                l = v < l ? v : l;
                h = h < v ? v : h;
            }
            lo[blk] = l;
            hi[blk] = h;
        }
    }
    // Several pieces into one block (a task writing many row segments); `first` starts it.
    void include(size_t blk, const T* __restrict p, size_t n, bool first) {
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            if (!on || n == 0) return;
            const T l0 = lo[blk], h0 = hi[blk];
            measure(blk, p, n);
            if (!first) { lo[blk] = std::min(lo[blk], l0); hi[blk] = std::max(hi[blk], h0); }
        }
    }
    void record(const MatrixBase& result) {
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            if (!on) return;
            Extremes e;
            e.lo.kind = e.hi.kind = ReductionValue::Kind::Int;
            e.lo.i = static_cast<int128>(*std::min_element(lo.begin(), lo.end()));
            e.hi.i = static_cast<int128>(*std::max_element(hi.begin(), hi.end()));
            record_extremes(result, e);
        }
    }
};

template<typename T>
    void parallel_simd_binary_op(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, SimdKernel<T> kernel) {
        if (a.is_transposed() || b.is_transposed() || result.is_transposed()) {
            // Fallback for non-contiguous memory layouts
            throw std::runtime_error("SIMD path requires contiguous memory (transpose not supported yet)");
        }
        // Assume dense checks passed by caller
        const T* a_ptr = reinterpret_cast<const DenseMatrix<T>&>(a).data();
        const T* b_ptr = reinterpret_cast<const DenseMatrix<T>&>(b).data();
        T* res_ptr = reinterpret_cast<DenseMatrix<T>&>(result).data();
        size_t total = result.rows() * result.cols();
        
        size_t block_size = 32768 / sizeof(T); // L1/L2 cache friendly chunk
        size_t num_blocks = (total + block_size - 1) / block_size;
        
        BlockExtremes<T> ext(num_blocks);
        ParallelFor(0, num_blocks, [&](size_t block_idx) {
            size_t start = block_idx * block_size;
            size_t end = std::min(start + block_size, total);
            kernel(res_ptr + start, a_ptr + start, b_ptr + start, end - start);
            ext.measure(block_idx, res_ptr + start, end - start);
        });
        ext.record(result);
    }

    template<typename T>
    bool try_fast_simd(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, SimdKernel<T> kernel) {
        if (auto* rd = dynamic_cast<DenseMatrix<T>*>(&result)) {
            if (auto* ad = dynamic_cast<const DenseMatrix<T>*>(&a)) {
                if (auto* bd = dynamic_cast<const DenseMatrix<T>*>(&b)) {
                    // Raw flat pointers only for full spans (not transposed, not a window).
                    auto full_span = [](const DenseMatrix<T>* m) { return !m->is_transposed() && !m->is_subview(); };
                    bool is_contiguous = full_span(rd) && full_span(ad) && full_span(bd);
                                         
                    if (is_contiguous &&
                        ad->rows() == bd->rows() && ad->cols() == bd->cols() &&
                        rd->rows() == ad->rows() && rd->cols() == ad->cols() &&
                        rd->get_scalar() == 1.0 && ad->get_scalar() == 1.0 && bd->get_scalar() == 1.0) {
                            parallel_simd_binary_op<T>(a, b, result, kernel);
                            return true;
                    }
                }
            }
        }
        return false;
    }
}

namespace {
    // Logical rows of an operand, as T, through the typed row reader (ViewRead.hpp): int64 for
    // integer results (lossless for every integer type, wrapping views exact), double for real,
    // complex128 for complex results. Rows [i0, i1) of the RESULT, broadcast from the operand
    // (one row or one column). Returns false when the reader cannot read the operand (lazy
    // closures, windows of structured classes).
    template <typename T>
    using wide_of_t = std::conditional_t<is_std_complex_v<T>, std::complex<double>,
                                         std::conditional_t<std::is_integral_v<T>, int64_t, double>>;

    template <typename T>
    bool load_rows(const MatrixBase& m, uint64_t i0, uint64_t i1, uint64_t cols, std::vector<T>& dst) {
        using W = wide_of_t<T>;
        const uint64_t mr = m.rows(), mc = m.cols();
        const uint64_t r0 = mr == 1 ? 0 : i0, r1 = mr == 1 ? 1 : i1;
        // Stored in T already, no view: the bulk reader straight into dst (no wide copy and no
        // per-element view rule). Tiles of rows in parallel; ParallelFor wants >= 32 items. A
        // one-row operand is read here too when it is not broadcast (a vector's single row).
        const bool unbroadcast = mc == cols && (mr != 1 || i1 - i0 == 1);
        if (unbroadcast && m.get_scalar() == std::complex<double>(1.0, 0.0) && !m.is_conjugated()) {
            bool done = false;
            visit_matrix(m, [&](const auto& typed) {
                using M = std::decay_t<decltype(typed)>;
                using In = std::decay_t<decltype(typed.get(0, 0))>;
                if constexpr (std::is_same_v<In, T> && has_raw_rows_v<T, M>) {
                    dst.resize((i1 - i0) * cols);
                    const uint64_t n = r1 - r0, tile = std::clamp<uint64_t>(n / 32, 1, 32);
                    std::atomic<bool> ok{true};
                    ParallelFor(0, (n + tile - 1) / tile, [&](size_t t) {
                        const uint64_t a = r0 + t * tile, b = std::min(r1, a + tile);
                        if (!raw_rows<T>(typed, a, b, dst.data() + (a - r0) * cols)) ok = false;
                    });
                    done = ok;
                } else if constexpr (std::is_same_v<In, bool> && !std::is_same_v<T, bool> && has_raw_rows_v<bool, M> &&
                                     (std::is_arithmetic_v<T> || is_std_complex_v<T>)) {
                    // Bits counted in T (C / C, B + 1.5): unpacked to bytes, then cast (through
                    // the double rows: 7.8 ms for a 1024 x 1024 B / B, NumPy 0.9; session 11).
                    dst.resize((i1 - i0) * cols);
                    const uint64_t n = r1 - r0, tile = std::clamp<uint64_t>(n / 32, 1, 32);
                    if constexpr (std::is_same_v<M, DenseMatrix<bool>>) {
                        if (n < 32 && !typed.is_transposed() && !typed.is_subview()) {
                            // A few long rows (a vector): spans of each row unpacked and cast in
                            // parallel (one thread unpacked a 2^20 bool vector: B / B 11 ms).
                            const auto* bytes = static_cast<const uint8_t*>(typed.require_mapper()->get_data());
                            tiles_and_spans(n, cols, 1, [&](uint64_t q0, uint64_t q1, uint64_t jb, uint64_t je) {
                                bool tmp[1024];
                                for (uint64_t q = q0; q < q1; ++q) {
                                    const auto* w = reinterpret_cast<const uint64_t*>(bytes + (r0 + q) * typed.stride_bytes());
                                    T* out = dst.data() + q * cols;
                                    for (uint64_t j = jb; j < je; j += 1024) {
                                        const uint64_t len = std::min<uint64_t>(1024, je - j);
                                        unpack_bits(w, j, len, tmp);
                                        for (uint64_t k = 0; k < len; ++k) out[j + k] = tmp[k] ? T(1) : T(0);
                                    }
                                }
                            });
                            done = true;
                            return;
                        }
                    }
                    std::atomic<bool> ok{true};
                    ParallelFor(0, (n + tile - 1) / tile, [&](size_t t) {
                        const uint64_t a = r0 + t * tile, b = std::min(r1, a + tile);
                        std::unique_ptr<bool[]> bits(new bool[(b - a) * cols]);
                        if (!raw_rows<bool>(typed, a, b, bits.get())) {
                            ok = false;
                            return;
                        }
                        T* out = dst.data() + (a - r0) * cols;
                        for (uint64_t k = 0; k < (b - a) * cols; ++k) out[k] = bits[k] ? T(1) : T(0);
                    });
                    done = ok;
                }
            });
            if (done) return true;
        }
        if constexpr (std::is_same_v<T, W>) {
            if (unbroadcast) {  // straight into dst, no copy pass
                dst.resize((i1 - i0) * cols);
                return pycauset::read_rows(m, r0, r1, dst.data());
            }
        }
        std::vector<W> w((r1 - r0) * mc);
        if (!pycauset::read_rows(m, r0, r1, w.data())) return false;
        dst.resize((i1 - i0) * cols);
        for (uint64_t i = i0; i < i1; ++i) {
            const W* src = w.data() + (mr == 1 ? 0 : i - i0) * mc;
            T* out = dst.data() + (i - i0) * cols;
            for (uint64_t j = 0; j < cols; ++j) {
                const W v = src[mc == 1 ? 0 : j];
                if constexpr (std::is_same_v<T, bool>) out[j] = v != W(0);
                else if constexpr (std::is_same_v<T, pycauset::float16_t>) out[j] = pycauset::float16_t(v);
                else out[j] = static_cast<T>(v);
            }
        }
        return true;
    }

    template <typename Op>
    void binary_op_complex16_impl(const MatrixBase& a, const MatrixBase& b, DenseMatrix<complex_half>& out, Op op) {
        const uint64_t rows = out.rows();
        const uint64_t cols = out.cols();
        if (!is_broadcast_compatible_dim(a.rows(), rows) ||
            !is_broadcast_compatible_dim(a.cols(), cols) ||
            !is_broadcast_compatible_dim(b.rows(), rows) ||
            !is_broadcast_compatible_dim(b.cols(), cols)) {
            throw std::invalid_argument("operands could not be broadcast together");
        }

        const bool t_c = out.is_transposed();
        const uint64_t storage_cols = out.base_cols();
        complex_half* dst = out.data();

        // Two plain complex_float16 operands of the result's shape (the common case): straight
        // from the interleaved buffers, widened to complex128, rounded once (no row buffers).
        {
            const auto* da = dynamic_cast<const DenseMatrix<complex_half>*>(&a);
            const auto* db = dynamic_cast<const DenseMatrix<complex_half>*>(&b);
            if (da && db && !t_c && is_plain(a) && is_plain(b) && a.rows() == rows && a.cols() == cols &&
                b.rows() == rows && b.cols() == cols && storage_cols == cols && a.base_cols() == cols &&
                b.base_cols() == cols) {
                // In chunks: halves to floats (F16C where present), the op in double as before,
                // back to halves (per element through std::complex and the scalar conversions:
                // 8-10 ns, X + Y at n = 1024 3.7 ms vs NumPy's complex64 1.4; session 11).
                const auto* ha = reinterpret_cast<const uint16_t*>(da->data());
                const auto* hb = reinterpret_cast<const uint16_t*>(db->data());
                auto* hd = reinterpret_cast<uint16_t*>(dst);
                ParallelForRange(0, rows * cols, [&](size_t k0, size_t k1) {
                    constexpr size_t kC = 256;
                    float fa[2 * kC], fb[2 * kC], fz[2 * kC];
                    for (size_t c0 = k0; c0 < k1; c0 += kC) {
                        const size_t len = std::min(kC, k1 - c0);
                        halves_to_floats(ha + 2 * c0, fa, 2 * len);
                        halves_to_floats(hb + 2 * c0, fb, 2 * len);
                        for (size_t q = 0; q < len; ++q) {
                            const std::complex<double> z = op(std::complex<double>(fa[2 * q], fa[2 * q + 1]),
                                                              std::complex<double>(fb[2 * q], fb[2 * q + 1]));
                            fz[2 * q] = static_cast<float>(z.real());
                            fz[2 * q + 1] = static_cast<float>(z.imag());
                        }
                        floats_to_halves(fz, hd + 2 * c0, 2 * len);
                    }
                });
                out.set_scalar(1.0);
                return;
            }
        }

        // Dense operands with any view (transpose, factor, conjugation, broadcast): read straight
        // from storage in complex128, rounded once, over row tiles x column spans (a vector's
        // conj view ran on one thread through the row buffers: 50 ms for 2^20 elements).
        if (!t_c && storage_cols == cols) {
            StridedReader<std::complex<double>> ra, rb;
            if (make_strided_reader(a, rows, cols, ra) && make_strided_reader(b, rows, cols, rb)) {
                constexpr uint64_t TILE = 64;
                tiles_and_spans(rows, cols, TILE, [&](uint64_t i0, uint64_t i1, uint64_t jb, uint64_t je) {
                    std::complex<double> bufa[TILE], bufb[TILE];
                    float fz[2 * TILE];
                    for (uint64_t j0 = jb; j0 < je; j0 += TILE) {
                        const uint64_t j1 = std::min<uint64_t>(je, j0 + TILE);
                        for (uint64_t i = i0; i < i1; ++i) {
                            ra.row(i, j0, j1, bufa);
                            rb.row(i, j0, j1, bufb);
                            for (uint64_t k = 0; k < j1 - j0; ++k) {  // rounded as complex_half(z): float, then half
                                const std::complex<double> z = op(bufa[k], bufb[k]);
                                fz[2 * k] = static_cast<float>(z.real());
                                fz[2 * k + 1] = static_cast<float>(z.imag());
                            }
                            floats_to_halves(fz, reinterpret_cast<uint16_t*>(dst + i * cols + j0), 2 * (j1 - j0));
                        }
                    }
                });
                out.set_scalar(1.0);
                return;
            }
        }

        // Operands through the typed row reader (complex128 rows, a block at a time), rounded
        // once to complex32 (the entry normalises operands: every one is row-readable).
        {
            const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 18) / std::max<uint64_t>(cols, 1));
            std::vector<std::complex<double>> ba, bb;
            bool typed = true;
            for (uint64_t i0 = 0; i0 < rows && typed; i0 += block) {
                const uint64_t i1 = std::min(rows, i0 + block);
                if (!(typed = load_rows<std::complex<double>>(a, i0, i1, cols, ba) &&
                              load_rows<std::complex<double>>(b, i0, i1, cols, bb))) break;
                ParallelFor(i0, i1, [&](size_t ii) {
                    const uint64_t i = static_cast<uint64_t>(ii);
                    for (uint64_t j = 0; j < cols; ++j) {
                        const std::complex<double> vc = op(ba[(i - i0) * cols + j], bb[(i - i0) * cols + j]);
                        const uint64_t idx = t_c ? (j * storage_cols + i) : (i * storage_cols + j);
                        dst[idx] = complex_half(vc);
                    }
                });
            }
            if (typed) {
                out.set_scalar(1.0);
                return;
            }
        }

        throw std::logic_error("element-wise (complex32): an operand the row readers do not read (the entry normalises operands)");
    }

}  // namespace

namespace {
    // Kernel: packed narrow (below): rows of two triangles of a narrower integer U into a triangle
    // of T, widened on read. A function template, not a lambda nested in the generic one
    // (CLAUDE.md's MSVC rule on the enclosing aliases).
    template <typename T, typename U, typename Op>
    void narrow_triangle_rows(const TriangularMatrix<U>& ta, const TriangularMatrix<U>& tb, TriangularMatrix<T>& tr,
                              Op op) {
        tr.ensure_unique();  // first: it may move the storage
        auto* zb = static_cast<uint8_t*>(tr.require_mapper()->get_data());
        const auto* xb = static_cast<const uint8_t*>(ta.require_mapper()->get_data());
        const auto* yb = static_cast<const uint8_t*>(tb.require_mapper()->get_data());
        const uint64_t n = tr.base_rows();
        const bool diag = tr.has_diagonal();
        ParallelFor(0, n, [&](size_t i) {
            const uint64_t first = diag ? i : i + 1;
            if (first >= n) return;
            const U* __restrict x = reinterpret_cast<const U*>(xb + ta.get_row_offset(i));
            const U* __restrict y = reinterpret_cast<const U*>(yb + tb.get_row_offset(i));
            T* __restrict z = reinterpret_cast<T*>(zb + tr.get_row_offset(i));
            const uint64_t len = n - first;
            for (uint64_t k = 0; k < len; ++k) z[k] = static_cast<T>(op(static_cast<T>(x[k]), static_cast<T>(y[k])));
        });
    }
    template <typename T, typename U, typename Op>
    void narrow_span(const U* x, const U* y, T* z, uint64_t n, Op op) {
        for (uint64_t k = 0; k < n; ++k) z[k] = static_cast<T>(op(static_cast<T>(x[k]), static_cast<T>(y[k])));
    }

    // The storage of a plain, full, unbroadcast DenseMatrix<T> (its rows are the logical rows),
    // else nullptr.
    template <typename T>
    const T* in_place_rows(const MatrixBase& m, uint64_t rows, uint64_t cols) {
        if constexpr (std::is_same_v<T, bool>) {
            return nullptr;  // bit storage
        } else {
            const auto* d = dynamic_cast<const DenseMatrix<T>*>(&m);
            if (!d || d->rows() != rows || d->cols() != cols || d->base_cols() != cols || d->is_transposed() ||
                d->is_subview() || d->is_conjugated() || d->get_scalar() != std::complex<double>(1.0, 0.0))
                return nullptr;
            return d->data();
        }
    }

    // a op b over result rows in blocks: operands through load_rows, then write(i, j, value)
    // for the stored columns [range(i).first, range(i).second) of each result row (only those
    // are computed: a symmetric or triangular result computes half). False if an operand is
    // unreadable.
    template <typename T, typename Op, typename Range, typename Write>
    bool rows_binary(const MatrixBase& a, const MatrixBase& b, uint64_t rows, uint64_t cols, Op op, Range range,
                     Write write) {
        // Many rows: tiles of about 16K elements, each loaded and computed by one task in its own
        // cache-sized buffers. One pair of block buffers of 2^18 elements, fresh each call, cost
        // their page faults (more than the arithmetic: X / X of a 1024 x 1024 float64 triangle
        // 2.1 ms, NumPy's dense 0.7; session 11).
        if (rows >= 64) {
            const T* pa = in_place_rows<T>(a, rows, cols);
            const T* pb = in_place_rows<T>(b, rows, cols);
            const uint64_t tile = std::max<uint64_t>(1, (uint64_t{1} << 14) / std::max<uint64_t>(cols, 1));
            std::atomic<bool> ok{true};
            ParallelFor(0, (rows + tile - 1) / tile, [&](size_t t) {
                const uint64_t i0 = t * tile, i1 = std::min(rows, i0 + tile);
                std::vector<T> la, lb;
                if ((!pa && !load_rows<T>(a, i0, i1, cols, la)) || (!pb && !load_rows<T>(b, i0, i1, cols, lb))) {
                    ok = false;
                    return;
                }
                const T* xa = pa ? pa + i0 * cols : la.data();
                const T* xb = pb ? pb + i0 * cols : lb.data();
                for (uint64_t i = i0; i < i1; ++i) {
                    const T* x = xa + (i - i0) * cols;
                    const T* y = xb + (i - i0) * cols;
                    const auto [lo, hi] = range(i);
                    for (uint64_t j = lo; j < hi; ++j) write(i, j, static_cast<T>(op(x[j], y[j])));
                }
            });
            return ok;
        }
        const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 18) / std::max<uint64_t>(cols, 1));
        std::vector<T> ba, bb;
        for (uint64_t i0 = 0; i0 < rows; i0 += block) {
            const uint64_t i1 = std::min(rows, i0 + block);
            // A plain full dense operand of type T is read in place (copying it into the
            // row buffer was a pass over memory for nothing).
            const T* pa = in_place_rows<T>(a, rows, cols);
            const T* pb = in_place_rows<T>(b, rows, cols);
            if ((!pa && !load_rows<T>(a, i0, i1, cols, ba)) || (!pb && !load_rows<T>(b, i0, i1, cols, bb))) return false;
            const T* xa = pa ? pa + i0 * cols : ba.data();
            const T* xb = pb ? pb + i0 * cols : bb.data();
            // Rows x column spans (a vector's one row ran on one thread).
            tiles_and_spans(i1 - i0, cols, 1, [&](uint64_t r0, uint64_t r1, uint64_t jb, uint64_t je) {
                for (uint64_t i = i0 + r0; i < i0 + r1; ++i) {
                    const T* x = xa + (i - i0) * cols;
                    const T* y = xb + (i - i0) * cols;
                    const auto [lo, hi] = range(i);
                    for (uint64_t j = std::max(lo, jb); j < std::min(hi, je); ++j) write(i, j, static_cast<T>(op(x[j], y[j])));
                }
            });
        }
        return true;
    }

    // Reads exactly its storage: plain, or a transposed diagonal / symmetric matrix (transposing
    // those changes no element).
    bool reads_as_stored(const MatrixBase& m) {
        if (is_plain(m)) return true;
        const Structure s = m.get_structure();
        return (s == Structure::DIAGONAL || s == Structure::SYMMETRIC) && !m.is_subview() &&
               m.get_scalar() == std::complex<double>(1.0, 0.0) && !m.is_conjugated();
    }

    // A float / complex packed operand whose logical stored elements are its stored values through
    // the view rule, element by element (a factor, conjugation; no window, not a transposed layout
    // other than a symmetric or diagonal one). Finite factors only (a structural zero times inf),
    // and not antisymmetric (its diagonal reads +0 whatever the factor, F-078).
    bool stored_view(const MatrixBase& m) {
        if (m.is_subview() || is_integer_or_bit(m.get_data_type())) return false;
        const std::complex<double> f = m.get_scalar();
        if (!std::isfinite(f.real()) || !std::isfinite(f.imag())) return false;
        const Structure s = m.get_structure();
        if (s == Structure::DIAGONAL || s == Structure::SYMMETRIC) return true;
        return (s == Structure::TRIANGULAR || s == Structure::HERMITIAN || s == Structure::SKEW_HERMITIAN) &&
               !m.is_transposed();
    }

    // The view rule's value of a stored element as T, as the general kernel reads it (the wide
    // logical value, then cast).
    template <typename T, typename In>
    inline T viewed_as(const In& raw, std::complex<double> s, bool conj) {
        const std::complex<double> z = pycauset::view_value(raw, s, conj);
        if constexpr (is_std_complex_v<T>) return static_cast<T>(z);
        else return static_cast<T>(z.real());
    }

    // One stored row of the symmetric-rows kernel past its diagonal (k = 1 .. len - 1): z = op(+-x,
    // +-y), the signs fixed per call (a factor -1, an antisymmetric transpose) so the loop has no
    // per-element branch and vectorizes (with one, int8 S + S ran at 0.18x NumPy, n = 1024).
    // Integer negation wraps, as the view rule's (ViewValue.hpp).
    template <bool NA, bool NB, typename UA, typename UB, typename T, typename Op>
    void sym_row(const UA* __restrict x, const UB* __restrict y, T* __restrict z, uint64_t len, Op op) {
        auto neg = [](T v) -> T {
            if constexpr (std::is_integral_v<T>)
                return static_cast<T>(std::make_unsigned_t<T>(0) - static_cast<std::make_unsigned_t<T>>(v));
            else return -v;
        };
        for (uint64_t k = 1; k < len; ++k) {
            T u = static_cast<T>(x[k]);
            T v = static_cast<T>(y[k]);
            if constexpr (NA) u = neg(u);
            if constexpr (NB) v = neg(v);
            z[k] = static_cast<T>(op(u, v));
        }
    }

    // Kernel: packed complex32 (the complex_float16 counterpart of `packed` below; the structure
    // resolver keeps a complex32 structure only for this case). Contract: a, b and result one
    // packed class C of complex_half (triangular, diagonal or the symmetric family) with the same
    // structure, triangle and storage size, each operand read as stored or a stored_view; the op
    // in complex128 per stored element, rounded once (float, then half, as complex_half(z)), the
    // halves converted a span at a time (F16C). False outside the contract.
    template <typename C, typename Op>
    bool packed_complex16(const MatrixBase& a, const MatrixBase& b, C* res, Op op) {
        const auto* ca = dynamic_cast<const C*>(&a);
        const auto* cb = dynamic_cast<const C*>(&b);
        if (!res || !ca || !cb || !is_plain(*res)) return false;
        if (a.get_structure() != res->get_structure() || b.get_structure() != res->get_structure()) return false;
        if (a.rows() != res->rows() || b.rows() != res->rows()) return false;
        if constexpr (requires { res->has_diagonal(); }) {
            if (ca->has_diagonal() != res->has_diagonal() || cb->has_diagonal() != res->has_diagonal()) return false;
        }
        const bool pa = reads_as_stored(a), pb = reads_as_stored(b);
        if (!(pa || stored_view(a)) || !(pb || stored_view(b))) return false;
        const size_t bytes = res->require_mapper()->get_data_size();
        if (ca->require_mapper()->get_data_size() != bytes || cb->require_mapper()->get_data_size() != bytes) return false;
        const auto* xa = reinterpret_cast<const uint16_t*>(ca->data());
        const auto* xb = reinterpret_cast<const uint16_t*>(cb->data());
        auto* xz = reinterpret_cast<uint16_t*>(res->data());
        const std::complex<double> sa = a.get_scalar(), sb = b.get_scalar();
        const bool ja = a.is_conjugated(), jb = b.is_conjugated();
        debug_trace::set_last("cpu.elementwise.packed_c16");
        ParallelForRange(0, bytes / sizeof(complex_half), [&](size_t k0, size_t k1) {
            constexpr size_t kC = 256;
            float fa[2 * kC], fb[2 * kC], fz[2 * kC];
            for (size_t c0 = k0; c0 < k1; c0 += kC) {
                const size_t len = std::min(kC, k1 - c0);
                halves_to_floats(xa + 2 * c0, fa, 2 * len);
                halves_to_floats(xb + 2 * c0, fb, 2 * len);
                for (size_t q = 0; q < len; ++q) {
                    const std::complex<float> ra(fa[2 * q], fa[2 * q + 1]), rb(fb[2 * q], fb[2 * q + 1]);
                    const std::complex<double> va = pa ? std::complex<double>(ra) : pycauset::view_value(ra, sa, ja);
                    const std::complex<double> vb = pb ? std::complex<double>(rb) : pycauset::view_value(rb, sb, jb);
                    const std::complex<double> z = op(va, vb);
                    fz[2 * q] = static_cast<float>(z.real());
                    fz[2 * q + 1] = static_cast<float>(z.imag());
                }
                floats_to_halves(fz, xz + 2 * c0, 2 * len);
            }
        });
        res->set_scalar(1.0);
        return true;
    }

    // The element-wise kernels (review N.1b, review/features/NORMALISER.md), tried in this order;
    // each states its contract in its comment and declines (falls through) outside it:
    //   identity result   an IdentityMatrix result: one value, op(a(0, 0), b(0, 0));
    //   closure pair      two C +- C^T closures, symmetric-family or dense result: 4-value tables of the
    //                     bits (C^T's below the diagonal of a dense one);
    //   symmetric rows    symmetric-family operands (of T or bits; factor +-1, transposes) and result;
    //   bit triangles     two causal matrices of one layout, triangle of T: a 4-value table;
    //   packed            operands and result of one packed layout read as stored: flat loop;
    //   dense plain       dense T, no view, full spans: flat loop recording the extremes;
    //   dense strided     dense numeric storage with views into a plain dense result, tiled;
    //   rows              anything the row readers read (every class but structured windows),
    //                     written straight into a fresh result's rows.
    // The entry (LinearAlgebra.cpp elementwise_entry) normalises operands (math/Normaliser.hpp):
    // every operand reaching here is row-readable, so there is no element-by-element path; an
    // operand outside every contract is a logic error.
    template <typename T, typename Op>
    void binary_op_impl(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, Op op) {
        const uint64_t rows = result.rows();
        const uint64_t cols = result.cols();

        if (!is_broadcast_compatible_dim(a.rows(), rows) ||
            !is_broadcast_compatible_dim(a.cols(), cols) ||
            !is_broadcast_compatible_dim(b.rows(), rows) ||
            !is_broadcast_compatible_dim(b.cols(), cols)) {
            throw std::invalid_argument("operands could not be broadcast together");
        }

        const bool a_full = (a.rows() == rows) && (a.cols() == cols);
        const bool b_full = (b.rows() == rows) && (b.cols() == cols);

        // Kernel: identity result. Contract: the result is an IdentityMatrix (no storage; its
        // value is its factor): op of the operands' (0, 0) elements, two reads.
        if (result.get_structure() == Structure::IDENTITY) {
            if (rows > 0 && cols > 0) {
                T va, vb;
                if constexpr (is_std_complex_v<T>) {
                    va = static_cast<T>(a.get_element_as_complex(0, 0));
                    vb = static_cast<T>(b.get_element_as_complex(0, 0));
                } else {
                    va = pycauset::scalar::from_double<T>(a.get_element_as_double(0, 0));
                    vb = pycauset::scalar::from_double<T>(b.get_element_as_double(0, 0));
                }
                const T v = op(va, vb);
                if constexpr (is_std_complex_v<T>) result.set_scalar(std::complex<double>(v));
                else result.set_scalar(static_cast<double>(v));
            }
            return;
        }

        // Every kernel up to the dense ones below reads a structured class or a view over bits:
        // skipped outright for three dense matrices (their failing dynamic_casts, each a type-name
        // strcmp across the shared libraries, were a quarter of a 2 x 2 A + B: 1.3 us, NumPy 0.3;
        // session 12).
        const bool all_dense = a.get_structure() == Structure::DENSE && b.get_structure() == Structure::DENSE &&
                               result.get_structure() == Structure::DENSE;
        if (!all_dense) {
        // Kernel: closure pair. Two C +- C^T closures (unmaterialized, int32 / float64 cells, a real factor) into a
        // symmetric-family result: above the diagonal each operand's cell is one of two values
        // (its `one` where its bit is set, `zero` where not, through its factor), so each stored
        // result cell is one of four, picked by the two bits; the diagonal is op(diagonals).
        // Packing both operands first cost two n^2 passes (X + Y 3.2 ms at n = 1024; session 11).
        if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
            // (lone / lzero: the cells below the diagonal, the mirror: negated for C - C^T.)
            struct Cells { T one, zero, diag, lone, lzero; const TriangularMatrix<bool>* bits; };
            auto cells_of = [&](const MatrixBase& m) -> std::optional<Cells> {
                const std::complex<double> f0 = m.get_scalar();
                if (m.is_subview() || f0.imag() != 0.0) return std::nullopt;
                auto from = [&](const auto* c) -> std::optional<Cells> {
                    if (!c || c->is_materialized()) return std::nullopt;
                    // A transposed C - C^T is its negative (C + C^T its own transpose).
                    const std::complex<double> f = (m.is_transposed() && c->sign() < 0) ? -f0 : f0;
                    // (The cell type from the parameter, not the enclosing generic lambda's alias:
                    // CLAUDE.md's MSVC rule, three integer instantiations since session 12.)
                    auto logical = [&](auto raw) -> T {
                        using U = decltype(raw);
                        T v = static_cast<T>(view_value(raw, f, false).real());
                        if constexpr (std::is_integral_v<U>) {
                            if (scalar::is_exact_int_factor(f))
                                v = static_cast<T>(scalar::wrap_scale<U>(raw, static_cast<int64_t>(f.real())));
                        }
                        return v;
                    };
                    const bool anti = c->sign() < 0;
                    auto mirror = [anti](auto raw) { return anti ? static_cast<decltype(raw)>(-raw) : raw; };
                    return Cells{logical(c->one()), logical(c->zero()), anti ? T(0) : logical(c->zero()),
                                 logical(mirror(c->one())), logical(mirror(c->zero())), &c->bits()};
                };
                if (auto r = with_int_cells<BitClosure>(m, from)) return r;
                return from(dynamic_cast<const BitClosure<double>*>(&m));
            };
            auto* rs = dynamic_cast<SymmetricMatrix<T>*>(&result);
            const Structure rst = result.get_structure();
            if (rs && a_full && b_full && rows == cols && is_plain(result) &&
                (rst == Structure::SYMMETRIC || rst == Structure::ANTISYMMETRIC)) {
                const auto ca = cells_of(a), cb = cells_of(b);
                if (ca && cb) {
                    const T tab[4] = {static_cast<T>(op(ca->zero, cb->zero)), static_cast<T>(op(ca->zero, cb->one)),
                                      static_cast<T>(op(ca->one, cb->zero)), static_cast<T>(op(ca->one, cb->one))};
                    const bool anti_out = rst == Structure::ANTISYMMETRIC;
                    const T d = anti_out ? T(0) : static_cast<T>(op(ca->diag, cb->diag));
                    rs->ensure_unique();  // first: it may move the storage
                    auto* zb = static_cast<uint8_t*>(rs->require_mapper()->get_data());
                    const auto* ab = reinterpret_cast<const uint8_t*>(ca->bits->data());
                    const auto* bb = reinterpret_cast<const uint8_t*>(cb->bits->data());
                    debug_trace::set_last("cpu.elementwise.closure_pair");
                    ParallelFor(0, rows, [&](size_t i) {
                        T* z = reinterpret_cast<T*>(zb + rs->get_row_offset(i));
                        z[0] = d;
                        const uint64_t len = ca->bits->row_bits(i);  // columns i + 1 .. n - 1
                        const auto* wa = reinterpret_cast<const uint64_t*>(ab + ca->bits->get_row_offset(i));
                        const auto* wb = reinterpret_cast<const uint64_t*>(bb + cb->bits->get_row_offset(i));
                        // By bytes or unpacked blocks (a shift per element kept it scalar: X + Y
                        // 0.53 ms at n = 1024, NumPy's bool or 0.12; atlas session 12).
                        pick4_bits(wa, wb, len, tab, z + 1);
                    });
                    return;
                }
            }
            // A dense result (a symmetric and an antisymmetric closure: X + Y has no structure):
            // above the diagonal as above, below it the same four values of the mirrored cells,
            // picked by C^T's bits (one bit transpose per operand), op(diagonals) between. It went
            // through the row reader: X + Y 4.7 ms at n = 1024, NumPy 0.12 (session 12).
            auto* rd = dynamic_cast<DenseMatrix<T>*>(&result);
            if (rd && a_full && b_full && rows == cols && rows > 0 && is_plain(result) &&
                result.get_structure() == Structure::DENSE && rd->base_cols() == cols) {
                const auto ca = cells_of(a), cb = cells_of(b);
                if (ca && cb) {
                    auto tbits = [](const Cells& c) { return convert(*c.bits->transposed_clone(), DataType::BIT, Keep::Dense); };
                    const auto ta = tbits(*ca), tb = tbits(*cb);
                    const auto* la = dynamic_cast<const DenseMatrix<bool>*>(ta.get());
                    const auto* lb = dynamic_cast<const DenseMatrix<bool>*>(tb.get());
                    if (la && lb) {
                        const T up[4] = {static_cast<T>(op(ca->zero, cb->zero)), static_cast<T>(op(ca->zero, cb->one)),
                                         static_cast<T>(op(ca->one, cb->zero)), static_cast<T>(op(ca->one, cb->one))};
                        const T lo[4] = {static_cast<T>(op(ca->lzero, cb->lzero)), static_cast<T>(op(ca->lzero, cb->lone)),
                                         static_cast<T>(op(ca->lone, cb->lzero)), static_cast<T>(op(ca->lone, cb->lone))};
                        const T d = static_cast<T>(op(ca->diag, cb->diag));
                        rd->ensure_unique();
                        T* zd = rd->data();
                        const auto* ab = reinterpret_cast<const uint8_t*>(ca->bits->data());
                        const auto* bb = reinterpret_cast<const uint8_t*>(cb->bits->data());
                        const uint64_t* law = la->data();
                        const uint64_t* lbw = lb->data();
                        const uint64_t sa = la->stride_bytes() / 8, sb = lb->stride_bytes() / 8;
                        debug_trace::set_last("cpu.elementwise.closure_pair_dense");
                        ParallelFor(0, rows, [&](size_t i) {
                            T* z = zd + i * cols;
                            pick4_bits(law + i * sa, lbw + i * sb, i, lo, z);  // columns 0 .. i - 1 (C^T's row i)
                            z[i] = d;
                            pick4_bits(reinterpret_cast<const uint64_t*>(ab + ca->bits->get_row_offset(i)),
                                       reinterpret_cast<const uint64_t*>(bb + cb->bits->get_row_offset(i)), ca->bits->row_bits(i),
                                       up, z + i + 1);
                        });
                        return;
                    }
                }
            }
        }

        // Kernel: symmetric rows. Symmetric-family operands and result (symmetric / antisymmetric storage, of T or bits,
        // no window, factor or conjugation): the stored upper triangles row by row. A transposed
        // antisymmetric operand reads its stored values mirrored (K.T = -K) off the diagonal; a
        // transposed symmetric one as stored; an antisymmetric result keeps a +0 diagonal (F-078).
        // K.T + K.T, K.T * K and S + S for a bool S ran per element: 10-15 ms at n = 1024,
        // NumPy 0.1-1.0 (session 11).
        if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
            auto sym_kind = [](Structure st) { return st == Structure::SYMMETRIC || st == Structure::ANTISYMMETRIC; };
            auto* rs = dynamic_cast<SymmetricMatrix<T>*>(&result);
            // Factor 1 or -1 (an antisymmetric K.T is K with factor -1): -1 negates exactly, wrapping
            // for integers as the view rule does (ViewValue.hpp).
            auto unit_factor = [](const MatrixBase& m) {
                const std::complex<double> f = m.get_scalar();
                return f.imag() == 0.0 && (f.real() == 1.0 || f.real() == -1.0);
            };
            auto plain_sym = [&](const MatrixBase& m) {
                return sym_kind(m.get_structure()) && !m.is_subview() && !m.is_conjugated() && unit_factor(m);
            };
            if (rs && a_full && b_full && rows == cols && is_plain(result) && sym_kind(result.get_structure()) &&
                plain_sym(a) && plain_sym(b)) {
                auto run_sym = [&](const auto* sa, const auto* sb) -> bool {
                    if (!sa || !sb) return false;
                    const bool anti_out = result.get_structure() == Structure::ANTISYMMETRIC;
                    const bool ma = a.is_transposed(), mb = b.is_transposed();
                    const bool fa = a.get_scalar().real() < 0, fb = b.get_scalar().real() < 0;
                    auto neg = [](T v) -> T {
                        if constexpr (std::is_integral_v<T>) return static_cast<T>(std::make_unsigned_t<T>(0) - static_cast<std::make_unsigned_t<T>>(v));
                        else return -v;
                    };
                    rs->ensure_unique();  // first: it may move the storage
                    auto* zb = static_cast<uint8_t*>(rs->require_mapper()->get_data());
                    const auto* ab = static_cast<const uint8_t*>(sa->require_mapper()->get_data());
                    const auto* bb = static_cast<const uint8_t*>(sb->require_mapper()->get_data());
                    using UA = std::decay_t<decltype(sa->get(0, 0))>;
                    using UB = std::decay_t<decltype(sb->get(0, 0))>;
                    debug_trace::set_last("cpu.elementwise.symmetric_rows");
                    ParallelFor(0, rows, [&](size_t i) {
                        const UA* x = reinterpret_cast<const UA*>(ab + sa->get_row_offset(i));
                        const UB* y = reinterpret_cast<const UB*>(bb + sb->get_row_offset(i));
                        T* z = reinterpret_cast<T*>(zb + rs->get_row_offset(i));
                        const uint64_t len = rows - i;
                        // An antisymmetric operand's diagonal is +0 whatever is stored (F-078).
                        T dx = sa->is_antisymmetric() ? T(0) : static_cast<T>(x[0]);
                        T dy = sb->is_antisymmetric() ? T(0) : static_cast<T>(y[0]);
                        if (fa && !sa->is_antisymmetric()) dx = neg(dx);
                        if (fb && !sb->is_antisymmetric()) dy = neg(dy);
                        z[0] = anti_out ? T(0) : static_cast<T>(op(dx, dy));
                        // Real storage: the mirror is the identity or (antisymmetric) a negation,
                        // so each operand is +-stored off the diagonal.
                        const bool na = fa != (ma && sa->is_antisymmetric()), nb = fb != (mb && sb->is_antisymmetric());
                        if (na && nb) sym_row<true, true>(x, y, z, len, op);
                        else if (na) sym_row<true, false>(x, y, z, len, op);
                        else if (nb) sym_row<false, true>(x, y, z, len, op);
                        else sym_row<false, false>(x, y, z, len, op);
                    });
                    return true;
                };
                // Narrower integer storage into a wider integer result (the value-bounds dtype:
                // uint16 S - S is int32, exact in it): the same rows, widened on read. Through the
                // general kernel uint16 S - S took 2.9 ms at n = 1024, NumPy 0.24.
                auto narrow = [&](auto* tag) -> bool {
                    using U = std::remove_pointer_t<decltype(tag)>;
                    // (And integers into a float that holds them exactly: int8 S / S is float32.)
                    if constexpr ((std::is_integral_v<T> && sizeof(U) < sizeof(T)) ||
                                  (std::is_floating_point_v<T> && std::numeric_limits<U>::digits <= std::numeric_limits<T>::digits)) {
                        return run_sym(dynamic_cast<const SymmetricMatrix<U>*>(&a), dynamic_cast<const SymmetricMatrix<U>*>(&b));
                    } else {
                        return false;
                    }
                };
                if (run_sym(dynamic_cast<const SymmetricMatrix<T>*>(&a), dynamic_cast<const SymmetricMatrix<T>*>(&b)) ||
                    run_sym(dynamic_cast<const SymmetricMatrix<bool>*>(&a), dynamic_cast<const SymmetricMatrix<bool>*>(&b)) ||
                    narrow(static_cast<int8_t*>(nullptr)) || narrow(static_cast<uint8_t*>(nullptr)) ||
                    narrow(static_cast<int16_t*>(nullptr)) || narrow(static_cast<uint16_t*>(nullptr)) ||
                    narrow(static_cast<int32_t*>(nullptr)) || narrow(static_cast<uint32_t*>(nullptr)))
                    return;
            }
        }

        // Kernel: bit triangles. Two causal matrices (bit triangles of one layout) into a triangle of T (C + D, C - D,
        // C * D counted in an integer or float dtype): each stored row's two bits pick one of
        // the four values op(0 | 1, 0 | 1). Through int64 rows and a per-element write: C + D at
        // n = 4000 took 100 ms, NumPy's int32 sum 20 (session 11).
        if constexpr (std::is_arithmetic_v<T> || is_std_complex_v<T>) {
            const auto* ta = dynamic_cast<const TriangularMatrix<bool>*>(&a);
            const auto* tb = dynamic_cast<const TriangularMatrix<bool>*>(&b);
            auto* tr = dynamic_cast<TriangularMatrix<T>*>(&result);
            if (ta && tb && tr && a_full && b_full && is_plain(a) && is_plain(b) && is_plain(result) &&
                ta->has_diagonal() == tb->has_diagonal() && tr->has_diagonal() == ta->has_diagonal()) {
                const T zero(0), one(1);
                const T tab[4] = {static_cast<T>(op(zero, zero)), static_cast<T>(op(zero, one)),
                                  static_cast<T>(op(one, zero)), static_cast<T>(op(one, one))};
                if (tab[0] == zero) {  // zeros stay zero: the triangle holds the result
                    tr->ensure_unique();  // first: it may move the storage
                    auto* rb = static_cast<uint8_t*>(tr->require_mapper()->get_data());
                    const auto* abytes = reinterpret_cast<const uint8_t*>(ta->data());
                    const auto* bbytes = reinterpret_cast<const uint8_t*>(tb->data());
                    // The table as t0 + x c1 + y c2 + x y c3 (exact: its values are op of 0 / 1, small
                    // integers), over bits unpacked a byte at a time: vectorizes (a bit pair at a time
                    // ran C + D at 0.3x NumPy's bool add, n = 1024; session 11).
                    using A = std::conditional_t<std::is_integral_v<T>, int64_t, T>;
                    const A t0 = A(tab[0]), c1 = A(tab[2]) - t0, c2 = A(tab[1]) - t0, c3 = A(tab[3]) - A(tab[2]) - A(tab[1]) + t0;
                    ParallelFor(0, rows, [&](size_t i) {
                        const uint64_t len = ta->row_bits(i);
                        const auto* wa = reinterpret_cast<const uint64_t*>(abytes + ta->get_row_offset(i));
                        const auto* wb = reinterpret_cast<const uint64_t*>(bbytes + tb->get_row_offset(i));
                        T* __restrict out = reinterpret_cast<T*>(rb + tr->get_row_offset(i));
                        bool ua[256], ub[256];
                        for (uint64_t k0 = 0; k0 < len; k0 += 256) {
                            const uint64_t m = std::min<uint64_t>(256, len - k0);
                            unpack_bits(wa, k0, m, ua);
                            unpack_bits(wb, k0, m, ub);
                            if constexpr (std::is_integral_v<T>) {
                                // Masks, not products, in T's unsigned twin (exact mod 2^bits; the
                                // results fit T): byte operations that vectorize (C + D into int8
                                // 0.29 ms at n = 1024 with products, NumPy's bool or 0.1).
                                using UT = std::make_unsigned_t<T>;
                                const UT u0 = static_cast<UT>(t0), u1 = static_cast<UT>(c1), u2 = static_cast<UT>(c2),
                                         u3 = static_cast<UT>(c3);
                                UT* __restrict o = reinterpret_cast<UT*>(out + k0);
                                for (uint64_t k = 0; k < m; ++k) {
                                    const UT x = static_cast<UT>(0u - static_cast<UT>(ua[k])), y = static_cast<UT>(0u - static_cast<UT>(ub[k]));
                                    o[k] = static_cast<UT>(u0 + (u1 & x) + (u2 & y) + (u3 & x & y));
                                }
                            } else {
                                for (uint64_t k = 0; k < m; ++k) {
                                    const A x = A(ua[k]), y = A(ub[k]);
                                    out[k0 + k] = static_cast<T>(t0 + x * c1 + y * c2 + x * y * c3);
                                }
                            }
                        }
                    });
                    return;
                }
            }
        }
        
        // Kernel: bit pair. Two views over causal bits of one layout (cast views k * C without a
        // diagonal shift, or a bit triangle) into a triangle of T: each stored cell is one of four
        // values op(a's one | zero, b's one | zero) picked by the two bits, the table's own values
        // (exact for floats). The normaliser keeps both as views for this kernel.
        if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
            struct BitSide { T one, zero; const TriangularMatrix<bool>* bits; };
            auto side_of = [&](const MatrixBase& m) -> std::optional<BitSide> {
                if (m.is_subview() || m.is_transposed() || m.get_scalar().imag() != 0.0) return std::nullopt;
                if (const auto* tb = dynamic_cast<const TriangularMatrix<bool>*>(&m)) {
                    if (m.get_scalar() != std::complex<double>(1.0, 0.0)) return std::nullopt;
                    return BitSide{T(1), T(0), tb};
                }
                const std::complex<double> f = m.get_scalar();
                auto from = [&](const auto* v) -> std::optional<BitSide> {
                    if (!v || v->is_materialized() || v->diag()) return std::nullopt;
                    const double o = view_value(v->one(), f, false).real(), z = view_value(v->zero(), f, false).real();
                    if (!std::isfinite(o) || !std::isfinite(z)) return std::nullopt;
                    return BitSide{static_cast<T>(o), static_cast<T>(z), &v->bits()};
                };
                if (auto r = from(dynamic_cast<const BitScaledMatrix<double>*>(&m))) return r;
                return with_int_cells<BitScaledMatrix>(m, from);
            };
            auto* tr = dynamic_cast<TriangularMatrix<T>*>(&result);
            const bool views = dynamic_cast<const BitView*>(&a) || dynamic_cast<const BitView*>(&b);
            if (tr && views && a_full && b_full && is_plain(result)) {
                const auto pa = side_of(a), pb = side_of(b);
                if (pa && pb && pa->bits->has_diagonal() == tr->has_diagonal() &&
                    pb->bits->has_diagonal() == tr->has_diagonal() && static_cast<T>(op(T(0), T(0))) == T(0)) {
                    const T tab[4] = {static_cast<T>(op(pa->zero, pb->zero)), static_cast<T>(op(pa->zero, pb->one)),
                                      static_cast<T>(op(pa->one, pb->zero)), static_cast<T>(op(pa->one, pb->one))};
                    tr->ensure_unique();  // first: it may move the storage
                    auto* rb = static_cast<uint8_t*>(tr->require_mapper()->get_data());
                    const auto* abytes = reinterpret_cast<const uint8_t*>(pa->bits->data());
                    const auto* bbytes = reinterpret_cast<const uint8_t*>(pb->bits->data());
                    const auto* ta = pa->bits;
                    const auto* tb = pb->bits;
                    debug_trace::set_last("cpu.elementwise.bit_pair");
                    ParallelFor(0, rows, [&](size_t i) {
                        const uint64_t len = ta->row_bits(i);
                        const auto* wa = reinterpret_cast<const uint64_t*>(abytes + ta->get_row_offset(i));
                        const auto* wb = reinterpret_cast<const uint64_t*>(bbytes + tb->get_row_offset(i));
                        T* __restrict out = reinterpret_cast<T*>(rb + tr->get_row_offset(i));
                        pick4_bits(wa, wb, len, tab, out);  // selects, not branches (random bits)
                    });
                    return;
                }
            }
        }

        // Kernel: packed narrow. Integer triangles or diagonals of one narrower element type U into
        // the value-bounds result T of the same layout (uint8 T - T2 is int16), all with the same
        // orientation and no other view: each stored row widened on read. Through the general
        // kernel uint8 T - T2 took 0.95 ms at n = 1024, NumPy 0.05; int16 operands 0.19
        // (atlas session 12).
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            auto as_stored = [&](const MatrixBase& m) {
                return !m.is_subview() && m.get_scalar() == std::complex<double>(1.0, 0.0) && !m.is_conjugated() &&
                       m.is_transposed() == result.is_transposed();
            };
            if (a_full && b_full && as_stored(a) && as_stored(b) && as_stored(result)) {
                auto narrow_packed = [&](auto* tag) -> bool {
                    using U = std::remove_pointer_t<decltype(tag)>;
                    if constexpr (sizeof(U) < sizeof(T)) {
                        const auto* ta = dynamic_cast<const TriangularMatrix<U>*>(&a);
                        const auto* tb = dynamic_cast<const TriangularMatrix<U>*>(&b);
                        auto* tr = dynamic_cast<TriangularMatrix<T>*>(&result);
                        if (ta && tb && tr && ta->has_diagonal() == tr->has_diagonal() &&
                            tb->has_diagonal() == tr->has_diagonal()) {
                            debug_trace::set_last("cpu.elementwise.packed_narrow");
                            narrow_triangle_rows<T, U>(*ta, *tb, *tr, op);
                            return true;
                        }
                        const auto* da = dynamic_cast<const DiagonalMatrix<U>*>(&a);
                        const auto* db = dynamic_cast<const DiagonalMatrix<U>*>(&b);
                        auto* dr = dynamic_cast<DiagonalMatrix<T>*>(&result);
                        if (da && db && dr && a.get_structure() == Structure::DIAGONAL &&
                            b.get_structure() == Structure::DIAGONAL && result.get_structure() == Structure::DIAGONAL) {
                            debug_trace::set_last("cpu.elementwise.packed_narrow");
                            narrow_span<T, U>(da->data(), db->data(), dr->data(), std::min(result.rows(), result.cols()), op);
                            return true;
                        }
                    }
                    return false;
                };
                if (narrow_packed(static_cast<int8_t*>(nullptr)) || narrow_packed(static_cast<uint8_t*>(nullptr)) ||
                    narrow_packed(static_cast<int16_t*>(nullptr)) || narrow_packed(static_cast<uint16_t*>(nullptr)) ||
                    narrow_packed(static_cast<int32_t*>(nullptr)) || narrow_packed(static_cast<uint32_t*>(nullptr)))
                    return;
            }
        }

        // Kernel: packed. Both operands and the result share one packed layout (same class and
        // element type, same triangle / symmetry kind, no view): the op runs over the stored
        // elements directly, contiguous and O(stored). Diagonal + diagonal read n^2 logical
        // elements for an O(n) result before (0.1x NumPy for every structured operand).
        const bool sa_plain = reads_as_stored(a), sb_plain = reads_as_stored(b);
        if (a_full && b_full && (sa_plain || stored_view(a)) && (sb_plain || stored_view(b)) && is_plain(result)) {
            auto packed = [&](auto* res_c) -> bool {
                using C = std::remove_pointer_t<decltype(res_c)>;
                if constexpr (std::is_same_v<T, bool>) {
                    return false;  // bit storage: the word kernels (math/Bitwise.cpp)
                } else {
                const auto* ca = dynamic_cast<const C*>(&a);
                const auto* cb = dynamic_cast<const C*>(&b);
                if (!res_c || !ca || !cb) return false;
                if (a.get_structure() != result.get_structure() || b.get_structure() != result.get_structure())
                    return false;  // e.g. an IdentityMatrix is a DiagonalMatrix without storage
                if constexpr (requires { res_c->has_diagonal(); }) {
                    if (ca->has_diagonal() != res_c->has_diagonal() || cb->has_diagonal() != res_c->has_diagonal())
                        return false;
                }
                const size_t bytes = res_c->require_mapper()->get_data_size();
                if (ca->require_mapper()->get_data_size() != bytes || cb->require_mapper()->get_data_size() != bytes)
                    return false;
                const T* x = ca->data();
                const T* y = cb->data();
                T* z = res_c->data();
                debug_trace::set_last("cpu.elementwise.packed");
                if (sa_plain && sb_plain) {
                    ParallelForRange(0, bytes / sizeof(T), [&](size_t k0, size_t k1) {
                        const T* __restrict xr = x;
                        const T* __restrict yr = y;
                        T* __restrict zr = z;
                        for (size_t k = k0; k < k1; ++k) zr[k] = static_cast<T>(op(xr[k], yr[k]));
                    });
                    return true;
                }
                // Views (stored_view): each stored element through the view rule, then the op.
                // They read every logical element through the wide row reader (complex64
                // S * 2.5 + S * 2.5 at n = 1024 6.4 ms, NumPy 1.4; session 11).
                if constexpr (std::is_floating_point_v<T> || is_std_complex_v<T>) {
                    const std::complex<double> fa = a.get_scalar(), fb = b.get_scalar();
                    const bool ca = a.is_conjugated(), cb = b.is_conjugated();
                    ParallelForRange(0, bytes / sizeof(T), [&](size_t k0, size_t k1) {
                        for (size_t k = k0; k < k1; ++k)
                            z[k] = static_cast<T>(op(viewed_as<T>(x[k], fa, ca), viewed_as<T>(y[k], fb, cb)));
                    });
                    return true;
                }
                return false;
                }
            };
            if (result.get_structure() == Structure::TRIANGULAR) {
                if (packed(dynamic_cast<TriangularMatrix<T>*>(&result))) return;
            } else if (result.get_structure() == Structure::DIAGONAL) {
                if (packed(dynamic_cast<DiagonalMatrix<T>*>(&result))) return;
            } else if (result.get_structure() == Structure::SYMMETRIC || result.get_structure() == Structure::ANTISYMMETRIC ||
                       result.get_structure() == Structure::HERMITIAN || result.get_structure() == Structure::SKEW_HERMITIAN) {
                if (packed(dynamic_cast<SymmetricMatrix<T>*>(&result))) return;
            }
        }

        }  // !all_dense

        // 1. DenseMatrix Result
        if (auto* res_dense = dynamic_cast<DenseMatrix<T>*>(&result)) {
            auto* a_dense = dynamic_cast<const DenseMatrix<T>*>(&a);
            auto* b_dense = dynamic_cast<const DenseMatrix<T>*>(&b);
            
            // Kernel: dense plain. All dense, no transpose, factor 1, full spans (not windows). a_dense /
            // b_dense may be null (mixed-type operands): checked first.
            if (a_dense && b_dense && a_full && b_full &&
                res_dense->get_scalar() == 1.0 && !res_dense->is_transposed() && !res_dense->is_subview() &&
                !res_dense->is_conjugated() &&
                a_dense->get_scalar() == 1.0 && !a_dense->is_transposed() && !a_dense->is_subview() &&
                !a_dense->is_conjugated() &&
                b_dense->get_scalar() == 1.0 && !b_dense->is_transposed() && !b_dense->is_subview() &&
                !b_dense->is_conjugated()) {
                
                const T* a_data = a_dense->data();
                const T* b_data = b_dense->data();
                T* res_data = res_dense->data();
                
                constexpr size_t kBlock = size_t{1} << 14;  // ParallelForRange's default block
                const size_t total = rows * cols;
                BlockExtremes<T> ext((total + kBlock - 1) / kBlock);
                ParallelForRange(0, total, [&](size_t i0, size_t i1) {
                    const T* __restrict xr = a_data;
                    const T* __restrict yr = b_data;
                    T* __restrict zr = res_data;
                    for (size_t i = i0; i < i1; ++i) zr[i] = op(xr[i], yr[i]);
                    ext.measure(i0 / kBlock, zr + i0, i1 - i0);
                }, kBlock);
                ext.record(result);
                return;
            }
            
            // Kernel: dense strided (F-043, F-049): each operand is read straight from storage,
            // with transpose / offsets / broadcasting as index arithmetic and the scale factor and
            // conjugation applied in the inner loop. Exact for integers (no detour through
            // double), as fast as the plain path, tiled so transposed reads stay in cache.
            // Operands that aren't dense numeric storage take the per-element path below.
            StridedReader<T> ra, rb;
            const bool res_plain = res_dense->rows() == res_dense->base_rows() &&
                                   res_dense->cols() == res_dense->base_cols() &&
                                   res_dense->get_scalar() == 1.0 && !res_dense->is_transposed() &&
                                   !res_dense->is_subview() && !res_dense->is_conjugated();
            if (res_plain && make_strided_reader(a, rows, cols, ra) && make_strided_reader(b, rows, cols, rb)) {
                T* res_data = res_dense->data();
                constexpr uint64_t TILE = 64;
                // The result's extremes measured while written (integers; PLAN F1.2), a block per task.
                BlockExtremes<T> ext(tiles_and_spans_tasks(rows, cols, TILE));
                // Row tiles x column spans: a vector (one row) ran on one thread.
                tiles_and_spans(rows, cols, TILE, [&](uint64_t i0, uint64_t i1, uint64_t jb, uint64_t je, size_t task) {
                    bool first = true;
                    for (uint64_t j0 = jb; j0 < je; j0 += TILE) {
                        const uint64_t j1 = std::min<uint64_t>(je, j0 + TILE);
                        T bufa[TILE];
                        T bufb[TILE];
                        const uint64_t w = j1 - j0;
                        for (uint64_t i = i0; i < i1; ++i) {
                            ra.row(i, j0, j1, bufa);
                            rb.row(i, j0, j1, bufb);
                            T* out = res_data + i * cols + j0;
                            for (uint64_t k = 0; k < w; ++k) {
                                out[k] = op(bufa[k], bufb[k]);
                            }
                            ext.include(task, out, w, first);
                            first = false;
                        }
                    }
                });
                if (rows > 0 && cols > 0) ext.record(result);
                return;
            }

            // Kernel: rows. Any other operand (bit, float16, structured, mixed dtypes): the typed row reader,
            // writing straight into a plain result (set() checks and dispatches per element).
            if (res_plain) {
                T* res_data = res_dense->data();
                if (rows_binary<T>(a, b, rows, cols, op, [cols](uint64_t) { return std::pair<uint64_t, uint64_t>(0, cols); },
                                   [res_data, cols](uint64_t i, uint64_t j, T v) { res_data[i * cols + j] = v; })) {
                    return;
                }
            } else if (rows_binary<T>(a, b, rows, cols, op, [cols](uint64_t) { return std::pair<uint64_t, uint64_t>(0, cols); },
                                      [&](uint64_t i, uint64_t j, T v) { res_dense->set(i, j, v); })) {
                return;
            }
            throw std::logic_error("element-wise: an operand the row readers do not read (the entry normalises operands)");
        }

        {
            // Kernel: rows, structured results (every element type, complex included since session 10): the
            // typed row reader over the stored positions; the virtual accessor only for operands
            // the reader cannot read.
            if (rows == cols) {
                // A fresh result (no view): written straight into its packed rows, one pointer per
                // row; set() per element paid ensure_unique and the triangle checks every time.
                const bool fresh = !std::is_same_v<T, bool> &&  // bit storage is packed words
                                   result.get_scalar() == std::complex<double>(1.0, 0.0) && !result.is_transposed() &&
                                   !result.is_subview() && !result.is_conjugated();
                if (auto* res_tri = dynamic_cast<TriangularMatrix<T>*>(&result)) {
                    const bool diag = res_tri->has_diagonal();
                    auto range = [diag, cols](uint64_t i) { return std::pair<uint64_t, uint64_t>(diag ? i : i + 1, cols); };
                    if (fresh) {
                        res_tri->ensure_unique();  // first: it may move the storage
                        auto* bytes = static_cast<uint8_t*>(res_tri->require_mapper()->get_data());
                        if (rows_binary<T>(a, b, rows, cols, op, range, [&, bytes, diag](uint64_t i, uint64_t j, T v) {
                                reinterpret_cast<T*>(bytes + res_tri->get_row_offset(i))[j - (diag ? i : i + 1)] = v;
                            }))
                            return;
                    } else if (rows_binary<T>(a, b, rows, cols, op, range,
                                              [&](uint64_t i, uint64_t j, T v) { if (v != static_cast<T>(0)) res_tri->set(i, j, v); }))
                        return;
                } else if (auto* res_sym = dynamic_cast<SymmetricMatrix<T>*>(&result)) {
                    auto range = [cols](uint64_t i) { return std::pair<uint64_t, uint64_t>(i, cols); };
                    if (fresh) {
                        res_sym->ensure_unique();  // first: it may move the storage
                        auto* bytes = static_cast<uint8_t*>(res_sym->require_mapper()->get_data());
                        // The diagonal through set(): it checks what the class requires there
                        // (0 for antisymmetric, real for Hermitian).
                        if (rows_binary<T>(a, b, rows, cols, op, range, [&, bytes](uint64_t i, uint64_t j, T v) {
                                if (j == i) res_sym->set(i, i, v);
                                else reinterpret_cast<T*>(bytes + res_sym->get_row_offset(i))[j - i] = v;
                            }))
                            return;
                    } else if (rows_binary<T>(a, b, rows, cols, op, range,
                                              [&](uint64_t i, uint64_t j, T v) { res_sym->set(i, j, v); }))
                        return;
                } else if (result.get_structure() == Structure::DIAGONAL) {
                    auto* res_diag = dynamic_cast<DiagonalMatrix<T>*>(&result);
                    // Kernel: diagonals. Operands of the result's shape: each one's diagonal (the
                    // typed diagonal reader, any class and view), O(n). The rows kernel read all
                    // n^2 elements for the n stored (bool D + D at n = 1024: 6.6 ms, NumPy's dense
                    // 0.11; session 11).
                    if (res_diag && a_full && b_full && rows == cols) {
                        using W = wide_of_t<T>;
                        std::vector<W> da(rows), db(rows);
                        if (pycauset::read_diagonal(a, da.data()) && pycauset::read_diagonal(b, db.data())) {
                            auto narrow = [](W v) -> T {
                                if constexpr (std::is_same_v<T, bool>) return v != W(0);
                                else if constexpr (std::is_same_v<T, pycauset::float16_t>) return pycauset::float16_t(v);
                                else return static_cast<T>(v);
                            };
                            for (uint64_t i = 0; i < rows; ++i) res_diag->set(i, i, static_cast<T>(op(narrow(da[i]), narrow(db[i]))));
                            return;
                        }
                    }
                    if (res_diag && rows_binary<T>(a, b, rows, cols, op,
                                                   [](uint64_t i) { return std::pair<uint64_t, uint64_t>(i, i + 1); },
                                                   [&](uint64_t i, uint64_t, T v) { res_diag->set(i, i, v); }))
                        return;
                }
            }
        }

        throw std::logic_error("element-wise: no kernel takes these operands and result (the entry normalises operands)");
    }

}

namespace {

enum class EwOp { Add, Sub, Mul, Div };

const char* dtype_tag(DataType d) {
    switch (d) {
        case DataType::INT8: return "i8";
        case DataType::INT16: return "i16";
        case DataType::INT32: return "i32";
        case DataType::INT64: return "i64";
        case DataType::UINT8: return "u8";
        case DataType::UINT16: return "u16";
        case DataType::UINT32: return "u32";
        case DataType::UINT64: return "u64";
        case DataType::FLOAT16: return "f16";
        case DataType::FLOAT32: return "f32";
        case DataType::FLOAT64: return "f64";
        case DataType::COMPLEX_FLOAT16: return "cf16";
        case DataType::COMPLEX_FLOAT32: return "c32";
        case DataType::COMPLEX_FLOAT64: return "c64";
        default: return "?";
    }
}

// The contiguous fast path (try_fast_simd) for the types that had it (the AVX2 kernels are
// float / double; the rest are the auto-vectorized loops). Kept as it was; review 3.4 C-15 asks
// whether the hand-written kernels are needed at all (timing pass).
template <typename T>
constexpr bool has_fast_path(EwOp op) {
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) return true;
    if constexpr (std::is_same_v<T, pycauset::float16_t> || std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> ||
                  std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t> || std::is_same_v<T, uint8_t>)
        return op == EwOp::Add;
    return false;
}

template <typename T>
SimdKernel<T> fast_kernel(EwOp op) {
    switch (op) {
        case EwOp::Add: return get_add_kernel<T>();
        case EwOp::Sub: return get_sub_kernel<T>();
        case EwOp::Mul: return get_mul_kernel<T>();
        default: return get_div_kernel<T>();
    }
}

// One templated element-wise kernel for every result dtype and the four operators: the four
// per-dtype if-ladders it replaces were 65 lines each (review 3.4 C-15). The result dtype
// selects the element type; the operands are read through binary_op_impl's typed readers.
template <EwOp op, typename F>
void elementwise(const char* name, const MatrixBase& a, const MatrixBase& b, MatrixBase& result, F f) {
    const DataType dtype = result.get_data_type();
    const std::string trace = std::string("cpu.") + name + "." + dtype_tag(dtype);
    debug_trace::set_last(trace.c_str());
    if (dtype == DataType::COMPLEX_FLOAT16) {
        if constexpr (kIntegerUnit) {
            throw std::logic_error("element-wise: dtype routed to the wrong unit");
        } else {
            if (auto* out = dynamic_cast<DenseMatrix<complex_half>*>(&result)) {
                binary_op_complex16_impl(a, b, *out, f);
                return;
            }
            // A structured result (StructureResolver: operands of the same packed layout only).
            const Structure rs = result.get_structure();
            bool done = false;
            if (rs == Structure::TRIANGULAR) done = packed_complex16(a, b, dynamic_cast<TriangularMatrix<complex_half>*>(&result), f);
            else if (rs == Structure::DIAGONAL) done = packed_complex16(a, b, dynamic_cast<DiagonalMatrix<complex_half>*>(&result), f);
            else done = packed_complex16(a, b, dynamic_cast<SymmetricMatrix<complex_half>*>(&result), f);
            if (!done) throw std::logic_error(std::string("CpuSolver::") + name + ": complex_float16 structured result outside the packed kernel");
            return;
        }
    }
    if (dtype == DataType::BIT || dtype == DataType::UNKNOWN) {
        // bool + - * never reach the device (the entry functions count / AND the packed words).
        throw std::logic_error(std::string("CpuSolver::") + name + ": no element-wise kernel for " + dtype_name(dtype));
    }
    visit_dtype(dtype, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, complex_half>) {
            throw std::logic_error("unreachable");  // handled above
        } else if constexpr (std::is_integral_v<T> != kIntegerUnit ||
                             (std::is_integral_v<T> && kIntegerWidth != 0 && ((sizeof(T) <= 2) != (kIntegerWidth == 1)))) {
            throw std::logic_error("element-wise: dtype routed to the wrong unit");  // not instantiated here
        } else {
            if constexpr (std::is_integral_v<T> && op == EwOp::Div) {
                // Integer and bool division gives a float result (DType System §2.5): an integer
                // result is a caller bug (the integer branches truncated and trapped on 0, C-17).
                // (Not instantiated: no integer division kernel exists.)
                throw std::logic_error("CpuSolver::elementwise_divide: result dtype must be float or complex");
            } else {
                if constexpr (!is_std_complex_v<T>) {
                    if (has_fast_path<T>(op) && try_fast_simd<T>(a, b, result, fast_kernel<T>(op))) return;
                }
                binary_op_impl<T>(a, b, result, f);
            }
        }
    });
}

}  // namespace

} // namespace pycauset
