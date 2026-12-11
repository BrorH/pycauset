// CpuSolver: matmul kernels and gemm (split from CpuSolver.cpp).
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ViewRead.hpp"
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
#include <type_traits>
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
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "CpuKernelsCommon.hpp"
#include "pycauset/core/Int128.hpp"
#include "pycauset/core/LongRun.hpp"

namespace pycauset {

namespace {
// C = op(A) op(B), row-major ?gemm (alpha 1, beta 0). A large product (from 2 x 10^10 flops: a
// tenth of a second here) runs as row panels of C, one ?gemm each: Ctrl-C between them, and the
// panels done are the progress line's fraction (core::long_run_tick). As one call a product of
// n = 11,000 ran 4 s past Ctrl-C (20 s on a laptop). Each panel keeps 256 rows or more.
template <typename T>
void gemm_watched(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, blas_int M, blas_int N, blas_int K, const T* a, blas_int lda,
                  const T* b, blas_int ldb, T* c, blas_int ldc) {
    constexpr bool cplx = std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>>;
    const double flops = 2.0 * double(M) * double(N) * double(K) * (cplx ? 4.0 : 1.0);
    blas_int panels = 1;
    if (flops > 2e10 && M >= 512) panels = std::clamp<blas_int>(static_cast<blas_int>(flops / 2e10), 2, std::min<blas_int>(64, M / 256));
    const blas_int step = (M + panels - 1) / panels;
    const bool a_rows = ta == CblasNoTrans || ta == CblasConjNoTrans;  // op(A)'s rows are A's
    const auto started = std::chrono::steady_clock::now();
    bool reported = false;
    for (blas_int i0 = 0; i0 < M; i0 += step) {
        const blas_int rows = std::min(step, M - i0);
        const T* ap = a_rows ? a + static_cast<size_t>(i0) * lda : a + i0;
        T* cp = c + static_cast<size_t>(i0) * ldc;
        if constexpr (std::is_same_v<T, double>) {
            cblas_dgemm(CblasRowMajor, ta, tb, rows, N, K, 1.0, ap, lda, b, ldb, 0.0, cp, ldc);
        } else if constexpr (std::is_same_v<T, float>) {
            cblas_sgemm(CblasRowMajor, ta, tb, rows, N, K, 1.0f, ap, lda, b, ldb, 0.0f, cp, ldc);
        } else {
            const T one(1), zero(0);
            if constexpr (std::is_same_v<T, std::complex<double>>)
                cblas_zgemm(CblasRowMajor, ta, tb, rows, N, K, &one, ap, lda, b, ldb, &zero, cp, ldc);
            else
                cblas_cgemm(CblasRowMajor, ta, tb, rows, N, K, &one, ap, lda, b, ldb, &zero, cp, ldc);
        }
        if (panels > 1)
            core::long_run_tick(std::chrono::steady_clock::now(), static_cast<size_t>(i0 + rows), static_cast<size_t>(M),
                                started, reported);
    }
    if (reported) core::long_run_finish(started);
}
}  // namespace

void set_num_threads(size_t n) {
    ThreadPool::set_num_threads(n);
    openblas_set_num_threads(static_cast<int>(blas_threads()));
}

void init_thread_budget() {
    // One count for every BLAS call, set here and by set_num_threads only:
    // the budget (OPENBLAS_NUM_THREADS / OMP_NUM_THREADS, else the CPUs this process may
    // use), as NumPy's OpenBLAS uses. GEMMs used to raise the count around each call and LAPACK
    // to default to 8: a process-wide setting changed while other Python threads (the GIL is
    // released) were inside OpenBLAS, which OpenBLAS does not support.
    // At most the physical cores (blas_threads, ParallelUtils.hpp).
    openblas_set_num_threads(static_cast<int>(blas_threads()));
}
using namespace cpu_detail;

namespace {
    // Runtime CPU detection for AVX-512 VPOPCNTDQ
    bool has_avx512_vpopcntdq() { return cpu_has_avx512_vpopcntdq(); }  // CpuKernelsCommon.hpp

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    __attribute__((target("avx512f,avx512vpopcntdq")))
#endif
#if defined(__x86_64__) || defined(_M_X64)
    int64_t dot_product_avx512(const uint64_t* a_row, const uint64_t* b_col, uint64_t count) {
        __m512i vsum = _mm512_setzero_si512();
        for (uint64_t w = 0; w < count; w += 8) {
            __m512i va = _mm512_loadu_si512((const void*)&a_row[w]);
            __m512i vb = _mm512_loadu_si512((const void*)&b_col[w]);
            __m512i vand = _mm512_and_si512(va, vb);
            __m512i vpop = _mm512_popcnt_epi64(vand);
            vsum = _mm512_add_epi64(vsum, vpop);
        }
        return _mm512_reduce_add_epi64(vsum);
    }
#endif
}

namespace {
    // Exact integer accumulation for the matmul kernels: 128 bits hold any 64 x 64-bit product.
    inline int128 checked_add_i128(int128 a, int128 b) {
        int128 out;
        if (add_overflow(a, b, &out)) throw std::overflow_error("Integer matmul overflow: accumulator overflow");
        return out;
    }
    template <typename T>
    inline void check_fits(int128 v) {
        if (v < static_cast<int128>((std::numeric_limits<T>::min)()) || v > static_cast<int128>((std::numeric_limits<T>::max)())) {
            throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
        }
    }

    inline int64_t checked_add_int64(int64_t a, int64_t b) {
        if ((b > 0 && a > (std::numeric_limits<int64_t>::max)() - b) ||
            (b < 0 && a < (std::numeric_limits<int64_t>::min)() - b)) {
            throw std::overflow_error("Integer matmul overflow: accumulator overflow");
        }
        return a + b;
    }

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    // popcount(x & y) summed over n words with the POPCNT instruction (the baseline build makes
    // std::popcount a libgcc call per word: the whole cost of a bit product without AVX-512).
    __attribute__((target("popcnt"))) int64_t and_popcount_hw(const uint64_t* x, const uint64_t* y, uint64_t n) {
        int64_t s = 0;
        for (uint64_t w = 0; w < n; ++w) s += __builtin_popcountll(x[w] & y[w]);
        return s;
    }
#endif
    int64_t and_popcount_sw(const uint64_t* x, const uint64_t* y, uint64_t n) {
        int64_t s = 0;
        for (uint64_t w = 0; w < n; ++w) s += std::popcount(x[w] & y[w]);
        return s;
    }

    // The words of each packed row that can hold set bits: [lo, hi) (lo == hi for an empty row).
    // A dot product of two rows only reads the overlap: for C^T C or C C^T of a causal triangle
    // (rows set only above, or columns only below, the diagonal) about a third of the words.
    void word_ranges(const uint64_t* data, uint64_t rows, uint64_t wpr, uint64_t last_mask,
                     std::vector<uint32_t>& lo, std::vector<uint32_t>& hi) {
        lo.assign(rows, 0);
        hi.assign(rows, 0);
        ParallelFor(0, rows, [&](size_t r) {
            const uint64_t* row = data + r * wpr;
            auto word = [&](uint64_t w) { return w + 1 == wpr ? row[w] & last_mask : row[w]; };
            uint64_t a = 0;
            while (a < wpr && word(a) == 0) ++a;
            if (a == wpr) return;
            uint64_t z = wpr;
            while (z > a && word(z - 1) == 0) --z;
            lo[r] = static_cast<uint32_t>(a);
            hi[r] = static_cast<uint32_t>(z);
        });
    }

    // Popcount-based dense bit x dense bit matmul producing int32: c(i, j) = popcount(row i of A
    // & row j of B^T), over the overlap of the two rows' word ranges. `same` (B^T is A: a product
    // M M^T, e.g. C @ C.T or C.T @ C) computes j >= i only and mirrors it.
    inline void bit_rows_product(const uint64_t* a_rows, const uint64_t* bt_rows, uint64_t m, uint64_t n,
                                 uint64_t wpr, uint64_t k, bool same, DenseMatrix<int32_t>& c) {
        const uint64_t rem_bits = k % 64u;
        const uint64_t last_mask = (rem_bits == 0u) ? ~0ull : ((1ull << rem_bits) - 1ull);
        std::vector<uint32_t> alo, ahi, blo, bhi;
        word_ranges(a_rows, m, wpr, last_mask, alo, ahi);
        if (same) { blo = alo; bhi = ahi; }
        else word_ranges(bt_rows, n, wpr, last_mask, blo, bhi);
        // One write gate for the whole result, then its buffer: c.set from every pool thread
        // bumped the storage version (two contended atomics) per element.
        c.ensure_unique();
        int32_t* c_data = c.data();
        const bool use_avx512 = has_avx512_vpopcntdq();
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        const auto scalar = cpu_has_popcnt() ? and_popcount_hw : and_popcount_sw;
#else
        const auto scalar = and_popcount_sw;
#endif
        auto dot = [&](const uint64_t* x, const uint64_t* y, uint64_t lo, uint64_t hi) -> int64_t {
            if (lo >= hi) return 0;
            // The row's last word is masked (padding bits are not trusted), so the vector and the
            // unmasked scalar parts stop before it.
            const bool tail = hi == wpr && rem_bits != 0u;
            const uint64_t body = tail ? hi - 1 : hi;
            int64_t s = 0;
            uint64_t w = lo;
#if defined(__x86_64__) || defined(_M_X64)
            if (use_avx512 && body > w + 8) {
                const uint64_t cnt = (body - w) & ~7ULL;
                s += dot_product_avx512(x + w, y + w, cnt);
                w += cnt;
            }
#endif
            if (body > w) s += scalar(x + w, y + w, body - w);
            if (tail) s += std::popcount(x[hi - 1] & y[hi - 1] & last_mask);
            return s;
        };
        ParallelFor(0, m, [&](size_t i) {
            const uint64_t* a_row = a_rows + i * wpr;
            for (uint64_t j = same ? i : 0; j < n; ++j) {
                const int64_t d = dot(a_row, bt_rows + j * wpr, std::max(alo[i], blo[j]), std::min(ahi[i], bhi[j]));
                if (d > static_cast<int64_t>((std::numeric_limits<int32_t>::max)()))
                    throw std::overflow_error("Integer matmul overflow: bit×bit result does not fit in int32 output");
                c_data[static_cast<uint64_t>(i) * n + j] = static_cast<int32_t>(d);
                if (same) c_data[j * n + i] = static_cast<int32_t>(d);
            }
        });
    }

    // B^T as packed rows (n x k bits, `wpr` words each) from B's packed words, set bits only, in
    // parallel over blocks of 64 rows of B (each block writes its own word of every B^T row). B is
    // plain (the caller writes views out). It read every element through b.get(), serially.
    std::unique_ptr<DenseBitMatrix> bit_transpose_rows(const DenseMatrix<bool>& b) {
        const uint64_t k = b.rows(), n = b.cols();
        auto bt = std::make_unique<DenseBitMatrix>(n, k, "");
        uint64_t* bt_data = bt->data();
        const uint64_t wpr = bt->stride_bytes() / 8;  // k bits a row
        const uint64_t* b_data = b.data();
        const uint64_t b_words = b.stride_bytes() / 8;
        ParallelFor(0, (k + 63) / 64, [&](size_t blk) {
            const uint64_t i1 = std::min<uint64_t>(k, (blk + 1) * 64);
            for (uint64_t i = blk * 64; i < i1; ++i) {
                const uint64_t* row = b_data + i * b_words;
                const uint64_t bit = 1ULL << (i % 64);
                for (uint64_t w = 0; w * 64 < n; ++w) {
                    uint64_t word = row[w];
                    if (w * 64 + 64 > n && n % 64 != 0) word &= (1ULL << (n % 64)) - 1ULL;  // padding
                    while (word) {
                        const uint64_t j = w * 64 + static_cast<uint64_t>(std::countr_zero(word));
                        bt_data[j * wpr + blk] |= bit;
                        word &= word - 1;
                    }
                }
            }
        });
        return bt;
    }

    // Dense bit x dense bit, both plain (not transposed): A's rows and B^T's rows.
    inline void bit_popcount_matmul(const DenseMatrix<bool>& a, const DenseMatrix<bool>& b,
                                    DenseMatrix<int32_t>& c) {
        const uint64_t wpr = a.stride_bytes() / 8;
        const auto bt = bit_transpose_rows(b);
        if (bt->stride_bytes() / 8 != wpr) throw std::logic_error("bit matmul: row strides differ");
        bit_rows_product(a.data(), bt->data(), a.rows(), b.cols(), wpr, a.cols(), false, c);
    }

}  // namespace

namespace {
    // --- Helper: Direct Path Optimization ---
    // Tries to pin all matrices and run BLAS directly.
    // Returns true if successful, false if memory budget didn't allow it.
    template <typename T>
    bool attempt_direct_path(const DenseMatrix<T>* a_dense, const DenseMatrix<T>* b_dense, DenseMatrix<T>* c_dense) {
        NVTX_RANGE("CpuSolver::attempt_direct_path");
        // Only supported for Float/Double where we have BLAS
        if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
            // BLAS on the operands' storage, mapped or not (out of core the OS pages; a RAM
            // check here chose between this and the same dgemm further down).
            // No pinning (VirtualLock): it cost ~1-2 ms per call at n = 1024 for nothing on CPU.
            {
                const T* a_data = a_dense->data() + (a_dense->row_offset() * a_dense->base_cols() + a_dense->col_offset());
                const T* b_data = b_dense->data() + (b_dense->row_offset() * b_dense->base_cols() + b_dense->col_offset());
                T* c_data = c_dense->data() + (c_dense->row_offset() * c_dense->base_cols() + c_dense->col_offset());

                bool t_a = a_dense->is_transposed();
                bool t_b = b_dense->is_transposed();

                const int M = static_cast<int>(a_dense->rows());
                const int N = static_cast<int>(b_dense->cols());
                const int K = static_cast<int>(a_dense->cols());
                const int lda = static_cast<int>(a_dense->base_cols());
                const int ldb = static_cast<int>(b_dense->base_cols());
                const int ldc = static_cast<int>(c_dense->base_cols());

                // Matrix-vector (N == 1) and vector-matrix (M == 1): BLAS gemv. OpenBLAS 0.3.26
                // runs ?gemm with one column through the full GEMM packing (5x slower than
                // gemv; newer versions forward it themselves).
                if (!c_dense->is_transposed() && (N == 1 || M == 1)) {
                    auto gemv = [&](bool trans, int rows, int cols, const T* mat, int ld, const T* x, int incx,
                                    T* y, int incy) {
                        const auto t = trans ? CblasTrans : CblasNoTrans;
                        // At least 1 (an empty inner dimension gave lda 0: OpenBLAS's xerbla
                        // message, VERIFY 72); nothing is read then.
                        ld = std::max(ld, 1), incx = std::max(incx, 1), incy = std::max(incy, 1);
                        if constexpr (std::is_same_v<T, double>) cblas_dgemv(CblasRowMajor, t, rows, cols, 1.0, mat, ld, x, incx, 0.0, y, incy);
                        else cblas_sgemv(CblasRowMajor, t, rows, cols, 1.0f, mat, ld, x, incx, 0.0f, y, incy);
                    };
                    if (N == 1) {  // y (M) = op(A) x, x = B's column, y = C's column
                        const int incx = t_b ? 1 : ldb;
                        if (!t_a) gemv(false, M, K, a_data, lda, b_data, incx, c_data, ldc);
                        else gemv(true, K, M, a_data, lda, b_data, incx, c_data, ldc);
                    } else {  // M == 1: y (N) = B^T x, x = A's row, y = C's row
                        const int incx = t_a ? lda : 1;
                        if (!t_b) gemv(true, K, N, b_data, ldb, a_data, incx, c_data, 1);
                        else gemv(false, N, K, b_data, ldb, a_data, incx, c_data, 1);
                    }
                    c_dense->set_scalar(compose_factors(a_dense->get_scalar(), b_dense->get_scalar()));
                    return true;
                }

                gemm_watched<T>(t_a ? CblasTrans : CblasNoTrans, t_b ? CblasTrans : CblasNoTrans, M, N, K, a_data, lda,
                                b_data, ldb, c_data, ldc);

                c_dense->set_scalar(compose_factors(a_dense->get_scalar(), b_dense->get_scalar()));
                return true;
            }
        }
        return false;
    }

    template <typename T>
    void matmul_impl(const DenseMatrix<T>* a_dense, const DenseMatrix<T>* b_dense, DenseMatrix<T>* c_dense) {
        NVTX_RANGE("CpuSolver::matmul_impl");
        const uint64_t m = a_dense->rows();
        const uint64_t k = a_dense->cols();
        if (b_dense->rows() != k) {
            throw std::invalid_argument("Matrix dimensions must match");
        }
        const uint64_t n = b_dense->cols();
        if (c_dense->rows() != m || c_dense->cols() != n) {
            throw std::invalid_argument("Matrix dimensions must match");
        }

        // Try Direct Path first (Generalized for Float/Double)
        if (attempt_direct_path(a_dense, b_dense, c_dense)) {
            return;
        }

        const T* a_data = a_dense->data() + (a_dense->row_offset() * a_dense->base_cols() + a_dense->col_offset());
        const T* b_data = b_dense->data() + (b_dense->row_offset() * b_dense->base_cols() + b_dense->col_offset());
        T* c_data = c_dense->data() + (c_dense->row_offset() * c_dense->base_cols() + c_dense->col_offset());

        const bool t_a = a_dense->is_transposed();
        const bool t_b = b_dense->is_transposed();
        const bool t_c = c_dense->is_transposed();

        const uint64_t lda = a_dense->base_cols();
        const uint64_t ldb = b_dense->base_cols();
        const uint64_t ldc = c_dense->base_cols();

        auto idx_a = [&](uint64_t i, uint64_t kk) -> uint64_t {
            return t_a ? (kk * lda + i) : (i * lda + kk);
        };
        auto idx_b = [&](uint64_t kk, uint64_t j) -> uint64_t {
            return t_b ? (j * ldb + kk) : (kk * ldb + j);
        };
        auto idx_c = [&](uint64_t i, uint64_t j) -> uint64_t {
            return t_c ? (j * ldc + i) : (i * ldc + j);
        };

        // --- Integer path: exact 128-bit accumulator + overflow check into T ---
        // Policy: never silently wrap, never silently widen output storage. A product of two
        // 64-bit values always fits in 128 bits; the sum is checked; the result must fit T.
        // (An int64 accumulator multiplied unchecked: [[2**31]] @ [[2**32]] wrapped to -2**63,
        // and uint64 values >= 2**63 were read as negative.)
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            size_t block_size = 64;
            const int128 lo = static_cast<int128>((std::numeric_limits<T>::min)());
            const int128 hi = static_cast<int128>((std::numeric_limits<T>::max)());

            ParallelBlockMap(m, n, block_size, [&](size_t i_start, size_t i_end, size_t j_start, size_t j_end) {
                std::vector<int128> sums(j_end - j_start);

                for (size_t i = i_start; i < i_end; ++i) {
                    for (size_t jj = 0; jj < sums.size(); ++jj) {
                        sums[jj] = 0;
                    }
                    for (size_t k_start = 0; k_start < k; k_start += block_size) {
                        const size_t k_end = std::min(k_start + block_size, static_cast<size_t>(k));
                        for (size_t kk = k_start; kk < k_end; ++kk) {
                            const int128 val_a = static_cast<int128>(a_data[idx_a(static_cast<uint64_t>(i), static_cast<uint64_t>(kk))]);
                            if (val_a == 0) continue;
                            for (size_t jj = 0; jj < sums.size(); ++jj) {
                                const uint64_t j = static_cast<uint64_t>(j_start + jj);
                                const int128 val_b = static_cast<int128>(b_data[idx_b(static_cast<uint64_t>(kk), j)]);
                                if (add_overflow(sums[jj], val_a * val_b, &sums[jj])) {
                                    throw std::overflow_error("Integer matmul overflow: accumulator overflow");
                                }
                            }
                        }
                    }

                    for (size_t jj = 0; jj < sums.size(); ++jj) {
                        const int128 s = sums[jj];
                        if (s < lo || s > hi) {
                            throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                        }
                        c_data[idx_c(static_cast<uint64_t>(i), static_cast<uint64_t>(j_start + jj))] = static_cast<T>(s);
                    }
                }
            });

            // The entry writes integer operands out (the 128-bit sums read raw storage): a view
            // factor here would be dropped, so it is a contract violation.
            if (a_dense->get_scalar() != std::complex<double>(1.0, 0.0) || b_dense->get_scalar() != std::complex<double>(1.0, 0.0))
                throw std::logic_error("integer matmul kernel: operands must carry no view factor");
            c_dense->set_scalar(1.0);
            return;
        }

        // --- Optimization: Use OpenBLAS for double/float (Fallback if Direct Path failed) ---
        if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
            // If C is a transposed view, fall back to scalar loops.
            if (!t_c) {
                const int M = static_cast<int>(m);
                const int N = static_cast<int>(n);
                const int K = static_cast<int>(k);
                const int lda_i = static_cast<int>(lda);
                const int ldb_i = static_cast<int>(ldb);
                const int ldc_i = static_cast<int>(ldc);
                gemm_watched<T>(t_a ? CblasTrans : CblasNoTrans, t_b ? CblasTrans : CblasNoTrans, M, N, K, a_data, lda_i,
                                b_data, ldb_i, c_data, ldc_i);
                c_dense->set_scalar(compose_factors(a_dense->get_scalar(), b_dense->get_scalar()));
                return;
            }
        }
        
        if constexpr (std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>>) {
            // A conjugated operand is BLAS's conj op (ConjNoTrans / ConjTrans) and contributes
            // conj(its factor): conj(raw s) = conj(raw) conj(s). It was written out first (a
            // conj(A) @ conj(B) at n = 384 2.5x NumPy's time).
            const bool ca = a_dense->is_conjugated(), cb = b_dense->is_conjugated();
            if ((ca || cb) && t_c) throw std::logic_error("complex matmul kernel: a conjugated operand needs a plain result");
            if (!t_c) {
                const T one(1), zero(0);
                const auto ta = t_a ? (ca ? CblasConjTrans : CblasTrans) : (ca ? CblasConjNoTrans : CblasNoTrans);
                const auto tb = t_b ? (cb ? CblasConjTrans : CblasTrans) : (cb ? CblasConjNoTrans : CblasNoTrans);
                (void)one;
                (void)zero;
                gemm_watched<T>(ta, tb, static_cast<blas_int>(m), static_cast<blas_int>(n), static_cast<blas_int>(k), a_data,
                                static_cast<blas_int>(lda), b_data, static_cast<blas_int>(ldb), c_data, static_cast<blas_int>(ldc));
                auto factor = [](const MatrixBase& x) { return x.is_conjugated() ? std::conj(x.get_scalar()) : x.get_scalar(); };
                c_dense->set_scalar(compose_factors(factor(*a_dense), factor(*b_dense)));
                return;
            }
        }

        // Initialize result to 0
        for (uint64_t i = 0; i < m; ++i) {
            for (uint64_t j = 0; j < n; ++j) {
                c_data[idx_c(i, j)] = static_cast<T>(0);
            }
        }
        
        size_t block_size = 64;

        ParallelBlockMap(m, n, block_size, [&](size_t i_start, size_t i_end, size_t j_start, size_t j_end) {
            for (size_t k_start = 0; k_start < k; k_start += block_size) {
                const size_t k_end = std::min(k_start + block_size, static_cast<size_t>(k));
                for (size_t i = i_start; i < i_end; ++i) {
                    for (size_t kk = k_start; kk < k_end; ++kk) {
                        const T val_a = a_data[idx_a(static_cast<uint64_t>(i), static_cast<uint64_t>(kk))];
                        if (val_a == static_cast<T>(0)) continue;
                        for (size_t j = j_start; j < j_end; ++j) {
                            const uint64_t jj = static_cast<uint64_t>(j);
                            c_data[idx_c(static_cast<uint64_t>(i), jj)] +=
                                val_a * b_data[idx_b(static_cast<uint64_t>(kk), jj)];
                        }
                    }
                }
            }
        });
        
        c_dense->set_scalar(compose_factors(a_dense->get_scalar(), b_dense->get_scalar()));
    }

    // Specializations for Double/Float are now handled by the template above
    // which includes the Direct Path optimization.

}  // namespace

namespace {
// Exact integer matmul through float64 BLAS. If every |a| <= A, |b| <= B and
// k * A * B < 2^53, every product and partial sum is an integer that double represents
// exactly, so dgemm returns the exact result in any summation order. The bound is MEASURED
// on the operands (an O(n^2) pass next to the O(n^3) product), never estimated. Returns
// false (nothing written) when not applicable; overflow of the output dtype raises as in the
// integer kernels.
template <typename R>
bool int_matmul_via_dgemm(const MatrixBase& a, const MatrixBase& b, DenseMatrix<R>& c) {
    const uint64_t m = a.rows(), k = a.cols(), n = b.cols();
    if (m == 0 || n == 0 || k == 0) return false;
    const size_t bytes = static_cast<size_t>((m * k + k * n + m * n) * sizeof(double));
    if (!pycauset::core::MemoryGovernor::instance().can_fit_in_ram(bytes)) return false;
    StridedReader<double> ra, rb;
    if (!make_strided_reader(a, m, k, ra) || !make_strided_reader(b, k, n, rb)) return false;
    // Work buffers are storage, placed like any new object (protocol §7: no operand-size heap
    // copies). Each is written in full before it is read.
    std::unique_ptr<DenseMatrix<double>> Abuf, Bbuf, Cbuf;
    {
        UninitializedStorage u;
        Abuf = std::make_unique<DenseMatrix<double>>(m, k, std::string());
        Bbuf = std::make_unique<DenseMatrix<double>>(k, n, std::string());
        Cbuf = std::make_unique<DenseMatrix<double>>(m, n, std::string());
    }
    double* const A = Abuf->data();
    double* const B = Bbuf->data();
    const double* const C = Cbuf->data();
    std::vector<double> amax(m, 0.0), bmax(k, 0.0);
    ParallelFor(0, m, [&](size_t i) {
        ra.row(i, 0, k, A + i * k);
        double mx = 0.0;
        for (uint64_t q = 0; q < k; ++q) mx = std::max(mx, std::abs(A[i * k + q]));
        amax[i] = mx;
    });
    ParallelFor(0, k, [&](size_t i) {
        rb.row(i, 0, n, B + i * n);
        double mx = 0.0;
        for (uint64_t q = 0; q < n; ++q) mx = std::max(mx, std::abs(B[i * n + q]));
        bmax[i] = mx;
    });
    double ma = 0.0, mb = 0.0;
    for (double v : amax) ma = std::max(ma, v);
    for (double v : bmax) mb = std::max(mb, v);
    // Integer-valued doubles: products of exact integers below 2^53 are exact; the bound
    // covers the largest partial sum.
    if (static_cast<long double>(k) * ma * mb >= 9007199254740992.0L) return false;
    gemm_watched<double>(CblasNoTrans, CblasNoTrans, static_cast<blas_int>(m), static_cast<blas_int>(n),
                         static_cast<blas_int>(k), A, static_cast<blas_int>(k), B, static_cast<blas_int>(n), Cbuf->data(),
                         static_cast<blas_int>(n));
    const double lo = static_cast<double>((std::numeric_limits<R>::lowest)());
    const double hi = static_cast<double>((std::numeric_limits<R>::max)());
    R* dst = c.data();
    std::atomic<bool> overflow{false};
    ParallelFor(0, m * n, [&](size_t idx) {
        const double v = C[idx];
        if (v < lo || v > hi) overflow.store(true, std::memory_order_relaxed);
        else dst[idx] = static_cast<R>(v);
    });
    if (overflow.load()) throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    c.set_scalar(1.0);
    return true;
}

// Exact integer matmul past one dgemm's 2^53 bound (VERIFY 60: values from 2^22 at n = 1000 took
// the 128-bit loop, 7.1 s; int64 at n = 1537 52 s). Each operand is split into balanced base-2^w
// digits, v = sum_t d_t 2^(w t) with -2^(w-1) <= d_t < 2^(w-1), and k 2^(2w - 2) < 2^53, so every
// digit product A_s @ B_t is one exact dgemm; C = sum_{s,t} 2^(w (s + t)) A_s B_t is summed in
// 128 bits. Digits are small where the values are (-1 is one digit), so a partial sum leaves 128
// bits only where the result is far outside 64 bits: then false (nothing written), and the
// 128-bit loop decides. Operands are the kernel's (no window, no view factor).
template <typename R>
bool int_matmul_via_split_dgemm(const DenseMatrix<R>& a, const DenseMatrix<R>& b, DenseMatrix<R>& c) {
    const uint64_t m = a.rows(), k = a.cols(), n = b.cols();
    if (m == 0 || n == 0 || k == 0) return false;
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || b.get_scalar() != std::complex<double>(1.0, 0.0)) return false;
    if (c.is_transposed() || c.is_subview() || c.rows() != c.base_rows() || c.cols() != c.base_cols()) return false;
    const int kb = std::bit_width(k);
    const int w = (55 - kb) / 2;  // kb + 2w - 2 <= 53
    if (w < 2) return false;
    // The digit count from the largest magnitude, one spare (balanced digits reach 2^(wp - 1)).
    auto magnitude = [](const DenseMatrix<R>& x) {
        const R* d = x.data();
        const uint64_t len = x.base_rows() * x.base_cols();
        uint64_t mx = 0;
        for (uint64_t q = 0; q < len; ++q) {
            const R v = d[q];
            uint64_t u;
            if constexpr (std::is_signed_v<R>) u = v < 0 ? uint64_t(0) - static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
            else u = static_cast<uint64_t>(v);
            mx = std::max(mx, u);
        }
        return mx;
    };
    const int bits = std::max(std::bit_width(magnitude(a)), std::bit_width(magnitude(b)));
    const int p = (bits + w - 1) / w + 1;
    const uint64_t bytes = static_cast<uint64_t>(p) * (m * k + k * n) * sizeof(double) + m * n * (sizeof(double) + sizeof(int128));
    if (!pycauset::core::MemoryGovernor::instance().can_fit_in_ram(bytes)) return false;
    // Digit matrices, row-major m x k and k x n; flags: which digits are not all zero.
    auto split = [&](const DenseMatrix<R>& x, uint64_t rows, uint64_t cols, std::vector<std::unique_ptr<DenseMatrix<double>>>& out,
                     std::vector<char>& nonzero) {
        out.resize(p);
        {
            UninitializedStorage u;  // every digit is written below
            for (int t = 0; t < p; ++t) out[t] = std::make_unique<DenseMatrix<double>>(rows, cols, std::string());
        }
        std::vector<double*> dst(p);
        for (int t = 0; t < p; ++t) dst[t] = out[t]->data();
        const R* src = x.data() + x.row_offset() * x.base_cols() + x.col_offset();
        const uint64_t ld = x.base_cols();
        const bool tr = x.is_transposed();
        const int64_t half = int64_t{1} << (w - 1);
        const int128 mask = (int128(1) << w) - int128(1);
        std::vector<std::atomic<char>> nz(p);
        for (auto& f : nz) f.store(0, std::memory_order_relaxed);
        ParallelFor(0, rows, [&](size_t i) {
            std::vector<char> local(p, 0);
            for (uint64_t j = 0; j < cols; ++j) {
                int128 v = int128(tr ? src[j * ld + i] : src[i * ld + j]);
                for (int t = 0; t < p; ++t) {
                    const int64_t d = static_cast<int64_t>((v + int128(half)) & mask) - half;
                    dst[t][i * cols + j] = static_cast<double>(d);
                    local[t] |= d != 0;
                    v = (v - int128(d)) >> w;
                }
            }
            for (int t = 0; t < p; ++t)
                if (local[t]) nz[t].store(1, std::memory_order_relaxed);
        });
        nonzero.resize(p);
        for (int t = 0; t < p; ++t) nonzero[t] = nz[t].load();
    };
    std::vector<std::unique_ptr<DenseMatrix<double>>> ad, bd;
    std::vector<char> anz, bnz;
    split(a, m, k, ad, anz);
    split(b, k, n, bd, bnz);
    std::unique_ptr<DenseMatrix<double>> cbuf;
    {
        UninitializedStorage u;
        cbuf = std::make_unique<DenseMatrix<double>>(m, n, std::string());
    }
    std::vector<int128> acc(m * n, int128(0));
    const double* cd = cbuf->data();
    std::atomic<bool> wide{false};
    for (int s = 0; s < p; ++s) {
        if (!anz[s]) continue;
        for (int t = 0; t < p; ++t) {
            if (!bnz[t]) continue;
            gemm_watched<double>(CblasNoTrans, CblasNoTrans, static_cast<blas_int>(m), static_cast<blas_int>(n),
                                 static_cast<blas_int>(k), ad[s]->data(), static_cast<blas_int>(k), bd[t]->data(),
                                 static_cast<blas_int>(n), cbuf->data(), static_cast<blas_int>(n));
            const int sh = w * (s + t);
            if (sh >= 126) {  // any non-zero term leaves 128 bits
                bool any = false;
                for (uint64_t q = 0; q < m * n && !any; ++q) any = cd[q] != 0.0;
                if (any) return false;
                continue;
            }
            const int128 scale = int128(1) << sh;
            ParallelFor(0, m, [&](size_t i) {
                for (uint64_t j = 0; j < n; ++j) {
                    int128 term;
                    const uint64_t q = i * n + j;
                    if (mul_overflow(int128(cd[q]), scale, &term) || add_overflow(acc[q], term, &acc[q]))
                        wide.store(true, std::memory_order_relaxed);
                }
            });
            if (wide.load()) return false;
        }
    }
    const int128 lo = int128((std::numeric_limits<R>::min)());
    const int128 hi = int128((std::numeric_limits<R>::max)());
    R* dst = c.data();
    std::atomic<bool> overflow{false};
    ParallelFor(0, m * n, [&](size_t q) {
        if (acc[q] < lo || acc[q] > hi) overflow.store(true, std::memory_order_relaxed);
        else dst[q] = static_cast<R>(acc[q]);
    });
    if (overflow.load()) throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    c.set_scalar(1.0);
    return true;
}

template <typename R>
bool try_int_matmul_via_dgemm(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    auto* c = dynamic_cast<DenseMatrix<R>*>(&result);
    if (c == nullptr || c->is_transposed() || c->is_subview() || c->rows() != c->base_rows() ||
        c->cols() != c->base_cols()) return false;
    return int_matmul_via_dgemm<R>(a, b, *c);
}
}  // namespace

namespace {
// --- Matmul kernels. Each states the inputs it accepts; dispatch_matmul
// (src/math/LinearAlgebra.cpp) normalises every other operand to one of these contracts.
// Common to all: no window (subview), no pending conjugation of complex values. Transposition
// and scalar factors are read by the kernels (the result scalar is the product of the
// operand scalars).

// Dense: DenseMatrix<T> x DenseMatrix<T> -> DenseMatrix<T>, T a float, complex or integer type.
template <typename T>
bool dense_kernel(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, const char* tag) {
    auto* A = dynamic_cast<const DenseMatrix<T>*>(&a);
    auto* B = dynamic_cast<const DenseMatrix<T>*>(&b);
    auto* C = dynamic_cast<DenseMatrix<T>*>(&result);
    if (!A || !B || !C) return false;
    if constexpr (std::is_integral_v<T>) {
        if (try_int_matmul_via_dgemm<T>(a, b, result)) {
            debug_trace::set_last("cpu.matmul.int_via_dgemm");
            return true;
        }
        if (int_matmul_via_split_dgemm<T>(*A, *B, *C)) {
            debug_trace::set_last("cpu.matmul.int_split_dgemm");
            return true;
        }
    }
    debug_trace::set_last(tag);
    matmul_impl(A, B, C);
    return true;
}

// dst[j] += va * src[j]: the row update of the triangular kernel. The AVX2 copy is the same
// loop compiled for AVX2 (GCC / Clang `target`, chosen at run time); the baseline build is
// SSE2, which has no 32-bit lane multiply (pmulld is SSE4.1) and no 4-wide double FMA.
template <typename Acc, typename T>
void row_axpy(Acc* __restrict dst, Acc va, const T* __restrict src, uint64_t len) {
    for (uint64_t j = 0; j < len; ++j) dst[j] += va * static_cast<Acc>(src[j]);
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define PYCAUSET_HAS_AVX2_AXPY 1
template <typename Acc, typename T>
__attribute__((target("avx2"))) void row_axpy_avx2(Acc* __restrict dst, Acc va, const T* __restrict src, uint64_t len) {
    for (uint64_t j = 0; j < len; ++j) dst[j] += va * static_cast<Acc>(src[j]);
}
#endif
template <typename Acc, typename T>
auto pick_row_axpy() -> void (*)(Acc*, Acc, const T*, uint64_t) {
#ifdef PYCAUSET_HAS_AVX2_AXPY
    if (cpu_has_avx2()) return row_axpy_avx2<Acc, T>;
#endif
    return row_axpy<Acc, T>;
}

// float / double / complex triangles through BLAS ?gemm by block rows: A and B unpacked dense
// (zeros below their triangles), then block row I of the product (rows I b .. I b + b) is
// A[I, I b:] @ B[I b:, I b:] (B's blocks below its diagonal are zero, so these are all its
// terms), packed into C a block row at a time. About a third of a full product's flops (b = n / 3
// at n = 384, n / 8 from n = 1024), every one at ?gemm speed: ?trmm (half the flops) took
// 0.62 ms at n = 384 float32, a dense product with NumPy 0.30; n = 2000 float64 the packed row
// kernel took 121 ms, NumPy's dense product 54. Real triangles below n = 128 keep the row kernel;
// none when the dense scratch (two n x n) would pass 2 GiB (large, file-backed operands keep the
// packed row kernel). Complex triangles have no row kernel (without SIMD it ran at 0.6x NumPy):
// always here.
template <typename T>
bool triangular_gemm(const TriangularMatrix<T>& A, const TriangularMatrix<T>& B, TriangularMatrix<T>& C) {
    constexpr bool kComplex = std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>>;
    if constexpr (!std::is_same_v<T, double> && !std::is_same_v<T, float> && !kComplex) {
        return false;
    } else {
        const uint64_t n = A.rows();
        if (n == 0) return true;
        if constexpr (!kComplex) {
            if (n < 128 || 2.0 * double(n) * double(n) * sizeof(T) > double(uint64_t{1} << 31)) return false;
        }
        require_blas_dims({n}, "matmul");
        const uint64_t b = std::max<uint64_t>(128, ((n / 8 + 63) / 64) * 64);
        // Scratch as storage (placed like any matrix, RAM or file; Adding Operations §7): every
        // element a product reads is written (A's part left of the diagonal block is not read).
        std::unique_ptr<DenseMatrix<T>> ad_m, bd_m, cd_m;
        {
            UninitializedStorage u;
            ad_m = std::make_unique<DenseMatrix<T>>(n, n, std::string());
            bd_m = std::make_unique<DenseMatrix<T>>(n, n, std::string());
            cd_m = std::make_unique<DenseMatrix<T>>(std::min(b, n), n, std::string());
        }
        T* const ad = ad_m->data();
        T* const bd = bd_m->data();
        T* const cd = cd_m->data();
        const char* a_base = reinterpret_cast<const char*>(A.data());
        const char* b_base = reinterpret_cast<const char*>(B.data());
        auto unpack = [&](size_t i) {
            // A: from its block's first column, zeros up to its row of the triangle.
            T* ar = ad + i * n;
            const T* as = reinterpret_cast<const T*>(a_base + A.get_row_offset(i));
            const uint64_t fa = A.has_diagonal() ? i : i + 1;
            std::fill(ar + (i / b) * b, ar + std::min(fa, n), T(0));
            if (fa < n) std::memcpy(ar + fa, as, (n - fa) * sizeof(T));
            // B: zeros below, its row above.
            T* br = bd + i * n;
            const T* bs = reinterpret_cast<const T*>(b_base + B.get_row_offset(i));
            const uint64_t fb = B.has_diagonal() ? i : i + 1;
            std::fill(br, br + std::min(fb, n), T(0));
            if (fb < n) std::memcpy(br + fb, bs, (n - fb) * sizeof(T));
        };
        // On one thread below 2 MiB an operand (as the packed copy, math/Conversions.cpp): the
        // pool's workers would still be spinning when ?gemm's threads start.
        if (n * n * sizeof(T) < (size_t{2} << 20)) for (size_t i = 0; i < n; ++i) unpack(i);
        else ParallelFor(0, n, unpack);
        debug_trace::set_last("cpu.matmul.triangular_gemm");
        char* c_base = reinterpret_cast<char*>(C.data());
        for (uint64_t i0 = 0; i0 < n; i0 += b) {
            const uint64_t rows = std::min(b, n - i0), w = n - i0;
            const auto M = static_cast<blas_int>(rows), N = static_cast<blas_int>(w), ld = static_cast<blas_int>(n);
            const T* a0 = ad + i0 * n + i0;
            const T* b0 = bd + i0 * n + i0;
            core::long_run_check_interrupt();  // Ctrl-C between the row blocks
            if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
                gemm_watched<T>(CblasNoTrans, CblasNoTrans, M, N, N, a0, ld, b0, ld, cd, N);
            } else {
                // A conjugated operand is BLAS's conj op (its factor conjugated in triangular_kernel).
                const auto ta = A.is_conjugated() ? CblasConjNoTrans : CblasNoTrans;
                const auto tb = B.is_conjugated() ? CblasConjNoTrans : CblasNoTrans;
                gemm_watched<T>(ta, tb, M, N, N, a0, ld, b0, ld, cd, N);
            }
            for (uint64_t r = 0; r < rows; ++r) {
                const uint64_t i = i0 + r, f = C.has_diagonal() ? i : i + 1;
                if (f < n) std::memcpy(c_base + C.get_row_offset(i), cd + r * w + (f - i0), (n - f) * sizeof(T));
            }
        }
        return true;
    }
}

// Triangular: upper TriangularMatrix<T> x upper TriangularMatrix<T> -> upper TriangularMatrix<T>,
// T a real non-bit, non-float16 type or complex64 / complex128. Row i of the product sums rows
// k >= i of B; only the stored triangles are read. Integers accumulate in int64 and raise on
// overflow of T. Float and complex triangles go through ?gemm (triangular_gemm).
template <typename T>
bool triangular_kernel(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    auto* A = dynamic_cast<const TriangularMatrix<T>*>(&a);
    auto* B = dynamic_cast<const TriangularMatrix<T>*>(&b);
    auto* C = dynamic_cast<TriangularMatrix<T>*>(&result);
    if (!A || !B || !C) return false;
    if (A->is_transposed() || B->is_transposed() || C->is_transposed()) {
        throw std::invalid_argument("CpuSolver::matmul: triangular kernel takes upper (untransposed) operands");
    }
    debug_trace::set_last("cpu.matmul.triangular");
    const uint64_t n = A->rows();
    const bool a_diag = A->has_diagonal(), b_diag = B->has_diagonal(), c_diag = C->has_diagonal();
    const char* a_base = reinterpret_cast<const char*>(A->data());
    const char* b_base = reinterpret_cast<const char*>(B->data());
    char* c_base = reinterpret_cast<char*>(C->data());
    // Row i sums a_ik * (row k of B) over k >= i into acc, then checks and stores it. Integers:
    // Checked = false sums in plain int32 / int64 when no partial sum can leave it (max|a|
    // max|b| n below 2^31 / 2^63, checked once up front); otherwise 128 bits with a checked add.
    // The checked add ran for every product (10x NumPy's float32 route on
    // causal powers).
    auto run = [&]<typename Acc, bool Checked>() {
        auto* axpy = pick_row_axpy<Acc, T>();
        ParallelFor(0, n, [&](size_t i) {
            const uint64_t k0 = a_diag ? i : i + 1;
            std::vector<Acc> acc(n - std::min<uint64_t>(n, k0), Acc(0));  // columns k0 .. n-1
            Acc* acc_k0 = acc.data();
            const T* a_row = reinterpret_cast<const T*>(a_base + A->get_row_offset(i));
            for (uint64_t k = k0; k < n; ++k) {
                const Acc va = static_cast<Acc>(a_row[k - k0]);
                if constexpr (std::is_integral_v<T>) {
                    if (va == 0) continue;  // exact: integer zeros contribute nothing
                }
                const uint64_t j0 = b_diag ? k : k + 1;
                const T* __restrict b_row = reinterpret_cast<const T*>(b_base + B->get_row_offset(k));
                Acc* __restrict dst = acc_k0 + (j0 - k0);
                const uint64_t len = n - j0;
                if constexpr (Checked) {
                    for (uint64_t j = 0; j < len; ++j) dst[j] = checked_add_i128(dst[j], va * static_cast<Acc>(b_row[j]));
                } else {
                    axpy(dst, va, b_row, len);
                }
            }
            const uint64_t c0 = c_diag ? i : i + 1;
            T* c_row = reinterpret_cast<T*>(c_base + C->get_row_offset(i));
            for (uint64_t j = c0; j < n; ++j) {
                if constexpr (std::is_integral_v<T>) check_fits<T>(static_cast<int128>(acc[j - k0]));
                c_row[j - c0] = static_cast<T>(acc[j - k0]);
            }
        });
    };
    if constexpr (std::is_integral_v<T>) {
        auto max_abs = [n](const TriangularMatrix<T>& M) {
            uint64_t mx = 0;
            const char* base = reinterpret_cast<const char*>(M.data());
            for (uint64_t i = 0; i < n; ++i) {
                const uint64_t c0 = M.has_diagonal() ? i : i + 1;
                const T* row = reinterpret_cast<const T*>(base + M.get_row_offset(i));
                for (uint64_t j = 0; j + c0 < n; ++j) {
                    const T e = row[j];
                    uint64_t m;
                    if constexpr (std::is_signed_v<T>) m = e < 0 ? uint64_t(0) - static_cast<uint64_t>(e) : static_cast<uint64_t>(e);
                    else m = static_cast<uint64_t>(e);
                    mx = std::max(mx, m);
                }
            }
            return mx;
        };
        const uint64_t ma = max_abs(*A), mb = max_abs(*B);
        constexpr uint64_t kMax = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
        auto fits = [&](uint64_t lim) {
            return ma == 0 || mb == 0 || (ma <= lim / mb && ma * mb <= lim / std::max<uint64_t>(n, 1));
        };
        // int32 lanes when every partial sum fits them (path-count powers: max|a| max|b| n < 2^31
        // up to n ~ 1290 for C^3), int64 when they fit 64 bits, else 128 bits checked.
        if (fits(static_cast<uint64_t>((std::numeric_limits<int32_t>::max)()))) run.template operator()<int32_t, false>();
        else if (fits(kMax)) run.template operator()<int64_t, false>();
        else run.template operator()<int128, true>();
    } else if constexpr (std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>>) {
        // conj(raw s) = conj(raw) conj(s): a conjugated operand contributes conj(its factor).
        triangular_gemm<T>(*A, *B, *C);
        auto factor = [](const MatrixBase& x) { return x.is_conjugated() ? std::conj(x.get_scalar()) : x.get_scalar(); };
        C->set_scalar(compose_factors(factor(*A), factor(*B)));
        return true;
    } else {
        if (!triangular_gemm<T>(*A, *B, *C)) run.template operator()<double, false>();
    }
    C->set_scalar(compose_factors(A->get_scalar(), B->get_scalar()));
    return true;
}

// Bit x dense: DenseMatrix<bool> x DenseMatrix<T> -> DenseMatrix<T>. Keeps A bit-packed and
// adds the rows of B selected by its set bits (scale-first: A is never widened).
template <typename T>
bool bit_x_dense_kernel(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    auto* A = dynamic_cast<const DenseMatrix<bool>*>(&a);
    auto* B = dynamic_cast<const DenseMatrix<T>*>(&b);
    auto* C = dynamic_cast<DenseMatrix<T>*>(&result);
    if (!A || !B || !C) return false;
    if (C->is_transposed()) throw std::invalid_argument("CpuSolver::matmul: result must not be transposed");
    debug_trace::set_last("cpu.matmul.bit_x_dense");
    using Acc = std::conditional_t<std::is_integral_v<T>, int128, T>;  // exact
    const uint64_t m = A->rows(), k = A->cols(), n = B->cols();
    const bool a_packed = !A->is_transposed();
    const bool b_rows = !B->is_transposed();
    const uint64_t words = A->stride_bytes() / 8;
    const uint64_t* a_data = A->data();
    const T* b_data = B->data();
    const uint64_t ldb = B->base_cols();
    T* c_data = C->data();
    const uint64_t ldc = C->base_cols();
    ParallelFor(0, m, [&](size_t i) {
        std::vector<Acc> acc(n, Acc(0));
        auto add_row = [&](uint64_t kk) {
            for (uint64_t j = 0; j < n; ++j) {
                const Acc v = static_cast<Acc>(b_rows ? b_data[kk * ldb + j] : b_data[j * ldb + kk]);
                if constexpr (std::is_integral_v<T>) acc[j] = checked_add_i128(acc[j], v);
                else acc[j] += v;
            }
        };
        if (a_packed) {
            const uint64_t* row = a_data + i * words;
            for (uint64_t w = 0; w < words; ++w) {
                for (uint64_t word = row[w]; word; word &= word - 1) {
                    const uint64_t kk = w * 64 + static_cast<uint64_t>(std::countr_zero(word));
                    if (kk < k) add_row(kk);
                }
            }
        } else {
            for (uint64_t kk = 0; kk < k; ++kk) if (A->get(i, kk)) add_row(kk);
        }
        for (uint64_t j = 0; j < n; ++j) {
            if constexpr (std::is_integral_v<T>) check_fits<T>(acc[j]);
            c_data[i * ldc + j] = static_cast<T>(acc[j]);
        }
    });
    // Only the set bits' rows are added. A dense bool matrix has no structural zeros: False * inf
    // and False * nan are nan (NumPy), so C(i, j) is nan where A(i, kk) is False against a
    // non-finite B(kk, j) (VERIFY 169). A column scan of A per non-finite element of B.
    if constexpr (std::is_floating_point_v<T>) {
        std::vector<std::pair<uint64_t, uint64_t>> bad;  // (kk, j)
        for (uint64_t kk = 0; kk < k; ++kk)
            for (uint64_t j = 0; j < n; ++j)
                if (!std::isfinite(b_rows ? b_data[kk * ldb + j] : b_data[j * ldb + kk])) bad.emplace_back(kk, j);
        if (!bad.empty()) {
            ParallelFor(0, m, [&](size_t i) {
                for (const auto& [kk, j] : bad)
                    if (!A->get(i, kk)) c_data[i * ldc + j] = std::numeric_limits<T>::quiet_NaN();
            });
        }
    }
    C->set_scalar(compose_factors(A->get_scalar(), B->get_scalar()));
    return true;
}

// Bit x bit: DenseMatrix<bool> x DenseMatrix<bool> -> DenseMatrix<int32_t> (path counts).
// dst[b] += 1 for every set bit b of an nbits-bit row (padding bits masked). The full words
// are a branchless loop that the AVX2 build vectorises (4-5x the set-bit walk at densities
// 0.05-0.5); the walk is the baseline and the MSVC path (no per-function target there).
inline void add_bits_walk(int32_t* dst, const uint64_t* w, uint64_t nbits) {
    for (uint64_t q = 0; q * 64 < nbits; ++q) {
        uint64_t bits = w[q];
        if (nbits - q * 64 < 64) bits &= (uint64_t{1} << (nbits - q * 64)) - 1;
        int32_t* d = dst + q * 64;
        while (bits) {
            ++d[std::countr_zero(bits)];
            bits &= bits - 1;
        }
    }
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define PYCAUSET_HAS_AVX2_BIT_ADD 1
__attribute__((target("avx2"))) void add_bits_avx2(int32_t* __restrict dst, const uint64_t* w, uint64_t nbits) {
    const uint64_t full = nbits / 64;
    for (uint64_t q = 0; q < full; ++q) {
        const uint32_t lo = static_cast<uint32_t>(w[q]), hi = static_cast<uint32_t>(w[q] >> 32);
        int32_t* __restrict d = dst + q * 64;
        for (int b = 0; b < 32; ++b) d[b] += static_cast<int32_t>((lo >> b) & 1u);
        for (int b = 0; b < 32; ++b) d[32 + b] += static_cast<int32_t>((hi >> b) & 1u);
    }
    if (nbits > full * 64) add_bits_walk(dst + full * 64, w + full, nbits - full * 64);
}
#elif defined(_MSC_VER) && defined(_M_X64)
// MSVC has no per-function target, but compiles AVX2 intrinsics in any function (only this one
// uses AVX2 instructions; it runs only when cpu_has_avx2()). The same loop by hand: each 32-bit
// half of a word broadcast, shifted by lane (vpsrlvd) and masked to 0 / 1, added to 8 counts at a
// time. Without it the path-count product ran 6x slower than the clang-cl / GCC build (n = 3000).
#define PYCAUSET_HAS_AVX2_BIT_ADD 1
void add_bits_avx2(int32_t* __restrict dst, const uint64_t* w, uint64_t nbits) {
    const uint64_t full = nbits / 64;
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i s0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i s1 = _mm256_add_epi32(s0, _mm256_set1_epi32(8));
    const __m256i s2 = _mm256_add_epi32(s0, _mm256_set1_epi32(16));
    const __m256i s3 = _mm256_add_epi32(s0, _mm256_set1_epi32(24));
    for (uint64_t q = 0; q < full; ++q) {
        int32_t* d = dst + q * 64;
        for (int half = 0; half < 2; ++half) {
            const __m256i v = _mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(w[q] >> (32 * half))));
            __m256i* p = reinterpret_cast<__m256i*>(d + 32 * half);
            _mm256_storeu_si256(p + 0, _mm256_add_epi32(_mm256_loadu_si256(p + 0), _mm256_and_si256(_mm256_srlv_epi32(v, s0), one)));
            _mm256_storeu_si256(p + 1, _mm256_add_epi32(_mm256_loadu_si256(p + 1), _mm256_and_si256(_mm256_srlv_epi32(v, s1), one)));
            _mm256_storeu_si256(p + 2, _mm256_add_epi32(_mm256_loadu_si256(p + 2), _mm256_and_si256(_mm256_srlv_epi32(v, s2), one)));
            _mm256_storeu_si256(p + 3, _mm256_add_epi32(_mm256_loadu_si256(p + 3), _mm256_and_si256(_mm256_srlv_epi32(v, s3), one)));
        }
    }
    if (nbits > full * 64) add_bits_walk(dst + full * 64, w + full, nbits - full * 64);
}
#endif

// Path counts: strictly upper TriangularMatrix<bool> x strictly upper TriangularMatrix<bool> ->
// strictly upper TriangularMatrix<O>, O the value-bounds dtype dispatch_matmul chose (a count is
// at most n - 2: int8 / int16 / int32). Row i of the product, stored as columns
// i+1.., is the sum of the bit rows k of B for the set bits k of A's row i, accumulated in int32
// (in place in C's row for int32, in a row buffer narrowed on the way out otherwise). It was a
// method of the bit class that walked every set bit of every added row and stored each count
// through set() (2.8x NumPy's float32 route at n = 256).
template <typename O>
bool bit_triangular_kernel_as(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    auto* A = dynamic_cast<const TriangularMatrix<bool>*>(&a);
    auto* B = dynamic_cast<const TriangularMatrix<bool>*>(&b);
    auto* C = dynamic_cast<TriangularMatrix<O>*>(&result);
    if (!A || !B || !C) return false;
    if (A->is_transposed() || B->is_transposed() || C->is_transposed() || A->has_diagonal() ||
        B->has_diagonal() || C->has_diagonal()) {
        throw std::invalid_argument("CpuSolver::matmul: the path-count kernel takes strictly upper operands");
    }
    debug_trace::set_last("cpu.matmul.bit_triangular");
#ifdef PYCAUSET_HAS_AVX2_BIT_ADD
    auto* add_bits = cpu_has_avx2() ? add_bits_avx2 : add_bits_walk;
#else
    auto* add_bits = add_bits_walk;
#endif
    const uint64_t n = A->rows();
    const char* a_base = reinterpret_cast<const char*>(A->data());
    const char* b_base = reinterpret_cast<const char*>(B->data());
    char* c_base = reinterpret_cast<char*>(C->data());
    // Rows shrink with i: chunk c takes rows c, c + chunks, ... so the chunks carry equal work.
    // A chunk is long (n = 100,000: about 30 s of one thread), so Ctrl-C is checked every row.
    const uint64_t chunks = std::min<uint64_t>(n, 256);
    const std::atomic<bool>* stop = core::stop_flag();
    ParallelFor(0, chunks, [&](size_t c) {
        std::vector<int32_t> buf;
        if constexpr (!std::is_same_v<O, int32_t>) buf.resize(n);
        for (uint64_t i = c; i + 1 < n; i += chunks) {
            core::throw_if_stopped(stop);
            O* out = reinterpret_cast<O*>(c_base + C->get_row_offset(i));  // columns i+1 .. n-1
            int32_t* acc;
            if constexpr (std::is_same_v<O, int32_t>) acc = out;
            else acc = buf.data();
            std::fill(acc, acc + (n - 1 - i), 0);
            const uint64_t* aw = reinterpret_cast<const uint64_t*>(a_base + A->get_row_offset(i));
            const uint64_t na = n - 1 - i;
            for (uint64_t q = 0; q * 64 < na; ++q) {
                uint64_t bits = aw[q];
                if (na - q * 64 < 64) bits &= (uint64_t{1} << (na - q * 64)) - 1;
                while (bits) {
                    const uint64_t k = i + 1 + q * 64 + static_cast<uint64_t>(std::countr_zero(bits));
                    bits &= bits - 1;
                    if (k + 1 >= n) continue;  // row n-1 of B is empty
                    // B's row k holds columns k+1..: offset k - i in C's row i.
                    add_bits(acc + (k - i), reinterpret_cast<const uint64_t*>(b_base + B->get_row_offset(k)), n - 1 - k);
                }
            }
            if constexpr (!std::is_same_v<O, int32_t>) {
                for (uint64_t j = 0; j < na; ++j) out[j] = static_cast<O>(acc[j]);  // <= n - 2: fits (bounds)
            }
        }
    });
    C->set_scalar(compose_factors(A->get_scalar(), B->get_scalar()));
    return true;
}

bool bit_triangular_kernel(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    return bit_triangular_kernel_as<int32_t>(a, b, result) || bit_triangular_kernel_as<int16_t>(a, b, result) ||
           bit_triangular_kernel_as<int8_t>(a, b, result);
}

bool bit_x_bit_kernel(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    auto* A = dynamic_cast<const DenseMatrix<bool>*>(&a);
    auto* B = dynamic_cast<const DenseMatrix<bool>*>(&b);
    auto* C = dynamic_cast<DenseMatrix<int32_t>*>(&result);
    if (!A || !B || !C) return false;
    debug_trace::set_last("cpu.matmul.bitbit_popcount");
    // M M^T: one storage, opposite orientations (C @ C.T, C.T @ C; the entry writes a causal
    // triangle out once for both). The product is symmetric and its rows are dot products of one
    // set of packed rows: M's rows for M M^T (no copy at all), M's columns for M^T M (one bit
    // transpose). Each operand was written out apart and B transposed again: C.T @ C at n = 4000
    // 91 ms.
    if (A->shared_mapper() && A->shared_mapper() == B->shared_mapper() && A->is_transposed() != B->is_transposed() &&
        !A->is_subview() && !B->is_subview() && A->rows() == B->cols()) {
        const DenseMatrix<bool>& plain = A->is_transposed() ? *B : *A;  // the stored orientation
        debug_trace::set_last("cpu.matmul.bit_gram");
        if (!A->is_transposed()) {  // A A^T: A's own rows
            bit_rows_product(plain.data(), plain.data(), A->rows(), A->rows(), plain.stride_bytes() / 8, A->cols(), true, *C);
        } else {                    // B^T B with B plain: B's columns, as rows
            const auto t = bit_transpose_rows(plain);
            bit_rows_product(t->data(), t->data(), A->rows(), A->rows(), t->stride_bytes() / 8, A->cols(), true, *C);
        }
        C->set_scalar(compose_factors(A->get_scalar(), B->get_scalar()));
        return true;
    }
    // The popcount kernel reads rows of A and columns of B as packed words: a transposed
    // operand gets one typed O(n^2) plain copy (the per-element O(n^3) branch this replaced
    // took 104 ms vs NumPy 1.4 ms at n = 384).
    // (write_out: the typed row reader, a block of rows at a time; it was get / set per element.)
    std::unique_ptr<MatrixBase> ha = A->is_transposed() ? write_out(*A) : nullptr;
    std::unique_ptr<MatrixBase> hb = B->is_transposed() ? write_out(*B) : nullptr;
    bit_popcount_matmul(ha ? static_cast<const DenseMatrix<bool>&>(*ha) : *A,
                        hb ? static_cast<const DenseMatrix<bool>&>(*hb) : *B, *C);
    C->set_scalar(compose_factors(A->get_scalar(), B->get_scalar()));
    return true;
}
}  // namespace

void CpuSolver::matmul(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    if (a.cols() != b.rows() || result.rows() != a.rows() || result.cols() != b.cols()) {
        throw std::invalid_argument("Dimension mismatch");
    }
    require_blas_dims({a.rows(), a.cols(), b.cols()}, "matmul");
    auto viewed = [](const MatrixBase& m) {
        const DataType d = m.get_data_type();
        const bool cplx = is_complex_dtype(d);
        // (A dense or triangular complex operand may be conjugated: zgemm / cgemm take conj ops.)
        const Structure s = m.get_structure();
        return m.is_subview() || (m.is_conjugated() && cplx && s != Structure::DENSE && s != Structure::TRIANGULAR);
    };
    if (viewed(a) || viewed(b) || result.is_subview()) {
        throw std::invalid_argument("CpuSolver::matmul: windows and conjugated operands are written out by "
                                    "dispatch_matmul, not passed to the kernels");
    }

    if (dense_kernel<double>(a, b, result, "cpu.matmul.f64") ||
        dense_kernel<float>(a, b, result, "cpu.matmul.f32") ||
        dense_kernel<std::complex<double>>(a, b, result, "cpu.matmul.c64") ||
        dense_kernel<std::complex<float>>(a, b, result, "cpu.matmul.c32") ||
        dense_kernel<int8_t>(a, b, result, "cpu.matmul.i8") ||
        dense_kernel<int16_t>(a, b, result, "cpu.matmul.i16") ||
        dense_kernel<int32_t>(a, b, result, "cpu.matmul.i32") ||
        dense_kernel<int64_t>(a, b, result, "cpu.matmul.i64") ||
        dense_kernel<uint8_t>(a, b, result, "cpu.matmul.u8") ||
        dense_kernel<uint16_t>(a, b, result, "cpu.matmul.u16") ||
        dense_kernel<uint32_t>(a, b, result, "cpu.matmul.u32") ||
        dense_kernel<uint64_t>(a, b, result, "cpu.matmul.u64")) {
        return;
    }
    if (triangular_kernel<double>(a, b, result) || triangular_kernel<float>(a, b, result) ||
        triangular_kernel<std::complex<double>>(a, b, result) || triangular_kernel<std::complex<float>>(a, b, result) ||
        triangular_kernel<int8_t>(a, b, result) || triangular_kernel<int16_t>(a, b, result) ||
        triangular_kernel<int32_t>(a, b, result) || triangular_kernel<int64_t>(a, b, result) ||
        triangular_kernel<uint8_t>(a, b, result) || triangular_kernel<uint16_t>(a, b, result) ||
        triangular_kernel<uint32_t>(a, b, result) || triangular_kernel<uint64_t>(a, b, result)) {
        return;
    }
    if (bit_triangular_kernel(a, b, result) || bit_x_bit_kernel(a, b, result) || bit_x_dense_kernel<double>(a, b, result) ||
        bit_x_dense_kernel<float>(a, b, result) || bit_x_dense_kernel<int32_t>(a, b, result) ||
        bit_x_dense_kernel<int16_t>(a, b, result)) {
        return;
    }
    throw std::invalid_argument(std::string("CpuSolver::matmul: no kernel for ") + dtype_name(a.get_data_type()) +
                                " x " + dtype_name(b.get_data_type()) + " -> " +
                                dtype_name(result.get_data_type()) +
                                " (dispatch_matmul normalises operands to a kernel contract)");
}


} // namespace pycauset
