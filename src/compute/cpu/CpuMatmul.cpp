// CPU kernels: matmul kernels and gemm.
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/DtypeRules.hpp"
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
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewValue.hpp"
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <bit>
#include <type_traits>
#include <vector>
#include <cstring>
#include <atomic>
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include <limits>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "CpuKernelsCommon.hpp"
#include "pycauset/core/Int128.hpp"
#include "pycauset/core/LongRun.hpp"
#include "../ooc/TiledGemm.hpp"

namespace pycauset {

namespace {
// C = op(A) op(B), row-major ?gemm (alpha 1, beta 0; with `add` beta 1: C += op(A) op(B), one term
// of a sum of products added where it is stored, no ?syrk). A large product (from 2 x 10^10 flops: a
// tenth of a second here) runs as row panels of C, in blocks: Ctrl-C between the panels, and the
// panels done are the progress line's fraction (core::long_run_tick). One call would not return
// to Python for the whole product. The panels and their column blocks are ooc::gemm_grid's.
// `tiled` (bytes, the matmul plan's ooc.tiled_gemm route) makes the same calls over strips of
// operands that do not fit the memory (ooc/TiledGemm.hpp); `files` says which are files.
//
// The routine is the one NumPy's matmul takes for the shape: an inner dimension of 1 is its own
// loop (0 + a_i b_j, NumPy's complex product), a 1 x 1 result ?dot, a row or a column ?gemv
// (unconjugated operands), else ?gemm. Their sums differ in the last bits, and in the nan / inf
// parts of an overflowing complex product (catalog 290, 323: [4.1] @ [3.4e38 + 1.08j] in complex64
// is inf + 4.43j by cdotu, inf + nan j by cgemm).
// `out`: C's rows, or a packed symmetric / Hermitian result's upper triangle (ooc::GemmOut). A
// packed result of a shape the block grid does not run (K <= 1, a few columns) is the dense
// product's rows a tile at a time (ooc::packed_tiles), so its values are the dense ones.
template <typename T>
void gemm_watched(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, blas_int M, blas_int N, blas_int K, const T* a, blas_int lda,
                  const T* b, blas_int ldb, const ooc::GemmOut<T>& out, uint64_t tiled = 0, ooc::GemmFiles files = {},
                  bool add = false) {
    const T beta = add ? T(1) : T(0);
    const bool a_rows = ta == CblasNoTrans || ta == CblasConjNoTrans;  // op(A)'s rows are A's
    const bool b_rows = tb == CblasNoTrans || tb == CblasConjNoTrans;
    const bool ca = ta == CblasConjNoTrans || ta == CblasConjTrans, cb = tb == CblasConjNoTrans || tb == CblasConjTrans;
    if (out.packed && add) throw std::logic_error("gemm_watched: a packed result is not added into");
    if (out.packed && (K <= 1 || N <= ooc::kThinColumns)) {
        return ooc::packed_tiles(out, 0, M, 0, N, [&](blas_int q0, blas_int q1, blas_int s, T* tile, blas_int w) {
            gemm_watched<T>(ta, tb, q1 - q0, w, K, a_rows ? a + static_cast<size_t>(q0) * lda : a + q0, lda,
                            b_rows ? b + s : b + static_cast<size_t>(s) * ldb, ldb, ooc::GemmOut<T>(tile, w));
        });
    }
    T* const c = out.c;
    const blas_int ldc = out.ldc;
    // op(A)'s row 0 and op(B)'s column 0 as strided vectors.
    const blas_int inc_a = a_rows ? 1 : lda, inc_b = b_rows ? ldb : 1;
    if (K == 0) {  // an empty inner dimension: zeros (?syrk's xerbla rejects its leading dimension 0)
        if (!add)
            for (blas_int i = 0; i < M; ++i) std::fill_n(c + static_cast<size_t>(i) * ldc, N, T(0));
        return;
    }
    if (K == 1) {
        auto x = [&](blas_int i) { const T v = a[a_rows ? i * lda : i]; return ca ? rules::Rules<T>::conj(v) : v; };
        auto y = [&](blas_int j) { const T v = b[b_rows ? j : j * ldb]; return cb ? rules::Rules<T>::conj(v) : v; };
        auto row = [&](size_t i) {
            const T xi = x(static_cast<blas_int>(i));
            for (blas_int j = 0; j < N; ++j) c[i * ldc + j] = (add ? c[i * ldc + j] : T(0)) + rules::Rules<T>::mul(xi, y(j));
        };
        if (double(M) * double(N) < 65536.0) for (blas_int i = 0; i < M; ++i) row(static_cast<size_t>(i));
        else ParallelFor(0, static_cast<size_t>(M), row);
        return;
    }
    if (M == 1 && N == 1) {
        const T d = blas::dot(K, a, inc_a, b, inc_b, ca, cb);
        c[0] = add ? c[0] + d : d;
        return;
    }
    if (!add && !out.packed && M > 1 && ooc::thin_product(N, K, b_rows, cb, ldb, ldc)) {  // a few columns: op(A) read once by panels
        ooc::panel_gemm<T>(!a_rows, ca, a_rows ? M : K, a_rows ? K : M, a, lda, T(1), b, N, c, files.a);
        return;
    }
    if ((M == 1 || N == 1) && !ca && !cb) {
        // (OpenBLAS 0.3.26 ran ?gemm with one column through the full packing, 5x slower than
        // ?gemv. Leading dimensions at least 1: an empty inner dimension gives 0, which xerbla reports.)
        const blas_int la = std::max<blas_int>(lda, 1), lb = std::max<blas_int>(ldb, 1);
        if (N == 1)  // c = op(A) b: A as stored (M x K, or K x M transposed)
            blas::gemv(CblasRowMajor, ta, a_rows ? M : K, a_rows ? K : M, T(1), a, la, b, std::max<blas_int>(inc_b, 1), beta,
                       c, std::max<blas_int>(ldc, 1));
        else  // c^T = op(B)^T a^T: B as stored (K x N, read transposed; or N x K)
            blas::gemv(CblasRowMajor, b_rows ? CblasTrans : CblasNoTrans, b_rows ? K : N, b_rows ? N : K, T(1), b, lb, a,
                       std::max<blas_int>(inc_a, 1), beta, c, 1);
        return;
    }
    // A A^T or A^T A of one stored matrix (unconjugated): NumPy's ?syrk on the upper triangle,
    // copied to the lower one (half the flops; exactly symmetric).
    const bool gram = !add && a == b && lda == ldb && M == N && !ca && !cb && a_rows != b_rows;
    const ooc::GemmGrid grid = ooc::gemm_grid(M, N, K, rules::Rules<T>::is_complex, gram, sizeof(T));
    if (tiled && grid.rows < M) return ooc::tiled_gemm<T>(ta, tb, M, N, K, a, lda, b, ldb, out, files, gram, grid, tiled, add);
    const auto started = std::chrono::steady_clock::now();
    bool reported = false;
    for (blas_int p0 = 0; p0 < M; p0 += grid.rows) {
        const blas_int p1 = std::min(M, p0 + grid.rows);
        const T* ap = a_rows ? a + static_cast<size_t>(p0) * lda : a + p0;
        for (blas_int j0 = 0; j0 < N; j0 += grid.cols)
            ooc::gemm_block<T>(ta, tb, K, ap, lda, b_rows ? b + j0 : b + static_cast<size_t>(j0) * ldb, ldb, out, p0, p1,
                               j0, std::min(N, j0 + grid.cols), gram, beta);
        if (grid.rows < M) {
            // The panel's rows of C, for the dirty-data budget when C is a file (the writer waits
            // past it for the write-behind; long_run_tick pauses while memory is short).
            if (core::write_behind_tracks(out.base())) out.account(p0, p1, 0, out.packed ? N : ldc);
            core::long_run_tick(std::chrono::steady_clock::now(), static_cast<size_t>(p1), static_cast<size_t>(M), started,
                                reported);
        }
    }
    if (gram && !out.packed) ooc::mirror_lower(c, static_cast<size_t>(ldc), size_t{0}, static_cast<size_t>(M));
    if (reported) core::long_run_finish(started);
}
}  // namespace

namespace cpu_detail {
template <typename T>
void gemm_panels(int ta, int tb, int64_t M, int64_t N, int64_t K, const T* a, int64_t lda, const T* b, int64_t ldb, T* c,
                 int64_t ldc) {
    gemm_watched<T>(static_cast<CBLAS_TRANSPOSE>(ta), static_cast<CBLAS_TRANSPOSE>(tb), M, N, K, a, lda, b, ldb, {c, static_cast<blas_int>(ldc)});
}
template void gemm_panels<float>(int, int, int64_t, int64_t, int64_t, const float*, int64_t, const float*, int64_t, float*, int64_t);
template void gemm_panels<double>(int, int, int64_t, int64_t, int64_t, const double*, int64_t, const double*, int64_t, double*, int64_t);
template void gemm_panels<std::complex<float>>(int, int, int64_t, int64_t, int64_t, const std::complex<float>*, int64_t,
                                               const std::complex<float>*, int64_t, std::complex<float>*, int64_t);
template void gemm_panels<std::complex<double>>(int, int, int64_t, int64_t, int64_t, const std::complex<double>*, int64_t,
                                                const std::complex<double>*, int64_t, std::complex<double>*, int64_t);
}  // namespace cpu_detail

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
    // plain (the caller writes views out).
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
    ooc::GemmFiles files_of(const MatrixBase& a, const MatrixBase& b) { return {a.is_file_backed(), b.is_file_backed()}; }

    // BLAS product of two dense float / double operands on their storage (gemv for a single
    // row or column, else gemm). Returns false for every other element type, which the caller
    // handles itself.
    template <typename T>
    bool attempt_direct_path(const DenseMatrix<T>* a_dense, const DenseMatrix<T>* b_dense, DenseMatrix<T>* c_dense,
                             uint64_t tiled, bool add) {
        // Only supported for Float/Double where we have BLAS
        if constexpr (rules::Rules<T>::is_real) {
            // BLAS on the operands' storage, mapped or not (out of core the OS pages). No
            // pinning (VirtualLock): it costs ~1-2 ms per call at n = 1024 for nothing on CPU.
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

                gemm_watched<T>(t_a ? CblasTrans : CblasNoTrans, t_b ? CblasTrans : CblasNoTrans, M, N, K, a_data, lda,
                                b_data, ldb, {c_data, ldc}, tiled, files_of(*a_dense, *b_dense), add);

                if (!add) c_dense->set_scalar(compose_factors(a_dense->get_scalar(), b_dense->get_scalar()));
                return true;
            }
        }
        return false;
    }

    template <typename T>
    void matmul_impl(const DenseMatrix<T>* a_dense, const DenseMatrix<T>* b_dense, DenseMatrix<T>* c_dense, uint64_t tiled,
                     bool add) {
        const uint64_t m = a_dense->rows();
        const uint64_t k = a_dense->cols();
        if (b_dense->rows() != k) {
            throw std::invalid_argument("Matrix dimensions must match");
        }
        const uint64_t n = b_dense->cols();
        if (c_dense->rows() != m || c_dense->cols() != n) {
            throw std::invalid_argument("Matrix dimensions must match");
        }

        // float / double: BLAS directly on the operands.
        if (attempt_direct_path(a_dense, b_dense, c_dense, tiled, add)) {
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
        if constexpr (rules::Rules<T>::is_int) {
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

        if constexpr (rules::is_blas_v<T> && rules::Rules<T>::is_complex) {
            // A conjugated operand is BLAS's conj op (ConjNoTrans / ConjTrans) and contributes
            // conj(its factor): conj(raw s) = conj(raw) conj(s). No operand is written out.
            const bool ca = a_dense->is_conjugated(), cb = b_dense->is_conjugated();
            if ((ca || cb) && t_c) throw std::logic_error("complex matmul kernel: a conjugated operand needs a plain result");
            if (!t_c) {
                const auto ta = t_a ? (ca ? CblasConjTrans : CblasTrans) : (ca ? CblasConjNoTrans : CblasNoTrans);
                const auto tb = t_b ? (cb ? CblasConjTrans : CblasTrans) : (cb ? CblasConjNoTrans : CblasNoTrans);
                gemm_watched<T>(ta, tb, static_cast<blas_int>(m), static_cast<blas_int>(n), static_cast<blas_int>(k), a_data,
                                static_cast<blas_int>(lda), b_data, static_cast<blas_int>(ldb), {c_data, static_cast<blas_int>(ldc)},
                                tiled, files_of(*a_dense, *b_dense), add);
                if (add) return;
                auto factor = [](const MatrixBase& x) { return x.is_conjugated() ? std::conj(x.get_scalar()) : x.get_scalar(); };
                c_dense->set_scalar(compose_factors(factor(*a_dense), factor(*b_dense)));
                return;
            }
        }

        // Scalar loop: only complex operands with a transposed result get here (float / double
        // return from the BLAS path, integers from their own block above).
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

}  // namespace

namespace {
// Exact integer matmul past one dgemm's 2^53 bound (values from 2^22 at n = 1000 would otherwise take the
// 128-bit loop, 7.1 s; int64 at n = 1537 52 s). Each operand is split into balanced base-2^w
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
            if constexpr (rules::Rules<R>::kind == rules::Kind::Signed) u = v < 0 ? uint64_t(0) - static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
            else u = static_cast<uint64_t>(v);
            mx = std::max(mx, u);
        }
        return mx;
    };
    const int bits = std::max(std::bit_width(magnitude(a)), std::bit_width(magnitude(b)));
    const int p = (bits + w - 1) / w + 1;
    // (No RAM check: its buffers are storage, on disk past RAM. Declining here ran the 128-bit loop,
    // hours instead of minutes, on the memory state of the moment.)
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
    // The 128-bit accumulator is storage too (16 bytes a result element, 40 GB at n = 50,000: as
    // a heap vector it took the RAM outside every plan): two int64 words an element, zeroed,
    // in a file past the budget's room (page-aligned there, 64-byte aligned in RAM).
    const auto accbuf = std::make_unique<DenseMatrix<int64_t>>(m, 2 * n, std::string());
    int128* const acc = reinterpret_cast<int128*>(accbuf->data());
    const double* cd = cbuf->data();
    std::atomic<bool> wide{false};
    for (int s = 0; s < p; ++s) {
        if (!anz[s]) continue;
        for (int t = 0; t < p; ++t) {
            if (!bnz[t]) continue;
            gemm_watched<double>(CblasNoTrans, CblasNoTrans, static_cast<blas_int>(m), static_cast<blas_int>(n),
                                 static_cast<blas_int>(k), ad[s]->data(), static_cast<blas_int>(k), bd[t]->data(),
                                 static_cast<blas_int>(n), {cbuf->data(), static_cast<blas_int>(n)});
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

}  // namespace

namespace {
// --- Matmul kernels. Each states the inputs it accepts; dispatch_matmul
// (src/math/LinearAlgebra.cpp) normalises every other operand to one of these contracts.
// Common to all: no window (subview), except the dense float and complex kernel's operands (BLAS
// reads a window with its base's stride); no pending conjugation of complex values. Transposition
// and scalar factors are read by the kernels (the result scalar is the product of the
// operand scalars).

// Dense: DenseMatrix<T> x DenseMatrix<T> -> DenseMatrix<T>, T a float, complex or integer type;
// for a BLAS type also -> SymmetricMatrix<T> (symmetric or Hermitian, plain), a product the entry
// knows to have that structure: its upper triangle written into the packed rows (ooc::GemmOut).
template <typename T>
void dense_kernel(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, uint64_t tiled, bool add) {
    auto* A = &cls::expect<DenseMatrix<T>>(a);
    auto* B = &cls::expect<DenseMatrix<T>>(b);
    if constexpr (rules::is_blas_v<T>) {
        if (result.get_structure() != Structure::DENSE) {
            auto& S = cls::expect<SymmetricMatrix<T>>(result);
            const bool ca = A->is_conjugated(), cb = B->is_conjugated();
            const auto ta = A->is_transposed() ? (ca ? CblasConjTrans : CblasTrans) : (ca ? CblasConjNoTrans : CblasNoTrans);
            const auto tb = B->is_transposed() ? (cb ? CblasConjTrans : CblasTrans) : (cb ? CblasConjNoTrans : CblasNoTrans);
            const auto& layout = *S.layout();
            debug_trace::set_last(rules::Rules<T>::is_complex ? "cpu.matmul.packed_c" : "cpu.matmul.packed_f");
            gemm_watched<T>(ta, tb, static_cast<blas_int>(A->rows()), static_cast<blas_int>(B->cols()), static_cast<blas_int>(A->cols()),
                            A->data() + (A->row_offset() * A->base_cols() + A->col_offset()), static_cast<blas_int>(A->base_cols()),
                            B->data() + (B->row_offset() * B->base_cols() + B->col_offset()), static_cast<blas_int>(B->base_cols()),
                            ooc::GemmOut<T>(static_cast<char*>(S.require_mapper()->get_data()), layout.row_offsets.data(),
                                            layout.size_in_bytes, S.kind() == Structure::HERMITIAN),
                            tiled, files_of(*A, *B));
            auto factor = [](const MatrixBase& x) { return x.is_conjugated() ? std::conj(x.get_scalar()) : x.get_scalar(); };
            S.set_scalar(compose_factors(factor(*A), factor(*B)));
            return;
        }
    }
    auto* C = &cls::expect<DenseMatrix<T>>(result);
    if constexpr (!rules::Rules<T>::is_float) {
        // (Values whose products fit an exact float64 panel took cpu::int_product_panels: the
        // entry's R5i. These are larger: digits, then the 128-bit loop.)
        if (int_matmul_via_split_dgemm<T>(*A, *B, *C)) {
            debug_trace::set_last("cpu.matmul.int_split_dgemm");
            return;
        }
    }
    // cpu.matmul.f64, .c64 (complex128: its parts' width), .i8, .u32, ...
    using Rl = rules::Rules<T>;
    const char kind = Rl::is_complex ? 'c' : Rl::is_real ? 'f' : Rl::kind == rules::Kind::Signed ? 'i' : 'u';
    debug_trace::set_last((std::string("cpu.matmul.") + kind + std::to_string(8 * sizeof(typename Rl::Real))).c_str());
    matmul_impl(A, B, C, tiled, add);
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
    if constexpr (!rules::is_blas_v<T>) {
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
            if constexpr (rules::Rules<T>::is_real) {  // (T: a BLAS type)
                gemm_watched<T>(CblasNoTrans, CblasNoTrans, M, N, N, a0, ld, b0, ld, {cd, N});
            } else {
                // A conjugated operand is BLAS's conj op (its factor conjugated in triangular_kernel).
                const auto ta = A.is_conjugated() ? CblasConjNoTrans : CblasNoTrans;
                const auto tb = B.is_conjugated() ? CblasConjNoTrans : CblasNoTrans;
                gemm_watched<T>(ta, tb, M, N, N, a0, ld, b0, ld, {cd, N});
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
void triangular_kernel(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    auto* A = &cls::expect<TriangularMatrix<T>>(a);
    auto* B = &cls::expect<TriangularMatrix<T>>(b);
    auto* C = &cls::expect<TriangularMatrix<T>>(result);
    if (A->is_transposed() || B->is_transposed() || C->is_transposed()) {
        throw std::invalid_argument("matmul: triangular kernel takes upper (untransposed) operands");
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
                if constexpr (!rules::Rules<T>::is_float) {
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
                if constexpr (!rules::Rules<T>::is_float) check_fits<T>(static_cast<int128>(acc[j - k0]));
                c_row[j - c0] = static_cast<T>(acc[j - k0]);
            }
        });
    };
    if constexpr (!rules::Rules<T>::is_float) {
        auto max_abs = [n](const TriangularMatrix<T>& M) {
            uint64_t mx = 0;
            const char* base = reinterpret_cast<const char*>(M.data());
            for (uint64_t i = 0; i < n; ++i) {
                const uint64_t c0 = M.has_diagonal() ? i : i + 1;
                const T* row = reinterpret_cast<const T*>(base + M.get_row_offset(i));
                for (uint64_t j = 0; j + c0 < n; ++j) {
                    const T e = row[j];
                    uint64_t m;
                    if constexpr (rules::Rules<T>::kind == rules::Kind::Signed) m = e < 0 ? uint64_t(0) - static_cast<uint64_t>(e) : static_cast<uint64_t>(e);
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
    } else if constexpr (rules::is_blas_v<T> && rules::Rules<T>::is_complex) {
        // conj(raw s) = conj(raw) conj(s): a conjugated operand contributes conj(its factor).
        triangular_gemm<T>(*A, *B, *C);
        auto factor = [](const MatrixBase& x) { return x.is_conjugated() ? std::conj(x.get_scalar()) : x.get_scalar(); };
        C->set_scalar(compose_factors(factor(*A), factor(*B)));
        return;
    } else {
        if (!triangular_gemm<T>(*A, *B, *C)) run.template operator()<double, false>();
    }
    C->set_scalar(compose_factors(A->get_scalar(), B->get_scalar()));
}

// Bit x dense: DenseMatrix<bool> x DenseMatrix<T> -> DenseMatrix<T>. Keeps A bit-packed and
// adds the rows of B selected by its set bits (scale-first: A is never widened).
template <typename T>
void bit_x_dense_kernel(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    auto* A = &cls::expect<DenseMatrix<bool>>(a);
    auto* B = &cls::expect<DenseMatrix<T>>(b);
    auto* C = &cls::expect<DenseMatrix<T>>(result);
    if (C->is_transposed()) throw std::invalid_argument("matmul: result must not be transposed");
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
                if constexpr (!rules::Rules<T>::is_float) acc[j] = checked_add_i128(acc[j], v);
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
            if constexpr (!rules::Rules<T>::is_float) check_fits<T>(acc[j]);
            c_data[i * ldc + j] = static_cast<T>(acc[j]);
        }
    });
    // Only the set bits' rows are added. A dense bool matrix has no structural zeros: False * inf
    // and False * nan are nan (NumPy), so C(i, j) is nan where A(i, kk) is False against a
    // non-finite B(kk, j). A column scan of A per non-finite element of B.
    if constexpr (rules::Rules<T>::is_float) {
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
// (in place in C's row for int32, in a row buffer narrowed on the way out otherwise).
template <typename O>
void bit_triangular_kernel(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    auto* A = &cls::expect<TriangularMatrix<bool>>(a);
    auto* B = &cls::expect<TriangularMatrix<bool>>(b);
    auto* C = &cls::expect<TriangularMatrix<O>>(result);
    if (A->is_transposed() || B->is_transposed() || C->is_transposed() || A->has_diagonal() ||
        B->has_diagonal() || C->has_diagonal()) {
        throw std::invalid_argument("matmul: the path-count kernel takes strictly upper operands");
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
}

void bit_x_bit_kernel(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    auto* A = &cls::expect<DenseMatrix<bool>>(a);
    auto* B = &cls::expect<DenseMatrix<bool>>(b);
    auto* C = &cls::expect<DenseMatrix<int32_t>>(result);
    debug_trace::set_last("cpu.matmul.bitbit_popcount");
    // M M^T: one storage, opposite orientations (C @ C.T, C.T @ C; the entry writes a causal
    // triangle out once for both). The product is symmetric and its rows are dot products of one
    // set of packed rows: M's rows for M M^T (no copy at all), M's columns for M^T M (one bit
    // transpose).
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
        return;
    }
    // The popcount kernel reads rows of A and columns of B as packed words: a transposed
    // operand gets one typed O(n^2) plain copy (the per-element O(n^3) branch this replaced
    // is O(n^3) per element, 100x slower at n = 384).
    // (write_out: the typed row reader, a block of rows at a time.)
    std::unique_ptr<MatrixBase> ha = A->is_transposed() ? write_out(*A) : nullptr;
    std::unique_ptr<MatrixBase> hb = B->is_transposed() ? write_out(*B) : nullptr;
    bit_popcount_matmul(ha ? static_cast<const DenseMatrix<bool>&>(*ha) : *A,
                        hb ? static_cast<const DenseMatrix<bool>&>(*hb) : *B, *C);
    C->set_scalar(compose_factors(A->get_scalar(), B->get_scalar()));
}
}  // namespace

void cpu::matmul(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, uint64_t tiled, bool add) {
    if (a.cols() != b.rows() || result.rows() != a.rows() || result.cols() != b.cols()) {
        throw std::invalid_argument("Dimension mismatch");
    }
    require_blas_dims({a.rows(), a.cols(), b.cols()}, "matmul");
    const DataType d = result.get_data_type();
    const Structure s = result.get_structure();
    // Three dense operands of one BLAS dtype: the dense kernel, which reads windows as stored.
    // (A symmetric or Hermitian result of dense operands: the dense kernel's packed result.)
    const bool packed = (s == Structure::SYMMETRIC || s == Structure::HERMITIAN) && !add && !result.is_transposed() &&
                        a.get_structure() == Structure::DENSE && b.get_structure() == Structure::DENSE;
    const bool blas_dense = (s == Structure::DENSE || packed) && a.get_structure() == Structure::DENSE &&
                            b.get_structure() == Structure::DENSE &&
                            a.get_data_type() == d && b.get_data_type() == d && is_blas_dtype(d) && !cls::bit_view(a) &&
                            !cls::bit_view(b) && !cls::bit_view(result);
    const std::complex<double> one(1.0, 0.0);
    if (add && (!blas_dense || result.is_transposed() || result.get_scalar() != one || a.get_scalar() != one ||
                b.get_scalar() != one))
        throw std::logic_error("matmul: a product added into its result takes three dense operands of one BLAS dtype, no factor");
    auto viewed = [](const MatrixBase& m) {
        const DataType d = m.get_data_type();
        const bool cplx = is_complex_dtype(d);
        // (A dense or triangular complex operand may be conjugated: zgemm / cgemm take conj ops.)
        const Structure s = m.get_structure();
        return m.is_subview() || (m.is_conjugated() && cplx && s != Structure::DENSE && s != Structure::TRIANGULAR);
    };
    if ((!blas_dense && (viewed(a) || viewed(b))) || result.is_subview()) {
        throw std::invalid_argument("matmul: windows and conjugated operands are written out by "
                                    "dispatch_matmul, not passed to the kernels");
    }

    // Three dense, or three triangular, operands of one float, complex or integer dtype (not
    // half precision, not bits): that dtype's kernel.
    if (blas_dense ||
        ((s == Structure::DENSE || s == Structure::TRIANGULAR) && a.get_structure() == s && b.get_structure() == s &&
         a.get_data_type() == d && b.get_data_type() == d && !cls::bit_view(a) && !cls::bit_view(b) &&
         !cls::bit_view(result))) {
        bool done = false;
        visit_dtype(d, [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (rules::is_blas_v<T> || rules::Rules<T>::is_int) {
                if (s != Structure::TRIANGULAR) dense_kernel<T>(a, b, result, tiled, add);
                else triangular_kernel<T>(a, b, result);
                done = true;
            }
        });
        if (done) return;
    }
    // A bit-packed left operand (dispatch_matmul's R2 contracts), by the tags: strict bit triangles
    // count paths into a triangle of int8 / int16 / int32; two dense bit operands into dense int32;
    // dense bits times a dense float64 / float32 / int32 / int16 operand keep the bits packed.
    const Structure sa = a.get_structure(), sb = b.get_structure();
    if (cls::plain_bits(a) && !cls::bit_view(result)) {
        if (cls::plain_bits(b)) {
            if (s == Structure::TRIANGULAR && sa == s && sb == s &&
                visit_dtype_in<int8_t, int16_t, int32_t>(d, [&](auto tag) {
                    bit_triangular_kernel<typename decltype(tag)::type>(a, b, result);
                })) {
                return;
            }
            if (s == Structure::DENSE && sa == s && sb == s && d == DataType::INT32) return bit_x_bit_kernel(a, b, result);
        } else if (s == Structure::DENSE && sa == s && sb == s && b.get_data_type() == d && !cls::bit_view(b) &&
                   visit_dtype_in<double, float, int32_t, int16_t>(d, [&](auto tag) {
                       bit_x_dense_kernel<typename decltype(tag)::type>(a, b, result);
                   })) {
            return;
        }
    }
    throw std::invalid_argument(std::string("matmul: no kernel for ") + dtype_name(a.get_data_type()) +
                                " x " + dtype_name(b.get_data_type()) + " -> " +
                                dtype_name(result.get_data_type()) +
                                " (dispatch_matmul normalises operands to a kernel contract)");
}


} // namespace pycauset
