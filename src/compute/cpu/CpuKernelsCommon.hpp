// Kernel helpers shared by the CPU solver files (split from CpuSolver.cpp).
// Internal to src/compute/cpu: include after the solver headers, not part of the public API.
#pragma once

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/Ram.hpp"
#include <algorithm>
#include <array>
#include "pycauset/math/DtypeRules.hpp"
#include <bit>
#include <complex>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "Popcount.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#include <immintrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>  // the target("avx2,f16c") span conversions
#endif

namespace pycauset::cpu {
enum class TopkKind;  // CpuSolver.hpp
}

namespace pycauset::cpu_detail {

    // The top-k eigenvalues of a real operator (symmetric, antisymmetric or general: `kind`) by
    // block Krylov-Schur, by |value| descending, each checked by a fresh product (CpuBlockKrylov.cpp;
    // cpu::eig_topk's path for every iterative top-k). A conjugate pair cut by k gives both: k + 1
    // values. The eigenvectors of its values, when asked for: X (n x c, column-major) holds real
    // columns; value t's unit eigenvector is X[:, col[t]] (sign 0: a real value), X[:, col[t]] + i
    // X[:, col[t] + 1] (sign +1: A x = z x, z = i mu or a + ib) or its conjugate (sign -1, the value
    // conj(z)). They are the vectors the fresh residual check multiplied: no product of their own.
    struct BlockVectors {
        std::shared_ptr<const double[]> X;  // (the solver's own matrix, kept)
        uint64_t n = 0;
        std::vector<int64_t> col;
        std::vector<int> sign;
    };
    // The tie of the top-k order: magnitudes within kTopkTie of the largest are equal to rounding.
    constexpr double kTopkTie = 1e-12;
    // The one order of top-k values (eigh / eig with k, eigvals_skew, eig_skew): |value|
    // descending, ties (kTopkTie) by the larger real part, then the larger imaginary part.
    std::vector<size_t> topk_order(const std::vector<std::complex<double>>& vals);
    // The column of a's first nonzero, row by row and stopping there (a.cols(): the zero matrix): a
    // start vector in a's null space gets its unit vector added.
    uint64_t nonzero_column(const MatrixBase& a);
    // Under the caller's `plan`, of a block_krylov_cost (and the caller's own results declared after its two bases).
    struct KrylovStores {
        core::StoreId v, w;
    };
    using KrylovCost = core::CostOf<KrylovStores>;
    KrylovCost block_krylov_cost(const MatrixBase& a, cpu::TopkKind kind, int k, int m, const char* op);
    std::vector<std::complex<double>> block_krylov_schur(const MatrixBase& a, cpu::TopkKind kind, int k, int m, double tol,
                                                         core::Plan& plan, const KrylovCost& stores,
                                                         BlockVectors* vectors, const char* op);
    // The basis size block_krylov_schur would keep for (a, k, m): at n, the whole space, the
    // dense solver is exact and needs less (eig_topk takes it there).
    uint64_t block_krylov_subspace(const MatrixBase& a, int k, int m, cpu::TopkKind kind);
    // The cost of a Krylov solver over A (core/MemoryPlan.hpp) that works in memory on `basis` doubles
    // (Spectra's Arnoldi basis, in its own vectors) and `held` more (the projected problem, a restart's block). A's
    // storage declared, read `passes` times at least. The block solver's V and W are temporaries of its own cost:
    // the plan keeps each of them and A in memory or puts it in a file by the device bytes it saves.
    core::Cost krylov_cost(const MatrixBase& a, double basis, double held, double passes, const char* op);

    // C = op(A) op(B), row-major, as cpu::matmul runs a dense product (CpuMatmul.cpp): from 2 x
    // 10^10 flops in row panels of C, Ctrl-C and the progress line between them. T is float,
    // double, std::complex<float> or std::complex<double>; `ta` / `tb` are CBLAS_TRANSPOSE values
    // (CblasConjNoTrans too).
    template <typename T>
    void gemm_panels(int ta, int tb, int64_t M, int64_t N, int64_t K, core::Ram<const T> a, int64_t lda, core::Ram<const T> b,
                     int64_t ldb, core::Ram<T> c, int64_t ldc);

    // x = a^-1 b, n x n and row-major, for a kernel's own matrices (expm): by an LU with partial pivoting whose factor
    // goes into f, or for an upper triangular a (`upper`; no f) one ?trsm. A zero pivot raises (CpuLinalg.cpp).
    template <typename T>
    void solve(uint64_t n, core::Ram<const T> a, core::Ram<const T> b, core::Ram<T> x, core::Ram<T> f, bool upper);

    // cpu::matrix_vector_multiply's kernels in units of their own, each false where its
    // contract does not hold (the caller goes on to the next route): a square triangular,
    // diagonal or mirrored class in its stored float32 / float64 / complex64 / complex128 dtype,
    // not a window or a view over bits (CpuMatvecPacked.cpp); float16 storage times a
    // bool, 8-bit or half-precision vector (CpuMatvecHalf.cpp).
    // Integer storage under a MeasuredReads scope (math/Reductions.hpp): the logical values'
    // range, measured on the same read (the integer product rule's optimistic pass, catalog 587).
    bool packed_matvec(const MatrixBase& m, const VectorBase& v, VectorBase& result);
    // The packed kernel w columns wide (Y = M X, X and Y n x w row-major in W; w 1, or 4, 8 or 16
    // for real W): the block product's packed route (ooc/PanelProduct.cpp). False outside the
    // contract above (a diagonal included).
    template <typename W>
    bool packed_product(const MatrixBase& m, const W* x, uint64_t w, W* y);
    // The window rows [r0, r1), columns [c0, c1) of square packed storage (packed_matvec's
    // classes but the diagonal) times x (c1 - c0 values) into y (r1 - r0 values): the packed kernel
    // over the stored rows the window reaches (catalog 571). False outside the contract.
    struct PackedWindow {
        uint64_t r0 = 0, r1 = 0, c0 = 0, c1 = 0;
    };
    bool packed_window_matvec(const MatrixBase& m, const PackedWindow& w, const VectorBase& x, VectorBase& y);
    bool half_matvec(const MatrixBase& m, const VectorBase& v, VectorBase& result);

    // BLAS is LP64 here (int lengths): a dimension of 2^31 or more became a negative length,
    // for which BLAS silently returns. The matmul and matrix-vector entries
    // check their dimensions first.
    inline void require_blas_dims(std::initializer_list<uint64_t> dims, const char* op) {
        for (uint64_t d : dims)
            if (d > static_cast<uint64_t>(std::numeric_limits<int>::max()))
                throw std::length_error(std::string(op) + ": a dimension of " + std::to_string(d) +
                                        " exceeds the BLAS int range (2^31 - 1)");
    }

    // CPU features for the runtime-dispatched kernels, checked once (a static const: thread-safe
    // initialisation), CPU and OS alike: AVX state must be saved by the OS (XGETBV), or an AVX
    // instruction is SIGILL where a hypervisor turns it off. The hand-written CPUID tests
    // checked the CPU only, in unsynchronised statics.
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    inline bool os_saves_xstate(unsigned long long mask) {
        int r[4];
        __cpuid(r, 1);
        if (!(r[2] & (1 << 27))) return false;  // OSXSAVE
        return (_xgetbv(0) & mask) == mask;
    }
    inline bool cpu_has_avx2() {
        static const bool v = [] {
            int r[4];
            __cpuid(r, 0);
            if (r[0] < 7) return false;
            __cpuidex(r, 7, 0);
            return (r[1] & (1 << 5)) != 0 && os_saves_xstate(0x6);  // XMM | YMM
        }();
        return v;
    }
    inline bool cpu_has_avx512_vpopcntdq() {
        static const bool v = [] {
            int r[4];
            __cpuid(r, 0);
            if (r[0] < 7) return false;
            __cpuidex(r, 7, 0);
            return (r[1] & (1 << 16)) != 0 && (r[2] & (1 << 14)) != 0 && os_saves_xstate(0xE6);  // + opmask, ZMM
        }();
        return v;
    }
#elif defined(__x86_64__) || defined(__i386__)
    inline bool cpu_has_avx2() {
        static const bool v = __builtin_cpu_supports("avx2");
        return v;
    }
    inline bool cpu_has_avx512_vpopcntdq() {
        static const bool v = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vpopcntdq");
        return v;
    }
    inline bool cpu_has_popcnt() {
        static const bool v = __builtin_cpu_supports("popcnt");
        return v;
    }
    // AVX2 with FMA and F16C (vcvtph2ps: eight halves to floats; every AVX2 CPU has both).
    inline bool cpu_has_avx2_f16c() {
        static const bool v = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
        return v;
    }
#else
    inline bool cpu_has_avx2() { return false; }
    inline bool cpu_has_avx512_vpopcntdq() { return false; }
#endif
#if !(defined(__x86_64__) || defined(__i386__)) || defined(_MSC_VER)
    inline bool cpu_has_avx2_f16c() { return false; }  // the target("avx2") copies are GCC / Clang only
    inline bool cpu_has_popcnt() { return false; }
#endif

    // Spans of IEEE halves (raw bits) to floats and back, round-to-nearest-even: F16C (eight per
    // instruction) where the CPU has it, else the branch-free scalar conversions (Float16.hpp),
    // which agree bit for bit except that the hardware quiets a signalling NaN (an arithmetic
    // result never is one). The scalar ones cost ~1.5 ns per float -> half: float16 X + Y ran
    // at 8 ns an element on one thread.
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    __attribute__((target("avx2,f16c"))) inline void halves_to_floats_f16c(const uint16_t* h, float* f, size_t n) {
        size_t k = 0;
        for (; k + 8 <= n; k += 8)
            _mm256_storeu_ps(f + k, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + k))));
        for (; k < n; ++k) f[k] = pycauset::detail::half_bits_to_float(h[k]);
    }
    __attribute__((target("avx2,f16c"))) inline void floats_to_halves_f16c(const float* f, uint16_t* h, size_t n) {
        size_t k = 0;
        for (; k + 8 <= n; k += 8)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(h + k), _mm256_cvtps_ph(_mm256_loadu_ps(f + k), _MM_FROUND_TO_NEAREST_INT));
        for (; k < n; ++k) h[k] = pycauset::detail::float_to_half_bits(f[k]);
    }
#endif
    inline void halves_to_floats(const uint16_t* h, float* f, size_t n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (cpu_has_avx2_f16c()) return halves_to_floats_f16c(h, f, n);
#endif
        for (size_t k = 0; k < n; ++k) f[k] = pycauset::detail::half_bits_to_float(h[k]);
    }
    inline void floats_to_halves(const float* f, uint16_t* h, size_t n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (cpu_has_avx2_f16c()) return floats_to_halves_f16c(f, h, n);
#endif
        for (size_t k = 0; k < n; ++k) h[k] = pycauset::detail::float_to_half_bits(f[k]);
    }

    inline bool is_broadcast_compatible_dim(uint64_t in_dim, uint64_t out_dim) {
        return (in_dim == out_dim) || (in_dim == 1);
    }

}  // namespace pycauset::cpu_detail
