// Kernel helpers shared by the CPU solver files (split from CpuSolver.cpp).
// Internal to src/compute/cpu: include after the solver headers, not part of the public API.
#pragma once

#include "pycauset/math/BlockOperator.hpp"

#include <algorithm>
#include <bit>
#include <complex>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#include <immintrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>  // the target("avx2,f16c") span conversions
#endif

namespace pycauset::cpu_detail {

    // The top-k eigenvalues of a real symmetric (skew = false) or antisymmetric operator by block
    // Krylov-Schur, by |value| descending, each checked by a fresh product (CpuBlockKrylov.cpp;
    // CpuSolver::eig_topk's path for that input). A pair +-i mu cut by k gives both: k + 1 values.
    // The eigenvectors of its values, when asked for: X (n x c, column-major) holds real columns;
    // value t's unit eigenvector is X[:, col[t]] (sign 0, symmetric), X[:, col[t]] + i X[:, col[t] + 1]
    // (sign +1, antisymmetric: A x = i mu x) or its conjugate (sign -1, the value -i mu). They are
    // the vectors the fresh residual check multiplied: no product of their own.
    struct BlockVectors {
        std::vector<double> X;
        uint64_t n = 0;
        std::vector<int64_t> col;
        std::vector<int> sign;
    };
    std::vector<std::complex<double>> block_krylov_schur(const BlockOperator& a, bool skew, int k, int m, double tol,
                                                         BlockVectors* vectors = nullptr,
                                                         const char* op = "eigvals_arnoldi");
    // The basis size block_krylov_schur would keep for (a, k, m): at n, the whole space, the
    // dense solver is exact and needs less (eig_topk takes it there).
    uint64_t block_krylov_subspace(const BlockOperator& a, int k, int m);

    // A dense LAPACK call works in RAM: its operand copied whole, and its workspace (`bytes` in
    // all). Where that is more than the free RAM above the memory reserve, it is refused up front
    // (pycauset::storage_error: MemoryError) instead of swapping the machine for hours or failing
    // half-way; `eigen` adds the pointer to the top-k solvers, which work out of core
    // (CpuLinalg.cpp).
    void require_ram(const char* op, double bytes, bool eigen);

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

    // Set bits in n words. The baseline build has no POPCNT (x86-64 v1): std::popcount is a libgcc
    // call per word there; the target copy uses the instruction where the CPU has it.
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    __attribute__((target("popcnt"))) inline uint64_t popcount_words_hw(const uint64_t* w, uint64_t n) {
        uint64_t c = 0;
        for (uint64_t k = 0; k < n; ++k) c += static_cast<uint64_t>(__builtin_popcountll(w[k]));
        return c;
    }
#endif
    inline uint64_t popcount_words(const uint64_t* w, uint64_t n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (cpu_has_popcnt()) return popcount_words_hw(w, n);
#endif
        uint64_t c = 0;
        for (uint64_t k = 0; k < n; ++k) c += static_cast<uint64_t>(std::popcount(w[k]));
        return c;
    }

    // The element traits of the kernels (one definition: CpuLinalg and CpuSolver had their own).
    template <typename T> struct real_of { using type = T; };
    template <typename T> struct real_of<std::complex<T>> { using type = T; };
    template <typename T> using real_of_t = typename real_of<T>::type;

    // `inline`: an explicit specialization is an ordinary variable with external linkage, defined
    // in every file that includes this header. GCC emits it weak; the MSVC ABI (clang-cl) emits it
    // strong and the link fails with duplicate symbols.
    template <typename T>
    inline constexpr bool is_std_complex_v = false;

    template <>
    inline constexpr bool is_std_complex_v<std::complex<float>> = true;

    template <>
    inline constexpr bool is_std_complex_v<std::complex<double>> = true;

    // Spans of IEEE halves (raw bits) to floats and back, round-to-nearest-even: F16C (eight per
    // instruction) where the CPU has it, else the branch-free scalar conversions (Float16.hpp),
    // which agree bit for bit except that the hardware quiets a signalling NaN (an arithmetic
    // result never is one). The scalar ones cost ~1.5 ns per float -> half: complex32 X + Y ran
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

    // Reads element (i, j) of a dense operand as the result type T, honouring the view
    // (transpose, offsets, broadcasting, scale factor, conjugation). Built once per operation.
    template <typename T>
    struct StridedReader {
        using RowFn = void (*)(const StridedReader&, uint64_t, uint64_t, uint64_t, T*);
        const void* data = nullptr;
        int64_t base = 0, si = 0, sj = 0;
        std::complex<double> scalar = 1.0;
        int64_t kf = 1;  // integer factor of an integer view (applied with wrapping in U)
        bool scaled = false, conj = false;
        RowFn row_fn = nullptr;
        // Fills out[0 .. j1-j0) with elements (i, j0) .. (i, j1-1).
        void row(uint64_t i, uint64_t j0, uint64_t j1, T* out) const { row_fn(*this, i, j0, j1, out); }
    };

    template <typename T, typename U>
    void strided_row(const StridedReader<T>& r, uint64_t i, uint64_t j0, uint64_t j1, T* out) {
        const U* src = static_cast<const U*>(r.data) + r.base + static_cast<int64_t>(i) * r.si;
        const int64_t sj = r.sj;
        const uint64_t n = j1 - j0;
        src += static_cast<int64_t>(j0) * sj;
        if constexpr (std::is_integral_v<U> && !std::is_same_v<U, bool>) {
            // Integer operand: the view's value is wrap(x * k) in U, then converted to T.
            if (r.scaled) {
                const int64_t k = r.kf;
                for (uint64_t q = 0; q < n; ++q) {
                    const U v = pycauset::scalar::wrap_scale(src[static_cast<int64_t>(q) * sj], k);
                    if constexpr (is_std_complex_v<T>) out[q] = static_cast<T>(std::complex<double>(static_cast<double>(v), 0.0));
                    else if constexpr (std::is_integral_v<T>) out[q] = static_cast<T>(v);
                    else out[q] = static_cast<T>(static_cast<double>(v));
                }
                return;
            }
        }
        if constexpr (is_std_complex_v<T>) {
            // The shared view rule (math/ViewValue.hpp): conj(raw * s), not conj(raw) * s.
            const bool conj = r.conj;
            const std::complex<double> s = r.scaled ? r.scalar : std::complex<double>(1.0, 0.0);
            if constexpr (std::is_same_v<U, pycauset::complex_half>) {
                // Contiguous complex32: the halves converted a span at a time (F16C where present),
                // then the view rule on the same values (a conversion per element is far slower).
                if (sj == 1) {
                    constexpr uint64_t kChunk = 128;
                    float f[2 * kChunk];
                    const auto* h = reinterpret_cast<const uint16_t*>(src);
                    for (uint64_t c0 = 0; c0 < n; c0 += kChunk) {
                        const uint64_t len = std::min(kChunk, n - c0);
                        halves_to_floats(h + 2 * c0, f, 2 * len);
                        for (uint64_t q = 0; q < len; ++q)
                            out[c0 + q] = static_cast<T>(pycauset::view_value(std::complex<double>(f[2 * q], f[2 * q + 1]), s, conj));
                    }
                    return;
                }
            }
            pycauset::view_values(src, sj, n, s, conj, out);
        } else if constexpr (std::is_integral_v<T>) {
            // A contiguous row (sj == 1, a window or plain storage): a copy, or a converting loop
            // that vectorizes (with a run-time stride it ran one element at a time).
            if (sj == 1) {
                if constexpr (std::is_same_v<T, U>) {
                    std::memcpy(out, src, n * sizeof(T));
                } else {
                    const U* __restrict s1 = src;
                    T* __restrict o1 = out;
                    for (uint64_t q = 0; q < n; ++q) o1[q] = static_cast<T>(s1[q]);
                }
                return;
            }
            for (uint64_t q = 0; q < n; ++q) out[q] = static_cast<T>(src[static_cast<int64_t>(q) * sj]);
        } else {
            if (r.scaled) {
                const double s = r.scalar.real();
                for (uint64_t q = 0; q < n; ++q) out[q] = static_cast<T>(static_cast<double>(src[static_cast<int64_t>(q) * sj]) * s);
            } else if constexpr (std::is_same_v<T, U>) {
                if (sj == 1) {
                    std::memcpy(out, src, n * sizeof(T));
                } else {
                    for (uint64_t q = 0; q < n; ++q) out[q] = src[static_cast<int64_t>(q) * sj];
                }
            } else {
                for (uint64_t q = 0; q < n; ++q) out[q] = static_cast<T>(static_cast<double>(src[static_cast<int64_t>(q) * sj]));
            }
        }
    }

    // Which (result T, operand U) pairs the strided path handles: any operand into a complex
    // result; real operands into a real float result; integer operands into an integer result.
    template <typename T, typename U>
    constexpr bool strided_supported_v =
        is_std_complex_v<T> || (!pycauset::is_complex_storage_v<U> && (!std::is_integral_v<T> || std::is_integral_v<U>));

    template <typename T, typename U>
    bool try_strided(const MatrixBase& m, uint64_t rows, uint64_t cols, StridedReader<T>& r) {
        if constexpr (!strided_supported_v<T, U>) {
            return false;
        } else {
            const auto* d = dynamic_cast<const DenseMatrix<U>*>(&m);
            if (d == nullptr) return false;
            if constexpr (std::is_integral_v<U> && !std::is_same_v<U, bool>) {
                // Integer operands carry only exact integer factors (integer views).
                if (!pycauset::scalar::is_exact_int_factor(m.get_scalar())) return false;
                r.kf = static_cast<int64_t>(m.get_scalar().real());
            }
            if constexpr (!is_std_complex_v<T>) {
                if (m.get_scalar().imag() != 0.0) return false;
            }
            const int64_t bc = static_cast<int64_t>(d->base_cols());
            const bool tr = d->is_transposed();
            int64_t si = tr ? 1 : bc, sj = tr ? bc : 1;
            if (d->rows() == 1 && rows != 1) si = 0;  // broadcasting
            if (d->cols() == 1 && cols != 1) sj = 0;
            r.data = d->data();
            r.base = static_cast<int64_t>(d->row_offset()) * bc + static_cast<int64_t>(d->col_offset());
            r.si = si;
            r.sj = sj;
            r.scalar = m.get_scalar();
            r.scaled = r.scalar != std::complex<double>(1.0, 0.0);
            r.conj = m.is_conjugated();
            r.row_fn = &strided_row<T, U>;
            return true;
        }
    }

    template <typename T>
    bool make_strided_reader(const MatrixBase& m, uint64_t rows, uint64_t cols, StridedReader<T>& r) {
        if (m.get_structure() != Structure::DENSE) return false;
        switch (m.get_data_type()) {
            case DataType::INT8: return try_strided<T, int8_t>(m, rows, cols, r);
            case DataType::INT16: return try_strided<T, int16_t>(m, rows, cols, r);
            case DataType::INT32: return try_strided<T, int32_t>(m, rows, cols, r);
            case DataType::INT64: return try_strided<T, int64_t>(m, rows, cols, r);
            case DataType::UINT8: return try_strided<T, uint8_t>(m, rows, cols, r);
            case DataType::UINT16: return try_strided<T, uint16_t>(m, rows, cols, r);
            case DataType::UINT32: return try_strided<T, uint32_t>(m, rows, cols, r);
            case DataType::UINT64: return try_strided<T, uint64_t>(m, rows, cols, r);
            case DataType::FLOAT32: return try_strided<T, float>(m, rows, cols, r);
            case DataType::FLOAT64: return try_strided<T, double>(m, rows, cols, r);
            case DataType::COMPLEX_FLOAT32: return try_strided<T, std::complex<float>>(m, rows, cols, r);
            case DataType::COMPLEX_FLOAT64: return try_strided<T, std::complex<double>>(m, rows, cols, r);
            case DataType::FLOAT16: return try_strided<T, pycauset::float16_t>(m, rows, cols, r);
            case DataType::COMPLEX_FLOAT16: return try_strided<T, pycauset::complex_half>(m, rows, cols, r);
            default: return false;  // bits: the row readers
        }
    }

    // fn(i0, i1, j0, j1) over row tiles x column spans of a rows x cols result, in parallel. A
    // vector is one long row (Adding Operations §7): a few row tiles split their columns into
    // spans of 16K elements, so the pool gets work (ParallelFor runs fewer than 32 items inline,
    // as any loop below 2^19 elements).
    // (fn may take a fifth argument, the task's index below tiles_and_spans_tasks(...).)
    inline uint64_t tiles_and_spans_count(uint64_t rows, uint64_t cols, uint64_t tile) {
        const uint64_t row_tiles = (rows + tile - 1) / tile;
        if (row_tiles >= 32) return 1;
        uint64_t spans = std::clamp<uint64_t>(cols / (uint64_t{1} << 14), 1, 64);
        // Large work in few row tiles (a 1024 x 1024 matrix in 64-row tiles is 16): enough spans
        // for 32 tasks, ParallelFor's floor below which it runs inline (16 tasks ran complex32
        // views on one thread, 15 ms). Spans of at least 256 columns.
        if (rows * cols >= (uint64_t{1} << 18))
            spans = std::max(spans, std::min((32 + row_tiles - 1) / row_tiles, std::max<uint64_t>(cols / 256, 1)));
        return spans;
    }
    inline uint64_t tiles_and_spans_tasks(uint64_t rows, uint64_t cols, uint64_t tile) {
        return (rows + tile - 1) / tile * tiles_and_spans_count(rows, cols, tile);
    }
    template <typename F>
    void tiles_and_spans(uint64_t rows, uint64_t cols, uint64_t tile, F&& fn) {
        const uint64_t row_tiles = (rows + tile - 1) / tile;
        const uint64_t spans = tiles_and_spans_count(rows, cols, tile);
        const uint64_t span = (cols + spans - 1) / spans;
        ParallelFor(0, row_tiles * spans, [&](size_t task) {
            const uint64_t rt = task / spans, sp = task % spans;
            const uint64_t i0 = rt * tile, i1 = std::min(rows, rt * tile + tile);
            const uint64_t j0 = sp * span, j1 = std::min(cols, sp * span + span);
            if constexpr (std::is_invocable_v<F&, uint64_t, uint64_t, uint64_t, uint64_t, size_t>) fn(i0, i1, j0, j1, task);
            else fn(i0, i1, j0, j1);
        });
    }

}  // namespace pycauset::cpu_detail
