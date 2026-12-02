// CpuSolver: vector ops, norms, compute_k, svd and solve. Matmul, element-wise and the
// iterative eigen solvers live in CpuMatmul.cpp, CpuElementwise*.cpp (kernels in CpuElementwiseKernels.hpp) and CpuIterative.cpp.
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/Reductions.hpp"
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

// Contract: two plain dense float64 or float32 vectors with real view factors (math's `dot`
// sends every other dtype and view through matmul).
double CpuSolver::dot(const VectorBase& a, const VectorBase& b) {
    const uint64_t n = a.size();
    if (b.size() != n) throw std::invalid_argument("Vector dimensions mismatch");
    auto* a_dbl = dynamic_cast<const DenseVector<double>*>(&a);
    auto* b_dbl = dynamic_cast<const DenseVector<double>*>(&b);
    // Dense float64 / float32: fixed blocks of eight-accumulator sums in double, combined in
    // block order, so the result does not depend on the thread count (BLAS ddot splits across
    // its own threads, review 3.4 C-11) and no length goes through an int (BLAS lengths: a dot of
    // 2^31 elements gave 0, C-12). The view factors multiply each value, as NumPy's dot of the
    // scaled vectors (a factor applied to the sum overflowed where the values did not).
    auto dense_dot = [&](const auto* x, const auto* y) -> double {
        const double fa = a.get_scalar().real(), fb = b.get_scalar().real();
        // OpenBLAS runs a ?dot of at most 10,000 elements on one thread: 8,192-element blocks
        // are deterministic, the pool runs them, and BLAS has the AVX2 / FMA kernels.
        constexpr uint64_t kBlock = 8192;
        const uint64_t blocks = (n + kBlock - 1) / kBlock;
        std::vector<double> part(blocks, 0.0);
        const auto* __restrict xp = x;
        const auto* __restrict yp = y;
        using E = std::remove_cv_t<std::remove_pointer_t<decltype(x)>>;
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t lo = static_cast<uint64_t>(blk) * kBlock, hi = std::min(n, lo + kBlock);
            if (fa == 1.0 && fb == 1.0) {
                const int len = static_cast<int>(hi - lo);
                if constexpr (std::is_same_v<E, double>) part[blk] = cblas_ddot(len, xp + lo, 1, yp + lo, 1);
                else part[blk] = cblas_dsdot(len, xp + lo, 1, yp + lo, 1);
                return;
            }
            auto prod = [&](uint64_t i) { return (fa * static_cast<double>(xp[i])) * (fb * static_cast<double>(yp[i])); };
            const uint64_t quads = (hi - lo) / 4;
            double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#pragma omp simd reduction(+ : a0, a1, a2, a3)
            for (uint64_t q = 0; q < quads; ++q) {
                a0 += prod(lo + 4 * q);
                a1 += prod(lo + 4 * q + 1);
                a2 += prod(lo + 4 * q + 2);
                a3 += prod(lo + 4 * q + 3);
            }
            for (uint64_t i = lo + 4 * quads; i < hi; ++i) a0 += prod(i);
            part[blk] = (a0 + a1) + (a2 + a3);
        });
        double sum = 0.0;
        for (double q : part) sum += q;
        return sum;
    };
    if (a_dbl && b_dbl) {
        debug_trace::set_last("cpu.dot.f64");
        return dense_dot(a_dbl->data(), b_dbl->data());
    }
    auto* a_f = dynamic_cast<const DenseVector<float>*>(&a);
    auto* b_f = dynamic_cast<const DenseVector<float>*>(&b);
    if (a_f && b_f) {
        debug_trace::set_last("cpu.dot.f32");
        return dense_dot(a_f->data(), b_f->data());
    }
    throw std::logic_error("CpuSolver::dot: plain dense float64 / float32 vectors only");
}

double CpuSolver::l2_norm(const VectorBase& v) {
    auto row = as_row_matrix(v);  // the 1 x n bridge: one norm implementation
    return frobenius_norm(*row);
}

namespace {
// The packed matrix-vector kernel's inner loop (matrix_vector_multiply's `packed`): four stored
// rows at once, each element read once for the gather (a[q] += row_q . x) and the scatter
// (ds += sum_q m(row_q) x_q). Complex: on the interleaved parts, m conjugates when cs = -1. The
// baseline build is SSE2; the AVX2 copy is the same body compiled for AVX2 (GCC / Clang
// `target`, chosen at run time): the SSE2 loop read the packed storage at half NumPy's gemv rate
// (session 11).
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
    return fused4_complex<R, G, S>;
}

// Packed bit rows of a DenseMatrix<bool> or TriangularMatrix<bool> in storage orientation: row
// i holds the bits of columns first(i) .. first(i) + nbits(i) - 1, in 64-bit words (padding
// bits are masked, not trusted).
struct BitRows {
    const char* base = nullptr;
    uint64_t rows = 0, cols = 0, stride = 0;
    const TriangularMatrix<bool>* tri = nullptr;
    const uint64_t* words(uint64_t i) const {
        return reinterpret_cast<const uint64_t*>(base + (tri ? tri->get_row_offset(i) : i * stride));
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
    b.base = static_cast<const char*>(m.require_mapper()->get_data());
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
// four threads; session 11). At n = 8000 and 10%, C @ v 1.8 ms and v @ C 2.2 against NumPy's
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

// y_j = sum_i bit(i, j) x_i (y has b.cols entries): a scatter, parallel over disjoint column
// blocks so no two tasks write the same y_j.
template <bool Checked, typename Acc>
void bit_scatter(const BitRows& b, const Acc* x, Acc* y) {
    std::fill(y, y + b.cols, Acc(0));
    // At least 64 blocks when parallel (ParallelFor runs fewer than 32 inline), 64-column
    // aligned; each block scans the rows that reach it (a triangle's rows start later and later).
    const bool par = bit_parallel(b);
    const uint64_t kBlock = par ? std::max<uint64_t>(64, (b.cols / 64 + 63) / 64 * 64) : b.cols + 1;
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
            // n = 4000 at 10% density; session 11). Only whole words inside this task's columns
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
    // gemv (n = 4000; session 11). Larger: the column blocks (no scratch).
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
    const uint64_t blocks = (b.cols + kBlock - 1) / kBlock;
    auto one_block = [&](size_t blk) {
        const uint64_t c0 = blk * kBlock, c1 = std::min<uint64_t>(b.cols, c0 + kBlock);
        scatter_rows(y, c0, c1, 0, 1);
    };
    if (par) ParallelFor(0, blocks, one_block);
    else for (uint64_t k = 0; k < blocks; ++k) one_block(k);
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
// gemv at n = 4000, 10% density (session 11).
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
// 0.23-0.5x NumPy's float32 gemv at n = 4000 (session 11).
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
// operations). n = 1024: ~10 us, against 0.18 / 0.26 ms through the byte tables over x as int64
// (atlas session 12, bool matvec / vecmat 0.02x NumPy's short-circuiting bool product).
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

// Kernel contract: a bit matrix (DenseMatrix<bool> / TriangularMatrix<bool>, either
// orientation, not a window, view scalar 1), a real vector, and a DenseVector<R> result with R
// int8..int64, uint8..uint32, float32 or float64. Integers sum exactly in int64 and raise when
// the sum does not fit R (F-055); floats sum in double.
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
            if (exact) bit_times<false>(*b, tr, x.data(), acc.data());
            else bit_times<true>(*b, tr, x.data(), acc.data());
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
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemv(order, op, rows, cols, alpha.real(), a, c, x, 1, 0.0, y, 1);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemv(order, op, rows, cols, static_cast<float>(alpha.real()), a, c, x, 1, 0.0f, y, 1);
    } else {
        const T al(alpha), zero(0);
        if constexpr (std::is_same_v<T, std::complex<double>>) cblas_zgemv(order, op, rows, cols, &al, a, c, x, 1, &zero, y, 1);
        else cblas_cgemv(order, op, rows, cols, &al, a, c, x, 1, &zero, y, 1);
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
// complex128 reader ran complex32 at n = 1024 in 5-14 ms (NumPy's complex64 0.08; session 11).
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
            bit_gather<false>(*b, x.data(), up.data());     // C x
            bit_scatter<false>(*b, x.data(), down.data());  // C^T x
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
        // of page faults per product; session 11), and at least 32 of them where there are rows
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
            const int r = static_cast<int>(i1 - i0), c = static_cast<int>(cols);
            if constexpr (std::is_same_v<W, double>) {
                cblas_dgemv(CblasRowMajor, CblasNoTrans, r, c, 1.0, buf.data(), c, x.data(), 1, 0.0, y + i0, 1);
            } else {
                const W one(1.0), zero_c(0.0);
                cblas_zgemv(CblasRowMajor, CblasNoTrans, r, c, &one, buf.data(), c, x.data(), 1, &zero_c, y + i0, 1);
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
        // blocked reader since session 11: a 4 x 6 one overran it).
        if (st == Structure::DENSE || rows != m.cols()) return false;
        const uint64_t n = rows;
        // x read in the wide type (the row reader's), then in W (float32 / complex64 results come
        // from operands float32 holds exactly: promotion widens anything else to 64 bits).
        using Wide = std::conditional_t<is_std_complex_v<W>, std::complex<double>, double>;
        std::vector<Wide> xw(n);
        if (!read_rows(*as_row_matrix(v), 0, 1, xw.data())) return false;
        std::vector<W> x(n);
        for (uint64_t k = 0; k < n; ++k) x[k] = static_cast<W>(xw[k]);
        if constexpr (is_std_complex_v<W>) if (cj) for (auto& e : x) e = std::conj(e);
        W* y = out->data();
        auto finish = [&](W raw) -> W {  // the view applied to (A_raw x)_i
            if constexpr (is_std_complex_v<W>) return cj ? std::conj(W(sv)) * std::conj(raw) : W(sv) * raw;
            else return static_cast<W>(sv.real() * raw);
        };
        if (st == Structure::DIAGONAL) {
            auto* d = dynamic_cast<const DiagonalMatrix<W>*>(&m);
            if (!d) return false;
            for (uint64_t i = 0; i < n; ++i) y[i] = finish(d->get(i, i) * x[i]);
            out->set_scalar(1.0);
            debug_trace::set_last("cpu.matvec.diagonal");
            return true;
        }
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
        const uint64_t chunks = std::min<uint64_t>(n, 64);
        std::vector<std::vector<W>> part(scatter ? chunks : 0);
        // One pass over the stored rows, four at a time (every packed layout: the symmetric family
        // gathers and scatters, an upper triangle gathers, a transposed one scatters with its
        // diagonal): each stored element read once for both halves, the reductions vectorized
        // with reassociation (omp simd), the inner loop's AVX2 copy chosen at run time; complex
        // in real arithmetic on the interleaved parts (std::complex's * is slow), the scatter
        // conjugated for the Hermitian kinds. Before: a BLAS dot per row and a separate scatter
        // (0.3x NumPy's gemv for real symmetric; complex Hermitian 0.62-0.73x at n = 4000).
        // Tasks claim one of as many n-wide partial buffers as threads (each zeroed once, summed
        // at the end); below 4 MB of storage one thread is faster than waking the pool.
        auto fused_pass = [&](auto g_c, auto s_c) {
            constexpr bool G = decltype(g_c)::value, S = decltype(s_c)::value;
            const uint64_t quads = (n + 3) / 4;
            const uint64_t qchunks = double(n) * double(n) * sizeof(W) < double(uint64_t{1} << 22) ? 1 : std::min<uint64_t>(quads, 64);
            const size_t nbuf = S ? std::max<size_t>(1, ThreadPool::get_num_threads()) + 1 : 0;  // + the caller
            part.assign(nbuf, {});
            std::unique_ptr<std::atomic<bool>[]> busy(new std::atomic<bool>[std::max<size_t>(nbuf, 1)]);
            for (size_t k = 0; k < nbuf; ++k) busy[k] = false;
            using R = typename real_part_of<W>::type;
            const R cs = conj_scatter ? R(-1) : R(1);  // conj(a) flips a's imaginary part
            // (Parameters `auto`: MSVC mis-resolves a type of the enclosing generic lambdas in
            // nested ones; session 11.)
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
                size_t k = 0;
                W* dq = nullptr;
                if constexpr (S) {
                    for (;; k = (k + 1) % nbuf) {
                        bool expected = false;
                        if (busy[k].compare_exchange_weak(expected, true, std::memory_order_acquire)) break;
                    }
                    if (part[k].empty()) part[k].assign(n, W(0));
                    dq = part[k].data();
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
                if constexpr (S) busy[k].store(false, std::memory_order_release);
            });
        };
        if (gather && scatter) fused_pass(std::true_type{}, std::true_type{});
        else if (gather) fused_pass(std::true_type{}, std::false_type{});
        else fused_pass(std::false_type{}, std::true_type{});
        if (scatter) {
            for (const auto& d : part)  // a buffer no task claimed is empty
                for (uint64_t j = 0; j < d.size(); ++j) acc[j] += static_cast<W>(sign) * d[j];
        }
        const W t_sign = (st == Structure::ANTISYMMETRIC && transposed) ? W(-1) : W(1);  // A^T = -A
        for (uint64_t i = 0; i < n; ++i) y[i] = finish(t_sign * acc[i]);
        out->set_scalar(1.0);
        debug_trace::set_last(std::is_same_v<W, double> ? "cpu.matvec.packed_f64"
                              : std::is_same_v<W, float> ? "cpu.matvec.packed_f32"
                              : std::is_same_v<W, std::complex<double>> ? "cpu.matvec.packed_c128" : "cpu.matvec.packed_c64");
        return true;
    };
    if (half_matvec<float16_t>(m, v, result) || half_matvec<complex_half>(m, v, result)) return;
    auto is_half = [](DataType d) { return d == DataType::FLOAT16 || d == DataType::COMPLEX_FLOAT16; };
    const bool int_m = is_int_dtype(m.get_data_type()) || m.get_data_type() == DataType::BIT;
    if (m.get_structure() != Structure::DENSE || is_half(m.get_data_type()) || is_half(v.get_data_type()) ||
        (int_m && dynamic_cast<DenseVector<double>*>(&result))) {
        // (Dense integer storage into float64 too: the entry's exact integer rule.)
        // (Dense operands of a half-precision result too: the entry's half rule. Half storage
        // took `half` above; other storage takes the blocked reader.)
        // float32 / complex64 results (the entry routes them here only for storage the packed
        // kernel reads: session 11; they were written out to an n x n dense matrix first).
        if (packed(0.0f) || packed(std::complex<float>(0.0f, 0.0f))) return;
        if (packed(0.0) || packed(std::complex<double>(0.0, 0.0))) return;
        if (blocked(0.0) || blocked(std::complex<double>(0.0, 0.0))) return;
    }
    throw std::invalid_argument("CpuSolver::matrix_vector_multiply: kernel contract is a bit closure, a bit matrix, a "
                                "structured matrix or half-precision storage");
}

std::unique_ptr<TriangularMatrix<double>> CpuSolver::compute_k_matrix(
    const TriangularMatrix<bool>& C,
    double a,
    const std::string& output_path
) {
    debug_trace::set_last("cpu.compute_k.bit_triangular");
    if (C.has_diagonal()) {
        throw std::invalid_argument("compute_k_matrix expects a causal (strictly upper triangular) matrix");
    }

    const uint64_t n = C.rows();
    auto K = std::make_unique<TriangularMatrix<double>>(n, output_path);

    const char* c_raw_bytes = reinterpret_cast<const char*>(C.data());
    char* k_base_ptr = reinterpret_cast<char*>(K->data());

    // K = C (aI + C)^-1 = I - a (aI + C)^-1 (C commutes with aI + C), so K's strict upper part is
    // -a times that of the inverse: one LAPACK ?trtri on the dense aI + C (n = 2000: 143 -> ~35 ms;
    // session 11). The back substitution below where the dense scratch would pass 2 GiB, for
    // n < 64, and for a = 0 or non-finite (pc.compute_k raises for a = 0 before this).
    if (n >= 64 && a != 0.0 && std::isfinite(a) && 8.0 * double(n) * double(n) <= double(uint64_t{1} << 31) &&
        n <= static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        // Scratch as storage (placed like any matrix, RAM or file; Adding Operations §7); the part
        // below the diagonal is never read.
        std::unique_ptr<DenseMatrix<double>> mm;
        {
            UninitializedStorage u;
            mm = std::make_unique<DenseMatrix<double>>(n, n, std::string());
        }
        double* const m = mm->data();
        ParallelFor(0, n, [&](size_t i) {
            double* r = m + i * n;
            r[i] = a;  // below the diagonal is not read
            const uint64_t* w = reinterpret_cast<const uint64_t*>(c_raw_bytes + C.get_row_offset(i));
            for (uint64_t b = 0; b + i + 1 < n; ++b) r[i + 1 + b] = ((w[b / 64] >> (b % 64)) & 1u) ? 1.0 : 0.0;
        });
        debug_trace::set_last("cpu.compute_k.trtri");
        const lapack_int ln = static_cast<lapack_int>(n);
        const lapack_int info = LAPACKE_dtrtri(LAPACK_ROW_MAJOR, 'U', 'N', ln, m, ln);
        if (info != 0) throw std::logic_error("compute_k: ?trtri failed (" + std::to_string(info) + ")");
        ParallelFor(0, n, [&](size_t i) {
            double* k = reinterpret_cast<double*>(k_base_ptr + K->get_row_offset(i));
            const double* r = m + i * n;
            for (uint64_t j = i + 1; j < n; ++j) k[j - i - 1] = -a * r[j];
        });
        return K;
    }

    ParallelFor(0, n, [&](size_t j) {
        std::vector<double> col_j(j + 1, 0.0);

        for (int64_t i = static_cast<int64_t>(j) - 1; i >= 0; --i) {
            double sum = 0.0;

            const uint64_t row_offset = C.get_row_offset(static_cast<uint64_t>(i));
            const uint64_t* row_ptr = reinterpret_cast<const uint64_t*>(c_raw_bytes + row_offset);

            if (j > static_cast<uint64_t>(i) + 1) {
                const uint64_t max_bit_index = j - static_cast<uint64_t>(i) - 2;
                const uint64_t num_words = (max_bit_index / 64) + 1;

                for (uint64_t w = 0; w < num_words; ++w) {
                    uint64_t word = row_ptr[w];
                    if (word == 0) continue;

                    if (w == num_words - 1) {
                        const uint64_t bits_in_last_word = (max_bit_index % 64) + 1;
                        if (bits_in_last_word < 64) {
                            const uint64_t mask = (1ULL << bits_in_last_word) - 1;
                            word &= mask;
                        }
                    }

                    while (word != 0) {
                        const int bit = std::countr_zero(word);
                        const uint64_t m = (static_cast<uint64_t>(i) + 1) + (w * 64 + static_cast<uint64_t>(bit));
                        if (m < j) {
                            sum += col_j[m];
                        }
                        word &= (word - 1);
                    }
                }
            }

            const uint64_t bit_offset_j = j - (static_cast<uint64_t>(i) + 1);
            const uint64_t word_idx_j = bit_offset_j / 64;
            const uint64_t bit_idx_j = bit_offset_j % 64;
            const uint64_t word_j = row_ptr[word_idx_j];
            const bool c_ij = ((word_j >> bit_idx_j) & 1ULL) != 0;

            const double val = ((c_ij ? 1.0 : 0.0) - sum) / a;
            col_j[static_cast<uint64_t>(i)] = val;

            const uint64_t k_row_offset = K->get_row_offset(static_cast<uint64_t>(i));
            const uint64_t k_col_idx = j - (static_cast<uint64_t>(i) + 1);
            double* k_row_ptr = reinterpret_cast<double*>(k_base_ptr + k_row_offset);
            k_row_ptr[k_col_idx] = val;
        }
    });

    return K;
}

namespace {
// Sum of f(i, j) over a rows x cols index set in fixed blocks of the flat range, partials
// combined in block order: parallel for any shape (a 1 x n vector too) and deterministic.
template <typename F>
double block_sum(uint64_t rows, uint64_t cols, F&& f) {
    const uint64_t total = rows * cols;
    if (total == 0) return 0.0;
    constexpr uint64_t kBlock = 1u << 14;
    const uint64_t blocks = (total + kBlock - 1) / kBlock;
    std::vector<double> part(blocks, 0.0);
    ParallelFor(0, blocks, [&](size_t blk) {
        uint64_t idx = static_cast<uint64_t>(blk) * kBlock;
        const uint64_t end = std::min(total, idx + kBlock);
        uint64_t i = idx / cols, j = idx % cols;
        double acc = 0.0;
        for (; idx < end; ++idx) {
            acc += f(i, j);
            if (++j == cols) { j = 0; ++i; }
        }
        part[blk] = acc;
    });
    double sum = 0.0;
    for (double p : part) sum += p;
    return sum;
}
}  // namespace

// Frobenius norm of any matrix (L2 for vectors through the 1 x n bridge). The view rule
// (math/ViewRead.hpp) makes it a property of the raw values: transposition and conjugation
// do not change it and a factor f scales it by |f|, except integer storage with an integer
// factor, where NumPy wraps each element first. One class dispatch, typed reads; plain
// contiguous float32/float64 storage sums squares with BLAS dot in fixed blocks.
namespace {
// sum (k |x|)^2 of len stored values, eight accumulators (one would serialise on the add) in a
// fixed order: the same result for any thread count (BLAS ddot splits a block across its own
// threads, review 3.4 C-11). The view factor k multiplies each value before squaring, as NumPy
// takes the norm of the scaled values (k * sqrt(sum x^2) overflowed: norm(A * 1e-100) with
// A = 1e200 was inf, review 3.4 C-7).
// (omp simd over four interleaved accumulators: the vector order is fixed at compile time, so
// the result is the same for any thread count; one accumulator ran at the add latency, and a
// plain loop does not vectorise a reduction.)
template <typename T>
double sum_squares(const T* __restrict p, uint64_t len, double k) {
    auto sq = [k](const T& v) {
        if constexpr (is_std_complex_v<T> || std::is_same_v<T, complex_half>) {
            const double re = k * static_cast<double>(v.real()), im = k * static_cast<double>(v.imag());
            return re * re + im * im;
        } else {
            const double x = k * static_cast<double>(v);
            return x * x;
        }
    };
    const uint64_t quads = len / 4;
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#pragma omp simd reduction(+ : a0, a1, a2, a3)
    for (uint64_t q = 0; q < quads; ++q) {
        a0 += sq(p[4 * q]);
        a1 += sq(p[4 * q + 1]);
        a2 += sq(p[4 * q + 2]);
        a3 += sq(p[4 * q + 3]);
    }
    for (uint64_t i = 4 * quads; i < len; ++i) a0 += sq(p[i]);
    return (a0 + a1) + (a2 + a3);
}

// Blocks of the norm and dot: OpenBLAS runs a ?dot of at most 10,000 elements on one thread,
// so a block's BLAS result is the same for any thread count; the pool runs the blocks.
constexpr uint64_t kDotBlock = 8192;

// sum |x|^2 of an unscaled block: BLAS (runtime-dispatched AVX2 / FMA kernels; the engine
// itself is built for the baseline ISA). Other element types: the loop above.
template <typename T>
double block_sum_squares(const T* p, uint64_t len, double k) {
    const int n = static_cast<int>(len);  // len <= kDotBlock
    if (k == 1.0) {
        if constexpr (std::is_same_v<T, double>) return cblas_ddot(n, p, 1, p, 1);
        else if constexpr (std::is_same_v<T, float>) return cblas_dsdot(n, p, 1, p, 1);
        else if constexpr (std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>>) {
            // sum |z|^2 = re . re + im . im: the dot of the interleaved parts, as NumPy's norm. (zdotc
            // gave nan for an infinite element: conj(z) z mixes inf - inf into the sum, review
            // session 10.) Two halves: each BLAS dot stays at most 8,192 long (one thread).
            using R = typename T::value_type;
            const R* q = reinterpret_cast<const R*>(p);
            auto half = [&](const R* x, int m) {
                if constexpr (std::is_same_v<R, double>) return cblas_ddot(m, x, 1, x, 1);
                else return cblas_dsdot(m, x, 1, x, 1);
            };
            return half(q, n) + half(q + n, n);
        }
    }
    return sum_squares<T>(p, len, k);
}
// Any length: kDotBlock pieces in order (each BLAS call one thread, so the same for any thread count).
template <typename T>
double span_sum_squares(const T* p, uint64_t len, double k) {
    double s = 0.0;
    for (uint64_t o = 0; o < len; o += kDotBlock) s += block_sum_squares<T>(p + o, std::min<uint64_t>(kDotBlock, len - o), k);
    return s;
}
}  // namespace

double CpuSolver::frobenius_norm(const MatrixBase& m) {
    const uint64_t rows = m.rows(), cols = m.cols();
    if (rows == 0 || cols == 0) return 0.0;
    const std::complex<double> f = m.get_scalar();
    // (Lazy closures go through visit_matrix too: the bulk path reads their bits.)
    const double fast = visit_matrix(m, [&](const auto& typed) -> double {
        using M = std::decay_t<decltype(typed)>;
        using T = std::decay_t<decltype(typed.get(0, 0))>;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
            if (scalar::is_exact_int_factor(f) && f.real() != 1.0) {
                const int64_t k = static_cast<int64_t>(f.real());
                debug_trace::set_last("cpu.norm.int_view");
                return std::sqrt(block_sum(rows, cols, [&](uint64_t i, uint64_t j) {
                    const double x = static_cast<double>(scalar::wrap_scale(typed.get(i, j), k));
                    return x * x;
                }));
            }
        }
        const double af = std::abs(f);  // |f x| = |f| |x|: conjugation and the sign do not matter
        // Bits with factor 1: the root of the count of set bits (sum's popcount; the same value as
        // summing ones). The bulk path unpacked all n^2 bits: norm(C) at n = 4000 8.2 ms, NumPy's
        // float32 2.3 (session 11).
        if constexpr (std::is_same_v<T, bool>) {
            if (af == 1.0 && !typed.is_subview() && rows == typed.base_rows() && cols == typed.base_cols() &&
                (std::is_same_v<M, DenseMatrix<bool>> || std::is_same_v<M, TriangularMatrix<bool>>)) {
                const ReductionValue s = pycauset::sum(m);
                if (s.kind == ReductionValue::Kind::Int) {
                    debug_trace::set_last("cpu.norm.bit_count");
                    return std::sqrt(static_cast<double>(s.i));
                }
            }
        }
        // The Frobenius norm is the same for A, A^T and conj(A): any dense matrix that is not
        // a window is its whole storage (a transposed view took the per-element path, 0.03x).
        const bool whole = !typed.is_subview() && rows * cols == typed.base_rows() * typed.base_cols();
        if constexpr (std::is_same_v<M, DenseMatrix<T>> && !std::is_same_v<T, bool> &&
                      !std::is_same_v<T, pycauset::float16_t>) {
            if (whole) {  // one contiguous pass over the storage, fixed blocks
                debug_trace::set_last("cpu.norm.dense");
                const T* p = typed.data();
                const uint64_t total = rows * cols;
                const uint64_t blocks = (total + kDotBlock - 1) / kDotBlock;
                std::vector<double> part(blocks, 0.0);
                ParallelFor(0, blocks, [&](size_t blk) {
                    const uint64_t lo = static_cast<uint64_t>(blk) * kDotBlock;
                    part[blk] = block_sum_squares<T>(p + lo, std::min(total, lo + kDotBlock) - lo, af);
                });
                double sum = 0.0;
                for (double q : part) sum += q;
                return std::sqrt(sum);
            }
        }
        // Packed storage (a triangle, the symmetric family, a diagonal; not a window): the stored
        // values' squares, the symmetric family's off-diagonal ones twice (each stands for two
        // elements; mirrors, signs and conjugation do not change a square). It read all n^2
        // logical elements: 0.14-0.6x NumPy for float / complex at n = 1024 (session 11).
        if constexpr (!std::is_same_v<T, bool> && !std::is_same_v<T, pycauset::float16_t> &&
                      !std::is_same_v<T, pycauset::complex_half>) {
            constexpr bool tri = std::is_same_v<M, TriangularMatrix<T>>, sym = std::is_same_v<M, SymmetricMatrix<T>>;
            if constexpr (std::is_same_v<M, IdentityMatrix<T>>) {
                // min(rows, cols) ones times the factor (as the diagonal's packed rule): O(1). It
                // read all n^2 elements: 0.45 ms at n = 1024, NumPy 0.044 (session 11).
                if (!typed.is_subview()) {
                    debug_trace::set_last("cpu.norm.identity");
                    return af * std::sqrt(static_cast<double>(std::min(rows, cols)));
                }
            } else if constexpr (std::is_same_v<M, DiagonalMatrix<T>>) {
                if (!typed.is_subview() && m.get_structure() == Structure::DIAGONAL) {
                    debug_trace::set_last("cpu.norm.packed");
                    return std::sqrt(span_sum_squares<T>(typed.data(), std::min(rows, cols), af));
                }
            } else if constexpr (tri || sym) {
                if (!typed.is_subview() && rows == cols) {
                    const auto* base = static_cast<const char*>(typed.require_mapper()->get_data());
                    std::vector<double> part(rows, 0.0);
                    ParallelFor(0, rows, [&](size_t i) {
                        const uint64_t c0 = tri ? (typed.has_diagonal() ? i : i + 1) : i;
                        if (c0 >= cols) return;
                        const T* r = reinterpret_cast<const T*>(base + typed.get_row_offset(i));
                        if constexpr (sym) {
                            part[i] = span_sum_squares<T>(r, 1, af) + 2.0 * span_sum_squares<T>(r + 1, cols - c0 - 1, af);
                        } else {
                            part[i] = span_sum_squares<T>(r, cols - c0, af);
                        }
                    });
                    debug_trace::set_last("cpu.norm.packed");
                    double sum = 0.0;
                    for (double q : part) sum += q;
                    return std::sqrt(sum);
                }
            }
        }
        // Structured, transposed-window and bit storage: stored values in bulk, a tile of rows
        // at a time (math/RawRows.hpp). Squares do not see the mirror's sign or conjugation.
        if constexpr (has_raw_rows_v<T, M> && !std::is_same_v<T, pycauset::float16_t> &&
                      !std::is_same_v<T, pycauset::complex_half>) {
            const uint64_t tile = std::clamp<uint64_t>(rows / 32, 1, 32);
            std::vector<double> part((rows + tile - 1) / tile, 0.0);
            std::atomic<bool> ok{true};
            ParallelFor(0, part.size(), [&](size_t t) {
                const uint64_t r0 = t * tile, r1 = std::min(rows, r0 + tile);
                std::unique_ptr<T[]> raw(new T[(r1 - r0) * cols]);
                if (!raw_rows<T>(typed, r0, r1, raw.get())) { ok = false; return; }
                part[t] = sum_squares<T>(raw.get(), (r1 - r0) * cols, af);
            });
            if (ok) {
                debug_trace::set_last("cpu.norm.bulk");
                double sum = 0.0;
                for (double q : part) sum += q;
                return std::sqrt(sum);
            }
        }
        debug_trace::set_last("cpu.norm.typed");  // typed get() is the stored value: scale it
        return std::sqrt(block_sum(rows, cols, [&](uint64_t i, uint64_t j) {
            return std::norm(af * scalar::to_complex_double(typed.get(i, j)));
        }));
    });
    // |f| ||A|| is NumPy's norm of the view's elements except where NumPy's complex product
    // makes an infinite component nan (2 * (inf + inf j) is nan + nan j): only when the result
    // is not finite, from a complex view whose factor is not a negation. Then the elements
    // themselves (found by the vector sweep, session 10).
    if (!std::isfinite(fast) && is_complex_dtype(m.get_data_type()) && f != std::complex<double>(1.0, 0.0) &&
        f != std::complex<double>(-1.0, 0.0)) {
        debug_trace::set_last("cpu.norm.elements");
        return std::sqrt(block_sum(rows, cols, [&](uint64_t i, uint64_t j) { return std::norm(m.get_element_as_complex(i, j)); }));
    }
    return fast;
}






namespace {

// SVD of dense row-major storage with LAPACK ?gesdd (divide and conquer, NumPy's routine),
// without LAPACKE's row-major transposes (F-108): a row-major m x n buffer is the
// column-major n x m matrix A^T. Factoring A^T = U' S V'^H gives A = conj(V') S U'^T, and the
// column-major outputs read row-major are exactly that: VT' (= V'^H) is U_A and U' is Vh_A.
// So the column-major call writes A's U into `u` and A's Vh into `vt`, no copies.
template <typename T>
lapack_int gesdd_transposed(char job, lapack_int m, lapack_int n, T* a, real_of_t<T>* s, T* u, lapack_int ldu, T* vt) {
    // Column-major problem: n x m matrix (lda n); its U' (n x .) goes to vt (ld n), its
    // VT' (. x m) to u (ld = A's U columns).
    if constexpr (std::is_same_v<T, double>) return LAPACKE_dgesdd(LAPACK_COL_MAJOR, job, n, m, a, std::max<lapack_int>(1, n), s, vt, std::max<lapack_int>(1, n), u, std::max<lapack_int>(1, ldu));
    else if constexpr (std::is_same_v<T, float>) return LAPACKE_sgesdd(LAPACK_COL_MAJOR, job, n, m, a, std::max<lapack_int>(1, n), s, vt, std::max<lapack_int>(1, n), u, std::max<lapack_int>(1, ldu));
    else if constexpr (std::is_same_v<T, std::complex<double>>) return LAPACKE_zgesdd(LAPACK_COL_MAJOR, job, n, m, a, std::max<lapack_int>(1, n), s, vt, std::max<lapack_int>(1, n), u, std::max<lapack_int>(1, ldu));
    else return LAPACKE_cgesdd(LAPACK_COL_MAJOR, job, n, m, a, std::max<lapack_int>(1, n), s, vt, std::max<lapack_int>(1, n), u, std::max<lapack_int>(1, ldu));
}

template <typename T>
bool svd_dense(const MatrixBase& in, MatrixBase& U, VectorBase& S, MatrixBase& VT) {
    using R = real_of_t<T>;
    auto* A = dynamic_cast<const DenseMatrix<T>*>(&in);
    auto* u = dynamic_cast<DenseMatrix<T>*>(&U);
    auto* vt = dynamic_cast<DenseMatrix<T>*>(&VT);
    auto* s = dynamic_cast<DenseVector<R>*>(&S);
    if (!A || !u || !vt || !s) return false;
    if (!is_plain(in)) throw std::logic_error("svd kernel called with a view operand");  // (3.4 C-18)
    debug_trace::set_last("cpu.svd.gesdd");
    const uint64_t m = in.rows(), n = in.cols();
    if (m == 0 || n == 0) {
        // No singular values; the square factors of full_matrices=True are identities, as in
        // NumPy (job 'N' left them zero, review 3.4 C-10).
        if (U.cols() == m) for (uint64_t i = 0; i < m; ++i) u->data()[i * m + i] = T(1);
        if (VT.rows() == n) for (uint64_t i = 0; i < n; ++i) vt->data()[i * n + i] = T(1);
        return true;
    }
    std::vector<T> a(A->data(), A->data() + m * n);  // gesdd destroys its input
    // A non-finite element: refused with NumPy's error (maintainer decision, session 11). gesdd
    // is undefined for it (?lascl reports an illegal value): with a NaN NumPy raises everywhere,
    // with an infinity the result depends on the LAPACK build (NumPy 2.5 raises on Windows and
    // returns nan values on Linux). Some LAPACK versions loop on a NaN.
    require_finite(a.data(), a.size(), "SVD did not converge");
    // U's shape says which: (m, m) is NumPy's full_matrices=True (job 'A'), (m, k) reduced
    // ('S'), (m, 0) singular values only ('N').
    const char job = U.cols() == 0 ? 'N'
                   : (U.cols() == m && m != std::min(m, n)) || (VT.rows() == n && n != std::min(m, n)) ? 'A' : 'S';
    const lapack_int info = gesdd_transposed<T>(job, (lapack_int)m, (lapack_int)n, a.data(), s->data(), u->data(),
                                                std::max<lapack_int>(1, (lapack_int)U.cols()), vt->data());
    if (info > 0) throw pycauset::linalg_error("SVD did not converge");
    if (info < 0) throw std::runtime_error("SVD: illegal argument to gesdd");
    return true;
}
}  // namespace

// Input is dense, plain, float32/float64/complex64/complex128 (LinearAlgebra::svd writes it out).
void CpuSolver::svd(const MatrixBase& in, MatrixBase& U, VectorBase& S, MatrixBase& VT) {
    if (svd_dense<double>(in, U, S, VT) || svd_dense<float>(in, U, S, VT) ||
        svd_dense<std::complex<double>>(in, U, S, VT) || svd_dense<std::complex<float>>(in, U, S, VT)) {
        return;
    }
    throw std::runtime_error("svd: operand must be dense float32/float64/complex64/complex128");
}

namespace {
// A X = B for dense row-major storage (F-108), the algorithm of LAPACK ?gesv (LU with partial
// pivoting, NumPy's solve) without LAPACKE's row-major transposes of A, B and X. The row-major
// A buffer is the column-major A^T: ?getrf factors it in place, A^T = P L U. Then
// A X = B  <=>  X^T P L U = B^T, and the row-major B buffer is the column-major B^T (nrhs x n):
// two right-sided triangular solves (U, then unit L) leave X^T P, and applying the row
// interchanges in reverse gives X^T, i.e. X row-major. No copy besides A's (getrf
// overwrites it) and B's into X.
template <typename T>
lapack_int getrf_transposed(lapack_int n, T* a, lapack_int* ipiv) {
    if constexpr (std::is_same_v<T, double>) return LAPACKE_dgetrf(LAPACK_COL_MAJOR, n, n, a, n, ipiv);
    else if constexpr (std::is_same_v<T, float>) return LAPACKE_sgetrf(LAPACK_COL_MAJOR, n, n, a, n, ipiv);
    else if constexpr (std::is_same_v<T, std::complex<double>>) return LAPACKE_zgetrf(LAPACK_COL_MAJOR, n, n, a, n, ipiv);
    else return LAPACKE_cgetrf(LAPACK_COL_MAJOR, n, n, a, n, ipiv);
}

// B := B * inv(op(F)) for the column-major nrhs x n matrix B and the triangle of F (n x n).
template <typename T>
void trsm_right(CBLAS_UPLO uplo, CBLAS_DIAG diag, int nrhs, int n, const T* f, T* b) {
    if constexpr (std::is_same_v<T, double>) cblas_dtrsm(CblasColMajor, CblasRight, uplo, CblasNoTrans, diag, nrhs, n, 1.0, f, n, b, nrhs);
    else if constexpr (std::is_same_v<T, float>) cblas_strsm(CblasColMajor, CblasRight, uplo, CblasNoTrans, diag, nrhs, n, 1.0f, f, n, b, nrhs);
    else {
        const T one(1);
        if constexpr (std::is_same_v<T, std::complex<double>>) cblas_ztrsm(CblasColMajor, CblasRight, uplo, CblasNoTrans, diag, nrhs, n, &one, f, n, b, nrhs);
        else cblas_ctrsm(CblasColMajor, CblasRight, uplo, CblasNoTrans, diag, nrhs, n, &one, f, n, b, nrhs);
    }
}

template <typename T>
bool solve_dense(const MatrixBase& a, const MatrixBase& b, MatrixBase& x) {
    auto* A = dynamic_cast<const DenseMatrix<T>*>(&a);
    auto* B = dynamic_cast<const DenseMatrix<T>*>(&b);
    auto* X = dynamic_cast<DenseMatrix<T>*>(&x);
    if (!A || !B || !X) return false;
    // The contract: plain operands (no factor, transpose, window or conjugation), as the entry
    // writes them out; data() would silently misread anything else (review 3.4 C-18).
    if (!is_plain(a) || !is_plain(b)) throw std::logic_error("dense LAPACK kernel called with a view operand");
    debug_trace::set_last("cpu.solve.getrf_trsm");
    const uint64_t n = a.rows(), nrhs = b.cols();
    std::vector<T> wa(A->data(), A->data() + n * n);  // getrf overwrites A with its LU factors
    std::vector<lapack_int> ipiv(std::max<uint64_t>(n, 1));
    T* xp = X->data();
    std::copy(B->data(), B->data() + n * nrhs, xp);
    if (n == 0) return true;
    const lapack_int info = getrf_transposed<T>((lapack_int)n, wa.data(), ipiv.data());
    if (info > 0) throw pycauset::linalg_error("solve: matrix is singular (zero pivot at " + std::to_string(info) + ")");
    if (info < 0) throw std::runtime_error("solve: illegal argument to getrf");
    if (nrhs == 0) return true;
    trsm_right<T>(CblasUpper, CblasNonUnit, (int)nrhs, (int)n, wa.data(), xp);
    trsm_right<T>(CblasLower, CblasUnit, (int)nrhs, (int)n, wa.data(), xp);
    for (uint64_t j = n; j-- > 0;) {  // X^T = (X^T P) P^T: row swaps of X, last interchange first
        const uint64_t p = static_cast<uint64_t>(ipiv[j] - 1);
        if (p != j) std::swap_ranges(xp + j * nrhs, xp + (j + 1) * nrhs, xp + p * nrhs);
    }
    return true;
}
}  // namespace

namespace {
// min ||A X - B|| with LAPACK ?gelsd (SVD, divide and conquer): NumPy's lstsq, with NumPy's
// cutoff rcond = eps * max(m, n). gelsd is column-major only in effect (its B must have
// max(m, n) rows), so A and B are copied column-major (gelsd destroys both anyway) and X is
// copied back: O(mn) next to the O(mn min(m, n)) solve.
template <typename T>
bool lstsq_dense(const MatrixBase& a, const MatrixBase& b, MatrixBase& x) {
    using R = real_of_t<T>;
    auto* A = dynamic_cast<const DenseMatrix<T>*>(&a);
    auto* B = dynamic_cast<const DenseMatrix<T>*>(&b);
    auto* X = dynamic_cast<DenseMatrix<T>*>(&x);
    if (!A || !B || !X) return false;
    // The contract: plain operands (no factor, transpose, window or conjugation), as the entry
    // writes them out; data() would silently misread anything else (review 3.4 C-18).
    if (!is_plain(a) || !is_plain(b)) throw std::logic_error("dense LAPACK kernel called with a view operand");
    debug_trace::set_last("cpu.lstsq.gelsd");
    const uint64_t m = a.rows(), n = a.cols(), k = b.cols();
    T* xp = X->data();
    std::fill(xp, xp + n * k, T(0));
    if (m == 0 || n == 0 || k == 0) return true;
    const uint64_t ldb = std::max(m, n);
    std::vector<T> ac(m * n), bc(ldb * k, T(0));
    const T* ap = A->data();
    const T* bp = B->data();
    for (uint64_t i = 0; i < m; ++i)
        for (uint64_t j = 0; j < n; ++j) ac[j * m + i] = ap[i * n + j];
    for (uint64_t i = 0; i < m; ++i)
        for (uint64_t c = 0; c < k; ++c) bc[c * ldb + i] = bp[i * k + c];
    // A non-finite A: ?lascl rejects it through xerbla (stderr) and NumPy raises; refused first
    // with NumPy's message. A non-finite b NumPy solves (nan results): passed on (it raised).
    require_finite(ac.data(), ac.size(), "SVD did not converge in Linear Least Squares");
    std::vector<R> s(std::min(m, n));
    const R rcond = std::numeric_limits<R>::epsilon() * static_cast<R>(std::max(m, n));
    lapack_int rank = 0, info = 0;
    const auto M = static_cast<lapack_int>(m), N = static_cast<lapack_int>(n), K = static_cast<lapack_int>(k);
    const auto LDB = static_cast<lapack_int>(ldb);
    if constexpr (std::is_same_v<T, double>) info = LAPACKE_dgelsd(LAPACK_COL_MAJOR, M, N, K, ac.data(), M, bc.data(), LDB, s.data(), rcond, &rank);
    else if constexpr (std::is_same_v<T, float>) info = LAPACKE_sgelsd(LAPACK_COL_MAJOR, M, N, K, ac.data(), M, bc.data(), LDB, s.data(), rcond, &rank);
    else if constexpr (std::is_same_v<T, std::complex<double>>) info = LAPACKE_zgelsd(LAPACK_COL_MAJOR, M, N, K, ac.data(), M, bc.data(), LDB, s.data(), rcond, &rank);
    else info = LAPACKE_cgelsd(LAPACK_COL_MAJOR, M, N, K, ac.data(), M, bc.data(), LDB, s.data(), rcond, &rank);
    if (info > 0) throw pycauset::linalg_error("SVD did not converge in Linear Least Squares");
    if (info < 0) throw std::runtime_error("lstsq: illegal argument to gelsd");
    for (uint64_t i = 0; i < n; ++i)
        for (uint64_t c = 0; c < k; ++c) xp[i * k + c] = bc[c * ldb + i];
    return true;
}
}  // namespace

void CpuSolver::lstsq(const MatrixBase& a, const MatrixBase& b, MatrixBase& x) {
    if (lstsq_dense<double>(a, b, x) || lstsq_dense<float>(a, b, x) ||
        lstsq_dense<std::complex<double>>(a, b, x) || lstsq_dense<std::complex<float>>(a, b, x)) {
        return;
    }
    throw std::runtime_error("lstsq: operands must be dense float32/float64/complex64/complex128");
}

namespace {
// A X = B for a triangular A: X^T A^T = B^T on the row-major buffers read column-major, one
// right-sided ?trsm (O(n^2) per right-hand side; it was the full LU, review 3.6 C-17). A zero
// on the diagonal is NumPy's singular-matrix error.
template <typename T>
bool solve_triangular_dense(const MatrixBase& a, const MatrixBase& b, MatrixBase& x, bool upper) {
    auto* A = dynamic_cast<const DenseMatrix<T>*>(&a);
    auto* B = dynamic_cast<const DenseMatrix<T>*>(&b);
    auto* X = dynamic_cast<DenseMatrix<T>*>(&x);
    if (!A || !B || !X) return false;
    // The contract: plain operands (no factor, transpose, window or conjugation), as the entry
    // writes them out; data() would silently misread anything else (review 3.4 C-18).
    if (!is_plain(a) || !is_plain(b)) throw std::logic_error("dense LAPACK kernel called with a view operand");
    debug_trace::set_last("cpu.solve.trsm");
    const uint64_t n = a.rows(), nrhs = b.cols();
    const T* ap = A->data();
    for (uint64_t i = 0; i < n; ++i)
        if (ap[i * n + i] == T(0)) throw pycauset::linalg_error("Singular matrix");
    T* xp = X->data();
    std::copy(B->data(), B->data() + n * nrhs, xp);
    if (n == 0 || nrhs == 0) return true;
    // The buffer read column-major is A^T: lower for an upper A.
    trsm_right<T>(upper ? CblasLower : CblasUpper, CblasNonUnit, (int)nrhs, (int)n, ap, xp);
    return true;
}
}  // namespace

void CpuSolver::solve_triangular(const MatrixBase& a, const MatrixBase& b, MatrixBase& x, bool upper) {
    if (solve_triangular_dense<double>(a, b, x, upper) || solve_triangular_dense<float>(a, b, x, upper) ||
        solve_triangular_dense<std::complex<double>>(a, b, x, upper) ||
        solve_triangular_dense<std::complex<float>>(a, b, x, upper)) {
        return;
    }
    throw std::runtime_error("solve_triangular: operands must be dense float32/float64/complex64/complex128");
}

// The upper triangle of a dense, plain n x n matrix replaced by its inverse (?trtri; the part
// below the diagonal is not read or written). A zero on the diagonal raises (singular).
void CpuSolver::triangular_inverse(MatrixBase& a) {
    if (a.rows() != a.cols() || !is_plain(a)) throw std::logic_error("triangular_inverse: a plain square dense matrix");
    const uint64_t n = a.rows();
    require_blas_dims({n}, "inv");
    if (n == 0) return;
    debug_trace::set_last("cpu.inverse.trtri");
    const lapack_int ln = static_cast<lapack_int>(n);
    lapack_int info = 0;
    if (auto* d = dynamic_cast<DenseMatrix<double>*>(&a)) info = LAPACKE_dtrtri(LAPACK_ROW_MAJOR, 'U', 'N', ln, d->data(), ln);
    else if (auto* f = dynamic_cast<DenseMatrix<float>*>(&a)) info = LAPACKE_strtri(LAPACK_ROW_MAJOR, 'U', 'N', ln, f->data(), ln);
    else if (auto* z = dynamic_cast<DenseMatrix<std::complex<double>>*>(&a))
        info = LAPACKE_ztrtri(LAPACK_ROW_MAJOR, 'U', 'N', ln, reinterpret_cast<lapack_complex_double*>(z->data()), ln);
    else if (auto* c = dynamic_cast<DenseMatrix<std::complex<float>>*>(&a))
        info = LAPACKE_ctrtri(LAPACK_ROW_MAJOR, 'U', 'N', ln, reinterpret_cast<lapack_complex_float*>(c->data()), ln);
    else throw std::logic_error("triangular_inverse: float32/float64/complex64/complex128 only");
    if (info > 0) throw pycauset::linalg_error("Singular matrix");
    if (info < 0) throw std::logic_error("triangular_inverse: LAPACK rejected argument " + std::to_string(-info));
}

// Inputs are dense, plain and of the result dtype (LinearAlgebra::solve writes them out).
void CpuSolver::solve(const MatrixBase& a, const MatrixBase& b, MatrixBase& x) {
    if (a.rows() != a.cols()) throw pycauset::linalg_error("Last 2 dimensions of the array must be square");
    if (a.rows() != b.rows()) throw std::invalid_argument("solve: A and B must have same row count");
    if (solve_dense<double>(a, b, x) || solve_dense<float>(a, b, x) ||
        solve_dense<std::complex<double>>(a, b, x) || solve_dense<std::complex<float>>(a, b, x)) {
        return;
    }
    throw std::runtime_error("solve: operands must be dense float32/float64/complex64/complex128");
}

} // namespace pycauset
