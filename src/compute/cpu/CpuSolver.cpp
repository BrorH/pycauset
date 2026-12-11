// CpuSolver: vector ops, norms, compute_k, svd and solve (matrix-vector products: CpuSolverMatvec.cpp). Matmul, element-wise and the
// iterative eigen solvers live in CpuMatmul.cpp, CpuElementwise*.cpp (kernels in CpuElementwiseKernels.hpp) and CpuIterative.cpp.
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/compute/cpu/WorkEstimate.hpp"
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
#include "LuFactor.hpp"

namespace pycauset {
using namespace cpu_detail;

// Contract: two plain dense float64 or float32 vectors, factor 1 (math's `dot`: views go through
// dot_views, every other dtype through its own kernels).
double CpuSolver::dot(const VectorBase& a, const VectorBase& b) {
    const uint64_t n = a.size();
    if (b.size() != n) throw std::invalid_argument("Vector dimensions mismatch");
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || b.get_scalar() != std::complex<double>(1.0, 0.0))
        throw std::logic_error("CpuSolver::dot: vectors with a view factor go through dot_views");
    auto* a_dbl = dynamic_cast<const DenseVector<double>*>(&a);
    auto* b_dbl = dynamic_cast<const DenseVector<double>*>(&b);
    // Fixed blocks of one BLAS ?dot each, combined in block order, so the result does not depend
    // on the thread count (BLAS ddot splits across its own threads) and no length goes through an
    // int (BLAS lengths: a dot of 2^31 elements gave 0). OpenBLAS runs a ?dot of at most 10,000
    // elements on one thread: 8,192-element blocks are deterministic, the pool runs them, and
    // BLAS has the AVX2 / FMA kernels.
    auto dense_dot = [&](const auto* x, const auto* y) -> double {
        constexpr uint64_t kBlock = 8192;
        const uint64_t blocks = (n + kBlock - 1) / kBlock;
        std::vector<double> part(blocks, 0.0);
        using E = std::remove_cv_t<std::remove_pointer_t<decltype(x)>>;
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t lo = static_cast<uint64_t>(blk) * kBlock, hi = std::min(n, lo + kBlock);
            const int len = static_cast<int>(hi - lo);
            if constexpr (std::is_same_v<E, double>) part[blk] = cblas_ddot(len, x + lo, 1, y + lo, 1);
            else part[blk] = cblas_dsdot(len, x + lo, 1, y + lo, 1);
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
    // -a times that of the inverse: one LAPACK ?trtri on the dense aI + C (n = 2000: 143 -> ~35 ms).
    // The back substitution below where the dense scratch would pass 2 GiB, for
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
// threads). The view factor k multiplies each value before squaring, as NumPy
// takes the norm of the scaled values (k * sqrt(sum x^2) overflowed: norm(A * 1e-100) with
// A = 1e200 was inf).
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
        // Single precision: widened to double first, then ddot. (dsdot is specified as a
        // double-precision sum of single products, but OpenBLAS's kernel multiplies and adds 32
        // values at a time in single precision: from 32 elements the norm of (3e19, 4e19, 0...)
        // was inf and the norm of values near 1e-25 was 0 or a tenth of the right one.)
        auto widened_dot = [](const float* x, int m) {
            double wide[1024];
            double sum = 0.0;
            for (int o = 0; o < m; o += 1024) {
                const int c = std::min(1024, m - o);
                for (int i = 0; i < c; ++i) wide[i] = static_cast<double>(x[o + i]);
                sum += cblas_ddot(c, wide, 1, wide, 1);
            }
            return sum;
        };
        if constexpr (std::is_same_v<T, double>) return cblas_ddot(n, p, 1, p, 1);
        else if constexpr (std::is_same_v<T, float>) return widened_dot(p, n);
        else if constexpr (std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>>) {
            // sum |z|^2 = re . re + im . im: the dot of the interleaved parts, as NumPy's norm. (zdotc
            // gave nan for an infinite element: conj(z) z mixes inf - inf into the sum.)
            // Two halves: each BLAS dot stays at most 8,192 long (one thread).
            using R = typename T::value_type;
            const R* q = reinterpret_cast<const R*>(p);
            auto half = [&](const R* x, int m) {
                if constexpr (std::is_same_v<R, double>) return cblas_ddot(m, x, 1, x, 1);
                else return widened_dot(x, m);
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
        // Not for a non-finite factor: a structural zero stays 0 under it (ViewValue.hpp) where
        // |f| 0 is nan, and a real inf factor made the zero imaginary part of a real value nan
        // (VERIFY 197: float16 I * inf and [-inf, 1, -2] * inf were nan for inf). The view's
        // own elements (rare: O(n^2) element reads).
        if (!std::isfinite(af)) {
            debug_trace::set_last("cpu.norm.elements");
            return std::sqrt(block_sum(rows, cols, [&](uint64_t i, uint64_t j) {
                return std::norm(m.get_element_as_complex(i, j));
            }));
        }
        // Bits with factor 1: the root of the count of set bits (sum's popcount; the same value as
        // summing ones). The bulk path unpacked all n^2 bits: norm(C) at n = 4000 8.2 ms, NumPy's
        // float32 2.3. A bool symmetric matrix: sum's count of its stored bytes (it read every
        // element through get(): 2.8 ms at n = 1024, NumPy 0.95).
        if constexpr (std::is_same_v<T, bool>) {
            if (af == 1.0 && !typed.is_subview() && rows == typed.base_rows() && cols == typed.base_cols() &&
                (std::is_same_v<M, DenseMatrix<bool>> || std::is_same_v<M, TriangularMatrix<bool>> ||
                 std::is_same_v<M, SymmetricMatrix<bool>>)) {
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
        // logical elements: 0.14-0.6x NumPy for float / complex at n = 1024.
        if constexpr (!std::is_same_v<T, bool> && !std::is_same_v<T, pycauset::float16_t> &&
                      !std::is_same_v<T, pycauset::complex_half>) {
            constexpr bool tri = std::is_same_v<M, TriangularMatrix<T>>, sym = std::is_same_v<M, SymmetricMatrix<T>>;
            if constexpr (std::is_same_v<M, IdentityMatrix<T>>) {
                // min(rows, cols) ones times the factor (as the diagonal's packed rule): O(1). It
                // read all n^2 elements: 0.45 ms at n = 1024, NumPy 0.044.
                if (!typed.is_subview()) {
                    debug_trace::set_last("cpu.norm.identity");
                    // The sum of the squares, as NumPy and the diagonal: |f| sqrt(k) avoided the
                    // overflow of f^2 (identity * 1e300 gave 1.4e300 where NumPy and the equal
                    // diagonal give inf; * 1e-300 1.4e-300, NumPy 0; VERIFY 242).
                    return std::sqrt(static_cast<double>(std::min(rows, cols)) * (af * af));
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
    // themselves (found by the vector sweep).
    if (!std::isfinite(fast) && is_complex_dtype(m.get_data_type()) && f != std::complex<double>(1.0, 0.0) &&
        f != std::complex<double>(-1.0, 0.0)) {
        debug_trace::set_last("cpu.norm.elements");
        return std::sqrt(block_sum(rows, cols, [&](uint64_t i, uint64_t j) { return std::norm(m.get_element_as_complex(i, j)); }));
    }
    return fast;
}






namespace {

// SVD of dense row-major storage with LAPACK ?gesdd (divide and conquer, NumPy's routine),
// without LAPACKE's row-major transposes: a row-major m x n buffer is the
// column-major n x m matrix A^T. Factoring A^T = U' S V'^H gives A = conj(V') S U'^T, and the
// column-major outputs read row-major are exactly that: VT' (= V'^H) is U_A and U' is Vh_A.
// So the column-major call writes A's U into `u` and A's Vh into `vt`, no copies.
template <typename T>
lapack_int gesdd_transposed(char job, lapack_int m, lapack_int n, T* a, real_of_t<T>* s, T* u, lapack_int ldu, T* vt) {
    // Column-major problem: n x m matrix (lda n); its U' (n x .) goes to vt (ld n), its
    // VT' (. x m) to u (ld = A's U columns).
    // One LAPACK call: a blocking step of the operation (svd, svdvals, pinv, matrix_rank, norm 2).
    const double work = double(m) * n * std::min(m, n) * (is_std_complex_v<T> ? 4.0 : 1.0);
    return cpu::blocking(job == 'N' ? cpu::Work::SvdValues : cpu::Work::SvdVectors, work, [&]() -> lapack_int {
        if constexpr (std::is_same_v<T, double>) return LAPACKE_dgesdd(LAPACK_COL_MAJOR, job, n, m, a, std::max<lapack_int>(1, n), s, vt, std::max<lapack_int>(1, n), u, std::max<lapack_int>(1, ldu));
        else if constexpr (std::is_same_v<T, float>) return LAPACKE_sgesdd(LAPACK_COL_MAJOR, job, n, m, a, std::max<lapack_int>(1, n), s, vt, std::max<lapack_int>(1, n), u, std::max<lapack_int>(1, ldu));
        else if constexpr (std::is_same_v<T, std::complex<double>>) return LAPACKE_zgesdd(LAPACK_COL_MAJOR, job, n, m, a, std::max<lapack_int>(1, n), s, vt, std::max<lapack_int>(1, n), u, std::max<lapack_int>(1, ldu));
        else return LAPACKE_cgesdd(LAPACK_COL_MAJOR, job, n, m, a, std::max<lapack_int>(1, n), s, vt, std::max<lapack_int>(1, n), u, std::max<lapack_int>(1, ldu));
    });
}

template <typename T>
bool svd_dense(const MatrixBase& in, MatrixBase& U, VectorBase& S, MatrixBase& VT) {
    using R = real_of_t<T>;
    auto* A = dynamic_cast<const DenseMatrix<T>*>(&in);
    auto* u = dynamic_cast<DenseMatrix<T>*>(&U);
    auto* vt = dynamic_cast<DenseMatrix<T>*>(&VT);
    auto* s = dynamic_cast<DenseVector<R>*>(&S);
    if (!A || !u || !vt || !s) return false;
    if (!is_plain(in)) throw std::logic_error("svd kernel called with a view operand");
    debug_trace::set_last("cpu.svd.gesdd");
    const uint64_t m = in.rows(), n = in.cols();
    if (m == 0 || n == 0) {
        // No singular values; the square factors of full_matrices=True are identities, as in
        // NumPy (job 'N' left them zero).
        if (U.cols() == m) for (uint64_t i = 0; i < m; ++i) u->data()[i * m + i] = T(1);
        if (VT.rows() == n) for (uint64_t i = 0; i < n; ++i) vt->data()[i * n + i] = T(1);
        return true;
    }
    // gesdd with vectors: about 4 n^2 of workspace and the factors besides the copy.
    require_ram(U.cols() == 0 ? "svdvals" : "svd",
                (U.cols() == 0 ? 1.1 : 4.0) * static_cast<double>(m) * static_cast<double>(n) * sizeof(T), false);
    std::vector<T> a(A->data(), A->data() + m * n);  // gesdd destroys its input
    // A non-finite element: refused with NumPy's error. gesdd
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
// A X = B for dense row-major storage, the algorithm of LAPACK ?gesv (LU with partial
// pivoting, NumPy's solve). A is transposed into column-major and factored, A = P L U, as
// NumPy's (VERIFY 70: the LU of the row-major buffer, A^T, has other roundings: an exactly
// singular integer matrix got no zero pivot and a 5.6e15 "inverse" where NumPy raises). The
// row-major B buffer is the column-major B^T (nrhs x n), and A X = B <=> X^T A^T = B^T, so
// X^T = B^T P L^-T U^-T: the row interchanges as column swaps of B^T in order, then two
// right-sided triangular solves with the transposed factors. No copies besides A's and B's.
template <typename T>
lapack_int lu_columns(lapack_int n, T* a, lapack_int* ipiv) {
    return lu_factor<T>(n, n, a, n, ipiv);  // LuFactor.hpp: ?getrf's result
}

// One ?trsm, B := B inv(op(F)), on m rows of B (leading dimension ldb) and the k x k triangle at
// f (leading dimension ldf).
template <typename T>
void trsm_call(CBLAS_UPLO uplo, CBLAS_TRANSPOSE trans, CBLAS_DIAG diag, int m, int k, const T* f, int ldf, T* b, int ldb) {
    if constexpr (std::is_same_v<T, double>) cblas_dtrsm(CblasColMajor, CblasRight, uplo, trans, diag, m, k, 1.0, f, ldf, b, ldb);
    else if constexpr (std::is_same_v<T, float>) cblas_strsm(CblasColMajor, CblasRight, uplo, trans, diag, m, k, 1.0f, f, ldf, b, ldb);
    else {
        const T one(1);
        if constexpr (std::is_same_v<T, std::complex<double>>) cblas_ztrsm(CblasColMajor, CblasRight, uplo, trans, diag, m, k, &one, f, ldf, b, ldb);
        else cblas_ctrsm(CblasColMajor, CblasRight, uplo, trans, diag, m, k, &one, f, ldf, b, ldb);
    }
}

// C := C - A op(B) (C m x n, A m x k, op(B) k x n; column-major).
template <typename T>
void gemm_subtract(CBLAS_TRANSPOSE tb, int m, int n, int k, const T* a, int lda, const T* b, int ldb, T* c, int ldc) {
    if constexpr (std::is_same_v<T, double>) cblas_dgemm(CblasColMajor, CblasNoTrans, tb, m, n, k, -1.0, a, lda, b, ldb, 1.0, c, ldc);
    else if constexpr (std::is_same_v<T, float>) cblas_sgemm(CblasColMajor, CblasNoTrans, tb, m, n, k, -1.0f, a, lda, b, ldb, 1.0f, c, ldc);
    else {
        const T minus(-1), one(1);
        if constexpr (std::is_same_v<T, std::complex<double>>) cblas_zgemm(CblasColMajor, CblasNoTrans, tb, m, n, k, &minus, a, lda, b, ldb, &one, c, ldc);
        else cblas_cgemm(CblasColMajor, CblasNoTrans, tb, m, n, k, &minus, a, lda, b, ldb, &one, c, ldc);
    }
}

// B := B * inv(op(F)) for the column-major nrhs x n matrix B and the triangle of F (n x n), with
// Ctrl-C between blocks (one ?trsm of inv at n = 11,000 ran 11 s past Ctrl-C). A large solve runs
// as block substitution along the triangle: per block of 512 columns of B, a ?trsm on the
// diagonal block (all of B's rows) and a ?gemm that takes it out of the columns still to solve.
// Panels of B's rows (they were: 256 at n = 9,000) starve OpenBLAS, whose right-sided ?trsm
// divides its work over the rows: 27 GFLOP/s against 200 on all of them, and solve / inv ran
// 3.2x NumPy at n = 9,000. The ?gemm updates run at the machine's full rate.
template <typename T>
void trsm_right(CBLAS_UPLO uplo, CBLAS_TRANSPOSE trans, CBLAS_DIAG diag, int nrhs, int n, const T* f, T* b) {
    constexpr bool cplx = !std::is_floating_point_v<T>;
    const double flops = double(nrhs) * double(n) * double(n) * (cplx ? 4.0 : 1.0);
    constexpr int nb = 512;
    if (flops < 2e10 || n <= 2 * nb) {
        trsm_call<T>(uplo, trans, diag, nrhs, n, f, n, b, nrhs);
        return;
    }
    // op(F) upper: X T = B solves block by block forwards; lower: backwards.
    const bool upper = (uplo == CblasUpper) == (trans == CblasNoTrans);
    // The update's columns in chunks of about 10^11 flops (a quarter of a second here).
    const int chunk = std::max(1024, static_cast<int>(1e11 / (2.0 * nrhs * nb * (cplx ? 4.0 : 1.0))));
    const int blocks = (n + nb - 1) / nb;
    for (int s = 0; s < blocks; ++s) {
        const int j = upper ? s : blocks - 1 - s;
        const int j0 = j * nb, w = std::min(nb, n - j0);
        if (s) core::long_run_check_interrupt();
        T* xj = b + static_cast<size_t>(j0) * nrhs;
        trsm_call<T>(uplo, trans, diag, nrhs, w, f + static_cast<size_t>(j0) * n + j0, n, xj, nrhs);
        // The columns still to solve: after the block (upper) or before it (lower).
        const int k0 = upper ? j0 + w : 0, k1 = upper ? n : j0;
        for (int c0 = k0; c0 < k1; c0 += chunk) {
            if (c0 != k0) core::long_run_check_interrupt();
            const int cw = std::min(chunk, k1 - c0);
            // T's block (rows j0.., columns c0..): F's at (j0, c0), or the transpose of F's at (c0, j0).
            const T* tb = trans == CblasNoTrans ? f + static_cast<size_t>(c0) * n + j0 : f + static_cast<size_t>(j0) * n + c0;
            gemm_subtract<T>(trans, nrhs, cw, w, xj, nrhs, tb, n, b + static_cast<size_t>(c0) * nrhs, nrhs);
        }
    }
}

template <typename T>
bool solve_dense(const MatrixBase& a, const MatrixBase& b, MatrixBase& x) {
    auto* A = dynamic_cast<const DenseMatrix<T>*>(&a);
    auto* B = dynamic_cast<const DenseMatrix<T>*>(&b);
    auto* X = dynamic_cast<DenseMatrix<T>*>(&x);
    if (!A || !B || !X) return false;
    // The contract: plain operands (no factor, transpose, window or conjugation), as the entry
    // writes them out; data() would silently misread anything else.
    if (!is_plain(a) || !is_plain(b)) throw std::logic_error("dense LAPACK kernel called with a view operand");
    debug_trace::set_last("cpu.solve.lu_trsm");
    const uint64_t n = a.rows(), nrhs = b.cols();
    // A in column-major (the LU overwrites it with its factors).
    require_ram("solve", 1.1 * static_cast<double>(n) * static_cast<double>(n + nrhs) * sizeof(T), false);
    std::vector<T> wa(n * n);
    {
        const T* ap = A->data();
        for (uint64_t i = 0; i < n; ++i)
            for (uint64_t j = 0; j < n; ++j) wa[j * n + i] = ap[i * n + j];
    }
    std::vector<lapack_int> ipiv(std::max<uint64_t>(n, 1));
    T* xp = X->data();
    std::copy(B->data(), B->data() + n * nrhs, xp);
    if (n == 0) return true;
    const lapack_int info = lu_columns<T>((lapack_int)n, wa.data(), ipiv.data());
    if (info > 0) throw pycauset::linalg_error("Singular matrix (zero pivot at " + std::to_string(info) + ")");
    if (nrhs == 0) return true;
    for (uint64_t j = 0; j < n; ++j) {  // B^T P: the interchanges in order, as columns of B^T (rows of X)
        const uint64_t p = static_cast<uint64_t>(ipiv[j] - 1);
        if (p != j) std::swap_ranges(xp + j * nrhs, xp + (j + 1) * nrhs, xp + p * nrhs);
    }
    trsm_right<T>(CblasLower, CblasTrans, CblasUnit, (int)nrhs, (int)n, wa.data(), xp);
    trsm_right<T>(CblasUpper, CblasTrans, CblasNonUnit, (int)nrhs, (int)n, wa.data(), xp);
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
    // writes them out; data() would silently misread anything else.
    if (!is_plain(a) || !is_plain(b)) throw std::logic_error("dense LAPACK kernel called with a view operand");
    debug_trace::set_last("cpu.lstsq.gelsd");
    const uint64_t m = a.rows(), n = a.cols(), k = b.cols();
    T* xp = X->data();
    std::fill(xp, xp + n * k, T(0));
    if (m == 0 || n == 0 || k == 0) return true;
    const uint64_t ldb = std::max(m, n);
    require_ram("lstsq", 2.0 * (static_cast<double>(m) * n + static_cast<double>(ldb) * k) * sizeof(T), false);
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
    const double lwork = double(M) * N * std::min(M, N) * (is_std_complex_v<T> ? 4.0 : 1.0);
    info = cpu::blocking(cpu::Work::Lstsq, lwork, [&]() -> lapack_int {
        if constexpr (std::is_same_v<T, double>) return LAPACKE_dgelsd(LAPACK_COL_MAJOR, M, N, K, ac.data(), M, bc.data(), LDB, s.data(), rcond, &rank);
        else if constexpr (std::is_same_v<T, float>) return LAPACKE_sgelsd(LAPACK_COL_MAJOR, M, N, K, ac.data(), M, bc.data(), LDB, s.data(), rcond, &rank);
        else if constexpr (std::is_same_v<T, std::complex<double>>) return LAPACKE_zgelsd(LAPACK_COL_MAJOR, M, N, K, ac.data(), M, bc.data(), LDB, s.data(), rcond, &rank);
        else return LAPACKE_cgelsd(LAPACK_COL_MAJOR, M, N, K, ac.data(), M, bc.data(), LDB, s.data(), rcond, &rank);
    });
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
// right-sided ?trsm (O(n^2) per right-hand side; it was the full LU). A zero
// on the diagonal is NumPy's singular-matrix error.
template <typename T>
bool solve_triangular_dense(const MatrixBase& a, const MatrixBase& b, MatrixBase& x, bool upper) {
    auto* A = dynamic_cast<const DenseMatrix<T>*>(&a);
    auto* B = dynamic_cast<const DenseMatrix<T>*>(&b);
    auto* X = dynamic_cast<DenseMatrix<T>*>(&x);
    if (!A || !B || !X) return false;
    // The contract: plain operands (no factor, transpose, window or conjugation), as the entry
    // writes them out; data() would silently misread anything else.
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
    trsm_right<T>(upper ? CblasLower : CblasUpper, CblasNoTrans, CblasNonUnit, (int)nrhs, (int)n, ap, xp);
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

// x + 0 for every real number of the upper triangle of a row-major n x n matrix of `parts` reals
// per element (1 real, 2 complex): -0.0 becomes +0.0, every other value (nan too) stays.
template <typename R>
static void plus_zero_upper(R* p, uint64_t n, uint64_t parts) {
    for (uint64_t i = 0; i < n; ++i) {
        R* row = p + i * n * parts;
        for (uint64_t k = i * parts; k < n * parts; ++k) row[k] += R(0);
    }
}

// ?trtri of the upper triangle of the row-major n x n block at `a` (leading dimension ld).
template <typename T>
lapack_int trtri_call(lapack_int n, T* a, lapack_int ld) {
    if constexpr (std::is_same_v<T, double>) return LAPACKE_dtrtri(LAPACK_ROW_MAJOR, 'U', 'N', n, a, ld);
    else if constexpr (std::is_same_v<T, float>) return LAPACKE_strtri(LAPACK_ROW_MAJOR, 'U', 'N', n, a, ld);
    else if constexpr (std::is_same_v<T, std::complex<double>>)
        return LAPACKE_ztrtri(LAPACK_ROW_MAJOR, 'U', 'N', n, reinterpret_cast<lapack_complex_double*>(a), ld);
    else return LAPACKE_ctrtri(LAPACK_ROW_MAJOR, 'U', 'N', n, reinterpret_cast<lapack_complex_float*>(a), ld);
}

// B := alpha op(T) B (left) or alpha B op(T) (right) for the upper triangle T, row-major ?trmm.
template <typename T>
void trmm_call(bool left, lapack_int m, lapack_int n, double alpha, const T* t, lapack_int ldt, T* b, lapack_int ldb) {
    const auto side = left ? CblasLeft : CblasRight;
    if constexpr (std::is_same_v<T, double>)
        cblas_dtrmm(CblasRowMajor, side, CblasUpper, CblasNoTrans, CblasNonUnit, m, n, alpha, t, ldt, b, ldb);
    else if constexpr (std::is_same_v<T, float>)
        cblas_strmm(CblasRowMajor, side, CblasUpper, CblasNoTrans, CblasNonUnit, m, n, static_cast<float>(alpha), t, ldt, b, ldb);
    else {
        const T al(static_cast<typename T::value_type>(alpha));
        if constexpr (std::is_same_v<T, std::complex<double>>)
            cblas_ztrmm(CblasRowMajor, side, CblasUpper, CblasNoTrans, CblasNonUnit, m, n, &al, t, ldt, b, ldb);
        else
            cblas_ctrmm(CblasRowMajor, side, CblasUpper, CblasNoTrans, CblasNonUnit, m, n, &al, t, ldt, b, ldb);
    }
}

// The upper triangle's inverse in place, by blocks: inv [[A, B], [0, D]] is
// [[inv A, -inv A B inv D], [0, inv D]]: ?trtri below 1024, the corner's two ?trmm in panels with
// Ctrl-C between them (one ?trtri of an n = 11,000 matrix ran 12 s past Ctrl-C). The same n^3 / 3
// work as ?trtri. Returns ?trtri's info: the 1-based index of a zero on the diagonal, or 0.
template <typename T>
lapack_int trtri_blocked(lapack_int n, T* a, lapack_int ld) {
    if (n <= 1024) return trtri_call<T>(n, a, ld);
    const lapack_int n1 = n / 2, n2 = n - n1;
    T* A = a;
    T* B = a + n1;
    T* D = a + static_cast<size_t>(n1) * ld + n1;
    lapack_int info = trtri_blocked<T>(n1, A, ld);
    if (info) return info;
    core::long_run_check_interrupt();
    info = trtri_blocked<T>(n2, D, ld);
    if (info) return info + n1;
    // Panels of about 2 x 10^10 flops (a tenth of a second here), 256 wide or more.
    auto panel = [](double per_unit, lapack_int count) {
        return std::clamp<lapack_int>(static_cast<lapack_int>(2e10 / std::max(per_unit, 1.0)), 256, std::max<lapack_int>(count, 256));
    };
    const lapack_int cw = panel(double(n1) * n1, n2);  // B := inv(A) B, B's columns independent
    for (lapack_int c0 = 0; c0 < n2; c0 += cw) {
        core::long_run_check_interrupt();
        trmm_call<T>(true, n1, std::min(cw, n2 - c0), 1.0, A, ld, B + c0, ld);
    }
    const lapack_int rh = panel(double(n2) * n2, n1);  // B := -B inv(D), B's rows independent
    for (lapack_int r0 = 0; r0 < n1; r0 += rh) {
        core::long_run_check_interrupt();
        trmm_call<T>(false, std::min(rh, n1 - r0), n2, -1.0, D, ld, B + static_cast<size_t>(r0) * ld, ld);
    }
    return 0;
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
    const bool cplx = is_complex_dtype(a.get_data_type());
    // A step of the operation that checks for Ctrl-C itself (trtri_blocked's panels).
    core::begin_blocking_step(cpu::estimate_seconds(cpu::Work::Triangular, double(n) * n * n * (cplx ? 4.0 : 1.0)), true);
    if (auto* d = dynamic_cast<DenseMatrix<double>*>(&a)) info = trtri_blocked<double>(ln, d->data(), ln);
    else if (auto* f = dynamic_cast<DenseMatrix<float>*>(&a)) info = trtri_blocked<float>(ln, f->data(), ln);
    else if (auto* z = dynamic_cast<DenseMatrix<std::complex<double>>*>(&a)) info = trtri_blocked<std::complex<double>>(ln, z->data(), ln);
    else if (auto* c = dynamic_cast<DenseMatrix<std::complex<float>>*>(&a)) info = trtri_blocked<std::complex<float>>(ln, c->data(), ln);
    else throw std::logic_error("triangular_inverse: float32/float64/complex64/complex128 only");
    if (info > 0) throw pycauset::linalg_error("Singular matrix");
    if (info < 0) throw std::logic_error("triangular_inverse: LAPACK rejected argument " + std::to_string(-info));
    // ?trtri negates exact zeros (-0.0 where NumPy's inverse has 0.0), and its threaded blocking
    // negates other ones than its serial code (inv(I - C), n = 200: 18,120 on 1 thread, 11,910 on
    // 2; VERIFY 106). Adding +0.0 to each real part makes every zero +0.0 and changes nothing else.
    if (auto* d = dynamic_cast<DenseMatrix<double>*>(&a)) plus_zero_upper(d->data(), n, 1);
    else if (auto* f = dynamic_cast<DenseMatrix<float>*>(&a)) plus_zero_upper(f->data(), n, 1);
    else if (auto* z = dynamic_cast<DenseMatrix<std::complex<double>>*>(&a)) plus_zero_upper(reinterpret_cast<double*>(z->data()), n, 2);
    else if (auto* c = dynamic_cast<DenseMatrix<std::complex<float>>*>(&a)) plus_zero_upper(reinterpret_cast<float*>(c->data()), n, 2);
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
