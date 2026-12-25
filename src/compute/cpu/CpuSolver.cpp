// CPU kernels: dot and compute_k. Matrix-vector products: CpuSolverMatvec.cpp; the dense LAPACK
// solvers (svd, solve, lstsq, triangular solve and inverse, factorizations, eigen): CpuLinalg.cpp;
// matmul and the iterative eigen solvers: CpuMatmul.cpp and CpuIterative.cpp; element-wise
// + - * / in the zip family (math/ZipFamily.hpp).
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/compute/cpu/WorkEstimate.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "CpuKernelsCommon.hpp"

namespace pycauset {
using namespace cpu_detail;


// Contract: two plain dense float64 or float32 vectors, factor 1 (math's `dot`: views go through
// dot_views, every other dtype through its own kernels).
double cpu::dot(const VectorBase& a, const VectorBase& b) {
    const uint64_t n = a.size();
    if (b.size() != n) throw std::invalid_argument("Vector dimensions mismatch");
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || b.get_scalar() != std::complex<double>(1.0, 0.0))
        throw std::logic_error("dot: vectors with a view factor go through dot_views");
    // Fixed blocks of one BLAS ?dot each, combined in block order, so the result does not depend
    // on the thread count (BLAS ddot splits across its own threads) and no length goes through an
    // int (BLAS lengths: a dot of 2^31 elements gave 0). OpenBLAS runs a ?dot of at most 10,000
    // elements on one thread: 8,192-element blocks are deterministic, the pool runs them, and
    // BLAS has the AVX2 / FMA kernels.
    auto dense_dot = [&](const auto* x, const auto* y) -> double {
        constexpr uint64_t kBlock = 8192;
        const uint64_t blocks = (n + kBlock - 1) / kBlock;
        std::vector<double> part(blocks, 0.0);
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t lo = static_cast<uint64_t>(blk) * kBlock, hi = std::min(n, lo + kBlock);
            const int len = static_cast<int>(hi - lo);
            part[blk] = blas::dot_double(len, x + lo, 1, y + lo, 1);
        });
        double sum = 0.0;
        for (double q : part) sum += q;
        return sum;
    };
    if (const double *x = cls::data<double>(a), *y = cls::data<double>(b); x && y) {
        debug_trace::set_last("cpu.dot.f64");
        return dense_dot(x, y);
    }
    if (const float *x = cls::data<float>(a), *y = cls::data<float>(b); x && y) {
        debug_trace::set_last("cpu.dot.f32");
        return dense_dot(x, y);
    }
    throw std::logic_error("dot: plain dense float64 / float32 vectors only");
}

std::unique_ptr<TriangularMatrix<double>> cpu::compute_k_matrix(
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

    const access::Layout Lc = access::layout_of(C), Lk = access::layout_of(*K);

    // K = C (aI + C)^-1 = I - a (aI + C)^-1 (C commutes with aI + C), so K's strict upper part is
    // -a times that of the inverse: one LAPACK ?trtri on the dense aI + C.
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
        double* const m = mm->data(PYCAUSET_RAW);
        ParallelFor(0, n, [&](size_t i) {
            double* r = m + i * n;
            r[i] = a;  // below the diagonal is not read
            const uint64_t* w = reinterpret_cast<const uint64_t*>(Lc.stored_row(i).ptr);
            for (uint64_t b = 0; b + i + 1 < n; ++b) r[i + 1 + b] = ((w[b / 64] >> (b % 64)) & 1u) ? 1.0 : 0.0;
        });
        debug_trace::set_last("cpu.compute_k.trtri");
        const lapack_int ln = static_cast<lapack_int>(n);
        // A blocking step (seconds at n = 16,000): Ctrl-C noticed and the progress line drawn.
        const lapack_int info = cpu::blocking(cpu::Work::Triangular, blas::units<double>(blas::cost::trtri(ln)),
                                              [&] { return blas::trtri(LAPACK_ROW_MAJOR, 'U', 'N', ln, m, ln); });
        if (info != 0) throw std::logic_error("compute_k: ?trtri failed (" + std::to_string(info) + ")");
        ParallelFor(0, n, [&](size_t i) {
            double* k = reinterpret_cast<double*>(Lk.writable_row(i, PYCAUSET_RAW));
            const double* r = m + i * n;
            for (uint64_t j = i + 1; j < n; ++j) k[j - i - 1] = -a * r[j];
        });
        return K;
    }

    ParallelFor(0, n, [&](size_t j) {
        std::vector<double> col_j(j + 1, 0.0);

        for (int64_t i = static_cast<int64_t>(j) - 1; i >= 0; --i) {
            double sum = 0.0;

            const uint64_t* row_ptr = reinterpret_cast<const uint64_t*>(Lc.stored_row(static_cast<uint64_t>(i)).ptr);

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

            const uint64_t k_col_idx = j - (static_cast<uint64_t>(i) + 1);
            double* k_row_ptr = reinterpret_cast<double*>(Lk.writable_row(static_cast<uint64_t>(i), PYCAUSET_RAW));
            k_row_ptr[k_col_idx] = val;
        }
    });

    return K;
}

} // namespace pycauset
