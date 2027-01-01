// CPU kernels: dot and compute_k. Matrix-vector products: CpuSolverMatvec.cpp; the dense LAPACK
// solvers (svd, solve, lstsq, triangular solve and inverse, factorizations, eigen): CpuLinalg.cpp;
// matmul and the iterative eigen solvers: CpuMatmul.cpp and CpuIterative.cpp; element-wise
// + - * / in the zip family (math/ZipFamily.hpp).
#include "pycauset/math/RawRows.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/compute/cpu/WorkEstimate.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include <algorithm>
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
            part[blk] = blas::dot_double(len, core::as_it_lies(core::Lies::DotBlocks, x + lo), 1, core::as_it_lies(core::Lies::DotBlocks, y + lo), 1);
        });
        double sum = 0.0;
        for (double q : part) sum += q;
        return sum;
    };
    if (const double *x = cls::data<double>(a, PYCAUSET_READ), *y = cls::data<double>(b, PYCAUSET_READ); x && y) {
        debug_trace::set_last("cpu.dot.f64");
        return dense_dot(x, y);
    }
    if (const float *x = cls::data<float>(a, PYCAUSET_READ), *y = cls::data<float>(b, PYCAUSET_READ); x && y) {
        debug_trace::set_last("cpu.dot.f32");
        return dense_dot(x, y);
    }
    throw std::logic_error("dot: plain dense float64 / float32 vectors only");
}

std::unique_ptr<MatrixBase> cpu::compute_k_matrix(const TriangularMatrix<bool>& C, double a) {
    debug_trace::set_last("cpu.compute_k.bit_triangular");
    if (C.has_diagonal()) {
        throw std::invalid_argument("compute_k_matrix expects a causal (strictly upper triangular) matrix");
    }

    const uint64_t n = C.rows();
    // Scratch as storage (placed by the plan, RAM or a file; Adding Operations §7), its part below the diagonal
    // never read. The back substitution below where it would pass 2 GiB, for n < 64, and for a = 0 or
    // non-finite (pc.compute_k raises for a = 0 before this).
    const bool dense = n >= 64 && a != 0.0 && std::isfinite(a) && 8.0 * double(n) * double(n) <= double(uint64_t{1} << 31) &&
                       n <= static_cast<uint64_t>(std::numeric_limits<int>::max());
    const MatrixBase* in[] = {&C};
    EntryCost cost(in);
    const core::StoreId k_id = cost.returned("K", core::Shape::of<double>(n, n, Structure::TRIANGULAR), core::How::Placed);
    const core::StoreId m_id = dense ? cost.temp("aI + C", core::Shape::of<double>(n, n), core::How::Once) : core::StoreId{};
    core::Plan plan = entry_plan(cost);
    auto K = plan.make(k_id);
    const access::Layout Lc = access::layout_of(C);

    // K = C (aI + C)^-1 = I - a (aI + C)^-1 (C commutes with aI + C), so K's strict upper part is
    // -a times that of the inverse: one LAPACK ?trtri on the dense aI + C.
    if (dense) {
        const auto mm = plan.make(m_id);
        double* const m = cls::expect<DenseMatrix<double>>(*mm).data(PYCAUSET_RAW);
        ParallelFor(0, n, [&](size_t i) {
            double* r = m + i * n;
            r[i] = a;  // below the diagonal is not read
            const uint64_t* w = reinterpret_cast<const uint64_t*>(Lc.stored_row(i).ptr);
            select_words(w, 0, n - i - 1, 0.0, 1.0, r + i + 1);
        });
        debug_trace::set_last("cpu.compute_k.trtri");
        const lapack_int ln = static_cast<lapack_int>(n);
        // A blocking step (seconds at n = 16,000): Ctrl-C noticed and the progress line drawn.
        const lapack_int info = cpu::blocking(cpu::Work::Triangular, blas::units<double>(blas::cost::trtri(ln)),
                                              [&] { return blas::trtri(LAPACK_ROW_MAJOR, 'U', 'N', ln, core::as_it_lies(core::Lies::CausalPropagator, m), ln); });
        if (info != 0) throw std::logic_error("compute_k: ?trtri failed (" + std::to_string(info) + ")");
        io::write_each_row<double>(*K, n, [&](uint64_t i, double* k) {
            const double* r = m + i * n;
            for (uint64_t j = i + 1; j < n; ++j) k[j - i - 1] = -a * r[j];
        });
        return K;
    }

    const access::Layout Lk = access::layout_of(cls::expect<TriangularMatrix<double>>(*K));
    ParallelFor(0, n, [&](size_t j) {
        std::vector<double> col_j(j + 1, 0.0);

        for (int64_t i = static_cast<int64_t>(j) - 1; i >= 0; --i) {
            double sum = 0.0;

            const uint64_t* row_ptr = reinterpret_cast<const uint64_t*>(Lc.stored_row(static_cast<uint64_t>(i)).ptr);

            if (j > static_cast<uint64_t>(i) + 1) {
                const uint64_t first = static_cast<uint64_t>(i) + 1;
                for_each_bit(row_ptr, j - first, [&](uint64_t b) { sum += col_j[first + b]; });
            }

            const bool c_ij = bit_at(row_ptr, j - (static_cast<uint64_t>(i) + 1));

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
