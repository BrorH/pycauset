// CPU kernel: products as GEMM panels read through the shared reader (cpu::int_product_panels,
// cpu::product_panels).
//
// An integer-valued float sum is exact while every partial sum is below 2^24 (float) or 2^53
// (double) in magnitude, in any order. With |a| <= A and |b| <= B, a k-panel of kc terms keeps
// every partial sum within kc A B, so a panel of kc <= 2^24 / (A B) terms is one exact ?sgemm
// (int8 data: kc 1040; 0 / 1 data: 2^24), and the panels' sums add exactly in the integer
// result. Operands are read a panel at a time in the float type through the shared reader (every
// class, dtype and view), never written out whole: the memory is the result and a few panels.
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h>
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "../ooc/Panels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace pycauset {

namespace {
using ooc::kPanelBytes;  // each buffer at most a panel (a few panels besides the result)

template <typename F, typename R>
void panels(const MatrixBase& a, const MatrixBase& b, R* out, uint64_t kc) {
    const uint64_t m = a.rows(), k = a.cols(), n = b.cols();
    // B's k-panel (kw x n), A's row block (mh x kw) and its product (mh x n), each within the budget.
    const uint64_t row_cap = std::max<uint64_t>(1, kPanelBytes / sizeof(F) / std::max<uint64_t>(n, 1));
    kc = std::clamp<uint64_t>(std::min(kc, row_cap), 1, k);
    const uint64_t mh = std::clamp<uint64_t>(std::min(row_cap, kPanelBytes / sizeof(F) / kc), 1, m);
    const bool whole_rows = a.get_structure() != Structure::DENSE && kc < k;
    const core::PoolScratch<F> bp(kc * n), ap(mh * kc), cp(mh * n), arows(whole_rows ? mh * k : 1);
    const auto started = std::chrono::steady_clock::now();
    bool reported = false;
    const uint64_t steps = ((k + kc - 1) / kc) * ((m + mh - 1) / mh);
    uint64_t done = 0;
    for (uint64_t k0 = 0; k0 < k; k0 += kc) {
        const uint64_t k1 = std::min(k, k0 + kc), kw = k1 - k0;
        read_rows(b, k0, k1, bp.get());
        for (uint64_t i0 = 0; i0 < m; i0 += mh) {
            const uint64_t i1 = std::min(m, i0 + mh), ih = i1 - i0;
            ooc::read_block(a, i0, i1, k0, k1, ap.get(), arows.get());
            blas::gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<blas_int>(ih), static_cast<blas_int>(n),
                       static_cast<blas_int>(kw), F(1), ap.get(), static_cast<blas_int>(kw), bp.get(),
                       static_cast<blas_int>(n), F(0), cp.get(), static_cast<blas_int>(n));
            const F* c = cp.get();
            R* o = out + i0 * n;
            ParallelFor(0, ih, [&](size_t i) {
                for (uint64_t j = 0; j < n; ++j) o[i * n + j] += static_cast<R>(c[i * n + j]);
            });
            core::long_run_tick(std::chrono::steady_clock::now(), ++done, steps, started, reported);
        }
    }
    if (reported) core::long_run_finish(started);
}
}  // namespace

// Kernel contract: a and b any classes and views whose values are integers (integer or bool
// dtypes), |a| <= A and |b| <= B with ab = A B (the value bounds); result a DenseMatrix<R> of an
// integer dtype, a.rows() x b.cols(), plain, that holds every partial sum (k A B within R).
// False (nothing written) when ab leaves no exact panel of a useful size: k-panels of at least
// 256 terms (or all k) in float or double. Then the caller's exact kernels decide.
bool cpu::int_product_panels(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, double ab) {
    const uint64_t k = a.cols();
    if (k == 0 || b.rows() != k || result.rows() != a.rows() || result.cols() != b.cols() || result.is_subview() ||
        result.is_transposed() || result.get_structure() != Structure::DENSE)
        return false;
    const double single = ab > 0 ? std::floor(16777216.0 / ab) : 1e300;
    const double dbl = ab > 0 ? std::floor(9007199254740992.0 / ab) : 1e300;
    const double need = std::min<double>(static_cast<double>(k), 256.0);
    const bool f32 = single >= need, f64 = !f32 && dbl >= need;
    if (!f32 && !f64) return false;
    bool done = false;
    visit_dtype(result.get_data_type(), [&](auto tag) {
        using R = typename decltype(tag)::type;
        if constexpr (rules::Rules<R>::is_int) {
            auto& c = cls::expect<DenseMatrix<R>>(result);
            R* out = c.data();
            ParallelFor(0, c.rows(), [&](size_t i) { std::fill(out + i * c.cols(), out + (i + 1) * c.cols(), R(0)); });
            const uint64_t kc = static_cast<uint64_t>(std::min<double>(f32 ? single : dbl, static_cast<double>(k)));
            if (f32) panels<float>(a, b, out, kc);
            else panels<double>(a, b, out, kc);
            c.set_scalar(1.0);
            done = true;
        }
    });
    if (done) debug_trace::set_last(f32 ? "cpu.matmul.int_panels_f32" : "cpu.matmul.int_panels_f64");
    return done;
}

// Kernel contract: a and b any classes, dtypes and views; result a plain DenseMatrix<T> of a BLAS
// dtype, a.rows() x b.cols(). The operands are read in T, A a block of its rows at a time over
// the full K (B's k-panels when B is wide: a panel each), never written out whole; one ?gemm a
// block. For a thin product of an operand not stored in T (catalog 556: an int32 file times a
// float64 X of 4 columns was written out whole as float64, 16 GB, then read back): one pass.
void cpu::product_panels(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    if (b.rows() != a.cols() || result.rows() != a.rows() || result.cols() != b.cols() || result.is_subview() ||
        result.is_transposed() || result.get_structure() != Structure::DENSE)
        throw std::logic_error("product_panels: a plain dense result of a.rows() x b.cols()");
    bool done = false;
    visit_dtype(result.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            auto& c = cls::expect<DenseMatrix<T>>(result);
            T* out = c.data();
            ParallelFor(0, c.rows(), [&](size_t i) { std::fill(out + i * c.cols(), out + (i + 1) * c.cols(), T(0)); });
            if (a.cols() > 0) panels<T>(a, b, out, a.cols());
            c.set_scalar(1.0);
            done = true;
        }
    });
    if (!done) throw std::logic_error("product_panels: a BLAS result dtype");
    debug_trace::set_last("cpu.matmul.panels");
}

}  // namespace pycauset
