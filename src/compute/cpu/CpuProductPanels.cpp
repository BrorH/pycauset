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
#include "CpuKernelsCommon.hpp"  // (packed_product)

#include <algorithm>
#include <limits>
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

// A packed A (a triangle or the real symmetric family, its storage read in T: cpu_detail::
// packed_product) times B: the stored rows read once for up to 16 columns, B's columns in groups
// of 16, 8, 4 and 1 (the kernel's widths). The row blocks of `panels` read a packed kind's full
// logical rows, its lower half from the stored columns: S @ X4 of a packed file past the memory
// read it 4.6 times (catalog 573). False (nothing written) outside the kernel's contract.
template <typename T>
bool packed_columns(const MatrixBase& a, const MatrixBase& b, T* out) {
    const uint64_t n = a.rows(), w = b.cols();
    const Structure st = a.get_structure();
    if (st == Structure::DENSE || st == Structure::DIAGONAL || n != a.cols() || a.is_subview() || w == 0) return false;
    std::vector<T> xb(n * w);
    read_rows(b, 0, n, xb.data());
    std::vector<T> xg, yg;
    for (uint64_t c0 = 0; c0 < w;) {
        const uint64_t left = w - c0, g = left >= 16 ? 16 : left >= 8 ? 8 : left >= 4 ? 4 : 1;
        xg.resize(n * g), yg.resize(n * g);
        for (uint64_t i = 0; i < n; ++i) std::copy(xb.begin() + i * w + c0, xb.begin() + i * w + c0 + g, xg.begin() + i * g);
        if (!cpu_detail::packed_product<T>(a, xg.data(), g, yg.data())) {
            if (c0 == 0) return false;
            throw std::logic_error("packed_columns: the packed kernel declined a later group");
        }
        for (uint64_t i = 0; i < n; ++i) std::copy(yg.begin() + i * g, yg.begin() + (i + 1) * g, out + i * w + c0);
        c0 += g;
    }
    return true;
}
}  // namespace

// Kernel contract: a and b any classes and views whose values are integers (integer or bool
// dtypes), |a| <= A and |b| <= B (the value bounds, exact integers); result a DenseMatrix<R> of an
// integer dtype, a.rows() x b.cols(), plain, that holds every partial sum (k A B within R).
// False (nothing written) when ab leaves no exact panel of a useful size: k-panels of at least
// 256 terms (or all k) in float or double. Then the caller's exact kernels decide.
bool cpu::int_product_panels(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, int128 A, int128 B) {
    const uint64_t k = a.cols();
    if (k == 0 || b.rows() != k || result.rows() != a.rows() || result.cols() != b.cols() || result.is_subview() ||
        result.is_transposed() || result.get_structure() != Structure::DENSE)
        return false;
    // A panel of kc terms is exact in float (double) when kc A B <= 2^24 (2^53): every product and
    // partial sum is an integer the format holds, and so is every operand value (|a| <= A <= A B
    // for a nonzero B). In integers: A B formed in double rounded 2^53 + 1 down to 2^53, which
    // passed ([[321]] @ [[(2^53 + 1) / 321]] gave 2^53), and an operand past 2^53 is not exact in
    // double at all. A zero bound: every product is 0, any panel is exact.
    constexpr int128 kTwo24 = int128(1) << 24, kTwo53 = int128(1) << 53;
    if (A > kTwo53 && B != 0) return false;
    if (B > kTwo53 && A != 0) return false;
    const int128 ab = A * B;  // (each at most 2^53 here, or the other 0: no overflow)
    const uint64_t big = std::numeric_limits<uint64_t>::max();
    const uint64_t single = ab > 0 ? static_cast<uint64_t>(kTwo24 / ab) : big;
    const uint64_t dbl = ab > 0 ? static_cast<uint64_t>(kTwo53 / ab) : big;
    const uint64_t need = std::min<uint64_t>(k, 256);
    const bool f32 = single >= need, f64 = !f32 && dbl >= need;
    if (!f32 && !f64) return false;
    bool done = false;
    visit_dtype(result.get_data_type(), [&](auto tag) {
        using R = typename decltype(tag)::type;
        if constexpr (rules::Rules<R>::is_int) {
            auto& c = cls::expect<DenseMatrix<R>>(result);
            R* out = c.data();
            ParallelFor(0, c.rows(), [&](size_t i) { std::fill(out + i * c.cols(), out + (i + 1) * c.cols(), R(0)); });
            const uint64_t kc = std::min<uint64_t>(f32 ? single : dbl, k);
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
    int done = 0;  // (2: the packed kernel)
    visit_dtype(result.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            auto& c = cls::expect<DenseMatrix<T>>(result);
            T* out = c.data();
            ParallelFor(0, c.rows(), [&](size_t i) { std::fill(out + i * c.cols(), out + (i + 1) * c.cols(), T(0)); });
            bool packed = false;
            if constexpr (rules::Rules<T>::is_real) packed = packed_columns<T>(a, b, out);
            if (!packed && a.cols() > 0) panels<T>(a, b, out, a.cols());
            c.set_scalar(1.0);
            done = packed ? 2 : 1;
        }
    });
    if (!done) throw std::logic_error("product_panels: a BLAS result dtype");
    debug_trace::set_last(done == 2 ? "cpu.matmul.packed_columns" : "cpu.matmul.panels");
}

}  // namespace pycauset
