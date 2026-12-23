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
#include "pycauset/core/Stored.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "../ooc/Panels.hpp"
#include "CpuKernelsCommon.hpp"  // (packed_product)

#include <algorithm>
#include <limits>
#include <optional>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace pycauset {

namespace {
using ooc::kPanelBytes;  // each buffer at most a panel (a few panels besides the result)
// The panels' least working memory, held whatever the plan grants (route()): 16 MB, k-panels and
// row blocks of about 330 at n = 6,000 in float (?gemm at speed, B read 18 times).
constexpr uint64_t kLeastBytes = uint64_t{16} << 20;

// The result is written through the stored-data object (core/Stored.hpp) in bands of its rows: a
// band's k-panels add into the band's own bytes (the storage's in RAM, the sink's stripes past the
// memory), and the band is put once, complete. Swept once per k-panel, the whole result was held
// (memory review F11). A band is whole row blocks of A (the same blocks, so the same GEMM calls
// and the same sums in the same order: bits unchanged), as many as the band's claim on the budget
// grants the writer's held rows (Stored::held_rows), from one row block up to kBandBytes of the
// result; B's k-panels are read again for each band (a result past the grant only). The band's
// rows stay pinned in the sink's stripes until they are put: the claim counts them in its bound.
constexpr uint64_t kBandBytes = uint64_t{256} << 20;

// The four panel buffers of `panels` for a k-panel of kc terms and a row block of mh rows, in
// elements of F: B's k-panel (kc x n), A's row block (mh x kc) and its product (mh x n), and A's
// whole rows (mh x k) when A's columns are not read through a window and kc < k.
struct Sizes {
    uint64_t kc, mh;
};
uint64_t elems(const MatrixBase& a, uint64_t n, Sizes s) {
    const uint64_t k = a.cols();
    const bool whole_rows = !cls::typed_window(a) && s.kc < k;
    return s.kc * n + s.mh * s.kc + s.mh * n + (whole_rows ? s.mh * k : 1);
}

// The panels for `work` bytes of working memory (the entry's plan: Plan::working, at least
// kLeastBytes): each buffer at most a panel (kPanelBytes), the k-panel at most `kc_max` terms (the
// exact panel's, or all k). Where the sums are exact in any panels (`exact`: the integer product),
// past `work` the k-panel and the row block are shorter by one factor, down to one term and one
// row. A float product's panels are a function of the shape alone: its k-panels are its sums'
// order, and OpenBLAS splits a call among threads and edge kernels by its shape (a shorter row
// block changes last bits; Out of Core.md): values never depend on the plan. Its plan claims them.
Sizes sizes(const MatrixBase& a, const MatrixBase& b, uint64_t f, uint64_t kc_max, bool exact, uint64_t work) {
    const uint64_t m = std::max<uint64_t>(a.rows(), 1), k = std::max<uint64_t>(a.cols(), 1), n = std::max<uint64_t>(b.cols(), 1);
    const uint64_t row_cap = std::max<uint64_t>(1, kPanelBytes / f / n);
    Sizes s;
    s.kc = std::clamp<uint64_t>(std::min(kc_max, row_cap), 1, k);
    s.mh = std::clamp<uint64_t>(std::min(row_cap, kPanelBytes / f / s.kc), 1, m);
    const uint64_t have = work / f, need = elems(a, n, s);
    if (!exact || need <= have) return s;
    // elems(t kc, t mh) <= q t^2 + l t: the largest t in (0, 1) within `work`.
    const double q = double(s.kc) * double(s.mh), l = double(need) - q;
    const double t = (-l + std::sqrt(l * l + 4 * q * double(have))) / (2 * q);
    s.kc = std::max<uint64_t>(1, static_cast<uint64_t>(double(s.kc) * t));
    s.mh = std::max<uint64_t>(1, static_cast<uint64_t>(double(s.mh) * t));
    return s;
}

// The panel product's route for the entry's plan (cpu::int_panel_route, cpu::panel_route): its
// buffers wanted a panel each. Its least is kLeastBytes of them, held whatever the plan grants (as
// the bands' first 64 MB, math/Access.hpp, and the writer's least band, Stored::held_rows): one
// row each was the least a plan could claim, and with no room (a 300 MB cgroup holding A and B)
// it granted none: 6,000 x 6,037 one-row ?gemm calls, 10 minutes for 2 s of work.
core::Route route(const MatrixBase& a, const MatrixBase& b, uint64_t f, uint64_t kc_max, bool exact) {
    const uint64_t n = std::max<uint64_t>(b.cols(), 1);
    core::Route r;
    r.name = "ram.panels";
    r.work_want = f * elems(a, n, sizes(a, b, f, kc_max, exact, std::numeric_limits<uint64_t>::max()));
    return r;
}

// The result is written through the stored-data object (core/Stored.hpp) in bands of its rows: a
// band's k-panels add into the band's own bytes (the storage's in RAM, the sink's stripes past the
// memory), and the band is put once, complete. Swept once per k-panel, the whole result was held
// (memory review F11). A band is whole row blocks of A (the same blocks, so the same GEMM calls
// and the same sums in the same order: bits unchanged), as many as the band's claim on the budget
// grants the writer's held rows (Stored::held_rows), from one row block up to kBandBytes of the
// result; B's k-panels are read again for each band (a result past the grant only). The band's
// rows stay pinned in the sink's stripes until they are put: the claim counts them in its bound.
constexpr uint64_t kBandBytes = uint64_t{256} << 20;

template <typename F, typename R>
void panels(const MatrixBase& a, const MatrixBase& b, io::Stored& res, uint64_t kc_max, uint64_t work) {
    const uint64_t m = a.rows(), k = a.cols(), n = b.cols();
    const Sizes sz = sizes(a, b, sizeof(F), kc_max, rules::Rules<R>::is_int, std::max(work, kLeastBytes));
    const uint64_t kc = sz.kc, mh = sz.mh;
    const uint64_t row = std::max<uint64_t>(n * sizeof(R), 1);
    const access::Bands claimed = res.held_rows(row, mh, std::min(m, std::max(mh, kBandBytes / row)));
    const uint64_t band = mh * std::max<uint64_t>(1, claimed.rows / mh);
    const bool whole_rows = !cls::typed_window(a) && kc < k;
    const core::PoolScratch<F> bp(kc * n), ap(mh * kc), cp(mh * n), arows(whole_rows ? mh * k : 1);
    std::vector<R*> held(std::min(band, m));  // the band's rows, where the writer put them
    auto out = res.rows<R>();
    const auto started = std::chrono::steady_clock::now();
    bool reported = false;
    const uint64_t steps = ((k + kc - 1) / kc) * ((m + mh - 1) / mh);
    uint64_t done = 0;
    for (uint64_t b0 = 0; b0 < m; b0 += band) {
        const uint64_t b1 = std::min(m, b0 + band);
        ParallelFor(0, b1 - b0, [&](size_t i) {
            held[i] = out.span(b0 + i, n);
            std::fill(held[i], held[i] + n, R(0));
        });
        for (uint64_t k0 = 0; k0 < k; k0 += kc) {
            const uint64_t k1 = std::min(k, k0 + kc), kw = k1 - k0;
            read_rows(b, k0, k1, bp.get());
            for (uint64_t i0 = b0; i0 < b1; i0 += mh) {
                const uint64_t i1 = std::min(b1, i0 + mh), ih = i1 - i0;
                ooc::read_block(a, i0, i1, k0, k1, ap.get(), arows.get());
                blas::gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<blas_int>(ih), static_cast<blas_int>(n),
                           static_cast<blas_int>(kw), F(1), ap.get(), static_cast<blas_int>(kw), bp.get(),
                           static_cast<blas_int>(n), F(0), cp.get(), static_cast<blas_int>(n));
                const F* c = cp.get();
                R* const* o = held.data() + (i0 - b0);
                ParallelFor(0, ih, [&](size_t i) {
                    for (uint64_t j = 0; j < n; ++j) o[i][j] += static_cast<R>(c[i * n + j]);
                });
                core::long_run_tick(std::chrono::steady_clock::now(), ++done, steps, started, reported);
            }
        }
        ParallelFor(0, b1 - b0, [&](size_t i) { out.put_span(held[i], b0 + i, n); });
    }
    res.finish();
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

namespace {
// The exact panel of an integer product of k terms with |a| <= A and |b| <= B: a panel of kc terms
// is exact in float (double) when kc A B <= 2^24 (2^53): every product and partial sum is an
// integer the format holds, and so is every operand value (|a| <= A <= A B for a nonzero B). In
// integers: A B formed in double rounded 2^53 + 1 down to 2^53, which passed ([[321]] @
// [[(2^53 + 1) / 321]] gave 2^53), and an operand past 2^53 is not exact in double at all. A zero
// bound: every product is 0, any panel is exact. None when ab leaves no exact panel of a useful
// size: k-panels of at least 256 terms (or all k) in float or double.
struct Exact {
    bool f32;
    uint64_t kc;
};
std::optional<Exact> exact_panel(uint64_t k, int128 A, int128 B) {
    constexpr int128 kTwo24 = int128(1) << 24, kTwo53 = int128(1) << 53;
    if (k == 0 || (A > kTwo53 && B != 0) || (B > kTwo53 && A != 0)) return std::nullopt;
    const int128 ab = A * B;  // (each at most 2^53 here, or the other 0: no overflow)
    const uint64_t big = std::numeric_limits<uint64_t>::max();
    const uint64_t single = ab > 0 ? static_cast<uint64_t>(kTwo24 / ab) : big;
    const uint64_t dbl = ab > 0 ? static_cast<uint64_t>(kTwo53 / ab) : big;
    const uint64_t need = std::min<uint64_t>(k, 256);
    if (single >= need) return Exact{true, std::min(single, k)};
    if (dbl >= need) return Exact{false, std::min(dbl, k)};
    return std::nullopt;
}
}  // namespace

std::optional<core::Route> cpu::int_panel_route(const MatrixBase& a, const MatrixBase& b, int128 A, int128 B) {
    const auto e = exact_panel(a.cols(), A, B);
    if (!e) return std::nullopt;
    return route(a, b, e->f32 ? sizeof(float) : sizeof(double), e->kc, true);
}

core::Route cpu::panel_route(const MatrixBase& a, const MatrixBase& b, DataType t) {
    uint64_t f = 0;
    visit_dtype(t, [&](auto tag) {
        if constexpr (rules::is_blas_v<typename decltype(tag)::type>) f = sizeof(typename decltype(tag)::type);
    });
    if (!f) throw std::logic_error("panel_route: a BLAS dtype");
    return route(a, b, f, a.cols(), false);
}

// Kernel contract: a and b any classes and views whose values are integers (integer or bool
// dtypes), |a| <= A and |b| <= B (the value bounds, exact integers); result a DenseMatrix<R> of an
// integer dtype, a.rows() x b.cols(), plain, that holds every partial sum (k A B within R); `work`
// the bytes of the entry plan's route (int_panel_route; Plan::working). False (nothing written)
// outside exact_panel's panels. Then the caller's exact kernels decide.
bool cpu::int_product_panels(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, int128 A, int128 B,
                             uint64_t work) {
    const uint64_t k = a.cols();
    if (k == 0 || b.rows() != k || result.rows() != a.rows() || result.cols() != b.cols() || result.is_subview() ||
        result.is_transposed() || result.get_structure() != Structure::DENSE)
        return false;
    const auto e = exact_panel(k, A, B);
    if (!e) return false;
    bool done = false;
    visit_dtype(result.get_data_type(), [&](auto tag) {
        using R = typename decltype(tag)::type;
        if constexpr (rules::Rules<R>::is_int) {
            auto& c = cls::expect<DenseMatrix<R>>(result);
            io::Stored out(result, true);  // (the caller made it for this call: written whole, once)
            if (e->f32) panels<float, R>(a, b, out, e->kc, work);
            else panels<double, R>(a, b, out, e->kc, work);
            c.set_scalar(1.0);
            done = true;
        }
    });
    if (done) debug_trace::set_last(e->f32 ? "cpu.matmul.int_panels_f32" : "cpu.matmul.int_panels_f64");
    return done;
}

// Kernel contract: a and b any classes, dtypes and views; result a plain DenseMatrix<T> of a BLAS
// dtype, a.rows() x b.cols(). The operands are read in T, A a block of its rows at a time over
// the full K (B's k-panels when B is wide: a panel each), never written out whole; one ?gemm a
// block. For a thin product of an operand not stored in T (catalog 556: an int32 file times a
// float64 X of 4 columns was written out whole as float64, 16 GB, then read back): one pass.
// Its panels are the shape's alone (sizes()): the entry's plan (panel_route) claims them.
void cpu::product_panels(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    if (b.rows() != a.cols() || result.rows() != a.rows() || result.cols() != b.cols() || result.is_subview() ||
        result.is_transposed() || result.get_structure() != Structure::DENSE)
        throw std::logic_error("product_panels: a plain dense result of a.rows() x b.cols()");
    int done = 0;  // (2: the packed kernel)
    visit_dtype(result.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            auto& c = cls::expect<DenseMatrix<T>>(result);
            bool packed = false;
            if constexpr (rules::Rules<T>::is_real) packed = packed_columns<T>(a, b, c.data());
            if (!packed) {
                io::Stored out(result, false);  // (it may be an out= destination: the mapping, reported)
                panels<T, T>(a, b, out, a.cols(), 0);
            }
            c.set_scalar(1.0);
            done = packed ? 2 : 1;
        }
    });
    if (!done) throw std::logic_error("product_panels: a BLAS result dtype");
    debug_trace::set_last(done == 2 ? "cpu.matmul.packed_columns" : "cpu.matmul.panels");
}

}  // namespace pycauset
