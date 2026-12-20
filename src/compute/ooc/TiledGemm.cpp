// The tiled GEMM: see TiledGemm.hpp (memory plan §3.4.4, bug catalog 522).
#include <atomic>
#include "TiledGemm.hpp"

#include <algorithm>
#include <chrono>
#include <complex>
#include <vector>

#include "Panels.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/WriteBehind.hpp"

namespace pycauset::ooc {

namespace {
// One operand's strips along its op dimension (op(A)'s rows, op(B)'s columns): a contiguous
// operand's strip is a run of stored rows (K elements each), a strided one's the same columns
// of all K stored rows.
template <typename T>
struct Side {
    const T* p;
    blas_int ld;
    bool contiguous, file;

    const T* at(blas_int s0) const { return contiguous ? p + static_cast<size_t>(s0) * ld : p + s0; }
    // The strip [s0, s1) copied into `buf` in its stored layout, packed; its leading dimension.
    // A file's stored rows are let go after the copy unless they are read again.
    blas_int copy(blas_int s0, blas_int s1, blas_int K, T* buf, bool let_go) const {
        const blas_int w = s1 - s0;
        const blas_int rows = contiguous ? w : K, len = contiguous ? K : w;
        const T* src = at(s0);
        ParallelFor(0, static_cast<size_t>(rows), [&](size_t r) {
            std::copy_n(src + r * static_cast<size_t>(ld), len, buf + r * static_cast<size_t>(len));
        });
        if (let_go && file && contiguous) core::read_done(src, static_cast<size_t>(w) * ld * sizeof(T));
        return len;
    }
};

// A strip in memory: positions from `base`, `ld` its leading dimension.
template <typename T>
struct Strip {
    const T* p;
    blas_int ld, base;
    bool contiguous;
    const T* at(blas_int i) const { return contiguous ? p + static_cast<size_t>(i - base) * ld : p + (i - base); }
};
}  // namespace

namespace {
std::atomic<double> g_panel_flops{2e11};
}  // namespace

double gemm_panel_flops() { return g_panel_flops.load(std::memory_order_relaxed); }
double set_gemm_panel_flops(double flops) {
    return g_panel_flops.exchange(flops > 0 ? flops : 2e11, std::memory_order_relaxed);
}

template <typename T>
void tiled_gemm(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, blas_int M, blas_int N, blas_int K, const T* a, blas_int lda,
                const T* b, blas_int ldb, T* c, blas_int ldc, GemmFiles files, bool gram, GemmGrid grid, uint64_t work,
                bool add) {
    const bool a_rows = ta == CblasNoTrans || ta == CblasConjNoTrans;  // op(A)'s rows are A's stored rows
    const bool b_rows = tb == CblasNoTrans || tb == CblasConjNoTrans;
    const Side<T> A{a, lda, a_rows, files.a}, B{b, ldb, !b_rows, files.b};
    // Hold the operand whose strip is strided (read once); A when both are alike, and always for
    // a Gram product (its lower triangle is copied from the strips done before).
    const bool hold_a = gram || !A.contiguous || B.contiguous;
    const Side<T>& H = hold_a ? A : B;
    const Side<T>& S = hold_a ? B : A;
    const blas_int DH = hold_a ? M : N, DS = hold_a ? N : M;
    // Strips of whole blocks: op(A)'s in the grid's rows, op(B)'s in its columns.
    const TiledStrips strips = tiled_strips(DH, DS, static_cast<uint64_t>(K) * sizeof(T), hold_a ? grid.rows : grid.cols,
                                            hold_a ? grid.cols : grid.rows, work, S.contiguous);
    const blas_int wh = strips.held, ws = strips.streamed;
    const core::PoolScratch<T> hbuf(static_cast<size_t>(wh) * K), sbuf(S.contiguous ? 1 : static_cast<size_t>(ws) * K);

    const auto started = std::chrono::steady_clock::now();
    bool reported = false;
    const size_t total = static_cast<size_t>((DH + wh - 1) / wh) * static_cast<size_t>((DS + ws - 1) / ws);
    size_t done = 0;
    const bool tracked = core::write_behind_tracks(c);  // C is a file: its panels are reported
    for (blas_int h0 = 0; h0 < DH; h0 += wh) {
        const blas_int h1 = std::min(DH, h0 + wh);
        // (A Gram strip's rows are streamed next: not let go.)
        const Strip<T> held{hbuf.get(), H.copy(h0, h1, K, hbuf.get(), !gram), h0, H.contiguous};
        // The streamed strips: all of them, or a Gram product's from the held strip's first row.
        std::vector<uint64_t> starts;
        for (blas_int s = gram ? h0 : 0; s < DS; s += ws) starts.push_back(static_cast<uint64_t>(s));
        starts.push_back(static_cast<uint64_t>(DS));
        for_each_panel(
            starts, reinterpret_cast<const char*>(S.p), S.file && S.contiguous,
            [&](uint64_t i) { return i * static_cast<uint64_t>(S.ld) * sizeof(T); },
            [&](size_t, uint64_t u0, uint64_t u1) {
                const blas_int s0 = static_cast<blas_int>(u0), s1 = static_cast<blas_int>(u1);
                const blas_int sld = S.contiguous ? S.ld : S.copy(s0, s1, K, sbuf.get(), false);
                const Strip<T> streamed{S.contiguous ? S.at(s0) : sbuf.get(), sld, s0, S.contiguous};
                const Strip<T>& rs = hold_a ? held : streamed;  // op(A)'s rows
                const Strip<T>& cs = hold_a ? streamed : held;  // op(B)'s columns
                const blas_int r0 = hold_a ? h0 : s0, r1 = hold_a ? h1 : s1, c0 = hold_a ? s0 : h0, c1 = hold_a ? s1 : h1;
                for (blas_int p0 = r0; p0 < r1; p0 += grid.rows)
                    for (blas_int j0 = c0; j0 < c1; j0 += grid.cols)
                        gemm_block<T>(ta, tb, K, rs.at(p0), rs.ld, cs.at(j0), cs.ld, c, ldc, p0, std::min(r1, p0 + grid.rows),
                                      j0, std::min(c1, j0 + grid.cols), gram, T(add ? 1 : 0));
                // This panel of C for the dirty-data budget when C is a file (as the RAM route's).
                if (tracked)
                    core::write_behind_account(c + static_cast<size_t>(r0) * ldc + c0,
                                               static_cast<uint64_t>(r1 - r0) * static_cast<uint64_t>(c1 - c0) * sizeof(T));
                core::long_run_tick(std::chrono::steady_clock::now(), ++done, total, started, reported);
            });
        if (gram)  // rows [h0, h1) left of the diagonal: the upper triangle's, as the RAM route copies it
            ParallelFor(static_cast<size_t>(h0), static_cast<size_t>(h1), [&](size_t i) {
                const size_t ld = static_cast<size_t>(ldc);
                for (size_t j = 0; j < i; ++j) c[i * ld + j] = c[j * ld + i];
            });
    }
    if (reported) core::long_run_finish(started);
}

#define PYCAUSET_TILED_GEMM(T)                                                                                       \
    template void tiled_gemm<T>(CBLAS_TRANSPOSE, CBLAS_TRANSPOSE, blas_int, blas_int, blas_int, const T*, blas_int, \
                                const T*, blas_int, T*, blas_int, GemmFiles, bool, GemmGrid, uint64_t, bool);
PYCAUSET_TILED_GEMM(float)
PYCAUSET_TILED_GEMM(double)
PYCAUSET_TILED_GEMM(std::complex<float>)
PYCAUSET_TILED_GEMM(std::complex<double>)
#undef PYCAUSET_TILED_GEMM

}  // namespace pycauset::ooc
