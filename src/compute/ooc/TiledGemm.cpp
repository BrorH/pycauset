// The tiled GEMM: see TiledGemm.hpp (memory plan §3.4.4, bug catalog 522).
#include <atomic>
#include "TiledGemm.hpp"

#include <algorithm>
#include <chrono>
#include <complex>
#include <vector>
#include <cstdio>
#include <cstdlib>

#include "Panels.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/StoredRows.hpp"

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
    blas_int copy(blas_int s0, blas_int s1, blas_int K, T* buf) const {
        const blas_int w = s1 - s0;
        const blas_int rows = contiguous ? w : K, len = contiguous ? K : w;
        const T* src = at(s0);
        // A strided file strip's runs asked for first, their pages only: a fault's read-around
        // read the rest of each stored row (B's column strips of A @ A at n = 30,000 read the
        // whole 7.2 GB file each, 36 GB for 7.2).
        core::runs_ahead(file && !contiguous, src, static_cast<int64_t>(ld) * static_cast<int64_t>(sizeof(T)),
                         static_cast<size_t>(len) * sizeof(T), 0, static_cast<size_t>(rows), [&](size_t k0, size_t k1) {
            ParallelFor(k0, k1, [&](size_t r) {
                std::copy_n(src + r * static_cast<size_t>(ld), len, buf + r * static_cast<size_t>(len));
            });
        });
        return len;
    }
    // Its D strips' stored rows for the stored-rows source (a contiguous file's only: the
    // others' strips are columns of every stored row, read as they come).
    access::Layout rows(blas_int D, bool walked) const {
        return io::pitched_rows(p, static_cast<uint64_t>(D), static_cast<uint64_t>(ld) * sizeof(T), file && contiguous && walked);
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
                const T* b, blas_int ldb, const GemmOut<T>& out, GemmFiles files, bool gram, GemmGrid grid, uint64_t work,
                bool add) {
    const bool a_rows = ta == CblasNoTrans || ta == CblasConjNoTrans;  // op(A)'s rows are A's stored rows
    const bool b_rows = tb == CblasNoTrans || tb == CblasConjNoTrans;
    const Side<T> A{a, lda, a_rows, files.a_file}, B{b, ldb, !b_rows, files.b_file};
    // Hold the operand whose strip is strided (read once); A when both are alike, and always for
    // a Gram product (its lower triangle is copied from the strips done before). A result written
    // past the memory (core/Stored.hpp's explicit route) holds A too: the held rows' band of C is
    // then complete as the last streamed strip passes, and is held beside the strip, in the work,
    // so each of its stripes is written once, in file order (with B's columns held, C's rows
    // complete only at the last held strip: every stripe was spilled into the mapping).
    const bool explicit_c = out.stored && !out.stored->in_place();
    const bool hold_a = gram || !A.contiguous || B.contiguous || explicit_c;
    const Side<T>& H = hold_a ? A : B;
    const Side<T>& S = hold_a ? B : A;
    const blas_int DH = hold_a ? M : N, DS = hold_a ? N : M;
    // Strips of whole blocks: op(A)'s in the grid's rows, op(B)'s in its columns.
    const uint64_t band_row = explicit_c ? static_cast<uint64_t>(N) * sizeof(T) : 0;  // (the band's row)
    const TiledStrips strips = tiled_strips(DH, DS, static_cast<uint64_t>(K) * sizeof(T), hold_a ? grid.rows : grid.cols,
                                            hold_a ? grid.cols : grid.rows, work, S.contiguous, band_row);
    const blas_int wh = strips.held, ws = strips.streamed;
    if (band_row) out.stored->hold(static_cast<uint64_t>(wh) * band_row);
    const core::PoolScratch<T> hbuf(static_cast<size_t>(wh) * K), sbuf(S.contiguous ? 1 : static_cast<size_t>(ws) * K);

    const auto started = std::chrono::steady_clock::now();
    bool reported = false;
    // (Probe, not for landing: wall time in the held copies, the streamed copies and the blocks.)
    double t_held = 0, t_stream = 0, t_blocks = 0;
    auto secs = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    const size_t total = static_cast<size_t>((DH + wh - 1) / wh) * static_cast<size_t>((DS + ws - 1) / ws);
    size_t done = 0;
    // The held strips by panels: a contiguous file's next strip asked for, a used one let go past
    // what stays resident (a Gram product's held rows are streamed next: kept).
    std::vector<uint64_t> hstarts;
    for (blas_int h = 0; h < DH; h += wh) hstarts.push_back(static_cast<uint64_t>(h));
    hstarts.push_back(static_cast<uint64_t>(DH));
    io::StoredRows(H.rows(DH, !gram), {std::move(hstarts)}, io::Passes::again).for_each([&](const io::RowPiece& g) {
        const blas_int h0 = static_cast<blas_int>(g.r0), h1 = static_cast<blas_int>(g.r1);
        auto th = std::chrono::steady_clock::now();
        const Strip<T> held{hbuf.get(), H.copy(h0, h1, K, hbuf.get()), h0, H.contiguous};
        t_held += secs(th);
        // The streamed strips: all of them, or from the held rows' first column block when only the
        // upper triangle is computed (a Gram product, a packed result).
        std::vector<uint64_t> starts;
        const blas_int from = hold_a && (gram || out.packed()) ? h0 / grid.cols * grid.cols : 0;
        for (blas_int s = from; s < DS; s += ws) starts.push_back(static_cast<uint64_t>(s));
        starts.push_back(static_cast<uint64_t>(DS));
        io::StoredRows(S.rows(DS, true), {std::move(starts)}, io::Passes::again).for_each([&](const io::RowPiece& u) {
            const blas_int s0 = static_cast<blas_int>(u.r0), s1 = static_cast<blas_int>(u.r1);
            auto ts = std::chrono::steady_clock::now();
            const blas_int sld = S.contiguous ? S.ld : S.copy(s0, s1, K, sbuf.get());
            t_stream += secs(ts);
            auto tk = std::chrono::steady_clock::now();
            const Strip<T> streamed{S.contiguous ? S.at(s0) : sbuf.get(), sld, s0, S.contiguous};
            const Strip<T>& rs = hold_a ? held : streamed;  // op(A)'s rows
            const Strip<T>& cs = hold_a ? streamed : held;  // op(B)'s columns
            const blas_int r0 = hold_a ? h0 : s0, r1 = hold_a ? h1 : s1, c0 = hold_a ? s0 : h0, c1 = hold_a ? s1 : h1;
            for (blas_int p0 = r0; p0 < r1; p0 += grid.rows)
                for (blas_int j0 = c0; j0 < c1; j0 += grid.cols)
                    gemm_block<T>(ta, tb, K, rs.at(p0), rs.ld, cs.at(j0), cs.ld, out, p0, std::min(r1, p0 + grid.rows),
                                  j0, std::min(c1, j0 + grid.cols), gram, T(add ? 1 : 0));
            t_blocks += secs(tk);
            core::long_run_tick(std::chrono::steady_clock::now(), ++done, total, started, reported);
        });
        if (gram && !out.packed())  // rows [h0, h1) left of the diagonal: the upper triangle's, as the RAM route copies it
            mirror_lower(out.c, static_cast<size_t>(out.ldc), static_cast<size_t>(h0), static_cast<size_t>(h1));
    });
    if (reported) core::long_run_finish(started);
    if (const char* log = std::getenv("PYC_TILED_LOG")) {
        if (FILE* f = std::fopen(log, "a")) {
            std::fprintf(f, "tiled_gemm M=%d N=%d K=%d work=%llu wh=%d ws=%d hold_a=%d explicit=%d held_copy=%.1fs streamed_copy=%.1fs blocks=%.1fs total=%.1fs\n",
                         (int)M, (int)N, (int)K, (unsigned long long)work, (int)wh, (int)ws, (int)hold_a, (int)explicit_c, t_held,
                         t_stream, t_blocks, secs(started));
            std::fclose(f);
        }
    }
}

#define PYCAUSET_TILED_GEMM(T)                                                                                       \
    template void tiled_gemm<T>(CBLAS_TRANSPOSE, CBLAS_TRANSPOSE, blas_int, blas_int, blas_int, const T*, blas_int, \
                                const T*, blas_int, const GemmOut<T>&, GemmFiles, bool, GemmGrid, uint64_t, bool);
PYCAUSET_TILED_GEMM(float)
PYCAUSET_TILED_GEMM(double)
PYCAUSET_TILED_GEMM(std::complex<float>)
PYCAUSET_TILED_GEMM(std::complex<double>)
#undef PYCAUSET_TILED_GEMM

}  // namespace pycauset::ooc
