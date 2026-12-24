#pragma once
// The tiled GEMM (documentation/dev/design/MEMORY_PLAN.md §3.4.4): C = op(A) op(B) past the
// memory. A strip of one operand (op(A)'s rows or op(B)'s columns, the full K) is held in a
// buffer while the other operand's strips stream past it; C's blocks (gemm_grid) are computed one
// BLAS call each over the full K, written once. The RAM route (gemm_watched, CpuMatmul.cpp) makes
// the same calls on the storage, so the values are the same bit for bit.
//
// The held operand is the one whose strip is strided in its storage (op(A) transposed, or op(B)
// untransposed: columns of the stored rows), so it is read once; the streamed one is read once
// per held strip, front to back by contiguous stored rows where it can be (straight from the
// mapping, the next strip asked for while one is computed). The claim decides the strips'
// widths (whole blocks of the grid), never a value.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/BufferPool.hpp"     // PoolScratch
#include "pycauset/core/IOAccelerator.hpp"  // read_soon_runs
#include "pycauset/core/ParallelUtils.hpp"  // ParallelFor
#include "pycauset/core/Stored.hpp"        // io::Stored
#include "pycauset/core/WriteBehind.hpp"   // write_behind_tracks, write_behind_account (mirror_lower)

namespace pycauset {
struct StoredMagnitudes;  // (math/Reductions.hpp)
class MatrixBase;
}

namespace pycauset::ooc {

// The storages the operands' bytes are in (null: memory of no storage): a file is read ahead and
// let go after use, or read on its explicit route (io::explicit_route).
struct GemmFiles {
    const MatrixBase *a = nullptr, *b = nullptr;
    bool a_file = false, b_file = false;  // (the plan's answer: CpuMatmul asks)
};

// Where a product's blocks go: a dense row-major C in memory (leading dimension ldc: a caller's
// buffer, or a window of a result), or a result's whole storage (`result`): a dense C, or the
// packed upper triangle of a symmetric or Hermitian result whose product is known to have that
// structure (structure::resolve_product_structure). A result is written through its stored-data
// object (core/Stored.hpp), which gemm_watched opens: each block of the grid is one piece, handed
// over in the order it is computed (no write report of its own). A packed result is written
// once, row by row: no dense C, no lower triangle (catalog 554: X^T X of a thin X past the memory
// wrote a 17 GB dense C, then 8.5 GB packed from it); a Hermitian one's diagonal is real (the
// class's structural diagonal, set by the object). `c` is also a dense result's mapping, which
// `add` (C += op(A) op(B)) and a Gram product's lower triangle read back: those write in place
// (until the object's reads of its own writes, U3 / U5).
template <typename T>
struct GemmOut {
    T* c = nullptr;
    blas_int ldc = 0;
    MatrixBase* result = nullptr;  // C is this result's whole storage
    bool whole = false;            // the call made the result and writes every value once
    io::Stored* stored = nullptr;  // (gemm_watched) the result's object: blocks are its pieces
    bool packed_ = false;

    GemmOut(T* c_, blas_int ldc_) : c(c_), ldc(ldc_) {}
    GemmOut(T* c_, blas_int ldc_, MatrixBase& r, bool whole_) : c(c_), ldc(ldc_), result(&r), whole(whole_) {}
    GemmOut(MatrixBase& r, bool whole_) : result(&r), whole(whole_), packed_(true) {}  // (a packed result: no c)
    bool packed() const { return packed_; }

    // Block rows [p0, p1), columns [j0, j1) of a dense C: where to write it (q's leading dimension
    // `ld`), handed back with done().
    struct Block {
        T* q;
        blas_int ld;
        io::Span s;
    };
    Block block(blas_int p0, blas_int p1, blas_int j0, blas_int j1) const {
        if (!stored) return {c + static_cast<size_t>(p0) * ldc + j0, ldc, {}};
        const io::Span s = stored->write({static_cast<uint64_t>(p0), static_cast<uint64_t>(p1), static_cast<uint64_t>(j0) * sizeof(T),
                                          static_cast<uint64_t>(j1) * sizeof(T)});
        return {reinterpret_cast<T*>(s.p), static_cast<blas_int>(s.ld / sizeof(T)), s};
    }
    void done(const Block& b) const {
        if (stored) stored->done(b.s);
    }
};

// The rows of a block (rows [p0, p1), columns [j0, j1)) of a packed result, a tile of at most
// kPackedTileBytes at a time: `compute(q0, q1, s, tile, w)` writes op(A) op(B)'s rows [q0, q1),
// columns [s, j1) into `tile` (leading dimension w = j1 - s; s = max(j0, q0): a row's part left
// of the diagonal is never computed), which is then handed to the result's object, each row from
// its diagonal. The tiles are a function of the block only (the same calls on every route).
inline constexpr uint64_t kPackedTileBytes = uint64_t{64} << 20;
template <typename T, typename F>
void packed_tiles(const GemmOut<T>& out, blas_int p0, blas_int p1, blas_int j0, blas_int j1, F&& compute) {
    if (j1 <= p0) return;  // wholly below the diagonal
    const uint64_t width = static_cast<uint64_t>(j1 - std::max(j0, p0));
    const blas_int step = static_cast<blas_int>(
        std::clamp<uint64_t>(kPackedTileBytes / (width * sizeof(T)), 1, static_cast<uint64_t>(p1 - p0)));
    const core::PoolScratch<T> tile(static_cast<size_t>(step) * width);
    auto rows = out.stored->template rows<T>();
    for (blas_int q0 = p0; q0 < p1; q0 += step) {
        const blas_int q1 = std::min(p1, q0 + step), s = std::max(j0, q0);
        if (s >= j1) break;
        const blas_int w = j1 - s;
        compute(q0, q1, s, tile.get(), w);
        ParallelFor(static_cast<size_t>(q0), static_cast<size_t>(q1), [&](size_t i) {
            const uint64_t from = static_cast<uint64_t>(std::max<blas_int>(s, static_cast<blas_int>(i)));
            if (from >= static_cast<uint64_t>(j1)) return;
            T* row = rows.get(i, from, static_cast<uint64_t>(j1), i);  // row[j] is (i, j)
            const T* src = tile.get() + (i - static_cast<size_t>(q0)) * static_cast<size_t>(w) + static_cast<size_t>(from - s);
            std::copy_n(src, static_cast<size_t>(j1 - from), row + from);
            rows.put(row, i, from, static_cast<uint64_t>(j1), i);
        });
    }
}

// The blocks of C = op(A) op(B) that a large product computes one BLAS call each, on every route
// (gemm_watched in RAM, tiled_gemm past it): a function of the shape only, so the routes give the
// same bits. OpenBLAS's sum for one element depends on K, and also on where the element falls in
// the call's thread partition and edge kernels, which depend on the call's M and N (the AVX2
// kernels' narrower edge kernels give other last bits): so both routes make the same calls.
// From 2 x 10^11 flops (about a second here) C runs as row panels, one per 2 x 10^11 flops (at
// most 64, 256 rows or more; Ctrl-C and progress between them), each in blocks of 2,048 columns
// (the tiled route streams the other operand in strips of whole blocks; a Gram product's blocks
// are the panels' squares: ?syrk on the diagonal one, ?gemm right of it, the lower triangle
// copied). Below that, one call. Each call repacks its operands and starts OpenBLAS's threads:
// at n = 8,000 in RAM, 124 calls (a panel per 2 x 10^10 flops) cost 26% over one call, 20 calls
// (these) 8% (BUG_CATALOG.md, "Rows 5 and 12 explained").
struct GemmGrid {
    blas_int rows, cols;
};
// The flops of one panel: 2 x 10^11; tests set a smaller one (set_gemm_panel_flops) to see the
// grid on small operands. Process-wide; returns the previous setting.
double gemm_panel_flops();
double set_gemm_panel_flops(double flops);
// A result of more than 1 GiB (`elem` bytes an element) is also at least one panel per 256 MiB of
// it, whatever its flops: one call over a C past the memory (X^T X of a thin X, n = 46,000: 17 GB
// from 1.7 x 10^10 flops) wrote it in OpenBLAS's column blocks, each a walk over every row's
// pages (catalog 554: over 13 minutes and 134 GB read).
inline GemmGrid gemm_grid(blas_int M, blas_int N, blas_int K, bool complex, bool gram, uint64_t elem) {
    const double flops = 2.0 * double(M) * double(N) * double(K) * (complex ? 4.0 : 1.0) / (gram ? 2.0 : 1.0);
    const double per_panel = gemm_panel_flops();
    const double bytes = double(M) * double(N) * double(elem);
    double want = flops > per_panel ? flops / per_panel : 1.0;
    if (bytes > double(uint64_t{1} << 30)) want = std::max(want, std::ceil(bytes / double(uint64_t{256} << 20)));
    blas_int panels = 1;
    if (want > 1.0 && M >= 512)
        panels = std::clamp<blas_int>(static_cast<blas_int>(want), 2, std::min<blas_int>(64, M / 256));
    const blas_int rows = (M + panels - 1) / panels;
    if (panels == 1) return {M, N};
    if (gram) return {rows, rows};
    return {rows, std::min<blas_int>(N, 2048)};
}

namespace {
// Block (rows [p0, p1), columns [j0, j1)) of C: `ap` op(A)'s row p0, `bp` op(B)'s column j0. A
// Gram product's diagonal block is ?syrk, a block left of it nothing (copied).
// Rows [i0, i1) of a Gram product's lower triangle from its upper one: c[i][j] = c[j][i], j < i, a
// band of access::kTile rows at a time, its tiles in parallel. A tile reads a 4 KB run of
// access::kTile stored rows (the band's column strip of the upper triangle: each of its pages once
// for the whole copy); a row at a time read one value of every stored row's page, which past the
// memory re-read the result (catalog 554).
// In a file C (a mapping the write-behind tracks) a tile's runs are asked for first, their pages
// only (core::read_soon_runs: a fault's read-around, 32 pages, would read the strip's
// neighbours, evicted before the next band uses them), and each band's rows go to the dirty-data
// budget as the panels' do.
template <typename T>
void mirror_lower(T* c, size_t ld, size_t i0, size_t i1) {
    constexpr size_t B = 512;  // (access::kTile)
    const bool file = core::write_behind_tracks(c);
    for (size_t b0 = i0; b0 < i1; b0 += B) {
        const size_t b1 = std::min(i1, b0 + B);
        ParallelFor(0, (b1 + B - 1) / B, [&](size_t t) {
            const size_t j0 = t * B, j1 = std::min(b1, j0 + B);
            if (file && j0 < j1)
                core::read_soon_runs(c + j0 * ld + b0, static_cast<int64_t>(ld * sizeof(T)), (b1 - b0) * sizeof(T), j1 - j0);
            for (size_t i = b0; i < b1; ++i)
                for (size_t j = j0; j < std::min(j1, i); ++j) c[i * ld + j] = c[j * ld + i];
        });
        if (file) core::write_behind_account(c + b0 * ld, static_cast<uint64_t>(b1 - b0) * ld * sizeof(T));
    }
}

// A packed result's block is computed in tiles of its rows (packed_tiles), from the diagonal:
// ?syrk on a Gram tile's square, ?gemm right of it.
template <typename T>
void gemm_block(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, blas_int K, const T* ap, blas_int lda, const T* bp,
                blas_int ldb, const GemmOut<T>& out, blas_int p0, blas_int p1, blas_int j0, blas_int j1, bool gram,
                T beta = T(0)) {
    auto block = [&](const T* a0, const T* b0, T* cp, blas_int ldc, blas_int r, blas_int w, bool square) {
        if (gram && square) blas::syrk(CblasRowMajor, CblasUpper, ta, r, K, T(1), a0, lda, beta, cp, ldc);
        else blas::gemm(CblasRowMajor, ta, tb, r, w, K, T(1), a0, lda, b0, ldb, beta, cp, ldc);
    };
    if (!out.packed()) {
        if (gram && j0 < p0) return;
        const auto cb = out.block(p0, p1, j0, j1);
        block(ap, bp, cb.q, cb.ld, p1 - p0, j1 - j0, j0 == p0);
        out.done(cb);
        return;
    }
    if (beta != T(0)) throw std::logic_error("gemm_block: a packed result is not added into");
    const bool a_rows = ta == CblasNoTrans || ta == CblasConjNoTrans, b_rows = tb == CblasNoTrans || tb == CblasConjNoTrans;
    auto row_of = [&](blas_int q) { return a_rows ? ap + static_cast<size_t>(q - p0) * lda : ap + (q - p0); };
    auto col_of = [&](blas_int j) { return b_rows ? bp + (j - j0) : bp + static_cast<size_t>(j - j0) * ldb; };
    packed_tiles(out, p0, p1, j0, j1, [&](blas_int q0, blas_int q1, blas_int s, T* tile, blas_int w) {
        if (!gram || s != q0) return block(row_of(q0), col_of(s), tile, w, q1 - q0, w, false);
        block(row_of(q0), col_of(q0), tile, w, q1 - q0, q1 - q0, true);  // the square on the diagonal
        if (j1 > q1) block(row_of(q0), col_of(q1), tile + (q1 - q0), w, q1 - q0, j1 - q1, false);
    });
}
}  // namespace

// The strips' widths (op dimension DH held, DS streamed; rows of `row_bytes`) at `work` bytes, in
// units of `held_unit` and `streamed_unit` (the grid's): the streamed strip about a panel and at
// most a quarter of the work (two in flight when it is read from its storage, one copy
// otherwise), the held one the rest, each held row with `held_extra` bytes beside it (its row of
// a result band held until the strip is done).
struct TiledStrips {
    blas_int held, streamed;
};
inline TiledStrips tiled_strips(blas_int DH, blas_int DS, uint64_t row_bytes, blas_int held_unit, blas_int streamed_unit,
                                uint64_t work, bool streamed_in_place, uint64_t held_extra = 0) {
    auto round_to = [](uint64_t v, blas_int unit, blas_int most) {
        const uint64_t u = static_cast<uint64_t>(unit);
        return static_cast<blas_int>(std::min<uint64_t>(std::max<uint64_t>(v / u * u, u), static_cast<uint64_t>(most)));
    };
    const blas_int ws = round_to(std::min<uint64_t>(uint64_t{64} << 20, work / 4) / row_bytes, streamed_unit, DS);
    const uint64_t streamed = (streamed_in_place ? 2 : 1) * static_cast<uint64_t>(ws) * row_bytes;
    return {round_to(work > streamed ? (work - streamed) / (row_bytes + held_extra) : 0, held_unit, DH), ws};
}

// The working memory the tiled route needs at least: a held strip and two streamed ones, one
// block of the grid wide each (either operand held), rows of K elements.
inline uint64_t tiled_gemm_min(uint64_t K, uint64_t elem, const GemmGrid& g) {
    const uint64_t r = static_cast<uint64_t>(g.rows), c = static_cast<uint64_t>(g.cols);
    return std::max(r + 2 * c, c + 2 * r) * K * elem;
}

// A thin product (bug catalog 496): op(B) of at most kThinColumns columns, stored as rows of
// exactly its width (X row-major), unconjugated, and C the same. Every route runs it as the panel
// product (panel_gemm): op(A) read once by its stored row panels, in RAM and in a file alike
// (a function of the shape only, so the values never depend on where A lives). One ?gemm over a
// mapped A past the memory read the file about 40 times for 4 columns (n = 46,000, 17 GB on 5 GB
// free); the tiled route has no strips to hold for so narrow a B.
inline constexpr blas_int kThinColumns = 64;
inline bool thin_product(blas_int N, blas_int K, bool b_rows, bool b_conj, blas_int ldb, blas_int ldc) {
    return N <= kThinColumns && K >= 2 && b_rows && !b_conj && ldb == N && ldc == N;
}

// Y = f op(S) X (PanelProduct.cpp): S dense storage of `sr` stored rows of `sc` elements (leading
// dimension ld), op S^T when `tr`, conjugated when `conj`; X (sc x w untransposed, sr x w
// transposed) and Y row-major, exactly w wide. One BLAS call a panel of S's stored rows (?gemv for
// w = 1); transposed, the panels' sums add into Y in panel order. `seen` (ld == sc: whole
// storage): the stored values' magnitudes measured too, each panel while it is read. `storage`:
// the storage whose bytes S is (null: none); a file that does not stay in memory, S its first
// value, is read on the explicit route (the same panels, so the same bits).
template <typename T>
void panel_gemm(bool tr, bool conj, uint64_t sr, uint64_t sc, const T* a, blas_int ld, T f, const T* x, uint64_t w, T* y,
                const MatrixBase* storage, StoredMagnitudes* seen = nullptr);

// C = op(A) op(B) in strips (alpha 1, beta 0, or 1 with `add`: C += op(A) op(B); row-major, ld* the
// stored strides): the grid's blocks, the strips sized from `work` bytes. `gram`: A A^T or A^T A of
// one storage (unconjugated; not with `add`). The grid has more than one panel; K >= 2
// (gemm_watched's thin shapes are its own).
template <typename T>
void tiled_gemm(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, blas_int M, blas_int N, blas_int K, const T* a, blas_int lda,
                const T* b, blas_int ldb, const GemmOut<T>& out, GemmFiles files, bool gram, GemmGrid grid, uint64_t work,
                bool add);

}  // namespace pycauset::ooc
