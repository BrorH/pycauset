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
#include <optional>
#include <stdexcept>

#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/BufferPool.hpp"     // PoolScratch
#include "pycauset/core/IOAccelerator.hpp"  // read_soon_runs
#include "pycauset/core/LongRun.hpp"        // run_step_watched
#include "pycauset/core/ParallelUtils.hpp"  // ParallelFor
#include "pycauset/core/Stored.hpp"         // a file result's pieces
#include "pycauset/core/WriteBehind.hpp"   // write_behind_tracks, write_behind_account
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/Load.hpp"  // OperandPieces, ResultPieces

namespace pycauset {
struct StoredMagnitudes;  // (math/Reductions.hpp)
class MatrixBase;
}

namespace pycauset::ooc {

// The storages the operands' bytes are in (null: memory of no storage): a file is read ahead and
// let go after use, or read on its explicit route (io::explicit_route).
struct GemmFiles {
    const MatrixBase *a = nullptr, *b = nullptr;
};

// Where a product's blocks go: a dense row-major C (leading dimension ldc), or the packed upper
// triangle of a symmetric or Hermitian result (SymmetricMatrix<T>: row i's values from column i,
// at byte offset rows[i] of `packed`, `bytes` in all), whose product is known to have that
// structure (structure::resolve_product_structure). A packed result is written once, row by
// row: no dense C, no lower triangle (catalog 554: X^T X of a thin X past the memory wrote a
// 17 GB dense C, then 8.5 GB packed from it). `real_diagonal`: a Hermitian result keeps its
// diagonal's real part, as the class does (pack_as). `file`: the writer of a result that is a file (io::Stored::of_file):
// BLAS writes the mapping itself, and each part is handed to the writer once it holds its values.
template <typename T>
struct GemmOut {
    core::Ram<T> c;
    blas_int ldc = 0;
    char* packed = nullptr;
    const uint64_t* rows = nullptr;
    uint64_t bytes = 0;
    bool real_diagonal = false;
    io::Stored* file = nullptr;

    GemmOut(core::Ram<T> c_, blas_int ldc_, std::optional<io::Stored>* w = nullptr) : c(c_), ldc(ldc_), file(w && *w ? &**w : nullptr) {}
    GemmOut(char* p, const uint64_t* r, uint64_t b, bool real_diag, std::optional<io::Stored>* w)
        : packed(p), rows(r), bytes(b), real_diagonal(real_diag), file(w && *w ? &**w : nullptr) {}
    const void* base() const { return packed ? static_cast<const void*>(packed) : c.get(); }
    // Rows [r0, r1), columns [c0, c1) of C hold their values (`upper`, and a packed C always: each row from its diagonal
    // on; a Gram product's lower triangle is mirror_lower's).
    void account(blas_int r0, blas_int r1, blas_int c0, blas_int c1, bool upper = false) const {
        upper = upper || packed;
        if (file) {
            auto to = file->template rows<T>();
            if (!upper && c0 == 0 && c1 == ldc) return to.put_span((c + static_cast<size_t>(r0) * ldc).get(), r0, static_cast<uint64_t>(r1 - r0) * ldc);
            for (blas_int i = r0; i < r1; ++i)
                if (const blas_int from = upper ? std::max(c0, i) : c0; from < c1)
                    to.put(packed ? reinterpret_cast<T*>(packed + rows[i]) - i : (c + static_cast<size_t>(i) * ldc).get(), i, from, c1, packed ? i : 0);
        } else if (!packed) {  // (a block of no matrix: the dirty-data budget)
            core::write_behind_account((c + static_cast<size_t>(r0) * ldc + c0).get(),
                                       static_cast<uint64_t>(r1 - r0) * static_cast<uint64_t>(c1 - c0) * sizeof(T),
                                       static_cast<uint64_t>(r1 - r0) * static_cast<uint64_t>(ldc) * sizeof(T));
        } else {
            throw std::logic_error("GemmOut: a packed result in a file without its writer");
        }
    }
};

// The rows of a block (rows [p0, p1), columns [j0, j1)) of a packed result, a tile of at most
// kPackedTileBytes at a time: `compute(q0, q1, s, tile, w)` writes op(A) op(B)'s rows [q0, q1),
// columns [s, j1) into `tile` (leading dimension w = j1 - s; s = max(j0, q0): a row's part left
// of the diagonal is never computed), which is then copied into the packed rows, each row from
// its diagonal. The tiles are a function of the block only (the same calls on every route).
inline constexpr uint64_t kPackedTileBytes = uint64_t{64} << 20;
template <typename T, typename F>
void packed_tiles(const GemmOut<T>& out, blas_int p0, blas_int p1, blas_int j0, blas_int j1, F&& compute) {
    if (j1 <= p0) return;  // wholly below the diagonal
    const uint64_t width = static_cast<uint64_t>(j1 - std::max(j0, p0));
    const blas_int step = static_cast<blas_int>(
        std::clamp<uint64_t>(kPackedTileBytes / (width * sizeof(T)), 1, static_cast<uint64_t>(p1 - p0)));
    const core::Plan held = scratch_plan<T>(static_cast<uint64_t>(step) * width);
    const core::PoolScratch<T> tile(static_cast<size_t>(step) * width);
    for (blas_int q0 = p0; q0 < p1; q0 += step) {
        const blas_int q1 = std::min(p1, q0 + step), s = std::max(j0, q0);
        if (s >= j1) break;
        const blas_int w = j1 - s;
        compute(q0, q1, s, core::Ram<T>(tile), w);
        ParallelFor(static_cast<size_t>(q0), static_cast<size_t>(q1), [&](size_t i) {
            const blas_int from = std::max<blas_int>(s, static_cast<blas_int>(i));
            if (from >= j1) return;
            T* row = reinterpret_cast<T*>(out.packed + out.rows[i]);  // row[j - i] is (i, j)
            const T* src = tile.get() + (i - static_cast<size_t>(q0)) * static_cast<size_t>(w) + static_cast<size_t>(from - s);
            std::copy_n(src, static_cast<size_t>(j1 - from), row + (from - static_cast<blas_int>(i)));
            if constexpr (requires(T z) { z.real(); })
                if (out.real_diagonal && from == static_cast<blas_int>(i)) row[0] = T(row[0].real(), 0);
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
// neighbours, evicted before the next band uses them), and each band's part is handed to the writer.
template <typename T>
void mirror_lower(const GemmOut<T>& out, size_t i0, size_t i1) {
    constexpr size_t B = 512;  // (access::kTile)
    T* const c = out.c.get();
    const size_t ld = static_cast<size_t>(out.ldc);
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
        if (file)
            for (size_t i = std::max<size_t>(b0, 1); i < b1; ++i) out.account(static_cast<blas_int>(i), static_cast<blas_int>(i) + 1, 0, static_cast<blas_int>(i));
    }
}

// A packed result's block is computed in tiles of its rows (packed_tiles), from the diagonal:
// ?syrk on a Gram tile's square, ?gemm right of it.
template <typename T>
void gemm_block(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, blas_int K, core::Ram<const T> ap, blas_int lda, core::Ram<const T> bp,
                blas_int ldb, const GemmOut<T>& out, blas_int p0, blas_int p1, blas_int j0, blas_int j1, bool gram,
                T beta = T(0)) {
    auto block = [&](core::Ram<const T> a0, core::Ram<const T> b0, core::Ram<T> cp, blas_int ldc, blas_int r, blas_int w, bool square) {
        const auto call = [&] {
            if (gram && square) blas::syrk(CblasRowMajor, CblasUpper, ta, r, K, T(1), a0, lda, beta, cp, ldc);
            else blas::gemm(CblasRowMajor, ta, tb, r, w, K, T(1), a0, lda, b0, ldb, beta, cp, ldc);
        };
        // (A call of 2 x 10^10 multiply-adds lasts up to a second on one thread: on a thread of its own,
        // this one answering Ctrl-C meanwhile. Not through cpu::blocking yet: its step replaces the product's
        // share on the progress line at every block, and its first estimate times a 1,024^3 product.)
        if (blas::units<T>(double(r) * double(w) * double(K)) >= 2e10) core::run_step_watched(call);
        else call();
    };
    if (!out.packed) {
        if (!gram || j0 >= p0) block(ap, bp, out.c + static_cast<size_t>(p0) * out.ldc + j0, out.ldc, p1 - p0, j1 - j0, j0 == p0);
        return;
    }
    if (beta != T(0)) throw std::logic_error("gemm_block: a packed result is not added into");
    const bool a_rows = ta == CblasNoTrans || ta == CblasConjNoTrans, b_rows = tb == CblasNoTrans || tb == CblasConjNoTrans;
    auto row_of = [&](blas_int q) { return a_rows ? ap + static_cast<size_t>(q - p0) * lda : ap + (q - p0); };
    auto col_of = [&](blas_int j) { return b_rows ? bp + (j - j0) : bp + static_cast<size_t>(j - j0) * ldb; };
    packed_tiles(out, p0, p1, j0, j1, [&](blas_int q0, blas_int q1, blas_int s, core::Ram<T> tile, blas_int w) {
        if (!gram || s != q0) return block(row_of(q0), col_of(s), tile, w, q1 - q0, w, false);
        block(row_of(q0), col_of(q0), tile, w, q1 - q0, q1 - q0, true);  // the square on the diagonal
        if (j1 > q1) block(row_of(q0), col_of(q1), tile + (q1 - q0), w, q1 - q0, j1 - q1, false);
    });
}
}  // namespace

// The strips' widths (op dimension DH held, DS streamed; rows of `row_bytes`) at `work` bytes, in
// units of `held_unit` and `streamed_unit` (the grid's): the streamed strip about a panel and at
// most a quarter of the work (two in flight when it is read from its storage, one copy
// otherwise), the held one the rest.
struct TiledStrips {
    blas_int held, streamed;
};
inline TiledStrips tiled_strips(blas_int DH, blas_int DS, uint64_t row_bytes, blas_int held_unit, blas_int streamed_unit,
                                uint64_t work, bool streamed_in_place) {
    auto round_to = [](uint64_t v, blas_int unit, blas_int most) {
        const uint64_t u = static_cast<uint64_t>(unit);
        return static_cast<blas_int>(std::min<uint64_t>(std::max<uint64_t>(v / u * u, u), static_cast<uint64_t>(most)));
    };
    const blas_int ws = round_to(std::min<uint64_t>(uint64_t{64} << 20, work / 4) / row_bytes, streamed_unit, DS);
    const uint64_t streamed = (streamed_in_place ? 2 : 1) * static_cast<uint64_t>(ws) * row_bytes;
    return {round_to(work > streamed ? (work - streamed) / row_bytes : 0, held_unit, DH), ws};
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
// w = 1); transposed, the panels' sums add into Y in panel order. X and Y are asked for by parts
// (math/Load.hpp): a panel's own rows of the one that follows the stored rows. `seen`: the stored values' magnitudes measured too, each panel while it is read. `storage`:
// the storage whose bytes S is (null: none); a file that does not stay in memory, S its first
// value, is read on the explicit route (the same panels, so the same bits).
template <typename T>
void panel_gemm(bool tr, bool conj, uint64_t sr, uint64_t sc, const T* a, blas_int ld, T f, OperandPieces<T>& x, uint64_t w,
                ResultPieces<T>& y, const MatrixBase* storage, StoredMagnitudes* seen = nullptr);
// X and Y in memory.
template <typename T>
void panel_gemm(bool tr, bool conj, uint64_t sr, uint64_t sc, const T* a, blas_int ld, T f, core::Ram<const T> x, uint64_t w,
                core::Ram<T> y, const MatrixBase* storage);

// C = op(A) op(B) in strips (alpha 1, beta 0, or 1 with `add`: C += op(A) op(B); row-major, ld* the
// stored strides): the grid's blocks, the strips sized from `work` bytes. `gram`: A A^T or A^T A of
// one storage (unconjugated; not with `add`). The grid has more than one panel; K >= 2
// (gemm_watched's thin shapes are its own).
template <typename T>
void tiled_gemm(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, blas_int M, blas_int N, blas_int K, core::Ram<const T> a, blas_int lda,
                core::Ram<const T> b, blas_int ldb, const GemmOut<T>& out, GemmFiles files, bool gram, GemmGrid grid, uint64_t work,
                bool add);

}  // namespace pycauset::ooc
