#pragma once
// The tiled GEMM (documentation/dev/design/MEMORY_PLAN.md §3.4.4): C = op(A) op(B) past the
// memory. A strip of one operand (op(A)'s rows or op(B)'s columns, the full K) is held in a
// buffer while the other operand's strips stream past it; each C tile is one BLAS call over the
// full K, written once. The values are the RAM route's (gemm_watched, CpuMatmul.cpp) bit for
// bit: OpenBLAS's sum for one element depends on K alone (its K blocking), never on how M and N
// are split, and a Gram product keeps the RAM route's ?syrk diagonal blocks.
//
// The held operand is the one whose strip is strided in its storage (op(A) transposed, or op(B)
// untransposed: columns of the stored rows), so it is read once; the streamed one is read once
// per held strip, front to back by contiguous stored rows where it can be (straight from the
// mapping, the next strip asked for while one is computed). The claim decides the strips'
// widths, never a value.

#include <algorithm>
#include <cstdint>

#include "pycauset/compute/cpu/Blas.hpp"

namespace pycauset::ooc {

// Where the operands live: a file is read ahead and let go after use.
struct GemmFiles {
    bool a = false, b = false;
};

// The RAM route's row panels of C (gemm_watched): from 2 x 10^10 flops (a tenth of a second
// here) a product runs as row panels, one BLAS call each (Ctrl-C and progress between them),
// each 256 rows or more, at most 64. Shape only. The tiled route keeps them (a call's last rows
// and a Gram product's ?syrk blocks are its panels').
inline blas_int gemm_panel_rows(blas_int M, double flops) {
    blas_int panels = 1;
    if (flops > 2e10 && M >= 512)
        panels = std::clamp<blas_int>(static_cast<blas_int>(flops / 2e10), 2, std::min<blas_int>(64, M / 256));
    return (M + panels - 1) / panels;
}

// The strips' widths (op dimension DH held, DS streamed; rows of `row_bytes`) at `work` bytes, in
// units of `held_unit` and `streamed_unit` rows: the streamed strip about a panel and at most a
// quarter of the work (two in flight when it is read from its storage, one copy otherwise), the
// held one the rest.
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

// The working memory the tiled route needs at least: a held strip and two streamed ones of
// `unit` rows of K elements (the larger of the RAM panel and 256).
inline uint64_t tiled_gemm_min(uint64_t K, uint64_t elem, uint64_t unit) { return 3 * unit * K * elem; }

// C = op(A) op(B) in tiles (alpha 1, beta 0; row-major, ld* the stored strides), the strips sized
// from `work` bytes. `gram`: A A^T or A^T A of one storage (unconjugated), C's upper triangle by
// ?syrk on the diagonal blocks of `step` rows and ?gemm right of them, the lower one copied.
// M, N >= 1, K >= 2 (gemm_watched's thin shapes are its own).
template <typename T>
void tiled_gemm(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, blas_int M, blas_int N, blas_int K, const T* a, blas_int lda,
                const T* b, blas_int ldb, T* c, blas_int ldc, GemmFiles files, bool gram, blas_int step, uint64_t work);

}  // namespace pycauset::ooc
