// The panel product (documentation/dev/design/MEMORY_PLAN.md §3.4.3): Y = M X for X of w columns
// (w = 1: the matrix-vector product), X and Y in RAM, M read once by its stored row panels
// (Panels.hpp), one BLAS call (or the packed kernel's pass) a panel. Dense storage is read as
// stored: a transpose, a window (the base's stride), a factor and a conjugation are the BLAS
// call's arguments, never a copy. Packed classes (a triangle, the symmetric family) take the
// packed kernel (CpuMatvecPacked.cpp) w columns wide; dense integer storage is read in float64
// a panel of rows at a time.
//
// The panels are the same in RAM and in a file (their boundaries depend on the shape and the
// dtype only), so the values never depend on where M lives. Untransposed, a panel is a range of
// outputs; transposed, the panels' sums add into Y in panel order.
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h>
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/LinearAlgebra.hpp"  // (ElementwiseRows)
#include "pycauset/math/Reductions.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/math/EntryPlan.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../cpu/CpuKernelsCommon.hpp"
#include "Panels.hpp"
#include "TiledGemm.hpp"

namespace pycauset {
using namespace cpu_detail;

namespace ooc {
// OpenBLAS's row-major no-transpose gemv (interface/gemv.c, driver/level2/gemv_thread.c) runs
// single-threaded below 115200 x GEMM_MULTITHREAD_THRESHOLD (4) elements, else splits the rows
// into one range a BLAS thread, each ceil(rows left / threads left) (at least 4), and its kernel
// takes a range's rows in groups of 4 from the range's start, the last few singly, each group's
// sums in another order. So blocks start at those ranges and at multiples of 4 rows from a
// range's start; each block (at most block_rows rows, a multiple of 4: a range is never narrower)
// runs single-threaded itself, and its kernel's own column blocks are the whole call's. So any
// such split of a range's rows gives the same sums. tests/engine/test_products_promotion.py
// checks the bits (a BLAS update that changes these rules fails there).
std::vector<uint64_t> gemv_row_blocks(uint64_t rows, uint64_t cols, bool threads_split, uint64_t block_rows) {
    std::vector<uint64_t> ranges{0};
    const uint64_t threads = !threads_split || rows * cols < 115200 * 4
                                 ? 1 : static_cast<uint64_t>(std::max(openblas_get_num_threads(), 1));
    for (uint64_t left = rows, t = 0; left > 0; ++t) {
        const uint64_t w = std::min(left, std::max<uint64_t>(4, (left + (threads - t) - 1) / std::max<uint64_t>(threads - t, 1)));
        ranges.push_back(ranges.back() + w);
        left -= w;
    }
    const uint64_t k = 4 * std::max<uint64_t>(block_rows / 4, 1);
    std::vector<uint64_t> starts{0};
    for (size_t r = 0; r + 1 < ranges.size(); ++r)
        for (uint64_t i = ranges[r] + k; i < ranges[r + 1] + k; i += k) starts.push_back(std::min(i, ranges[r + 1]));
    return starts;
}

GemvPieces gemv_pieces(const std::vector<uint64_t>& blocks, uint64_t row_bytes, uint64_t cap) {
    GemvPieces g{{0}, {0}};
    for (size_t b = 1; b + 1 < blocks.size(); ++b)
        if ((blocks[b + 1] - g.rows.back()) * row_bytes > cap) g.rows.push_back(blocks[b]), g.first.push_back(b);
    g.rows.push_back(blocks.back());
    g.first.push_back(blocks.size() - 1);
    return g;
}

namespace {
// One panel of k stored rows at ap (leading dimension ld, sc columns), `first` the matrix's first: its outputs into y
// (untransposed; x whole), or its sum into y (transposed: y whole, x the panel's own; the first panel writes, the others add).
template <typename T>
void panel_call(bool tr, bool conj, bool first, blas_int k, uint64_t sc, core::Ram<const T> ap, blas_int ld, T f,
                core::Ram<const T> x, uint64_t w, core::Ram<T> y) {
    const blas_int c = static_cast<blas_int>(sc), W = static_cast<blas_int>(w);
    const T beta = first ? T(0) : T(1);
    if (w == 1) {
        if (tr)  // y += S_p^T x_p (S_p^H with conj)
            blas::gemv(CblasRowMajor, conj ? CblasConjTrans : CblasTrans, k, c, f, ap, ld, x, 1, beta, y, 1);
        else if (!conj)  // y_p = S_p x
            blas::gemv(CblasRowMajor, CblasNoTrans, k, c, f, ap, ld, x, 1, T(0), y, 1);
        else  // y_p = conj(S_p) x: columns of the column-major S^T
            blas::gemv(CblasColMajor, CblasConjTrans, c, k, f, ap, ld, x, 1, T(0), y, 1);
    } else if (tr) {  // Y += op(S_p)^T X_p
        blas::gemm(CblasRowMajor, conj ? CblasConjTrans : CblasTrans, CblasNoTrans, c, W, k, f, ap, ld, x, W, beta, y, W);
    } else {  // Y_p = op(S_p) X
        blas::gemm(CblasRowMajor, conj ? CblasConjNoTrans : CblasNoTrans, CblasNoTrans, k, W, c, f, ap, ld, x, W, T(0), y, W);
    }
}

// Blocks [b0, b1) of gemv_row_blocks' starts, row r0's stored values at p (leading dimension ld):
// y's rows from r0 on, each block one single-threaded ?gemv, the blocks in parallel; every block (the whole
// matrix in one piece): the one ?gemv they emulate.
template <typename T>
void gemv_blocks(const std::vector<uint64_t>& starts, size_t b0, size_t b1, uint64_t r0, core::Ram<const T> p, blas_int ld,
                 uint64_t sc, T f, core::Ram<const T> x, core::Ram<T> y) {
    if (b0 == 0 && b1 + 1 == starts.size()) {
        blas::gemv(CblasRowMajor, CblasNoTrans, static_cast<blas_int>(starts.back()), static_cast<blas_int>(sc), f, p, ld, x, 1,
                   T(0), y, 1);
        return;
    }
    ParallelForFew(b1 - b0, [&](size_t q) {  // (a few heavy blocks too: one a BLAS thread's range)
        const uint64_t i0 = starts[b0 + q], i1 = starts[b0 + q + 1];
        blas::gemv(CblasRowMajor, CblasNoTrans, static_cast<blas_int>(i1 - i0), static_cast<blas_int>(sc), f,
                   p + (i0 - r0) * static_cast<uint64_t>(ld), ld, x, 1, T(0), y + (i0 - r0), 1);
    });
}

// The panels of sr stored rows of row_bytes each: a function of the shape and dtype only.
std::vector<uint64_t> row_panels(uint64_t sr, uint64_t row_bytes) {
    const uint64_t pr = panel_rows(row_bytes);
    std::vector<uint64_t> starts{0};
    for (uint64_t i = pr; i < sr; i += pr) starts.push_back(i);
    starts.push_back(sr);
    return starts;
}
}  // namespace

template <typename T>
void panel_gemm(bool tr, bool conj, uint64_t sr, uint64_t sc, const T* a, blas_int ld, T f, OperandPieces<T>& x, uint64_t w,
                ResultPieces<T>& y, const MatrixBase* storage, StoredMagnitudes* seen) {
    // The leading dimension is at least 1: a matrix of no columns (lda 0) makes OpenBLAS print
    // "On entry to DGEMV parameter number 6 had an illegal value".
    ld = std::max<blas_int>(ld, 1);
    const uint64_t row_bytes = static_cast<uint64_t>(ld) * sizeof(T);
    if (sr == 0) {
        if (tr) std::fill_n(y.at(0, sc).get(), sc * w, T(0)), y.done(0, sc);
        return;
    }
    const uint64_t run = sc < static_cast<uint64_t>(ld) ? sc * sizeof(T) : 0;  // a window: its runs of each row
    // The route asked once (walk_of: explicit, or a file read by pieces; else none).
    const std::optional<io::Walk> walk = storage ? io::walk_of(*storage, a, 0, sr * row_bytes) : std::nullopt;
    // Untransposed y = S x: NumPy's one ?gemv's row blocks (gemv_row_blocks), in pieces of whole
    // blocks, so the bits are NumPy's at any size and a file under 512 MB still reads its pieces
    // explicitly (64 MB panels were past the walk's eighth: read through the mapping).
    const bool blocks = w == 1 && !tr && !conj;
    const uint64_t cap = std::min(gemv_piece_cap(blocks && walk, sr * row_bytes), y.buffered() ? kPanelBytes : UINT64_MAX);
    const std::vector<uint64_t> starts = blocks ? gemv_row_blocks(sr, sc, true, gemv_block_rows(sc, row_bytes, cap)) : std::vector<uint64_t>{};
    const GemvPieces g = blocks ? gemv_pieces(starts, row_bytes, cap) : GemvPieces{};
    io::StoredRows(io::pitched_rows(a, sr, row_bytes, storage), {blocks ? g.rows : row_panels(sr, row_bytes), run},
                   io::Passes::again, io::MadeRows{}, walk ? walk->explicit_route() : nullptr)
        .for_each([&](const io::RowPiece& q) {
            const core::Ram<const T> p = q.block<T>();
            const core::Ram<const T> xp = tr ? x.at(q.r0, q.r1) : x.at(0, sc);
            const core::Ram<T> yp = tr ? y.at(0, sc) : y.at(q.r0, q.r1);
            if (blocks) gemv_blocks<T>(starts, g.first[q.index], g.first[q.index + 1], q.r0, p, ld, sc, f, xp, yp);
            else panel_call<T>(tr, conj, q.r0 == 0, static_cast<blas_int>(q.r1 - q.r0), sc, p, ld, f, xp, w, yp);
            if (!tr) y.done(q.r0, q.r1);
            if (!seen) return;
            std::mutex lock;
            const uint64_t lines = run ? q.r1 - q.r0 : 1, line = run ? sc : (q.r1 - q.r0) * sc;  // (a window: row by row)
            for (uint64_t i = 0; i < lines; ++i)
                ParallelForRange(0, line, [&](size_t q0, size_t q1) {
                    StoredMagnitudes part;
                    span_magnitudes(part, p.get() + i * static_cast<uint64_t>(ld) + q0, q1 - q0);
                    const std::lock_guard<std::mutex> hold(lock);
                    merge_magnitudes(*seen, part);
                });
        });
    if (tr) y.done(0, sc);
}
template <typename T>
void panel_gemm(bool tr, bool conj, uint64_t sr, uint64_t sc, const T* a, blas_int ld, T f, core::Ram<const T> x, uint64_t w,
                core::Ram<T> y, const MatrixBase* storage) {
    OperandPieces<T> from(x, w);
    ResultPieces<T> to(y, w);
    panel_gemm<T>(tr, conj, sr, sc, a, ld, f, from, w, to, storage, nullptr);
}
#define PYCAUSET_PANEL_GEMM(T) \
    template void panel_gemm<T>(bool, bool, uint64_t, uint64_t, const T*, blas_int, T, core::Ram<const T>, uint64_t, core::Ram<T>, const MatrixBase*); \
    template void panel_gemm<T>(bool, bool, uint64_t, uint64_t, const T*, blas_int, T, OperandPieces<T>&, uint64_t, ResultPieces<T>&, const MatrixBase*, \
                                 StoredMagnitudes*);
PYCAUSET_PANEL_GEMM(float)
PYCAUSET_PANEL_GEMM(double)
PYCAUSET_PANEL_GEMM(std::complex<float>)
PYCAUSET_PANEL_GEMM(std::complex<double>)
#undef PYCAUSET_PANEL_GEMM
}  // namespace ooc

namespace {
// Y (rows x w) = f op(S) X over dense storage S of T (row-major, the base's stride; a window's
// rows and columns), op one of S, S^T, conj(S), S^H as the view says (ooc::panel_gemm).
// w = 1: a stored row past core::kMostLineBytes is taken a window of that many bytes at a time, so the vector as long
// as the stored rows is never held whole. A function of the shape only, as every panel.
template <typename T>
void dense_panels(const MatrixBase& m, T f, OperandPieces<T>& x, uint64_t w, ResultPieces<T>& y, StoredMagnitudes* seen = nullptr) {
    const bool tr = m.is_transposed(), conj = rules::Rules<T>::is_complex && m.is_conjugated();
    const blas_int ld = static_cast<blas_int>(m.base_cols());
    const T* a = cls::expect<DenseMatrix<T>>(m).data(PYCAUSET_READ) + m.row_offset() * static_cast<uint64_t>(ld) + m.col_offset();
    const uint64_t sr = tr ? m.cols() : m.rows(), sc = tr ? m.rows() : m.cols();
    constexpr uint64_t kWide = core::kMostLineBytes / sizeof(T);
    if (w > 1 || sc <= kWide) return ooc::panel_gemm<T>(tr, conj, sr, sc, a, ld, f, x, w, y, &m, seen);
    const core::Plan held = scratch_plan<T>(tr ? 0 : 2 * sr);
    const core::PoolScratch<T> sum(tr ? 0 : sr, /*zeroed=*/true), part(tr ? 0 : sr);  // (untransposed: the windows' sums)
    for (uint64_t c0 = 0; c0 < sc; c0 += kWide) {
        const uint64_t n = std::min(kWide, sc - c0);
        if (tr) {
            y.count_from(c0);
            ooc::panel_gemm<T>(tr, conj, sr, n, a + c0, ld, f, x, 1, y, &m, seen);
        } else {
            x.count_from(c0);
            ResultPieces<T> to{core::Ram<T>(part)};
            ooc::panel_gemm<T>(tr, conj, sr, n, a + c0, ld, f, x, 1, to, &m, seen);
            for (uint64_t i = 0; i < sr; ++i) sum[i] += part[i];
        }
    }
    if (!tr) std::copy_n(sum.get(), sr, y.at(0, sr).get()), y.done(0, sr);
}

// The factor of a dense view as T (the one view rule, ViewValue.hpp: value = conj?(raw * s),
// so conj(raw) * conj(s)), times the vector's.
template <typename T>
T dense_alpha(const MatrixBase& m, std::complex<double> vs) {
    std::complex<double> alpha = m.get_scalar();
    if (rules::Rules<T>::is_complex && m.is_conjugated()) alpha = std::conj(alpha);
    alpha *= vs;
    if (!rules::Rules<T>::is_complex && alpha.imag() != 0.0) throw std::logic_error("panel product: complex factor on real storage");
    return rules::Rules<T>::from_complex(alpha);
}

// Which route the float64 block product takes for m (block_product_ok / block_product).
enum class BlockKind { None, Dense, Packed, DenseRows, Pending };
BlockKind block_kind(const MatrixBase& m) {
    const Structure st = m.get_structure();
    const DataType d = m.get_data_type();
    const bool f64 = d == DataType::FLOAT64;
    const std::complex<double> s = m.get_scalar();
    if (m.rows() != m.cols() || m.rows() == 0 || s.imag() != 0.0 || !std::isfinite(s.real()) || cls::bit_view(m) ||
        cls::closure(m) || !m.shared_mapper())
        return BlockKind::None;
    // A pending dense float64 element-wise result (astype's cast, a solver's dtype=): computed
    // once, its storage's own plan placing it (block_product), then read as stored.
    if (m.shared_mapper()->is_pending()) {
        const auto r = elementwise_rows(m);
        return r && f64 && st == Structure::DENSE && !r->layout && !m.is_transposed()
                   ? BlockKind::Pending
                   : BlockKind::None;
    }
    // float32 storage multiplies in single precision, as its matrix-vector product does (the
    // block in float32: block_product).
    const bool real = is_blas_dtype(d) && !is_complex_dtype(d);  // float32 or float64
    if (st == Structure::DENSE && real) return BlockKind::Dense;
    if (st == Structure::DENSE && is_int_dtype(d)) return BlockKind::DenseRows;
    if (real && !m.is_subview() &&
        (st == Structure::TRIANGULAR || st == Structure::SYMMETRIC || st == Structure::ANTISYMMETRIC))
        return BlockKind::Packed;
    return BlockKind::None;
}
}  // namespace

// Kernel contract: M a DenseMatrix<T> (T float32 / float64 / complex64 / complex128) with any
// transpose, conjugation, factor and window; x a DenseVector<T> (a factor allowed, not a
// conjugated complex one); y a DenseVector<T> of M's rows. One ?gemv a panel of stored rows.
bool cpu::dense_gemv(const MatrixBase& m, const VectorBase& v, VectorBase& out, StoredMagnitudes* seen) {
    require_blas_dims({m.rows(), m.cols(), m.base_cols()}, "matrix-vector product");
    const DataType d = m.get_data_type();
    if (m.get_structure() != Structure::DENSE || v.get_structure() != Structure::VECTOR || v.get_data_type() != d ||
        out.get_data_type() != d)
        return false;
    bool done = false;
    visit_dtype(d, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            if ((rules::Rules<T>::is_complex && v.is_conjugated()) || out.size() != m.rows() || v.size() != m.cols())
                throw std::logic_error("dense_gemv: contract violated (conjugated vector or sizes)");
            if (seen && m.is_subview()) throw std::logic_error("dense_gemv: magnitudes of a window");
            OperandPieces<T> x(v, OperandPieces<T>::As::Stored);
            ResultPieces<T> y(out);
            dense_panels<T>(m, dense_alpha<T>(m, v.get_scalar()), x, 1, y, seen);
            y.finish();
            out.set_scalar(1.0);
            done = true;
        }
    });
    if (done) debug_trace::set_last("cpu.matvec.gemv");
    return done;
}

// Kernel contract: src a DenseMatrix<T> (T float32 / float64 / complex64 / complex128; any
// transpose, conjugation and window, no factor); rows and cols a stepped selection of its logical
// rows and columns (any nonzero step, negative ones too); x a DenseVector<T> without factor or
// conjugation; y a DenseVector<T>. y = op(src[rows, cols]) x, op the transpose when `tr` (x @
// src[rows, cols]). The selection is read where it is used (catalog 501, A15): the panels of its
// stored rows, the gathered copy's (row_panels of the selected width), each gathered into a
// scratch panel, in the selection's order, from the stored rows it selects, then the panel's BLAS
// call. So the copy's product is computed (the same panels, the same calls) without the copy:
// a file's selected rows are read, each once, their selected span only, and nothing is written.
namespace {
int64_t last_of(const StepAxis& a) { return static_cast<int64_t>(a.first) + a.step * static_cast<int64_t>(a.count - 1); }

// o[q] = s[q step] for q < n.
template <typename T>
void gather_run(const T* s, int64_t step, uint64_t n, T* o) {
    if (step == 1) std::memcpy(static_cast<void*>(o), s, n * sizeof(T));
    else for (uint64_t q = 0; q < n; ++q) o[q] = s[static_cast<int64_t>(q) * step];
}

// selection_gemv's work for one dtype (a function template, not a generic lambda: MSVC).
template <typename T>
void selection_panels(const DenseMatrix<T>& src, StepAxis sr, StepAxis sc, bool op_t, bool conj, OperandPieces<T>& x, ResultPieces<T>& y) {
    const T* base = src.data(PYCAUSET_READ);
    const uint64_t bc = src.base_cols(), n = sc.count;
    const int64_t c_lo = std::min<int64_t>(static_cast<int64_t>(sc.first), last_of(sc));
    const uint64_t span = static_cast<uint64_t>(std::abs(sc.step)) * (n - 1) + 1;  // a row's selected run
    const int64_t pitch = sr.step * static_cast<int64_t>(bc);                   // its stored rows apart
    const T* first = base + sr.first * bc;
    auto row_at = [first, pitch](uint64_t i) { return first + static_cast<int64_t>(i) * pitch; };
    // Untransposed: the copy's ?gemv row blocks (ooc::gemv_row_blocks, NumPy's bits), in pieces of
    // whole blocks; transposed: the copy's panels.
    const bool blocks = !op_t && !conj;
    const uint64_t cap = ooc::kPanelBytes;  // (a gathered panel's scratch: at most a panel)
    const std::vector<uint64_t> bl =
        blocks ? ooc::gemv_row_blocks(sr.count, n, true, ooc::gemv_block_rows(n, n * sizeof(T), cap)) : std::vector<uint64_t>{};
    const ooc::GemvPieces g = blocks ? ooc::gemv_pieces(bl, n * sizeof(T), cap) : ooc::GemvPieces{};
    const std::vector<uint64_t> starts = blocks ? g.rows : ooc::row_panels(sr.count, n * sizeof(T));
    uint64_t widest = 0;
    for (size_t q = 0; q + 1 < starts.size(); ++q) widest = std::max(widest, starts[q + 1] - starts[q]);
    const core::Plan held = scratch_plan<T>(widest * n);
    const core::PoolScratch<T> panel(widest * n);
    T* out = panel.get();
    auto compute = [&](uint64_t i0, uint64_t i1) {
        ParallelForRange(i0, i1, [&](size_t r0, size_t r1) {
            for (size_t i = r0; i < r1; ++i) gather_run(row_at(i) + sc.first, sc.step, n, out + (i - i0) * n);
        }, std::max<size_t>(1, (size_t{1} << 14) / n));
        if (blocks) {
            const size_t p = static_cast<size_t>(std::lower_bound(g.rows.begin(), g.rows.end(), i0) - g.rows.begin());
            ooc::gemv_blocks<T>(bl, g.first[p], g.first[p + 1], i0, panel, static_cast<blas_int>(n), n, T(1), x.at(0, n), y.at(i0, i1));
        } else {
            ooc::panel_call<T>(op_t, conj, i0 == 0, static_cast<blas_int>(i1 - i0), n, panel, static_cast<blas_int>(n), T(1),
                               op_t ? x.at(i0, i1) : x.at(0, n), 1, op_t ? y.at(0, n) : y.at(i0, i1));
        }
        if (!op_t) y.done(i0, i1);
    };
    // The selected rows read by the stored-rows source (each row's selected run, the first piece
    // asked for too: a backward walk's faults get no read-around, x @ A[::-2] of a file 3x the
    // time) in storage order: a negative row step's panels are those of the rows counted from the
    // last, walked backward, so they are the same panels in the same order (the sums' order)
    // whatever the step's sign.
    const uint64_t m = sr.count;
    const bool up = pitch > 0;
    const char* lo = reinterpret_cast<const char*>(row_at(up ? 0 : m - 1) + c_lo);
    const uint64_t pb = static_cast<uint64_t>(std::abs(pitch)) * sizeof(T);
    std::vector<uint64_t> stored(starts.size());
    for (size_t q = 0; q < starts.size(); ++q) stored[q] = up ? starts[q] : m - starts[starts.size() - 1 - q];
    io::StoredRows(io::pitched_rows(lo, m, pb, &src), {std::move(stored), span * sizeof(T), !up},
                   io::Passes::again)
        .for_each([&](const io::RowPiece& q) { up ? compute(q.r0, q.r1) : compute(m - q.r1, m - q.r0); });
    if (op_t) y.done(0, n);
    y.finish();
}
}  // namespace

bool cpu::selection_gemv(const MatrixBase& src, StepAxis rows, StepAxis cols, bool tr, const VectorBase& x, VectorBase& y) {
    const DataType d = src.get_data_type();
    if (src.get_structure() != Structure::DENSE) {
        // Packed storage, a window (571): the packed kernel over the stored rows it reaches; the
        // transpose's window for op = T (src^T[cols, rows]).
        if (rows.step != 1 || cols.step != 1 || x.get_scalar() != std::complex<double>(1.0, 0.0) || x.is_conjugated())
            return false;
        const auto t = tr ? src.transpose() : nullptr;
        if (tr) std::swap(rows, cols);
        return cpu_detail::packed_window_matvec(tr ? *t : src, {rows.first, rows.first + rows.count, cols.first,
                                                               cols.first + cols.count}, x, y);
    }
    if (src.get_structure() != Structure::DENSE || src.get_scalar() != std::complex<double>(1.0, 0.0) ||
        x.get_data_type() != d || y.get_data_type() != d || x.get_structure() != Structure::VECTOR ||
        x.get_scalar() != std::complex<double>(1.0, 0.0) || x.is_conjugated() || rows.step == 0 || cols.step == 0)
        return false;
    // The selection in storage coordinates: its stored rows sr, its stored columns sc.
    const bool st = src.is_transposed();
    StepAxis sr = st ? cols : rows, sc = st ? rows : cols;
    sr.first += src.row_offset();
    sc.first += src.col_offset();
    if (sr.count == 0 || sc.count == 0 || std::min<int64_t>(static_cast<int64_t>(sr.first), last_of(sr)) < 0 ||
        std::min<int64_t>(static_cast<int64_t>(sc.first), last_of(sc)) < 0 ||
        static_cast<uint64_t>(std::max<int64_t>(static_cast<int64_t>(sr.first), last_of(sr))) >= src.base_rows() ||
        static_cast<uint64_t>(std::max<int64_t>(static_cast<int64_t>(sc.first), last_of(sc))) >= src.base_cols())
        throw std::logic_error("selection_gemv: the selection is outside the storage");
    const bool op_t = st != tr;  // the stored panels' product: transposed or not
    require_blas_dims({sr.count, sc.count}, "matrix-vector product");
    bool done = false;
    visit_dtype(d, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            if (x.size() != (op_t ? sr.count : sc.count) || y.size() != (op_t ? sc.count : sr.count))
                throw std::logic_error("selection_gemv: contract violated (sizes)");
            OperandPieces<T> xp(x, OperandPieces<T>::As::Stored);
            ResultPieces<T> yp(y);
            selection_panels<T>(cls::expect<DenseMatrix<T>>(src), sr, sc, op_t, rules::Rules<T>::is_complex && src.is_conjugated(), xp, yp);
            y.set_scalar(1.0);
            done = true;
        }
    });
    if (done) debug_trace::set_last("cpu.matvec.selection_panels");
    return done;
}

// Kernel contract: s the stored rows of a pending dense element-wise result of `rows` x `cols`
// (elementwise_rows; T float32 / float64 / complex64 / complex128); x a DenseVector<T> without
// factor or conjugation; y a DenseVector<T>. y = op(R) x for R the result's storage, op the
// transpose when `tr`: the panels of its stored rows (the panel product's, the shape's only) made
// from one read of the operands' rows (make_rows: the eager result's values), then the panel's
// BLAS call. So the values are the eager result's product, bit for bit, and each file is read
// once, nothing n x n written (row 9, (A + A) @ v).
bool cpu::rows_gemv(const ElementwiseRows& s, uint64_t sr, uint64_t sc, bool tr, const VectorBase& x, VectorBase& y) {
    const DataType d = s.dtype;
    if (x.get_data_type() != d || y.get_data_type() != d || x.get_structure() != Structure::VECTOR ||
        x.get_scalar() != std::complex<double>(1.0, 0.0) || x.is_conjugated())
        return false;
    require_blas_dims({sr, sc}, "matrix-vector product");
    bool done = false;
    visit_dtype(d, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            if (s.bytes != sr * sc * sizeof(T)) return;  // (not dense rows of this shape)
            if (y.size() != (tr ? sc : sr) || x.size() != (tr ? sr : sc))
                throw std::logic_error("rows_gemv: contract violated (sizes)");
            OperandPieces<T> xs(x, OperandPieces<T>::As::Stored);
            ResultPieces<T> ys(y);
            if (sr == 0) {
                std::fill_n(ys.at(0, y.size()).get(), y.size(), T(0));
            } else {
                const uint64_t row_bytes = sc * sizeof(T);
                // Untransposed: the eager result's ?gemv row blocks (NumPy's bits) in pieces of whole blocks.
                const uint64_t cap = ooc::kPanelBytes;  // (a gathered panel's scratch: at most a panel)
                const std::vector<uint64_t> bl =
                    tr ? std::vector<uint64_t>{} : ooc::gemv_row_blocks(sr, sc, true, ooc::gemv_block_rows(sc, row_bytes, cap));
                const ooc::GemvPieces g = tr ? ooc::GemvPieces{} : ooc::gemv_pieces(bl, row_bytes, cap);
                io::StoredRows(io::pitched_rows(nullptr, sr, row_bytes, false), {tr ? ooc::row_panels(sr, row_bytes) : g.rows},
                               io::Passes::once, made_rows(s))
                    .for_each([&](const io::RowPiece& q) {
                        const core::Ram<const T> p = q.block<T>();
                        if (tr) {
                            ooc::panel_call<T>(tr, false, q.r0 == 0, static_cast<blas_int>(q.r1 - q.r0), sc, p, static_cast<blas_int>(sc), T(1),
                                               xs.at(q.r0, q.r1), 1, ys.at(0, sc));
                        } else {
                            ooc::gemv_blocks<T>(bl, g.first[q.index], g.first[q.index + 1], q.r0, p, static_cast<blas_int>(sc), sc, T(1),
                                                xs.at(0, sc), ys.at(q.r0, q.r1));
                            ys.done(q.r0, q.r1);
                        }
                    });
            }
            if (tr || sr == 0) ys.done(0, y.size());
            ys.finish();
            y.set_scalar(1.0);
            done = true;
        }
    });
    if (done) debug_trace::set_last("cpu.matvec.rows_panels");
    return done;
}

// Kernel contract (the eigensolver's block product, matrix_block_multiply): M square, a real
// finite factor, not a view over bits or a closure, with storage of its own, and one of: dense
// float64 or float32 (any transpose and window), dense integer storage (read in float64), a
// float64 or float32 triangle or symmetric / antisymmetric class (no window); float32 storage
// is multiplied in float32. X and Y n x w row-major float64, w
// >= 1. Y = M X, each column M x_c to rounding (not bit for bit M's matrix-vector product: one
// ?gemm or one packed pass for all w columns), from one read of M's storage.
bool cpu::block_product_ok(const MatrixBase& m) { return block_kind(m) != BlockKind::None; }

bool cpu::block_product(const MatrixBase& m, core::Ram<const double> x, uint64_t w, core::Ram<double> y) {
    BlockKind kind = block_kind(m);
    const uint64_t n = m.rows();
    if (kind == BlockKind::None || w < 1) return false;
    // A pending cast is computed once (its first pass) and read as stored: converting every pass
    // cost 1.5x the time (eigvalsh, n = 6,000, k = 5: 5.35 s against 3.51 s). Past the room its
    // storage is a file, by the storage's own plan; reading it a panel at a time unwritten is the
    // streaming read's (#420).
    if (kind == BlockKind::Pending) {
        (void)m.require_mapper()->get_data(PYCAUSET_READ);  // (computes the pending storage)
        kind = block_kind(m);
        if (kind == BlockKind::None || kind == BlockKind::Pending) return false;
    }
    require_blas_dims({n, m.base_cols(), n * w}, "block product");
    bool single = false;  // float32 storage
    visit_dtype(m.get_data_type(), [&](auto tag) { single = std::is_same_v<typename decltype(tag)::type, float>; });
    if (single) {
        // Single precision, as M's matrix-vector product: X rounded to float32, one ?sgemm a panel
        // (or the packed kernel in float32), Y widened. The block of 4 had been 4 single products
        // (sgemv each, one read of M's storage each): eigvalsh n = 5,000, 1.55 s against 0.98 s
        // in float64 (PR 425).
        const core::Plan held = scratch_plan<float>(2 * n * w);
        const core::PoolScratch<float> xf(n * w), yf(n * w);
        for (uint64_t i = 0; i < n * w; ++i) xf.get()[i] = static_cast<float>(x[i]);
        if (kind == BlockKind::Dense) {
            OperandPieces<float> X(xf, w);
            ResultPieces<float> Y(yf, w);
            dense_panels<float>(m, dense_alpha<float>(m, 1.0), X, w, Y);
            debug_trace::set_last("cpu.block.sgemm");
        } else {
            if (!packed_product<float>(m, xf.get(), w, yf.get())) return false;
            debug_trace::set_last("cpu.block.packed");
        }
        for (uint64_t i = 0; i < n * w; ++i) y[i] = static_cast<double>(yf.get()[i]);
        return true;
    }
    if (kind == BlockKind::Dense) {
        OperandPieces<double> X(x, w);
        ResultPieces<double> Y(y, w);
        dense_panels<double>(m, dense_alpha<double>(m, 1.0), X, w, Y);
        debug_trace::set_last("cpu.block.gemm");
        return true;
    }
    if (kind == BlockKind::Packed) {
        if (!packed_product<double>(m, x.get(), w, y.get())) return false;
        debug_trace::set_last("cpu.block.packed");
        return true;
    }
    // Dense integer storage: a panel of rows at a time in float64 (the value reader), one ?gemm.
    const uint64_t pr = std::min<uint64_t>(ooc::panel_rows(n * sizeof(double)), n);
    const core::Plan held = scratch_plan<double>(pr * n);
    const core::PoolScratch<double> buf(pr * n);
    for (uint64_t i0 = 0; i0 < n; i0 += pr) {
        const uint64_t i1 = std::min(n, i0 + pr);
        read_rows(m, i0, i1, buf.get());
        blas::gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<blas_int>(i1 - i0), static_cast<blas_int>(w),
                   static_cast<blas_int>(n), 1.0, buf, static_cast<blas_int>(n), x, static_cast<blas_int>(w), 0.0,
                   y + i0 * w, static_cast<blas_int>(w));
    }
    debug_trace::set_last("cpu.block.rows");
    return true;
}

}  // namespace pycauset
