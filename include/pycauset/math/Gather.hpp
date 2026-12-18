#pragma once
// Indexing kernels: the elements an integer-array, slice or mask subscript selects, read or
// written in one pass over the storage (A[rows, cols], A[r, c] paired, A[i, cols], A[mask], and
// their assignments). The bindings parse the key (src/bindings/matrix_indexing.hpp) and call
// these. Element by element through get() / set() (a copy-on-write check and a storage-version
// bump per write) is far slower than NumPy's gather, so these kernels read and write the storage
// directly.
//
// Positions are in range (the bindings check them; the kernels check again and throw
// std::out_of_range), in any order, repeats allowed. A dense matrix is read at its storage
// (window and transposition applied, its factor and conjugation kept on the result: a copy of
// stored values is still a view of them). Other classes are read by the typed row reader
// (math/ViewRead.hpp), the view folded in. A function returns null (false) for a class it does
// not read; the caller then reads element by element.
//
// Threads and the GIL. Every engine object is touched on the calling thread: the dynamic casts,
// the new result, ensure_unique (the write gate, which can replace the storage), the storage
// pins (shared_mapper) and the data pointers. Only a gather's loop over those raw pointers goes
// through `run` (LoopRunner), which the bindings use to release the GIL around a large loop, so
// another Python thread using the same object never races a std::shared_ptr member; a write keeps
// the GIL (scatter_dense says why). Loops are scheduled by ParallelBlocks (core/ParallelUtils.hpp),
// the one rule of the copy kernels.
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "pycauset/core/BufferPool.hpp"

namespace pycauset {

class MatrixBase;
class VectorBase;

// Runs loop(ctx) once, `work` elements of copying: loop touches raw pointers only (no engine or
// Python object). The bindings release the GIL around a large one. Null: called as it is.
using LoopRunner = void (*)(uint64_t work, void (*loop)(const void* ctx), const void* ctx);

using Positions = std::span<const uint64_t>;

// A DenseMatrix's elements at rows x cols as a new dense matrix (rows.size() x cols.size()) of
// its dtype, a's factor and conjugation kept. A row-major source is copied a row at a time
// (memcpy for contiguous columns, a bit matrix's contiguous columns by window_copy); a transposed
// one in 32 x 32 tiles (bits: 64 rows x 64 columns, a tile owning its words). Null when `a` is not
// a DenseMatrix.
std::unique_ptr<MatrixBase> gather_dense(const MatrixBase& a, Positions rows, Positions cols, LoopRunner run = nullptr);

// out[k] = a(rows[k], cols[k]) for k < count, where an axis of one position repeats it (a fixed
// row: A[i, cols]; a fixed column: A[rows, j]; a length-1 index array paired with a longer one;
// a mask's positions). A new dense vector of a's dtype with a's view kept; an integer factor is
// folded in (wrapping, the view rule's integer case: the vector readers take no integer factor).
// Null when `a` is not a DenseMatrix.
std::unique_ptr<VectorBase> gather_dense_points(const MatrixBase& a, Positions rows, Positions cols, uint64_t count,
                                                LoopRunner run = nullptr);

// A slice of one row (row_fixed) or column of a dense matrix: out[q] = a(fixed, start + q step)
// (or a(start + q step, fixed)) for q < count, as gather_dense_points without a position list
// (`A[0, 1:]` of 3e7 elements built and read one: 0.41 s, NumPy's copy 0.07). Null when `a` is
// not a DenseMatrix of a byte-addressed dtype (bits take gather_dense_points).
std::unique_ptr<VectorBase> gather_dense_line(const MatrixBase& a, bool row_fixed, uint64_t fixed, int64_t start,
                                              int64_t step, uint64_t count, LoopRunner run = nullptr);

// Any class: the logical values (view folded in) at
// rows x cols, each selected row read once. As a dense matrix (rows.size() x cols.size()), or with
// `flat` a vector of rows.size() * cols.size() values (A[i, cols]). The row reader works on the
// engine objects, so this runs on the calling thread's terms (no LoopRunner: the GIL stays held).
std::unique_ptr<MatrixBase> gather_rows(const MatrixBase& a, Positions rows, Positions cols);
std::unique_ptr<VectorBase> gather_rows_flat(const MatrixBase& a, Positions rows, Positions cols);

// Shapes (NumPy's ravel, reshape, triu / tril, flip), any class, the view folded in, through the
// row reader: new dense results of a's dtype, placed in RAM or on disk like any new object.
// gather_flat: a's values in C order (row after row) as a vector. gather_reshaped: the same values
// as a rows x cols matrix (rows * cols elements, as a's). gather_band: a's values where
// lo <= j - i <= hi, zero elsewhere (triu(a, k): lo = k, hi = cols; tril(a, k): lo = -rows,
// hi = k). gather_flipped: the rows (`rows`) and / or the columns (`cols`) in reverse order.
std::unique_ptr<VectorBase> gather_flat(const MatrixBase& a);
std::unique_ptr<MatrixBase> gather_reshaped(const MatrixBase& a, uint64_t rows, uint64_t cols);
std::unique_ptr<MatrixBase> gather_band(const MatrixBase& a, int64_t lo, int64_t hi);
std::unique_ptr<MatrixBase> gather_flipped(const MatrixBase& a, bool rows, bool cols);

// Rows `rows` (any order, repeats allowed) and columns [c0, c0 + width) of a, logical values, as a
// new dense matrix of a's dtype (gather_rows: bits as words, values::bit_words; other dtypes read
// a row at a time in their own type); rows in parallel. Null where a factor or conjugation must
// apply (the caller's gather then).
std::unique_ptr<MatrixBase> window_copy(const MatrixBase& a, const std::vector<uint64_t>& rows, uint64_t c0,
                                        uint64_t width);

// A 2-D boolean mask, rows x cols, row-major: bit-packed rows (`words`, `word_stride` words a
// row: a plain DenseMatrix<bool>'s storage) or one byte per element (`bytes`, `byte_stride`
// bytes a row: a NumPy bool array). Exactly one of the two is set. The caller keeps it alive.
struct MaskRows {
    const uint64_t* words = nullptr;
    uint64_t word_stride = 0;
    const uint8_t* bytes = nullptr;
    uint64_t byte_stride = 0;
    uint64_t rows = 0;
    uint64_t cols = 0;
};

// The set positions of a mask in row-major order (NumPy's a[mask] order): a byte mask packed into
// words without a branch, a popcount per row, then each row's positions by count-trailing-zeros
// into its slice (rows in parallel for a large mask). Uninitialised pooled storage, 16 bytes a
// position: no zero fill of what is written next.
struct MaskPositions {
    std::unique_ptr<core::PoolScratch<uint64_t>> row_buf, col_buf;
    uint64_t count = 0;
    Positions rows() const { return {row_buf->get(), count}; }
    Positions cols() const { return {col_buf->get(), count}; }
};
MaskPositions mask_positions(const MaskRows& mask, LoopRunner run = nullptr);

// The right-hand side of a scatter: a plain DenseMatrix of the target's dtype (broadcast as
// NumPy: an axis of length 1 repeats; `as_column`: a 1 x n value runs down a column target,
// A[rows, j] = v), or `scalar`, one T (a bool for bits) for every position.
struct ScatterValues {
    const MatrixBase* matrix = nullptr;
    const void* scalar = nullptr;
    bool as_column = false;
};

// a[rows, cols] = values for a DenseMatrix whose view is folded (factor 1, not conjugated: the
// caller folds it, as every write). Grid targets rows x cols, or with `paired` the positions
// (rows[k], cols[k]) (an axis of one position repeats). The caller has checked the broadcast.
// ensure_unique once (the write gate: copy on write, the derived-value cache), then pointer
// writes. Repeated positions keep the last value, as NumPy: in order on one thread unless the
// positions cannot repeat (increasing row positions of a grid, increasing paired positions such
// as a mask's), which go in parallel; bit targets on one thread. False when `a` is not a
// DenseMatrix.
//
// A write keeps the caller's locks (no LoopRunner: the bindings hold the GIL throughout). With
// the GIL released, another Python thread could take a view of the storage being written (a view
// shares it until a write separates them: copy on write), and the rest of the loop would change
// that view, an object the write does not own. A gather writes only its own new result, so its
// loop can run unlocked: a writer of the source meanwhile copies first (the gather's pin is a
// second owner).
bool scatter_dense(MatrixBase& a, Positions rows, Positions cols, bool paired, const ScatterValues& values);
// The same for a grid whose columns are the run col_start ... col_start + col_count - 1: no list
// of the columns (v[:] = 1 of a long vector would otherwise build and check a position per element).
bool scatter_dense_run(MatrixBase& a, Positions rows, uint64_t col_start, uint64_t col_count, const ScatterValues& values);

}  // namespace pycauset
