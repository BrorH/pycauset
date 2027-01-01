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
// not read: the binding then reads the selection in chunks through the row reader (a route chosen
// by class, named in the kernel log, not a recovery from an error).
//
// Threads and the GIL. Every engine object is touched on the calling thread: the class questions (core/ClassQuestions.hpp),
// the new result, ensure_unique (the write gate, which can replace the storage), the storage
// pins (shared_mapper) and the data pointers. Only a gather's loop over those raw pointers goes
// through `run` (LoopRunner), which the bindings use to release the GIL around a large loop, so
// another Python thread using the same object never races a std::shared_ptr member; a write keeps
// the GIL (scatter_dense says why). Loops are scheduled by ParallelBlocks (core/ParallelUtils.hpp),
// the one rule of the copy kernels.
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "pycauset/core/BufferPool.hpp"

namespace pycauset {

class MatrixBase;
class VectorBase;

// Runs loop(ctx) once, `work` elements of copying: loop touches raw pointers only (no engine or
// Python object). The bindings release the GIL around a large one. Null: called as it is.
using LoopRunner = void (*)(uint64_t work, void (*loop)(const void* ctx), const void* ctx);

// A slice of one axis: positions first + q step for q < count (step nonzero, negative allowed).
struct StepAxis {
    uint64_t first = 0;
    int64_t step = 1;
    uint64_t count = 0;
};

// The positions an axis selects, in order: a list (the caller keeps it alive) or a slice, of
// which no list is made (one of every position was half of a vector's flatten).
class Positions {
public:
    Positions() = default;
    Positions(const uint64_t* list, uint64_t n) : list_(list), n_(n) {}
    Positions(std::span<const uint64_t> list) : list_(list.data()), n_(list.size()) {}
    Positions(const std::vector<uint64_t>& list) : list_(list.data()), n_(list.size()) {}
    Positions(const StepAxis& s) : first_(s.first), step_(s.step), n_(s.count) {}
    static Positions run(uint64_t first, uint64_t n) { return StepAxis{first, 1, n}; }

    uint64_t size() const { return n_; }
    bool empty() const { return n_ == 0; }
    uint64_t operator[](uint64_t k) const { return list_ ? list_[k] : first_ + k * static_cast<uint64_t>(step_); }
    int64_t step() const { return list_ ? 0 : step_; }  // 0: a list
    std::span<const uint64_t> list() const { return {list_, list_ ? n_ : 0}; }  // (empty: a slice) a loop over it vectorizes
    // One axis of pairs (rows[k], cols[k]): a list, or one position for every pair (then this
    // object's own: keep it alive). Plain, so that no pair asks whether its axis is a slice.
    const uint64_t* pair_axis() const {
        if (!list_ && n_ > 1) throw std::invalid_argument("Positions: an axis of pairs is a list or one position");
        return list_ ? list_ : &first_;
    }
    // p[0], p[0] + 1, ...: one memcpy instead of a gather, no list to read for a slice.
    bool is_run() const {
        if (!list_) return n_ == 1 || (n_ > 0 && step_ == 1);
        for (uint64_t k = 1; k < n_; ++k)
            if (list_[k] != list_[0] + k) return false;
        return n_ > 0;
    }
    Positions from(uint64_t k) const { return part(k, n_ - k); }
    Positions part(uint64_t k, uint64_t n) const { return list_ ? Positions(list_ + k, n) : StepAxis{(*this)[k], step_, n}; }

private:
    const uint64_t* list_ = nullptr;
    uint64_t first_ = 0;
    int64_t step_ = 1;
    uint64_t n_ = 0;
};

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
// Any class: the logical values at the paired positions (rows[k], cols[k]) as a vector of a's
// dtype, each run of equal rows read once by the row reader (A[mask] of a structured class).
std::unique_ptr<VectorBase> gather_rows_points(const MatrixBase& a, Positions rows, Positions cols);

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
std::unique_ptr<MatrixBase> window_copy(const MatrixBase& a, Positions rows, uint64_t c0, uint64_t width);

// The principal window [a, a + len) x [a, a + len) of packed storage (a triangle, not transposed,
// or a symmetric-family class; not bits nor a view over them) in its own class: each stored row's
// first stored values, copied through the result's sink, the view kept (catalog 571: the window
// was gathered as dense logical rows, its lower part from the stored columns, then packed). Null
// for anything else.
std::unique_ptr<MatrixBase> packed_principal_window(const MatrixBase& m, uint64_t a, uint64_t len);

// A NumPy bool array as a 2-D mask: one byte per element, rows x cols, `byte_stride` bytes a row.
// The caller keeps it alive.
struct MaskRows {
    const uint8_t* bytes = nullptr;
    uint64_t byte_stride = 0;
    uint64_t rows = 0;
    uint64_t cols = 0;
};

// Index results: the positions of the non-zero logical values of a matrix (view folded in), in
// row-major order (NumPy's nonzero / argwhere / flatnonzero order, and A[mask]'s). The one tool for
// every index result: a bool operand of any class or view is read as bit words (a plain dense
// or causal matrix in its own storage, any other through values::bit_words, a band of rows at a
// time), any other dtype as `!= 0` of its logical rows (read_rows, a band at a time: no n^2
// temporary mask), a NumPy mask's bytes packed a band at a time. Two passes: a popcount per row,
// the prefix sum, then each row writes its slice (rows in parallel); a band is read once per pass
// (once for both when the whole mask fits one band). The results are int64 engine objects made by
// ObjectFactory, so a large one is file-backed like any object.
enum class IndexForm {
    Count,      // the count alone
    Pairs,      // rows and cols: two int64 vectors (nonzero, A[mask])
    Flat,       // flat: one int64 vector of i * cols + j (flatnonzero)
    FlatColumn, // matrix: count x 1 of i * cols + j (argwhere of a vector)
    Argwhere,   // matrix: count x 2, row k = (i, j)
};
struct IndexResult {
    uint64_t count = 0;
    std::unique_ptr<VectorBase> rows, cols, flat;
    std::unique_ptr<MatrixBase> matrix;
    // The Pairs form's positions as the gathers and scatters take them.
    std::span<const uint64_t> row_positions() const;
    std::span<const uint64_t> col_positions() const;
};
IndexResult index_positions(const MatrixBase& a, IndexForm form);
IndexResult index_positions(const MaskRows& mask, IndexForm form);

// a[mask]: the values of a dense, non-bool, not transposed matrix at a mask's set positions, in
// row-major order (NumPy's), the mask read as index_positions reads it and each row's values
// written straight into its slice (no position lists). A new dense vector of a's dtype, a's view
// kept or its integer factor folded in, as gather_dense_points. Null for any other `a` (the
// caller takes the positions and a points gather). The mask's shape must be a's.
std::unique_ptr<VectorBase> gather_dense_masked(const MatrixBase& a, const MatrixBase& mask);
std::unique_ptr<VectorBase> gather_dense_masked(const MatrixBase& a, const MaskRows& mask);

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

}  // namespace pycauset
