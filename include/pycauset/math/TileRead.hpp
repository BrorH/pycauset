#pragma once
// Bulk reads of an operand stored in T, shared by the element-wise kernels that walk rows in
// tiles (bitwise operations, comparisons): read in place when plain dense, a tile of rows at a
// time when the class has raw_rows (math/RawRows.hpp), written out otherwise by the caller.
#include <algorithm>
#include <complex>
#include <cstdint>
#include <type_traits>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"

namespace pycauset::tile {

// A plain dense matrix of T over its whole storage: its data() is the logical matrix.
template <typename T>
bool plain_dense(const MatrixBase& m) {
    return dynamic_cast<const DenseMatrix<T>*>(&m) != nullptr && is_plain(m) && m.rows() == m.base_rows() &&
           m.cols() == m.base_cols();
}

// An operand stored in T with no factor or conjugation, readable in bulk: rows are read tile by
// tile, nothing is written out first. `as_stored`: any view, which the caller applies to the
// stored values read_tile gives (the view rule's value, as compare_scalar's factor loop).
template <typename T>
bool bulk_readable(const MatrixBase& m, bool as_stored = false) {
    if (!as_stored && (m.get_scalar() != std::complex<double>(1.0, 0.0) || m.is_conjugated())) return false;
    bool ok = false;
    visit_matrix(m, [&](const auto& typed) {
        using M = std::decay_t<decltype(typed)>;
        using In = std::decay_t<decltype(typed.get(0, 0))>;
        if constexpr (std::is_same_v<In, T> && has_raw_rows_v<T, M>)
            ok = (!m.is_subview() || std::is_same_v<M, DenseMatrix<T>>) && bit_view_rows_readable(typed);
    });
    return ok;
}

// fn(i, j0, j1) over rows x column spans in parallel, j0 a multiple of 64 (a span is whole words
// of a bit row). A vector is one long row (Adding Operations §7): rows alone ran it on one thread
// (x == y of two scaled float32 vectors: 6.8 ms at 2^20, NumPy 0.33). Fewer than 32
// rows split their columns into spans of about 16K.
template <typename F>
inline void row_spans(uint64_t rows, uint64_t cols, F&& fn) {
    const uint64_t spans = rows >= 32 ? 1 : std::clamp<uint64_t>(cols >> 14, 1, 64);
    const uint64_t span = ((cols + spans - 1) / spans + 63) & ~uint64_t{63};
    ParallelFor(0, rows * spans, [&](size_t t) {
        const uint64_t i = t / spans, j0 = (t % spans) * span;
        if (j0 < cols) fn(i, j0, std::min(cols, j0 + span));
    });
}

// Logical rows [r0, r1) of a bulk_readable operand into dst (row-major, cols per row).
template <typename T>
bool read_tile(const MatrixBase& m, uint64_t r0, uint64_t r1, T* dst) {
    bool ok = false;
    visit_matrix(m, [&](const auto& typed) {
        using M = std::decay_t<decltype(typed)>;
        using In = std::decay_t<decltype(typed.get(0, 0))>;
        if constexpr (std::is_same_v<In, T> && has_raw_rows_v<T, M>) ok = raw_rows<T>(typed, r0, r1, dst);
    });
    return ok;
}

}  // namespace pycauset::tile
