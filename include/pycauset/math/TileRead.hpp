#pragma once
// Bulk reads of an operand stored in T, a tile of rows at a time when the class has raw_rows
// (math/RawRows.hpp), written out otherwise by the caller: the gathers and conversions that
// walk rows in tiles.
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
