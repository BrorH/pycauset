#pragma once

#include <algorithm>
#include <complex>
#include <cstdint>
#include <memory>

#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

// Typed readers of the logical values (the view rule: math/ViewValue.hpp). The logical value of
// element (i, j) of any matrix is
//
//     conj?(raw(i, j) * factor)
//
// where raw is the stored value at the (transposed, windowed) storage position, factor is
// the scalar view factor and conj the pending conjugation. Integer storage with an integer
// factor wraps like NumPy; real storage with a real factor multiplies in real
// arithmetic (a factor stored as (-1, -0) gives 0.0 * -1 = -0.0, as NumPy scaling a real
// array; a complex product would give +0.0); the diagonal of an antisymmetric matrix is +0.0
// whatever the factor.

// Logical rows [i0, i1) of a into out (row-major, a.cols() wide), typed and view-applied: each
// class's typed reader (values::read_rows_into), in parallel tiles; windows of structured classes
// through the virtual accessor.
void read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, int64_t* out);
void read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, double* out);
void read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, std::complex<double>* out);
// The diagonal at `offset` (NumPy's: (i, i + offset) above the main one, (i - offset, i) below),
// diagonal_length entries. complex64: rounded once (a complex64 matrix's own diagonal without a
// complex128 copy).
inline uint64_t diagonal_length(uint64_t rows, uint64_t cols, int64_t k) {
    if (k >= 0) return static_cast<uint64_t>(k) >= cols ? 0 : std::min(rows, cols - static_cast<uint64_t>(k));
    const uint64_t m = static_cast<uint64_t>(-(k + 1)) + 1;  // |k| without overflow at INT64_MIN
    return m >= rows ? 0 : std::min(rows - m, cols);
}
void read_diagonal(const MatrixBase& a, int64_t offset, int64_t* out);
void read_diagonal(const MatrixBase& a, int64_t offset, double* out);
void read_diagonal(const MatrixBase& a, int64_t offset, std::complex<double>* out);
void read_diagonal(const MatrixBase& a, int64_t offset, std::complex<float>* out);
// The main diagonal, min(rows, cols) entries.
template <typename W>
void read_diagonal(const MatrixBase& a, W* out) { read_diagonal(a, 0, out); }

}  // namespace pycauset
