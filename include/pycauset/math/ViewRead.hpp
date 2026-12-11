#pragma once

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
enum class WideKind { Int64, Float64, Complex128 };

// The operand as a plain DenseMatrix<int64_t | double | std::complex<double>> holding its
// logical values (view applied, no structure kept), read through each class's typed `get`
// with one class dispatch per call: no per-element virtual call. Returns nullptr when the
// class has no typed reader for this operand (windows of structured classes, lazy/closure
// classes); callers then read through the virtual accessor.
std::unique_ptr<MatrixBase> read_wide(const MatrixBase& a, WideKind kind);

// Row reader: logical rows [i0, i1) of a into out (row-major, a.cols() wide),
// typed and view-applied, O(rows x cols) memory instead of the whole matrix. The diagonal
// reader fills min(rows, cols) entries. Same element rules and the same `false` cases as
// read_wide (windows of structured classes, lazy closures): callers then read virtually.
// Whether read_rows reads a (it does not read windows of structured or bit classes).
bool rows_readable(const MatrixBase& a);
bool read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, int64_t* out);
bool read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, double* out);
bool read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, std::complex<double>* out);
bool read_diagonal(const MatrixBase& a, int64_t* out);
bool read_diagonal(const MatrixBase& a, double* out);
bool read_diagonal(const MatrixBase& a, std::complex<double>* out);
// The diagonal at `offset` (NumPy's: (i, i + offset) above the main one, (i - offset, i) below),
// diagonal_length entries; the same false cases.
uint64_t diagonal_length(uint64_t rows, uint64_t cols, int64_t offset);
bool read_diagonal(const MatrixBase& a, int64_t offset, int64_t* out);
bool read_diagonal(const MatrixBase& a, int64_t offset, double* out);
bool read_diagonal(const MatrixBase& a, int64_t offset, std::complex<double>* out);
// The same values rounded once to complex64: a complex64 matrix's own diagonal, without the
// complex128 copy (widening and narrowing again is a large part of a small diagonal's cost).
bool read_diagonal(const MatrixBase& a, int64_t offset, std::complex<float>* out);

}  // namespace pycauset
