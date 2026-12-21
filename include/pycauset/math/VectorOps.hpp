#pragma once

#include "pycauset/math/Compare.hpp"
// Vector arithmetic through the matrix machinery.
//
// A dense vector of length n has the same memory layout as a 1 x n dense matrix of the same
// dtype (bit vectors are padded like a bit-matrix row; complex float16 keeps its two planes).
// So vectors reuse the matrix kernels and their NumPy result-dtype rules (ScalarOps.hpp,
// PromotionResolver) instead of a second, weaker implementation: one source of truth for
// promotion, integer wrapping, exactness and views. Orientation (row/column) is vector
// metadata and is carried over from the left operand.

#include <memory>

#include "pycauset/math/ScalarOps.hpp"

#include <cstdint>

namespace pycauset {

class MatrixBase;
class VectorBase;

// 1 x n matrix over v's storage (no copy for dense vectors; UnitVector is written out).
// The vector's factor and conjugation flag carry over; its orientation does not.
std::unique_ptr<MatrixBase> as_row_matrix(const VectorBase& v);

// Vector over the storage of a 1 x n (or n x 1) result; views are written out first.
std::unique_ptr<VectorBase> as_vector(std::unique_ptr<MatrixBase> m, bool transposed);
// For sum / extremes / norm of a unit vector: the length-2 one-hot vector with its dtype and view
// (same results, no n-element write-out); null otherwise.
std::unique_ptr<VectorBase> unit_reduction_proxy(const VectorBase& v);
// v op k for a unit vector v (longer than 2) and a 1 x 1 operand: a word fill plus the active
// bit, read off the comparison of the length-2 proxy; null otherwise.
std::unique_ptr<VectorBase> unit_vector_compare(const VectorBase& v, const MatrixBase& other, CompareOp op);
// a op b for two unit vectors of one length (longer than 3) and orientation: the same, from
// proxies of length 2 or 3; null otherwise.
std::unique_ptr<VectorBase> unit_vector_compare(const VectorBase& a, const VectorBase& b, CompareOp op);

std::unique_ptr<VectorBase> scalar_op(const VectorBase& v, ScalarOpKind op, const ScalarArg& s);
std::unique_ptr<VectorBase> negate(const VectorBase& v);

enum class VectorBinaryOp { Add, Sub, Mul, Div };
// Element-wise a op b (sizes must match), NumPy result dtype.
std::unique_ptr<VectorBase> binary_op(const VectorBase& a, const VectorBase& b, VectorBinaryOp op);

// NumPy's diagonal(a, offset): the elements (i, i + offset) (offset > 0 above the main
// diagonal, < 0 below), view applied, as a new vector of a's dtype; NumPy's length (empty past
// the corner). Every class, structure and view.
std::unique_ptr<VectorBase> diagonal_of(const MatrixBase& a, int64_t offset);
// NumPy's arange / linspace values: n elements a + i * d of seed's dtype (not bool), where a is
// seed[0] and d is seed[1] - seed[0] (`difference`: NumPy's arange fill from its first two
// values) or seed[1] itself. Computed in the dtype (integers wrap; half precision in single,
// rounded once, as NumPy).
std::unique_ptr<VectorBase> linear_vector(const VectorBase& seed, uint64_t n, bool difference);

}  // namespace pycauset
