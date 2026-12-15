#pragma once

// Matrix (op) scalar operations: one entry point for `A + s`, `A - s`, `s - A`, `A * s`,
// `A / s`, `s / A` and `-A`.
//
// Result dtype: promotion::resolve_scalar (PromotionResolver.hpp), the one table.
//
// Kernels: a float / complex result of the matrix's dtype is an O(1) scale view (`A * s`,
// `A / s` when 1/s is finite); integer factors are O(1) integer views where the factor stays
// exact; everything else is the map family (MapFamily.hpp) with the operator as its functor,
// which keeps a class where the operator's algebra does.

#include <complex>
#include <cstdint>
#include <memory>
#include <vector>
#include <utility>

#include "pycauset/core/ScalarArg.hpp"
#include "pycauset/core/Types.hpp"

namespace pycauset {

class MatrixBase;
class VectorBase;

std::unique_ptr<MatrixBase> scalar_op(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s);

// -A. Raises std::invalid_argument for bit/bool (NumPy forbids boolean negation).
std::unique_ptr<MatrixBase> negate(const MatrixBase& a);

// The one normaliser: a's logical values (factor, conjugation, transpose and
// window applied) in fresh storage of dtype dt, exact where dt can represent them. Keep::Dense
// gives a plain dense matrix (any structure, any view in); Keep::Structure keeps a's structure
// class where the dtype offers it (promoting operands to a result dtype; pc.materialize).
// Half-precision targets are always dense. A bool target only from bool input (raises otherwise).
enum class Keep { Dense, Structure };
std::unique_ptr<MatrixBase> convert(const MatrixBase& a, DataType dt, Keep keep = Keep::Dense);

// No view metadata a kernel could ignore: not transposed, not a window, factor 1, and not a
// conjugated complex matrix. (Structure may be anything.)
bool is_plain(const MatrixBase& a);

// convert(a, a's dtype, Keep::Dense): same dtype (bit stays bit), view folded into storage. For
// kernels that read storage directly.
std::unique_ptr<MatrixBase> write_out(const MatrixBase& a);

// Whether a's values under its view are rounded products: half or single storage with a factor
// other than +-1 (ViewValue.hpp's round_to_storage). A kernel that applies the factor
// to a whole result (a norm's |k|, a BLAS alpha) reads such a view written out instead
// (else norm(2.5 * X) of float32 would use the unrounded products).
bool view_rounds_values(const MatrixBase& a);


// Rows `rows` (any order, repeats allowed) and columns [c0, c0 + width) of a, logical values, as a
// new dense matrix of a's dtype: bit rows shifted a word at a time, other dtypes read a row at
// a time in their own type; rows in parallel. Null where a factor or conjugation must apply, or
// for a small window of a bit matrix that is not plain bits (the caller's gather then).
std::unique_ptr<MatrixBase> window_copy(const MatrixBase& a, const std::vector<uint64_t>& rows, uint64_t c0,
                                        uint64_t width);

// a's stored region (view applied) as a new matrix of structure s in a's dtype; entries
// outside the region are not read. Exact for every dtype. Raises for pairs not offered.
std::unique_ptr<MatrixBase> pack_as(const MatrixBase& a, Structure s, bool has_diagonal = false);

// Whether a (view applied) has structure s (SYMMETRIC: A == A.T, ANTISYMMETRIC: A == -A.T with a
// zero diagonal, HERMITIAN: A == conj(A).T), read a block of rows and columns at a time. Exact for
// integer and bool dtypes (in the dtype's wrapping arithmetic, as NumPy's -A); NumPy's
// isclose(rtol, atol) element by element for float and complex. Raises for a non-square matrix
// and for antisymmetric with an unsigned or bool dtype.
bool has_structure(const MatrixBase& a, Structure s, double rtol, double atol);

// For pc.causal_matrix(data): (some value is neither 0 nor 1, some non-zero value is on or below
// the diagonal), read a block of rows at a time.
std::pair<bool, bool> causal_input_check(const MatrixBase& a);

// A DiagonalMatrix of v's dtype with v (view applied) on its diagonal.
std::unique_ptr<MatrixBase> diagonal_from_vector(const VectorBase& v);
// A bool or signed-integer diagonal or identity's n diagonal values (view applied) as a 1 x n
// dense row of its dtype, for the operations whose result is diagonal (the op on the rows, then
// diagonal_from_vector): O(n) where the dense route wrote n x n. Null for other operands.
std::unique_ptr<MatrixBase> diagonal_row(const MatrixBase& m);

}  // namespace pycauset
