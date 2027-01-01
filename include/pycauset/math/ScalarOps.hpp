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

#include "pycauset/core/Doors.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/MatrixTraits.hpp"
#include "pycauset/core/ScalarArg.hpp"
#include "pycauset/core/Types.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"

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
// a's logical values as plain dense storage of a kernel's own element type.
template <typename T>
std::unique_ptr<DenseMatrix<T>> convert_to(const MatrixBase& a) {
    std::unique_ptr<MatrixBase> out = convert(a, MatrixTraits<T>::data_type);
    auto& typed = cls::expect<DenseMatrix<T>>(*out);
    out.release();
    return std::unique_ptr<DenseMatrix<T>>(&typed);
}
// convert(a, dt, keep) of an operand, prepared for the call's own kernel: never the call's result,
// so it never takes the call's destination (in place or out=; Destination.hpp). Through convert a
// refused x -= D wrote 2 M into x = M * 2 first, and a cast operand took the out= (slot 13's hunt).
std::unique_ptr<MatrixBase> convert_operand(const MatrixBase& a, DataType dt, Keep keep = Keep::Dense);

// No view metadata a kernel could ignore: not transposed, not a window, factor 1, and not a
// conjugated complex matrix. (Structure may be anything.)
bool is_plain(const MatrixBase& a);

// convert(a, a's dtype, Keep::Dense): same dtype (bit stays bit), view folded into storage. For
// kernels that read storage directly.
std::unique_ptr<MatrixBase> write_out(const MatrixBase& a);
// a's logical values become its stored ones, its factor and conjugation folded in (before an assignment into the view):
// convert with a as its destination, in a's own storage where it holds it alone. All or nothing; a class that
// cannot hold a value is the caller's to ask first (the class's check()).
void fold_view(MatrixBase& a);
// write_out(a) as pending storage (the plain dense class, computed on its first read): what save
// computes straight into the file's payload section (`_save_pending`), so a window is written once
// (bug catalog 553: through a temporary storage it was written twice).
std::unique_ptr<MatrixBase> deferred_write_out(const MatrixBase& a);

// Whether a's values under its view are rounded products: half or single storage with a factor
// other than +-1 (ViewValue.hpp's round_to_storage). A kernel that applies the factor
// to a whole result (a norm's |k|, a BLAS alpha) reads such a view written out instead
// (else norm(2.5 * X) of float32 would use the unrounded products).
bool view_rounds_values(const MatrixBase& a);


// a's stored region (view applied) as a new matrix of structure s in a's dtype; entries
// outside the region are not read. Exact for every dtype. Raises for pairs not offered.
std::unique_ptr<MatrixBase> pack_as(const MatrixBase& a, Structure s, bool has_diagonal = false);

// Whether a (view applied) has structure s (SYMMETRIC: A == A.T, ANTISYMMETRIC: A == -A.T with a
// zero diagonal, HERMITIAN: A == conj(A).T), read in tiles (a grid's tile pair by tile pair). Exact for
// integer and bool dtypes (in the dtype's wrapping arithmetic, as NumPy's -A); NumPy's
// isclose(rtol, atol) element by element for float and complex. Raises for a non-square matrix
// and for antisymmetric with an unsigned or bool dtype.
PYCAUSET_DOOR(check) bool has_structure(const MatrixBase& a, Structure s, double rtol, double atol);

// Whether a (view applied) has structure s exactly, with no tolerance: every mirrored pair equal
// (opposite, with a zero diagonal; conjugate) in a's dtype, integers exactly, NaN equal to nothing,
// an unsigned or bool matrix antisymmetric only when zero; false for a non-square matrix. The
// question that picks a solver (eigh with k: symmetric or antisymmetric), where a guess may not
// decide. Read in tiles (each element once, page by page out of core); a grid tile pair by tile
// pair (math/BlockOps.hpp's mirrored_tiles).
// `by_class`: a matrix or grid tile whose class holds s by construction (cls::holds_structure) is
// answered by its class, unread: the top-k solvers' question, which picks a route. Without it every
// value is read, so an antisymmetric matrix holding nan is not exactly antisymmetric (the skew
// solvers then name the nan).
PYCAUSET_DOOR(check) bool has_exact_structure(const MatrixBase& a, Structure s, bool by_class = false);

// For pc.causal_matrix(data): (some value is neither 0 nor 1, some non-zero value is on or below
// the diagonal), read a block of rows at a time.
PYCAUSET_DOOR(check) std::pair<bool, bool> causal_input_check(const MatrixBase& a);

// A DiagonalMatrix of v's dtype with v (view applied) on its diagonal.
std::unique_ptr<MatrixBase> diagonal_from_vector(const VectorBase& v);
// A bool or signed-integer diagonal or identity's n diagonal values (view applied) as a 1 x n
// dense row of its dtype, for the operations whose result is diagonal (the op on the rows, then
// diagonal_from_vector): O(n) where the dense route wrote n x n. Null for other operands.
std::unique_ptr<MatrixBase> diagonal_row(const MatrixBase& m);

}  // namespace pycauset
