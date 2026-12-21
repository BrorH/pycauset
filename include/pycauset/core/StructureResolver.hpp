#pragma once

#include <span>

#include "pycauset/core/Types.hpp"

namespace pycauset {
class MatrixBase;
}

namespace pycauset::structure {

// What an element-wise operation f(x, y) declares about itself (documentation/dev/design/OPERATOR_LAYER.md
// §3.2). The class of its result follows from these and the operands' classes alone: one rule for
// every operation of two operands (+ - * /, comparisons, & | ^), none decides its class itself.
struct BinaryAlgebra {
    bool zero = false;     // f(0, 0) = 0 (False for a bool result): a zero both operands share stays
    bool absorbs = false;  // f(0, y) = f(x, 0) = 0: either operand's zeros are the result's
    int swap = 0;          // f(y, x) = f(x, y) (+1) or -f(x, y) (-1): A op A^T is symmetric / antisymmetric
    int negate = 0;        // +1: f(-x, -y) = -f(x, y) (as +); -1: f(-x, y) = f(x, -y) = -f(x, y) (as *)
    bool conj = false;     // f(conj x, conj y) = conj f(x, y): the Hermitian kinds follow the same signs
    bool unit = false;     // f(x, 0) = x: 0 on the right keeps every class (an antisymmetric one too)
};

// The class of a result (the zip family writes every one of them).
struct ResultStructure {
    Structure structure = Structure::DENSE;
    bool has_diagonal = false;  // TRIANGULAR: the result stores its diagonal
};

// The class of f(a, b) as `result_dtype` for operands of one square shape (anything else, a window
// included, is dense: a 1 x 1 operand broadcasts and its partner's structure does not survive it).
// A transposed triangle is a lower one: the entries run such pairs on their transposes
// (ZipEntry.hpp, the orientation rule).
ResultStructure resolve_result_structure(const BinaryAlgebra& f, const MatrixBase& a, const MatrixBase& b,
                                         DataType result_dtype);

// The class of f of N operands of one square shape (pc.where, clip with matrix bounds), anything
// else dense, by the operands' roles:
//   values     f is 0 where all of them are 0 (f.zero; the rest anything): their zero patterns'
//              union; and the result mirrors theirs where all share one sign s (s = -1 for an odd
//              f, f.negate = 1; the Hermitian kinds for f.conj)
//   selectors  their values only pick (where's condition): they must be symmetric to keep a mirror
//   constant   a non-zero 1 x 1 value operand (as its 1 x 1 matrix in neither list): s = +1 only.
ResultStructure resolve_result_structure(const BinaryAlgebra& f, std::span<const MatrixBase* const> values,
                                         std::span<const MatrixBase* const> selectors, bool constant, DataType result_dtype);

// The class of the product a @ b as `result_dtype`: a matrix with its own transpose, X X^T or
// X^T X, is symmetric (X X^H Hermitian); a mirrored matrix times itself, M M, is symmetric
// (Hermitian for the Hermitian kinds): M^T = +-M. Dense otherwise (the triangular and diagonal
// products are the product's kernels: upper @ upper, diagonal @ anything).
ResultStructure resolve_product_structure(const MatrixBase& a, const MatrixBase& b, DataType result_dtype);

// Whether an element-wise result can be stored as class t in dtype dt: the pair is offered
// (DTypeDispatch.hpp), and a bool result keeps zero patterns only. A mirrored bool result is dense
// bits (the family mirrors them by 64 x 64 bit-block transposes): the symmetric family's bytes are
// four times larger, and C | C.T through them took 2.5 times as long at n = 2048.
bool writable(Structure t, DataType dt);

}  // namespace pycauset::structure
