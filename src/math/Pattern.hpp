#pragma once
// Patterns and an operation's declared algebra (documentation/dev/design/OPERATOR_LAYER.md §3.2): which
// elements a class stores, and the class an element-wise map gives, from what the map does to 0,
// to a sign and to a conjugate. One rule for every map; no operation decides its class itself.

#include <cstdint>

#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/core/Types.hpp"
#include "pycauset/core/WorkCount.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset::pattern {

// What an element-wise map f declares about itself.
struct Algebra {
    bool zero = false;        // f(0) = 0: a triangle or a diagonal keeps its class
    int parity = 0;           // 1 odd (f(-x) = -f(x)), 2 even (f(-x) = f(x)), 0 neither
    int conj = 0;             // +1: f(conj z) = conj f(z) and reals to reals (a Hermitian matrix stays
                              // one); -1: f(conj z) = -conj f(z) (z -> 1j * z: Hermitian <-> skew-Hermitian)
    bool branch_cut = false;  // complex f with a branch cut: on the cut the value depends on the
                              // sign of a zero part, which a mirrored element (-z) does not carry
                              // as the stored one does, so its parity is not used for complex operands
};

// The class f gives a whole square matrix of class st (complex values: `complex`).
inline Structure class_under(Structure st, bool complex, Algebra f) {
    if (complex && f.branch_cut) f.parity = 0;
    switch (st) {
        case Structure::TRIANGULAR:
        case Structure::DIAGONAL: return f.zero ? st : Structure::DENSE;
        case Structure::IDENTITY: return f.zero ? Structure::DIAGONAL : Structure::DENSE;
        case Structure::SYMMETRIC: return Structure::SYMMETRIC;
        case Structure::ANTISYMMETRIC:
            if (f.parity == 2) return Structure::SYMMETRIC;
            return f.parity == 1 && f.zero ? Structure::ANTISYMMETRIC : Structure::DENSE;
        // f(H)_ji = f(conj H_ij) = conj * conj f(H)_ij; a skew-Hermitian S_ji = -conj S_ij adds f's parity.
        case Structure::HERMITIAN:
            return f.conj > 0 ? Structure::HERMITIAN : f.conj < 0 ? Structure::SKEW_HERMITIAN : Structure::DENSE;
        case Structure::SKEW_HERMITIAN: {
            const int sign = f.conj * (f.parity == 1 ? -1 : f.parity == 2 ? 1 : 0);  // S_ji = sign * conj S_ij
            return sign > 0 ? Structure::HERMITIAN : sign < 0 ? Structure::SKEW_HERMITIAN : Structure::DENSE;
        }
        default: return Structure::DENSE;
    }
}

// The class of f(a) by its algebra (before the result dtype: unary_result).
inline Structure unary_class(const MatrixBase& a, Algebra f) {
    if (a.is_subview() || a.rows() != a.cols()) return Structure::DENSE;
    return class_under(a.get_structure(), is_complex_dtype(a.get_data_type()), f);
}

// Whether a's class holds f(a) (a window: the class it is cut from), so an O(1) view of a with f
// folded into its view state (a factor) is f(a): H * 1j is neither Hermitian nor skew-Hermitian.
// An identity holds what a diagonal does (a constant one); a class with no structure (dense, an
// expression: what x -> x maps to dense) holds anything.
inline bool keeps_class(const MatrixBase& a, Algebra f) {
    const Structure st = a.get_structure();
    const bool complex = is_complex_dtype(a.get_data_type());
    const Structure r = class_under(st, complex, f);
    return r == st || (st == Structure::IDENTITY && r == Structure::DIAGONAL) ||
           class_under(st, complex, Algebra{true, 1, 1, false}) == Structure::DENSE;
}

// The class of f(a) as `result` dtype. A triangle here is an upper one (a lower triangle is mapped
// through its transpose: map::unary); a window or a rectangle is dense; a real result of a
// Hermitian class is symmetric (|z| of a Hermitian matrix); a class the result dtype does not
// offer is dense (an antisymmetric matrix cast to uint8).
inline Structure unary_result(const MatrixBase& a, Algebra f, DataType result) {
    Structure st = unary_class(a, f);
    if (!is_complex_dtype(result))
        st = st == Structure::HERMITIAN ? Structure::SYMMETRIC : st == Structure::SKEW_HERMITIAN ? Structure::ANTISYMMETRIC : st;
    return st == Structure::DENSE || is_offered(st, result) ? st : Structure::DENSE;
}

// The columns [j0, j1) a class stores in row i of n (an upper triangle from its diagonal, or
// past it when strict; the symmetric family's upper half with the diagonal; a diagonal's one).
struct Columns {
    uint64_t j0, j1;
};
inline Columns stored_columns(Structure st, bool has_diagonal, uint64_t i, uint64_t n) {
    switch (st) {
        case Structure::DENSE: return {0, n};
        case Structure::DIAGONAL: return {i, i + 1};
        case Structure::TRIANGULAR: return {has_diagonal ? i : i + 1, n};
        default: return {i, n};  // the symmetric family
    }
}

// The values a class stores of a rows x n matrix: stored_columns summed over its rows (closed
// form). A family's loop walks them: its work (core/WorkCount.hpp, kernels), one unit a value.
inline uint64_t stored_count(Structure st, bool has_diagonal, uint64_t rows, uint64_t n) {
    if (st == Structure::DENSE || st == Structure::VECTOR || rows != n) return rows * n;
    if (st == Structure::DIAGONAL || st == Structure::IDENTITY) return n;
    if (st == Structure::TRIANGULAR && !has_diagonal) return n * (n - (n > 0)) / 2;
    return n * (n + 1) / 2;  // packed-ok (a count: the triangle with its diagonal, the symmetric family)
}

// Whether m is a triangle that stores its diagonal (false for every other class).
inline bool has_diagonal(const MatrixBase& m) {
    return m.get_structure() == Structure::TRIANGULAR && cls::stored_diagonal(m);
}

// A family's loop over m's stored values (the result it writes, or the operand it reduces),
// counted as it is handed out: one unit a value, under
// the family's route (core/WorkCount.hpp).
inline void count_loop(const MatrixBase& m, work::Route route) {
    work::add(double(stored_count(m.get_structure(), has_diagonal(m), m.rows(), m.cols())), route);
}

// Where m's structural zeros are (ViewValue.hpp's structural-zero rule: 0 times anything is 0): a
// triangle's empty part, a diagonal or identity's off-diagonal, an antisymmetric diagonal.
// Decided once per operand; at(i, j) is the per-element test.
struct StructuralRule {
    enum Kind { None, OffDiagonal, Diagonal, Triangle } kind = None;
    bool transposed = false, with_diagonal = false;
    explicit StructuralRule(const MatrixBase& m) {
        switch (m.get_structure()) {
        case Structure::DIAGONAL:
        case Structure::IDENTITY:
            kind = OffDiagonal;
            break;
        case Structure::ANTISYMMETRIC:
            kind = Diagonal;
            break;
        case Structure::TRIANGULAR:
            kind = Triangle;
            transposed = m.is_transposed();
            with_diagonal = has_diagonal(m);
            break;
        default:
            break;
        }
    }
    bool at(uint64_t i, uint64_t j) const {
        switch (kind) {
        case OffDiagonal:
            return i != j;
        case Diagonal:
            return i == j;
        case Triangle: {
            const uint64_t r = transposed ? j : i, c = transposed ? i : j;
            return with_diagonal ? r > c : r >= c;
        }
        default:
            return false;
        }
    }
};

// The zero matrix (a zero block, cls::zero_identity) is a structural zero all through (ViewValue.hpp's
// rule; Differences from NumPy): f of it, for an f with f(0) = 0 (a map, a conversion, a product
// with a scalar), is the zero of `result` in its shape, with no storage, whatever f does to inf or
// nan. Null where `a` is not one or `result` holds no factor (bool).
inline std::unique_ptr<MatrixBase> zero_result(const MatrixBase& a, DataType result) {
    if (!rules::holds_factor(result) || !cls::zero_identity(a)) return nullptr;
    return ObjectFactory::create_zero(a.rows(), a.cols(), result);
}
// The same for a product of two operands (`op`: a matmul, rows x cols; an element-wise product of
// one shape), where either is the zero matrix: 0 against inf and nan in the other. Float and
// complex results (an integer product is 0 already, in the dtype its value bounds give).
inline std::unique_ptr<MatrixBase> zero_result(promotion::BinaryOp op, const MatrixBase& a, const MatrixBase& b, uint64_t rows,
                                               uint64_t cols) {
    if (!cls::zero_identity(a, b)) return nullptr;
    const DataType r = promotion::resolve(op, a.get_data_type(), b.get_data_type()).result_dtype;
    if (rules::int_bits(r) != 0 || !rules::holds_factor(r)) return nullptr;
    return ObjectFactory::create_zero(rows, cols, r);
}

}  // namespace pycauset::pattern
