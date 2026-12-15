// Bitwise operations for every structure and view (protocol: Adding Operations).
//
//   entry:      bitwise(a, b, op), bitwise_not(a)
//   result:     bool op bool -> bool; integers: NumPy's promotion (promotion::resolve Add);
//               the class by bitwise_structure
//   normaliser: rows_operand (a window of a structured class written out; views over causal
//               bits kept unless transposed)
//   kernels:    the zip family (ZipBitwise.cpp): integers in their compute dtype, stored as the
//               result's (bitwise results commute with the modular narrowing); bool as a
//               predicate whose bits come word by word. ~a is a ^ (all ones).
#include "pycauset/math/Bitwise.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "ZipArithmetic.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/StructureResolver.hpp"
#include "pycauset/math/Normaliser.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {
namespace {

void require_bitwise_dtype(DataType d, const char* what) {
    if (d != DataType::BIT && !is_int_dtype(d)) {
        throw dtype_error(std::string(what) + " is defined for bool and integer dtypes (got " + dtype_name(d) + ")");
    }
}

// The class of a & | ^ result. & is zero where either operand is (the product's rules), | and ^
// where both are (the sum's rules, A | A^T symmetric included). Bitwise operations are not odd
// functions, so an antisymmetric operand gives no symmetry (a & b at (j, i) is (-a) & (-b)).
// With a scalar k (a 1 x 1 operand): any element-wise function keeps a symmetric matrix
// symmetric; & k, | 0 and ^ 0 keep zeros zero (a triangle, a diagonal); | 0 and ^ 0 are the
// identity (an antisymmetric matrix too).
structure::ResultStructure bitwise_structure(const MatrixBase& a, const MatrixBase& b, BitwiseOp op, DataType r) {
    using S = Structure;
    // A scalar: a dense 1 x 1 operand (a 1 x 1 symmetric matrix keeps its class under ~).
    auto scalar = [](const MatrixBase& m) { return m.rows() == 1 && m.cols() == 1 && m.get_structure() == S::DENSE; };
    const bool sa = scalar(a), sb = scalar(b);
    structure::ResultStructure res;
    if (sa != sb) {
        const MatrixBase& m = sa ? b : a;
        const bool identity = op != BitwiseOp::And && (sa ? a : b).get_element_as_complex(0, 0).real() == 0.0;
        const bool keeps_zero = op == BitwiseOp::And || identity;
        const S st = m.get_structure();
        if (m.is_subview() || m.rows() != m.cols()) return {};
        if (st == S::SYMMETRIC) res = {S::SYMMETRIC, false};
        else if (st == S::ANTISYMMETRIC && identity) res = {S::ANTISYMMETRIC, false};
        else if (st == S::TRIANGULAR && !m.is_transposed() && keeps_zero)
            res = {S::TRIANGULAR, static_cast<const TriangularMatrixBase&>(m).has_diagonal()};
        else if ((st == S::DIAGONAL || st == S::IDENTITY) && keeps_zero) res = {S::DIAGONAL, false};
    } else {
        res = structure::resolve_result_structure(
            op == BitwiseOp::And ? promotion::BinaryOp::ElementwiseMultiply : promotion::BinaryOp::Add, a, b,
            r == DataType::BIT ? DataType::INT8 : r);
        const bool anti = a.get_structure() == S::ANTISYMMETRIC || b.get_structure() == S::ANTISYMMETRIC;
        if (res.structure == S::ANTISYMMETRIC || (res.structure == S::SYMMETRIC && anti)) return {};
        if (res.structure == S::IDENTITY) res = {S::DIAGONAL, false};
    }
    if (res.structure != S::DENSE && !is_offered(res.structure, r)) return {};
    return res;
}

}  // namespace

std::unique_ptr<MatrixBase> bitwise(const MatrixBase& a, const MatrixBase& b, BitwiseOp op) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    require_bitwise_dtype(da, "bitwise &, |, ^");
    require_bitwise_dtype(db, "bitwise &, |, ^");
    // Signed with uint64: no integer dtype holds both (NumPy's TypeError).
    if ((da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da)))
        throw dtype_error(std::string("bitwise ops: no common integer dtype for ") + dtype_name(da) + " and " + dtype_name(db));
    // A 1 x 1 operand on the right (& | ^ commute).
    if (a.rows() == 1 && a.cols() == 1 && !(b.rows() == 1 && b.cols() == 1)) return bitwise(b, a, op);
    const uint64_t rows = a.rows() == 1 ? b.rows() : a.rows(), cols = a.cols() == 1 ? b.cols() : a.cols();
    auto fits = [](uint64_t x, uint64_t n) { return x == n || x == 1; };
    if (!fits(a.rows(), rows) || !fits(b.rows(), rows) || !fits(a.cols(), cols) || !fits(b.cols(), cols))
        throw std::invalid_argument("bitwise ops: operands could not be broadcast together with shapes (" +
                                    std::to_string(a.rows()) + "," + std::to_string(a.cols()) + ") and (" +
                                    std::to_string(b.rows()) + "," + std::to_string(b.cols()) + ")");
    const bool sb = b.rows() == 1 && b.cols() == 1 && !(a.rows() == 1 && a.cols() == 1);
    // Transposed operands (dense or triangular, no window) of one shape, or one against a 1 x 1
    // operand: A^T op B^T = (A op B)^T, computed in their stored order and returned as the
    // transposed view (O(1)), as + - * / and the comparisons do.
    auto transposed = [](const MatrixBase& m) {
        const Structure s = m.get_structure();
        return m.is_transposed() && !m.is_subview() && (s == Structure::DENSE || s == Structure::TRIANGULAR);
    };
    if (transposed(a) && ((transposed(b) && a.rows() == b.rows() && a.cols() == b.cols()) || sb))
        return bitwise(*a.transpose(), sb ? b : *b.transpose(), op)->transpose();

    const bool bits = da == DataType::BIT && db == DataType::BIT;
    const DataType r = bits ? DataType::BIT : promotion::resolve(promotion::BinaryOp::Add, da, db).result_dtype;
    const auto rs = bitwise_structure(a, b, op, r);
    std::unique_ptr<MatrixBase> out;
    {
        // Every stored element (a bool result's words, padding included) is written by the zip family.
        std::optional<UninitializedStorage> u;
        if (bits ? rs.structure == Structure::DENSE || rs.structure == Structure::TRIANGULAR : rs.structure != Structure::IDENTITY)
            u.emplace();
        out = ObjectFactory::create_matrix(rows, cols, r, rs.structure, std::string(), MatrixOptions{rs.has_diagonal});
    }
    auto keep_views = [](const MatrixBase& m) { return m.get_structure() != Structure::DENSE && !m.is_transposed(); };
    const Operand oa = rows_operand(a, keep_views(a)), ob = rows_operand(b, keep_views(b));
    const DataType compute = bits ? DataType::INT8 : promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic);
    detail::zip_bitwise(op, *oa, *ob, *out, compute);
    return out;
}

std::unique_ptr<MatrixBase> bitwise_not(const MatrixBase& a) {
    const DataType d = a.get_data_type();
    require_bitwise_dtype(d, "~ (bitwise not)");
    // ~a is a ^ (all ones): True for bool, -1 (two's complement) or the largest value for an
    // integer dtype. The zip family's words for bits, its rows for the rest.
    auto ones = ObjectFactory::create_matrix(1, 1, d, Structure::DENSE, std::string());
    visit_dtype(d, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_same_v<T, bool>) static_cast<DenseMatrix<bool>&>(*ones).set(0, 0, true);
        else if constexpr (std::is_integral_v<T>) static_cast<DenseMatrix<T>&>(*ones).data()[0] = static_cast<T>(~T(0));
    });
    return bitwise(a, *ones, BitwiseOp::Xor);
}

}  // namespace pycauset
