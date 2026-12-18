// Bitwise operations for every structure and view (protocol: Adding Operations).
//
//   entry:      bitwise(a, b, op), bitwise_not(a)
//   result:     bool op bool -> bool; integers: NumPy's promotion (promotion::resolve Add);
//               the class by the operation's algebra (ZipEntry.hpp, StructureResolver.hpp)
//   kernels:    the zip family (ZipBitwise.cpp): integers in their compute dtype, stored as the
//               result's (bitwise results commute with the modular narrowing); bool as a
//               predicate whose bits come word by word. ~a is a ^ (all ones).
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/math/Bitwise.hpp"
#include "pycauset/math/DtypeRules.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "ZipArithmetic.hpp"
#include "ZipEntry.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/StructureResolver.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"

namespace pycauset {
namespace {

void require_bitwise_dtype(DataType d, const char* what) {
    if (d != DataType::BIT && !is_int_dtype(d)) {
        throw dtype_error(std::string(what) + " is defined for bool and integer dtypes (got " + dtype_name(d) + ")");
    }
}

}  // namespace

std::unique_ptr<MatrixBase> bitwise(const MatrixBase& a, const MatrixBase& b, BitwiseOp op) {
    if (auto g = block::tilewise({&a, &b}, [&](const auto& t) { return bitwise(*t[0], *t[1], op); })) return g;  // a grid: per leaf (BlockOps.hpp)
    const DataType da = a.get_data_type(), db = b.get_data_type();
    require_bitwise_dtype(da, "bitwise &, |, ^");
    require_bitwise_dtype(db, "bitwise &, |, ^");
    // Signed with uint64: no integer dtype holds both (NumPy's TypeError).
    if ((da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da)))
        throw dtype_error(std::string("bitwise ops: no common integer dtype for ") + dtype_name(da) + " and " + dtype_name(db));
    (void)zip::broadcast_shape(a, b, "bitwise ops");
    // & is zero where either operand is, | and ^ where both are; none is odd (a & b at (j, i) of
    // antisymmetric operands is (-a) & (-b)); all commute; x | 0 and x ^ 0 are x.
    const structure::BinaryAlgebra f{.zero = true, .absorbs = op == BitwiseOp::And, .swap = 1,
                                     .unit = op != BitwiseOp::And};
    if (zip::runs_transposed(a, b, f.absorbs)) return bitwise(*a.transpose(), *b.transpose(), op)->transpose();

    const bool bits = da == DataType::BIT && db == DataType::BIT;
    const DataType r = bits ? DataType::BIT : promotion::resolve(promotion::BinaryOp::Add, da, db).result_dtype;
    const auto rs = zip::result_class(f, a, b, r, [op](const MatrixBase& x, const MatrixBase& y) { return bitwise(x, y, op); });
    const DataType compute = bits ? DataType::INT8 : promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic);
    return zip::run("bitwise ops", a, b, r, rs, [&](const MatrixBase& x, const MatrixBase& y, MatrixBase& out) {
        detail::zip_bitwise(op, x, y, out, compute);
    });
}

std::unique_ptr<MatrixBase> bitwise_not(const MatrixBase& a) {
    if (auto g = block::tilewise(a, [&](const MatrixBase& x) { return bitwise_not(x); })) return g;  // a grid: per leaf (BlockOps.hpp)
    const DataType d = a.get_data_type();
    require_bitwise_dtype(d, "~ (bitwise not)");
    // ~a is a ^ (all ones): True for bool, -1 (two's complement) or the largest value for an
    // integer dtype. The zip family's words for bits, its rows for the rest.
    auto ones = ObjectFactory::create_matrix(1, 1, d, Structure::DENSE, std::string());
    visit_dtype(d, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_bool) static_cast<DenseMatrix<bool>&>(*ones).set(0, 0, true);
        else if constexpr (!rules::Rules<T>::is_float) static_cast<DenseMatrix<T>&>(*ones).data()[0] = static_cast<T>(~T(0));
    });
    return bitwise(a, *ones, BitwiseOp::Xor);
}

}  // namespace pycauset
