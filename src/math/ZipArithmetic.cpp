// + - * / between two matrices: the operators as functors of the zip family (ZipFamily.hpp).
#include "ZipArithmetic.hpp"

#include "ZipFamily.hpp"
#include "pycauset/core/ScalarUtils.hpp"

namespace pycauset::detail {
namespace {

// x op y in C: integers wrap (NumPy), complex products and quotients are NumPy's (ScalarUtils.hpp).
template <Arith O>
struct ArithFn {
    template <typename C>
    static constexpr bool accepts = O != Arith::Div || !std::is_integral_v<C>;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C y) const {
        if constexpr (O == Arith::Add) return static_cast<C>(scalar::WrapPlus{}(x, y));
        else if constexpr (O == Arith::Sub) return static_cast<C>(scalar::WrapMinus{}(x, y));
        else if constexpr (O == Arith::Mul) return static_cast<C>(scalar::WrapMultiplies{}(x, y));
        else return scalar::true_divide(x, y);
    }
};

}  // namespace

void zip_arithmetic(Arith op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute) {
    switch (op) {
        case Arith::Add: return zip::binary(a, b, out, compute, ArithFn<Arith::Add>{}, "zip.add");
        case Arith::Sub: return zip::binary(a, b, out, compute, ArithFn<Arith::Sub>{}, "zip.subtract");
        case Arith::Mul: return zip::binary(a, b, out, compute, ArithFn<Arith::Mul>{}, "zip.multiply");
        case Arith::Div: return zip::binary(a, b, out, compute, ArithFn<Arith::Div>{}, "zip.divide");
    }
}

}  // namespace pycauset::detail
