// + - * / between two matrices: the operators as functors of the zip family (ZipFamily.hpp).
#include "ZipArithmetic.hpp"

#include "ZipFamily.hpp"
#include "StreamFamily.hpp"
#include "pycauset/math/DtypeRules.hpp"

namespace pycauset::detail {
namespace {

// x op y in C, by the rulebook: integers wrap (NumPy), complex products and quotients are NumPy's.
template <Arith O>
struct ArithFn {
    template <typename C>
    static constexpr bool accepts = O != Arith::Div || rules::Rules<C>::is_float;
    template <typename C>
    PYCAUSET_SCALAR_INLINE C operator()(C x, C y) const {
        using R = rules::Rules<C>;
        if constexpr (O == Arith::Add) return R::add(x, y);
        else if constexpr (O == Arith::Sub) return R::sub(x, y);
        else if constexpr (O == Arith::Mul) return R::mul(x, y);
        else return R::div(x, y);
    }
};

}  // namespace

void zip_arithmetic(Arith op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute) {
    switch (op) {
        case Arith::Add: return stream::binary(a, b, out, compute, ArithFn<Arith::Add>{}, "zip.add");
        case Arith::Sub: return zip::binary(a, b, out, compute, ArithFn<Arith::Sub>{}, "zip.subtract");
        case Arith::Mul: return zip::binary(a, b, out, compute, ArithFn<Arith::Mul>{}, "zip.multiply");
        case Arith::Div: return zip::binary(a, b, out, compute, ArithFn<Arith::Div>{}, "zip.divide");
    }
}

}  // namespace pycauset::detail
