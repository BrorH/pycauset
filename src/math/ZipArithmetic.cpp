// + - * / between two matrices: the operators as functors of the zip family (ZipFamily.hpp).
#include "ZipArithmetic.hpp"

#include "ZipFamily.hpp"

namespace pycauset::detail {
void zip_arithmetic(Arith op, const MatrixBase& a, const MatrixBase& b, MatrixBase& out, DataType compute) {
    switch (op) {
        case Arith::Add: return zip::binary(a, b, out, compute, ArithFn<Arith::Add>{}, "zip.add");
        case Arith::Sub: return zip::binary(a, b, out, compute, ArithFn<Arith::Sub>{}, "zip.subtract");
        case Arith::Mul: return zip::binary(a, b, out, compute, ArithFn<Arith::Mul>{}, "zip.multiply");
        case Arith::Div: return zip::binary(a, b, out, compute, ArithFn<Arith::Div>{}, "zip.divide");
    }
}

}  // namespace pycauset::detail
