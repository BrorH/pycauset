// Element-wise division (float and complex results only: integer division gives a float result,
// DType System §2.5): the kernels (CpuElementwiseKernels.hpp) for them.
#include "pycauset/compute/cpu/CpuSolver.hpp"

namespace pycauset {
namespace {
constexpr bool kIntegerUnit = false;
constexpr int kIntegerWidth = 0;
}  // namespace
}  // namespace pycauset

#include "CpuElementwiseKernels.hpp"

namespace pycauset::detail {
void elementwise_div_float(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    elementwise<EwOp::Div>("div", a, b, result, [](auto x, auto y) { return pycauset::scalar::true_divide(x, y); });
}
}  // namespace pycauset::detail
