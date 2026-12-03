// Element-wise add into float and complex results: the kernels (CpuElementwiseKernels.hpp) for them.
#include "pycauset/compute/cpu/CpuSolver.hpp"

namespace pycauset {
namespace {
constexpr bool kIntegerUnit = false;
constexpr int kIntegerWidth = 0;
}  // namespace
}  // namespace pycauset

#include "CpuElementwiseKernels.hpp"

namespace pycauset::detail {
void elementwise_add_float(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    elementwise<EwOp::Add>("add", a, b, result, scalar::WrapPlus{});
}
}  // namespace pycauset::detail
