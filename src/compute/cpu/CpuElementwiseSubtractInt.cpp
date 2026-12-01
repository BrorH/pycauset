// Element-wise subtract into integer results: the kernels (CpuElementwiseKernels.hpp) for them.
#include "pycauset/compute/cpu/CpuSolver.hpp"

namespace pycauset {
namespace {
constexpr bool kIntegerUnit = true;
}  // namespace
}  // namespace pycauset

#include "CpuElementwiseKernels.hpp"

namespace pycauset::detail {
void elementwise_subtract_int(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    elementwise<EwOp::Sub>("subtract", a, b, result, scalar::WrapMinus{});
}
}  // namespace pycauset::detail
