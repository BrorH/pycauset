// Element-wise add into integer results: the kernels (CpuElementwiseKernels.hpp) for them.
#include "pycauset/compute/cpu/CpuSolver.hpp"

namespace pycauset {
namespace {
constexpr bool kIntegerUnit = true;
}  // namespace
}  // namespace pycauset

#include "CpuElementwiseKernels.hpp"

namespace pycauset::detail {
void elementwise_add_int(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    elementwise<EwOp::Add>("add", a, b, result, scalar::WrapPlus{});
}
}  // namespace pycauset::detail
