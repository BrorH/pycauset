// Element-wise mul into float and complex results: the kernels (CpuElementwiseKernels.hpp) for them.
#include "pycauset/compute/cpu/CpuSolver.hpp"

namespace pycauset {
namespace {
constexpr bool kIntegerUnit = false;
constexpr int kIntegerWidth = 0;
}  // namespace
}  // namespace pycauset

#include "CpuElementwiseKernels.hpp"

namespace pycauset::detail {
void elementwise_mul_float(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    elementwise<EwOp::Mul>("mul", a, b, result, scalar::WrapMultiplies{});
}
}  // namespace pycauset::detail
