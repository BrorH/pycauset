// Element-wise mul into integer results: the kernels (CpuElementwiseKernels.hpp) for them.
#include "pycauset/compute/cpu/CpuSolver.hpp"

namespace pycauset {
namespace {
constexpr bool kIntegerUnit = true;
}  // namespace
}  // namespace pycauset

#include "CpuElementwiseKernels.hpp"

namespace pycauset::detail {
void elementwise_mul_int(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    elementwise<EwOp::Mul>("mul", a, b, result, scalar::WrapMultiplies{});
}
}  // namespace pycauset::detail
