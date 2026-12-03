// Element-wise mul into integer results: the kernels (CpuElementwiseKernels.hpp) for them.
#include "pycauset/compute/cpu/CpuSolver.hpp"

namespace pycauset {
namespace {
constexpr bool kIntegerUnit = true;
// 8- and 16-bit integer results (the 32 / 64-bit ones: the *IntWide.cpp unit; split for compile memory).
constexpr int kIntegerWidth = 1;
}  // namespace
}  // namespace pycauset

#include "CpuElementwiseKernels.hpp"

namespace pycauset::detail {
void elementwise_mul_int(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    elementwise<EwOp::Mul>("mul", a, b, result, scalar::WrapMultiplies{});
}
}  // namespace pycauset::detail
