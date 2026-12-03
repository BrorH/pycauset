// Element-wise subtract into integer results: the kernels (CpuElementwiseKernels.hpp) for them.
#include "pycauset/compute/cpu/CpuSolver.hpp"

namespace pycauset {
namespace {
constexpr bool kIntegerUnit = true;
// 32- and 64-bit integer results (8 / 16-bit: the *Int.cpp unit; split for compile memory: one unit took 3.6 GB, session 12).
constexpr int kIntegerWidth = 2;
}  // namespace
}  // namespace pycauset

#include "CpuElementwiseKernels.hpp"

namespace pycauset::detail {
void elementwise_subtract_int_wide(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    elementwise<EwOp::Sub>("subtract", a, b, result, scalar::WrapMinus{});
}
}  // namespace pycauset::detail
