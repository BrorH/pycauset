// The comparison kernels (CompareKernels.hpp) for the operator Gt, a matrix against an integer or bool 1 x 1 operand
// (CompareGt.cpp forwards these here; split for compile memory, session 12).
#include "pycauset/math/Compare.hpp"

#include <stdexcept>

namespace pycauset {
namespace {
constexpr bool compiled_op(CompareOp op) { return op == CompareOp::Gt; }
constexpr int kCompareUnit = 2;
constexpr bool kScalarUnit = true;
std::unique_ptr<MatrixBase> scalar_unit(const MatrixBase&, const MatrixBase&, CompareOp) {
    throw std::logic_error("compare: the scalar unit forwards nothing");
}
}  // namespace
}  // namespace pycauset

#include "CompareKernels.hpp"

namespace pycauset::detail {
std::unique_ptr<MatrixBase> compare_gt_scalar_int(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    return compare_unit(a, b, op);
}
}  // namespace pycauset::detail
