// The comparison kernels (CompareKernels.hpp) for the operator Ge.
#include "pycauset/math/Compare.hpp"

namespace pycauset {
namespace {
constexpr bool compiled_op(CompareOp op) { return op == CompareOp::Ge; }
}  // namespace
}  // namespace pycauset

#include "CompareKernels.hpp"

namespace pycauset::detail {
std::unique_ptr<MatrixBase> compare_ge(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    return compare_unit(a, b, op);
}
}  // namespace pycauset::detail
