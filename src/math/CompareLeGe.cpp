// The comparison kernels (CompareKernels.hpp) for the operators Le, Ge (a pair closed under mirroring).
#include "pycauset/math/Compare.hpp"

namespace pycauset {
namespace {
constexpr bool compiled_op(CompareOp op) { return op == CompareOp::Le || op == CompareOp::Ge; }
}  // namespace
}  // namespace pycauset

#include "CompareKernels.hpp"

namespace pycauset::detail {
std::unique_ptr<MatrixBase> compare_lege(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    return compare_unit(a, b, op);
}
}  // namespace pycauset::detail
