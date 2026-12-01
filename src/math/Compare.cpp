// Comparisons for every dtype, structure and view (review F-128; protocol: Adding Operations):
// the entry. The kernels are in CompareKernels.hpp (its header comment has the design), compiled
// once per mirror-closed pair of operators (for build time); each operator goes to its unit.
#include "pycauset/math/Compare.hpp"

namespace pycauset {
namespace detail {
std::unique_ptr<MatrixBase> compare_eqne(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_ltgt(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_lege(const MatrixBase& a, const MatrixBase& b, CompareOp op);
}  // namespace detail

std::unique_ptr<MatrixBase> compare(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    switch (op) {
        case CompareOp::Eq: case CompareOp::Ne: return detail::compare_eqne(a, b, op);
        case CompareOp::Lt: case CompareOp::Gt: return detail::compare_ltgt(a, b, op);
        default: return detail::compare_lege(a, b, op);
    }
}

}  // namespace pycauset
