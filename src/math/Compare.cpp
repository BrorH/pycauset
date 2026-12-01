// Comparisons for every dtype, structure and view (review F-128; protocol: Adding Operations):
// the entry. The kernels are in CompareKernels.hpp (its header comment has the design), compiled
// once per operator (for build time); each call goes to its operator's unit.
#include "pycauset/math/Compare.hpp"

namespace pycauset {
namespace detail {
std::unique_ptr<MatrixBase> compare_eq(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_ne(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_lt(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_le(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_gt(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_ge(const MatrixBase& a, const MatrixBase& b, CompareOp op);
}  // namespace detail

std::unique_ptr<MatrixBase> compare(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    // k op x is x mirror(op) k (exact for every kind, NaN and the complex order included): a 1 x 1
    // operand on the left is swapped to the right, so each unit compiles only its own operator.
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    if (sa && !sb) {
        switch (op) {
            case CompareOp::Lt: return compare(b, a, CompareOp::Gt);
            case CompareOp::Le: return compare(b, a, CompareOp::Ge);
            case CompareOp::Gt: return compare(b, a, CompareOp::Lt);
            case CompareOp::Ge: return compare(b, a, CompareOp::Le);
            default: return compare(b, a, op);
        }
    }
    switch (op) {
        case CompareOp::Eq: return detail::compare_eq(a, b, op);
        case CompareOp::Ne: return detail::compare_ne(a, b, op);
        case CompareOp::Lt: return detail::compare_lt(a, b, op);
        case CompareOp::Le: return detail::compare_le(a, b, op);
        case CompareOp::Gt: return detail::compare_gt(a, b, op);
        default: return detail::compare_ge(a, b, op);
    }
}

}  // namespace pycauset
