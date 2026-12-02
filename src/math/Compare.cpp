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

static CompareOp mirrored(CompareOp op) {
    switch (op) {
        case CompareOp::Lt: return CompareOp::Gt;
        case CompareOp::Le: return CompareOp::Ge;
        case CompareOp::Gt: return CompareOp::Lt;
        case CompareOp::Ge: return CompareOp::Le;
        default: return op;
    }
}

std::unique_ptr<MatrixBase> compare(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    // k op x is x mirror(op) k (exact for every kind, NaN and the complex order included): a 1 x 1
    // operand on the left is swapped to the right, so each unit compiles only its own operator.
    const bool sa = a.rows() == 1 && a.cols() == 1, sb = b.rows() == 1 && b.cols() == 1;
    if (sa && !sb) return compare(b, a, mirrored(op));
    // Normaliser rule: -x op -y is x mirror(op) y (negation is exact and reverses the order; a
    // NaN compares the same either way). Two negated real operands (an antisymmetric A^T is the
    // view -A, as is -X) compare their stored values, which the bulk kernels read without a
    // view: A.T < B.T int8 at n = 1024 went the general way, 5 ms, NumPy 0.11 (session 11).
    auto negated = [](const MatrixBase& m) {
        const DataType d = m.get_data_type();
        return m.get_scalar() == std::complex<double>(-1.0, 0.0) && !m.is_conjugated() && !is_complex_dtype(d) &&
               d != DataType::BIT;
    };
    if (negated(a) && negated(b)) {
        const auto pa = a.multiply_scalar(int64_t{-1});
        const auto pb = b.multiply_scalar(int64_t{-1});
        if (pa->get_scalar() == std::complex<double>(1.0, 0.0) && pb->get_scalar() == std::complex<double>(1.0, 0.0) &&
            pa->get_data_type() == a.get_data_type() && pb->get_data_type() == b.get_data_type())
            return compare(*pa, *pb, mirrored(op));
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
