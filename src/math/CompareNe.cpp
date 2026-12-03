// The comparison kernels (CompareKernels.hpp) for the operator Ne, two matrices; a matrix against
// a 1 x 1 operand is the CompareNeScalar[Int].cpp units (split for compile memory: one unit took 3.7 GB,
// session 12).
#include "pycauset/math/Compare.hpp"

namespace pycauset {
namespace detail {
std::unique_ptr<MatrixBase> compare_ne_scalar(const MatrixBase& a, const MatrixBase& b, CompareOp op);
std::unique_ptr<MatrixBase> compare_ne_scalar_int(const MatrixBase& a, const MatrixBase& b, CompareOp op);
}  // namespace detail
namespace {
constexpr bool compiled_op(CompareOp op) { return op == CompareOp::Ne; }
constexpr int kCompareUnit = 0;
constexpr bool kScalarUnit = false;
// The scalar unit for the 1 x 1 operand's kind: an integer (or bool) k, or a float / complex one.
std::unique_ptr<MatrixBase> scalar_unit(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    const MatrixBase& k = (b.rows() == 1 && b.cols() == 1) ? b : a;
    const DataType d = k.get_data_type();
    const bool int_k = !is_complex_dtype(d) && !is_real_float_dtype(d);
    return int_k ? detail::compare_ne_scalar_int(a, b, op) : detail::compare_ne_scalar(a, b, op);
}
}  // namespace
}  // namespace pycauset

#include "CompareKernels.hpp"

namespace pycauset::detail {
std::unique_ptr<MatrixBase> compare_ne(const MatrixBase& a, const MatrixBase& b, CompareOp op) {
    return compare_unit(a, b, op);
}
}  // namespace pycauset::detail
