// The scalar-op kernels (ScalarKernels.hpp) for the result types int32_t, int64_t.
#include "ScalarKernels.hpp"

namespace pycauset::detail {

std::unique_ptr<MatrixBase> scalar_kernels_i32(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<int32_t>(a, op, s, keep_structure);
}
std::unique_ptr<MatrixBase> scalar_kernels_i64(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<int64_t>(a, op, s, keep_structure);
}

}  // namespace pycauset::detail
