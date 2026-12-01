// The scalar-op kernels (ScalarKernels.hpp) for the result types uint32_t, uint64_t.
#include "ScalarKernels.hpp"

namespace pycauset::detail {

std::unique_ptr<MatrixBase> scalar_kernels_u32(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<uint32_t>(a, op, s, keep_structure);
}
std::unique_ptr<MatrixBase> scalar_kernels_u64(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<uint64_t>(a, op, s, keep_structure);
}

}  // namespace pycauset::detail
