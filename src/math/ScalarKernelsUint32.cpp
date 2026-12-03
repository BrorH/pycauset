// The scalar-op kernels (ScalarKernels.hpp) for the result type uint32_t (split for compile memory, session 12).
#include "ScalarKernels.hpp"

namespace pycauset::detail {

std::unique_ptr<MatrixBase> scalar_kernels_u32(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<uint32_t>(a, op, s, keep_structure);
}

}  // namespace pycauset::detail
