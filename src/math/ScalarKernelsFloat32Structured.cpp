// The scalar-op kernels (ScalarKernels.hpp) for the result type float, structured sources (split for compile memory, session 12).
#include "ScalarKernels.hpp"

namespace pycauset::detail {

std::unique_ptr<MatrixBase> scalar_kernels_f32_structured(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<float, 2>(a, op, s, keep_structure);
}

}  // namespace pycauset::detail
