// The scalar-op kernels (ScalarKernels.hpp) for the result type std::complex<float>.
#include "ScalarKernels.hpp"

namespace pycauset::detail {

std::unique_ptr<MatrixBase> scalar_kernels_c64(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<std::complex<float>>(a, op, s, keep_structure);
}

}  // namespace pycauset::detail
