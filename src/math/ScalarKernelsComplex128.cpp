// The scalar-op kernels (ScalarKernels.hpp) for the result type std::complex<double>.
#include "ScalarKernels.hpp"

namespace pycauset::detail {

std::unique_ptr<MatrixBase> scalar_kernels_c128(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<std::complex<double>>(a, op, s, keep_structure);
}

}  // namespace pycauset::detail
