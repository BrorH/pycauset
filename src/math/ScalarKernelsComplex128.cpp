// The scalar-op kernels (ScalarKernels.hpp) for the result type std::complex<double>, dense sources (split for compile memory, session 12).
#include "ScalarKernels.hpp"

namespace pycauset::detail {

std::unique_ptr<MatrixBase> scalar_kernels_c128(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<std::complex<double>, 1>(a, op, s, keep_structure);
}

}  // namespace pycauset::detail
