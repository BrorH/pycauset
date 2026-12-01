// The scalar-op kernels (ScalarKernels.hpp) for the result types int8_t, int16_t.
#include "ScalarKernels.hpp"

namespace pycauset::detail {

std::unique_ptr<MatrixBase> scalar_kernels_i8(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<int8_t>(a, op, s, keep_structure);
}
std::unique_ptr<MatrixBase> scalar_kernels_i16(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<int16_t>(a, op, s, keep_structure);
}

}  // namespace pycauset::detail
