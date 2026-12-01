// The scalar-op kernels (ScalarKernels.hpp) for the result types uint8_t, uint16_t.
#include "ScalarKernels.hpp"

namespace pycauset::detail {

std::unique_ptr<MatrixBase> scalar_kernels_u8(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<uint8_t>(a, op, s, keep_structure);
}
std::unique_ptr<MatrixBase> scalar_kernels_u16(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure) {
    return run_for_result<uint16_t>(a, op, s, keep_structure);
}

}  // namespace pycauset::detail
