// CpuSolver: element-wise add / subtract / multiply / divide, the entry points. Each routes by the
// result dtype to the unit compiled for it (CpuElementwiseKernels.hpp has the kernels; split for
// build time).
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/core/DTypeDispatch.hpp"

#include <stdexcept>

namespace pycauset {
namespace detail {
void elementwise_add_int(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
void elementwise_add_float(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
void elementwise_subtract_int(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
void elementwise_subtract_float(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
void elementwise_mul_int(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
void elementwise_add_int_wide(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
void elementwise_subtract_int_wide(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
void elementwise_mul_int_wide(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
void elementwise_mul_float(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
void elementwise_div_float(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
}  // namespace detail

namespace {
bool integer_result(const MatrixBase& result) { return is_int_dtype(result.get_data_type()); }
// 32 / 64-bit integer results: the *IntWide.cpp units (one unit per width class, compile memory).
bool wide_int(const MatrixBase& result) {
    const DataType d = result.get_data_type();
    return d == DataType::INT32 || d == DataType::UINT32 || d == DataType::INT64 || d == DataType::UINT64;
}
}  // namespace

void CpuSolver::add(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    if (!integer_result(result)) return detail::elementwise_add_float(a, b, result);
    wide_int(result) ? detail::elementwise_add_int_wide(a, b, result) : detail::elementwise_add_int(a, b, result);
}

void CpuSolver::subtract(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    if (!integer_result(result)) return detail::elementwise_subtract_float(a, b, result);
    wide_int(result) ? detail::elementwise_subtract_int_wide(a, b, result) : detail::elementwise_subtract_int(a, b, result);
}

void CpuSolver::elementwise_multiply(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    if (!integer_result(result)) return detail::elementwise_mul_float(a, b, result);
    wide_int(result) ? detail::elementwise_mul_int_wide(a, b, result) : detail::elementwise_mul_int(a, b, result);
}

void CpuSolver::elementwise_divide(const MatrixBase& a, const MatrixBase& b, MatrixBase& result) {
    // Integer and bool division gives a float result (DType System §2.5): an integer result is a
    // caller bug (the integer branches truncated and trapped on 0, C-17).
    if (integer_result(result)) throw std::logic_error("CpuSolver::elementwise_divide: result dtype must be float or complex");
    detail::elementwise_div_float(a, b, result);
}

}  // namespace pycauset
