// The typed readers (ViewReadKernels.hpp) into double.
#include "ViewReadKernels.hpp"

namespace pycauset {

bool read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, double* out) { return rows_as<double>(a, i0, i1, out); }
bool read_diagonal(const MatrixBase& a, double* out) { return diagonal_as<double>(a, out); }
bool read_diagonal(const MatrixBase& a, int64_t k, double* out) { return diagonal_at<double>(a, k, out); }

}  // namespace pycauset
