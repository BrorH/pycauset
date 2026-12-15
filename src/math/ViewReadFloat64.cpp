// The typed readers (ViewReadKernels.hpp) into double.
#include "ViewReadKernels.hpp"

namespace pycauset {

void read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, double* out) { rows_as<double>(a, i0, i1, out); }
void read_diagonal(const MatrixBase& a, int64_t k, double* out) { diagonal_at<double>(a, k, out); }

}  // namespace pycauset
