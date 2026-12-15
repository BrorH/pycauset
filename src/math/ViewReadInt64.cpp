// The typed readers (ViewReadKernels.hpp) into int64_t.
#include "ViewReadKernels.hpp"

namespace pycauset {

void read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, int64_t* out) { rows_as<int64_t>(a, i0, i1, out); }
void read_diagonal(const MatrixBase& a, int64_t k, int64_t* out) { diagonal_at<int64_t>(a, k, out); }

}  // namespace pycauset
