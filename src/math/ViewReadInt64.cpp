// The typed readers (ViewReadKernels.hpp) into int64_t.
#include "ViewReadKernels.hpp"

namespace pycauset {

bool read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, int64_t* out) { return rows_as<int64_t>(a, i0, i1, out); }
bool read_diagonal(const MatrixBase& a, int64_t* out) { return diagonal_as<int64_t>(a, out); }
bool read_diagonal(const MatrixBase& a, int64_t k, int64_t* out) { return diagonal_at<int64_t>(a, k, out); }

}  // namespace pycauset
