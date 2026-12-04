// The typed readers (ViewReadKernels.hpp) into std::complex<double> (and the diagonal reader
// into std::complex<float>).
#include "ViewReadKernels.hpp"

namespace pycauset {

bool read_rows(const MatrixBase& a, uint64_t i0, uint64_t i1, std::complex<double>* out) { return rows_as<std::complex<double>>(a, i0, i1, out); }
bool read_diagonal(const MatrixBase& a, std::complex<double>* out) { return diagonal_as<std::complex<double>>(a, out); }
bool read_diagonal(const MatrixBase& a, int64_t k, std::complex<double>* out) { return diagonal_at<std::complex<double>>(a, k, out); }
bool read_diagonal(const MatrixBase& a, int64_t k, std::complex<float>* out) { return diagonal_at<std::complex<float>>(a, k, out); }

}  // namespace pycauset
