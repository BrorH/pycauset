// The value reader (Values.hpp) for the complex compute types: every class's reader and the
// row and diagonal readers (ViewRead.hpp), compiled once.
#include "ViewReadKernels.hpp"

namespace pycauset::values {
template class Reader<std::complex<float>>;
template class Reader<std::complex<double>>;
}  // namespace pycauset::values

namespace pycauset {
PYCAUSET_VIEW_READ(std::complex<float>, )
PYCAUSET_VIEW_READ(std::complex<double>, )
template bool columns_by_bands<std::complex<float>>(const MatrixBase&);
template void read_columns<std::complex<float>>(const MatrixBase&, uint64_t, uint64_t, uint64_t, uint64_t, std::complex<float>*, uint64_t);
template bool columns_by_bands<std::complex<double>>(const MatrixBase&);
template void read_columns<std::complex<double>>(const MatrixBase&, uint64_t, uint64_t, uint64_t, uint64_t, std::complex<double>*, uint64_t);
}  // namespace pycauset
