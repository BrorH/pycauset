// The value reader (Values.hpp) for the real compute types: every class's reader and the
// row and diagonal readers (ViewRead.hpp), compiled once.
#include "ViewReadKernels.hpp"

namespace pycauset::values {
template class Reader<float>;
template class Reader<double>;
}  // namespace pycauset::values

namespace pycauset {
PYCAUSET_VIEW_READ(float, )
PYCAUSET_VIEW_READ(double, )
template bool columns_by_bands<float>(const MatrixBase&);
template void read_columns<float>(const MatrixBase&, uint64_t, uint64_t, uint64_t, uint64_t, float*, uint64_t);
template bool columns_by_bands<double>(const MatrixBase&);
template void read_columns<double>(const MatrixBase&, uint64_t, uint64_t, uint64_t, uint64_t, double*, uint64_t);
}  // namespace pycauset
