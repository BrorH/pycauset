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
}  // namespace pycauset
