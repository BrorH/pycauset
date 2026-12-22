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
}  // namespace pycauset
