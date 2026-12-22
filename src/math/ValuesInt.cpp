// The value reader (Values.hpp) for the int compute types: every class's reader and the
// row and diagonal readers (ViewRead.hpp), compiled once.
#include "ViewReadKernels.hpp"

namespace pycauset::values {
template class Reader<int8_t>;
template class Reader<int16_t>;
template class Reader<int32_t>;
template class Reader<int64_t>;
template class Reader<uint64_t>;
}  // namespace pycauset::values

namespace pycauset {
PYCAUSET_VIEW_READ(int8_t, )
PYCAUSET_VIEW_READ(int16_t, )
PYCAUSET_VIEW_READ(int32_t, )
PYCAUSET_VIEW_READ(int64_t, )
PYCAUSET_VIEW_READ(uint64_t, )
}  // namespace pycauset
