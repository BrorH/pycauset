// The value reader (Values.hpp) for the narrow unsigned types (reductions read them as stored).
#include "ViewReadKernels.hpp"

namespace pycauset::values {
template class Reader<uint8_t>;
template class Reader<uint16_t>;
template class Reader<uint32_t>;
}  // namespace pycauset::values

namespace pycauset {
PYCAUSET_VIEW_READ(uint8_t, )
PYCAUSET_VIEW_READ(uint16_t, )
PYCAUSET_VIEW_READ(uint32_t, )
}  // namespace pycauset
