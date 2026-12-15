// The value reader (Values.hpp) for the narrow unsigned types (reductions read them as stored).
#include "Values.hpp"

namespace pycauset::values {
template class Reader<uint8_t>;
template class Reader<uint16_t>;
template class Reader<uint32_t>;
}  // namespace pycauset::values
