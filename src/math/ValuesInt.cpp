// The value reader (Values.hpp) for the int compute types: every class's reader, compiled once.
#include "Values.hpp"

namespace pycauset::values {
template class Reader<int8_t>;
template class Reader<int16_t>;
template class Reader<int32_t>;
template class Reader<int64_t>;
template class Reader<uint64_t>;
}  // namespace pycauset::values
