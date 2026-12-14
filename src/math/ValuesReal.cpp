// The value reader (Values.hpp) for the real compute types: every class's reader, compiled once.
#include "Values.hpp"

namespace pycauset::values {
template class Reader<float>;
template class Reader<double>;
}  // namespace pycauset::values
