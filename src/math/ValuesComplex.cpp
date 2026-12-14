// The value reader (Values.hpp) for the complex compute types: every class's reader, compiled once.
#include "Values.hpp"

namespace pycauset::values {
template class Reader<std::complex<float>>;
template class Reader<std::complex<double>>;
}  // namespace pycauset::values
