// The element-wise walk (StreamWalks.hpp) for the complex compute types.
#include "StreamWalks.hpp"

namespace pycauset::stream {
PYCAUSET_WALKS_BOOL(std::complex<float>)
PYCAUSET_WALKS(std::complex<float>, std::complex<float>)
PYCAUSET_WALK(std::complex<float>, float, 1, false, false, false)
PYCAUSET_WALK(std::complex<float>, float16_t, 1, false, false, false)
PYCAUSET_WALKS_BOOL(std::complex<double>)
PYCAUSET_WALKS(std::complex<double>, std::complex<double>)
PYCAUSET_WALK(std::complex<double>, double, 1, false, false, false)
PYCAUSET_WALK(std::complex<double>, float16_t, 1, false, false, false)
}  // namespace pycauset::stream
