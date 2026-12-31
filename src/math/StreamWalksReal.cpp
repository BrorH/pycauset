// The element-wise walk (StreamWalks.hpp) for the real compute types.
#include "StreamWalks.hpp"

namespace pycauset::stream {
PYCAUSET_WALKS_BOOL(float)
PYCAUSET_WALKS(float, float)
PYCAUSET_WALKS(float, float16_t)
PYCAUSET_WALK(float, std::complex<float>, 1, false, false, false)
PYCAUSET_WALKS_BOOL(double)
PYCAUSET_WALKS(double, double)
PYCAUSET_WALKS_ONE(double, float16_t)
PYCAUSET_WALK(double, std::complex<double>, 1, false, false, false)
}  // namespace pycauset::stream
