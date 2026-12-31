// The element-wise walk (StreamWalks.hpp) for the unsigned integer compute types.
#include "StreamWalks.hpp"

namespace pycauset::stream {
PYCAUSET_WALKS_BOOL(uint8_t)
PYCAUSET_WALKS_INT(uint8_t, uint8_t)
PYCAUSET_WALKS_BOOL(uint16_t)
PYCAUSET_WALKS_INT(uint16_t, uint16_t)
PYCAUSET_WALKS_BOOL(uint32_t)
PYCAUSET_WALKS_INT(uint32_t, uint32_t)
PYCAUSET_WALKS_BOOL(uint64_t)
PYCAUSET_WALKS_INT(uint64_t, uint64_t)
}  // namespace pycauset::stream
