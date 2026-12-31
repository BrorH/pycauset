// The element-wise walk (StreamWalks.hpp) for the signed integer compute types.
#include "StreamWalks.hpp"

namespace pycauset::stream {
PYCAUSET_WALKS_BOOL(int8_t)
PYCAUSET_WALKS_INT(int8_t, int8_t)
PYCAUSET_WALKS_BOOL(int16_t)
PYCAUSET_WALKS_INT(int16_t, int16_t)
PYCAUSET_WALKS_BOOL(int32_t)
PYCAUSET_WALKS_INT(int32_t, int32_t)
PYCAUSET_WALKS_BOOL(int64_t)
PYCAUSET_WALKS_INT(int64_t, int64_t)
PYCAUSET_WALKS_ONE(int16_t, uint8_t)
PYCAUSET_WALKS_INT(int32_t, uint8_t)
PYCAUSET_WALKS_INT(int32_t, uint16_t)
PYCAUSET_WALKS_INT(int64_t, uint32_t)
PYCAUSET_WALK(int64_t, uint64_t, 2, false, false, false)
// (integer products of a power that report an overflow)
PYCAUSET_WALK(int64_t, int64_t, 2, false, true, false)
PYCAUSET_WALK(int64_t, uint64_t, 2, false, true, false)
}  // namespace pycauset::stream
