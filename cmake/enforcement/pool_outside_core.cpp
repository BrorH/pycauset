// Planted violation: a kernel takes a raw block from the buffer pool (memory charged to no plan).
#include "pycauset/core/BufferPool.hpp"
void* planted() { return pycauset::core::pool_acquire(PYCAUSET_SCRATCH, 1 << 20, false); }
