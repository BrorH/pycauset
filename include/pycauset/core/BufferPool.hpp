#pragma once
// A bounded, process-wide pool of freed RAM storage blocks (maintainer decision, session 12).
//
// A new result's storage is fresh memory: the operating system sets up each 4 KB page on its
// first write (a page fault), which for an 8 MB result costs about as much as the arithmetic. The
// C library usually reuses a freed block for the next allocation, but it also returns memory to
// the system from time to time, and the next result then pays the faults again: the same call
// varied 2-5x, and blocks of 32 MiB and more were a fresh mapping every time (glibc's ceiling):
// n = 2048 float64 A + B 4-5 ms with every page faulted, 1.4-1.9 ms reused. The pool keeps freed
// blocks of at least 128 KiB and at most half its limit, grouped by size (rounded up to
// 64 KiB), and hands the most recent one of the size to the next result. It holds at most a
// configurable number of bytes (`set_pool_limit`, Python `pycauset.set_memory_pool`; 0 turns it
// off), dropping the oldest blocks first. Blocks are not cleared on reuse unless the caller asks
// for zeroed storage. Thread-safe; the state lives in BufferPool.cpp (one copy per process,
// CLAUDE.md's Windows rule).

#include <cstddef>

namespace pycauset::core {

// A block of at least `bytes` (its capacity is pool_capacity(bytes)), zeroed when `zero` is true.
// nullptr when the allocation fails.
void* pool_acquire(size_t bytes, bool zero);
// Return a block from pool_acquire(bytes, ...): kept for reuse within the limit, else freed.
void pool_release(void* block, size_t bytes);
// The capacity pool_acquire gives for a request of `bytes`.
size_t pool_capacity(size_t bytes);

// The most bytes the pool keeps (default 256 MiB); setting a smaller limit frees blocks at once.
void set_pool_limit(size_t bytes);
size_t pool_limit();
// Bytes currently held, and frees them all.
size_t pool_held();
void pool_clear();

}  // namespace pycauset::core
