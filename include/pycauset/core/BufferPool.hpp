#pragma once
// A bounded, process-wide pool of freed RAM storage blocks.
//
// A new result's storage is fresh memory: the operating system sets up each 4 KB page on its
// first write (a page fault), which for an 8 MB result costs about as much as the arithmetic. The
// C library usually reuses a freed block for the next allocation, but it also returns memory to
// the system from time to time, and the next result then pays the faults again: the same call
// varied 2-5x, and blocks of 32 MiB and more were a fresh mapping every time (glibc's ceiling):
// n = 2048 float64 A + B 4-5 ms with every page faulted, 1.4-1.9 ms reused. The pool keeps freed
// blocks of at least 128 KiB and at most half its limit, their sizes rounded up to 64 KiB, and
// hands the next result the most recent one of its size, else one that covers it at most twice
// over, else one that can grow to it from at least half (a block of 4 MiB and more reserves twice its size). It holds at most a
// configurable number of bytes (`set_pool_limit`, Python `pycauset.set_memory_pool`; 0 turns it
// off) and, above a 128 MiB floor, at most the memory budget's room (so at most half of what
// PyCauset may still take, MemoryBudget.hpp), dropping the oldest blocks first. Blocks of the pooled sizes are the
// system's pages (mmap, VirtualAlloc), given back whole when the pool lets them go: never the C
// library's heap, which kept them (BufferPool.cpp). Blocks are not cleared on reuse unless the
// caller asks for zeroed storage. Thread-safe; the state lives in BufferPool.cpp (one copy per process,
// CLAUDE.md's Windows rule).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>

#include "pycauset/core/Keys.hpp"

namespace pycauset::core {

// A block of at least `bytes` (its capacity is pool_capacity(bytes)), zeroed when `zero` is true.
// nullptr when the allocation fails. Core's alone (key::Scratch: a block charged to no plan); a
// kernel's working memory is a PoolScratch below.
void* pool_acquire(key::Scratch, size_t bytes, bool zero);
// Return a block from pool_acquire(bytes, ...): kept for reuse within the limit and the room, else
// freed.
void pool_release(void* block, size_t bytes);
// The same for buffers of direct (unbuffered) I/O: blocks aligned to kIoAlign, kept apart from
// the others. The write sink's stripes and the explicit reader's pieces (RangeWriter.cpp,
// ReadRoute.cpp) take theirs here on every system: a fresh 8 MiB buffer per stripe faulted
// its pages in again each time on Windows, whose heap gives a freed large block's pages back.
constexpr size_t kIoAlign = 4096;
void* pool_acquire_aligned(key::Scratch, size_t bytes, bool zero);
void pool_release_aligned(void* block, size_t bytes);
// The capacity pool_acquire gives for a request of `bytes`.
size_t pool_capacity(size_t bytes);

// The most bytes the pool keeps (default 256 MiB); setting a smaller limit frees blocks at once.
void set_pool_limit(size_t bytes);
size_t pool_limit();
// Bytes currently held.
size_t pool_held();
// Bytes handed out and not returned: PyCauset's RAM storage and its kernels' scratch (a refusal
// says how much of what the process holds is PyCauset's: budget::refuse).
uint64_t pool_in_use();

// The scratch a call may hold (MemoryPlan.cpp; MEMORY_PLAN.md §3.8): the working memory its plan granted and
// its steps' claims, taken by every thread that works for the call.
struct Grant;
// `bytes` of the governing plan's grant, asked before they are allocated: one atomic addition when it is inside. Past it (1 MiB
// over: a few small buffers are no claim's) the plan claims the rest from the budget, or refuses the call
// (pycauset::storage_error) before anything is allocated, and the call is marked late (Plan::last_scratch; a breach of the
// I/O check): its declaration was wrong, its memory is counted all the same.
Grant* grant_take(size_t bytes);
void grant_give(Grant* grant, size_t bytes);

// A kernel's scratch buffer of `count` T (a tile of rows read out of a structured operand), out of
// the call's grant: a pool block, returned to both. Not initialized (`zeroed`: all zero), T a plain
// value type. An array of its elements, as far as one is asked for: empty by default, moved, and given back before
// its scope ends by `x = {}`. The C library's heap is the wrong place for these on Windows: it gives back the pages of a freed block of 128 KiB or
// more, so every tile's buffer faulted its pages in again (allocate, write, free: 33 us for
// 128 KiB against 2.7 us for the write alone, 200 us for 1 MiB), and the same comparison of two
// 1024 x 1024 float32 triangles took 0.2 to 1 ms. Smaller buffers are plain heap blocks (the
// pool's own rule).
template <typename T>
class PoolScratch {
public:
    PoolScratch() = default;
    explicit PoolScratch(size_t count, bool zeroed = false)
        : count_(count), from_(grant_take(bytes())), p_(static_cast<T*>(pool_acquire(PYCAUSET_SCRATCH, bytes(), zeroed))) {
        static_assert(std::is_trivially_copyable_v<T>, "PoolScratch holds plain values");
        if (!p_) {
            grant_give(from_, bytes());
            throw std::bad_alloc();
        }
    }
    ~PoolScratch() {
        if (!p_) return;
        pool_release(p_, bytes());
        grant_give(from_, bytes());
    }
    PoolScratch(PoolScratch&& o) noexcept
        : count_(std::exchange(o.count_, 0)), from_(std::exchange(o.from_, nullptr)), p_(std::exchange(o.p_, nullptr)) {}
    PoolScratch& operator=(PoolScratch&& o) noexcept {
        PoolScratch old(std::move(*this));
        count_ = std::exchange(o.count_, 0), from_ = std::exchange(o.from_, nullptr), p_ = std::exchange(o.p_, nullptr);
        return *this;
    }
    T* get() const { return p_; }
    T* data() const { return p_; }
    size_t size() const { return count_; }
    bool empty() const { return count_ == 0; }
    T& operator[](size_t i) const { return p_[i]; }
    T* begin() const { return p_; }
    T* end() const { return p_ + count_; }

private:
    size_t bytes() const { return std::max<size_t>(count_, 1) * sizeof(T); }
    size_t count_ = 0;
    Grant* from_ = nullptr;
    T* p_ = nullptr;
};

}  // namespace pycauset::core
