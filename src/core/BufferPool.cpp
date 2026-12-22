#include "pycauset/core/BufferPool.hpp"

#include "pycauset/core/MemoryBudget.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <list>
#include <mutex>
#ifdef _WIN32
#include <malloc.h>  // _aligned_malloc
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>  // VirtualAlloc
#else
#include <sys/mman.h>
#endif

namespace pycauset::core {
namespace {

constexpr size_t kMinPooled = size_t{128} << 10;  // smaller blocks: the C library reuses them well
constexpr size_t kGranule = size_t{64} << 10;      // size classes

// Blocks of the pooled sizes are the operating system's pages, mapped for the block and unmapped
// when it is freed, on every system: page-aligned (so also the aligned requests' blocks) and given
// back whole. From the C library, glibc served them from its heaps once its mmap threshold had
// grown (it rises to the largest block freed, up to 32 MiB), and kept what was freed there: a
// researcher's hour (sprinkle, links, Pauli-Jordan, save, reload, union, delete) held 10 MB of live
// heap but 280 MB of freed memory in the worker threads' heaps, the process 306 MB and creeping,
// against 35 MB flat with its threshold pinned. Windows' heap gives back only its blocks from
// about 512 KiB. Fresh pages are zero: no clear.
void* map_pages(size_t cap) {
#ifdef _WIN32
    return VirtualAlloc(nullptr, cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void* p = mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}

void unmap_pages(void* p, size_t cap) {
#ifdef _WIN32
    (void)cap;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, cap);
#endif
}

// A block below the pooled sizes: the C library's.
void* allocate_small(size_t bytes, bool zero, bool aligned) {
    if (!aligned) return zero ? std::calloc(1, bytes) : std::malloc(bytes);
#ifdef _WIN32
    void* p = _aligned_malloc(bytes, kIoAlign);
#else
    void* p = std::aligned_alloc(kIoAlign, (bytes + kIoAlign - 1) / kIoAlign * kIoAlign);
#endif
    if (p && zero) std::memset(p, 0, bytes);
    return p;
}

void free_small(void* p, bool aligned) {
#ifdef _WIN32
    if (aligned) {
        _aligned_free(p);
        return;
    }
#endif
    (void)aligned;
    std::free(p);
}

struct Block {
    size_t size;
    void* ptr;
};

// The pool's state (one per process: defined here, not in a header), never destroyed: a matrix
// freed during interpreter shutdown, after static destructors ran, still finds it.
struct State {
    std::mutex mutex;
    std::list<Block> blocks;  // in release order: the front is the oldest
    size_t held = 0;
    size_t limit = size_t{256} << 20;
};

State& state() {
    static State* s = new State();
    return *s;
}

// Frees the oldest blocks until at most `limit` bytes are held. The caller holds the mutex.
void evict_locked(State& st, size_t limit) {
    while (st.held > limit && !st.blocks.empty()) {
        st.held -= st.blocks.front().size;
        unmap_pages(st.blocks.front().ptr, st.blocks.front().size);
        st.blocks.pop_front();
    }
}

}  // namespace

size_t pool_capacity(size_t bytes) {
    if (bytes < kMinPooled) return bytes;
    return (bytes + kGranule - 1) / kGranule * kGranule;
}

namespace {

void* acquire(size_t bytes, bool zero, bool aligned) {
    const size_t cap = pool_capacity(bytes);
    if (cap < kMinPooled) return allocate_small(cap, zero, aligned);
    void* hit = nullptr;
    {
        State& st = state();
        std::lock_guard<std::mutex> lock(st.mutex);
        for (auto it = st.blocks.rbegin(); it != st.blocks.rend(); ++it) {  // the most recent first
            if (it->size == cap) {
                hit = it->ptr;
                st.held -= cap;
                st.blocks.erase(std::next(it).base());
                break;
            }
        }
    }
    if (hit) {
        if (zero) std::memset(hit, 0, cap);  // reused pages: no fault, a plain clear
        return hit;
    }
    return map_pages(cap);
}

void release(void* block, size_t bytes, bool aligned) {
    if (!block) return;
    const size_t cap = pool_capacity(bytes);
    if (cap < kMinPooled) {
        free_small(block, aligned);
        return;
    }
    // The pool keeps at most the memory budget's room (MemoryBudget.hpp), which already counts what
    // it holds as taken: at most half of what PyCauset may still take, given back as the room
    // shrinks. At a fixed 256 MiB it held most of a 300 MB set_memory_limit, which then sent every
    // new object to a file. Without a figure from the system, the limit alone.
    const uint64_t room = budget::known() ? budget::room() : UINT64_MAX;
    State& st = state();
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        // At most half the limit per block: one very large freed matrix goes back to the system
        // at once instead of filling the pool (and its memory staying with the process).
        const size_t keep = static_cast<size_t>(std::min<uint64_t>(st.limit, room));
        if (cap <= st.limit / 2 && cap <= keep) {
            st.blocks.push_back(Block{cap, block});
            st.held += cap;
            evict_locked(st, keep);
            return;
        }
        evict_locked(st, keep);
    }
    unmap_pages(block, cap);
}

}  // namespace

void* pool_acquire(size_t bytes, bool zero) { return acquire(bytes, zero, false); }
void pool_release(void* block, size_t bytes) { release(block, bytes, false); }
void* pool_acquire_aligned(size_t bytes, bool zero) { return acquire(bytes, zero, true); }
void pool_release_aligned(void* block, size_t bytes) { release(block, bytes, true); }

void set_pool_limit(size_t bytes) {
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.limit = bytes;
    evict_locked(st, st.limit);
}

size_t pool_limit() {
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.limit;
}

size_t pool_held() {
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.held;
}

}  // namespace pycauset::core
