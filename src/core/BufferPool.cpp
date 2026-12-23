#include "pycauset/core/BufferPool.hpp"

#include <cstdlib>
#ifdef _WIN32
#include <malloc.h>  // _aligned_malloc
#endif
#include <cstring>
#include <iterator>
#include <list>
#include <atomic>
#include <mutex>

namespace pycauset::core {
namespace {

constexpr size_t kMinPooled = size_t{128} << 10;  // smaller blocks: the C library reuses them well
constexpr size_t kGranule = size_t{64} << 10;      // size classes

struct Block {
    size_t size;
    void* ptr;
    bool aligned;  // pool_acquire_aligned's (freed by free_block)
};

void* allocate(size_t cap, bool aligned) {
    if (!aligned) return std::malloc(cap);
#ifdef _WIN32
    return _aligned_malloc(cap, kIoAlign);
#else
    return std::aligned_alloc(kIoAlign, (cap + kIoAlign - 1) / kIoAlign * kIoAlign);
#endif
}

void free_block(void* p, bool aligned) {
#ifdef _WIN32
    if (aligned) {
        _aligned_free(p);
        return;
    }
#endif
    (void)aligned;
    std::free(p);
}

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
        free_block(st.blocks.front().ptr, st.blocks.front().aligned);
        st.blocks.pop_front();
    }
}

}  // namespace

std::atomic<uint64_t> g_in_use{0};  // pool_in_use()

size_t pool_capacity(size_t bytes) {
    if (bytes < kMinPooled) return bytes;
    return (bytes + kGranule - 1) / kGranule * kGranule;
}

namespace {

void* acquire(size_t bytes, bool zero, bool aligned) {
    const size_t cap = pool_capacity(bytes);
    if (cap >= kMinPooled) {
        void* hit = nullptr;
        {
            State& st = state();
            std::lock_guard<std::mutex> lock(st.mutex);
            for (auto it = st.blocks.rbegin(); it != st.blocks.rend(); ++it) {  // the most recent first
                if (it->size == cap && it->aligned == aligned) {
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
    }
    // calloc skips the clear for memory it gets fresh from the system.
    if (zero && !aligned) return std::calloc(1, cap);
    void* p = allocate(cap, aligned);
    if (p && zero) std::memset(p, 0, cap);
    return p;
}

void release(void* block, size_t bytes, bool aligned) {
    if (!block) return;
    const size_t cap = pool_capacity(bytes);
    {
        State& st = state();
        std::lock_guard<std::mutex> lock(st.mutex);
        // At most half the limit per block: one very large freed matrix goes back to the system
        // at once instead of filling the pool (and its memory staying with the process).
        if (cap >= kMinPooled && cap <= st.limit / 2) {
            st.blocks.push_back(Block{cap, block, aligned});
            st.held += cap;
            evict_locked(st, st.limit);
            return;
        }
    }
    free_block(block, aligned);
}

}  // namespace

namespace {
void* counted(void* p, size_t bytes) {
    if (p) g_in_use.fetch_add(pool_capacity(bytes), std::memory_order_relaxed);
    return p;
}
void uncount(void* p, size_t bytes) {
    if (p) g_in_use.fetch_sub(pool_capacity(bytes), std::memory_order_relaxed);
}
}  // namespace

void* pool_acquire(size_t bytes, bool zero) { return counted(acquire(bytes, zero, false), bytes); }
void pool_release(void* block, size_t bytes) { uncount(block, bytes), release(block, bytes, false); }
void* pool_acquire_aligned(size_t bytes, bool zero) { return counted(acquire(bytes, zero, true), bytes); }
void pool_release_aligned(void* block, size_t bytes) { uncount(block, bytes), release(block, bytes, true); }

uint64_t pool_in_use() { return g_in_use.load(std::memory_order_relaxed); }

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
