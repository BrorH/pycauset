#include "pycauset/core/BufferPool.hpp"

#include <cstdlib>
#include <cstring>
#include <iterator>
#include <list>
#include <mutex>

namespace pycauset::core {
namespace {

constexpr size_t kMinPooled = size_t{128} << 10;  // smaller blocks: the C library reuses them well
constexpr size_t kGranule = size_t{64} << 10;      // size classes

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
        std::free(st.blocks.front().ptr);
        st.blocks.pop_front();
    }
}

}  // namespace

size_t pool_capacity(size_t bytes) {
    if (bytes < kMinPooled) return bytes;
    return (bytes + kGranule - 1) / kGranule * kGranule;
}

void* pool_acquire(size_t bytes, bool zero) {
    const size_t cap = pool_capacity(bytes);
    if (cap >= kMinPooled) {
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
    }
    // calloc skips the clear for memory it gets fresh from the system.
    return zero ? std::calloc(1, cap) : std::malloc(cap);
}

void pool_release(void* block, size_t bytes) {
    if (!block) return;
    const size_t cap = pool_capacity(bytes);
    {
        State& st = state();
        std::lock_guard<std::mutex> lock(st.mutex);
        // At most half the limit per block: one very large freed matrix goes back to the system
        // at once instead of filling the pool (and its memory staying with the process).
        if (cap >= kMinPooled && cap <= st.limit / 2) {
            st.blocks.push_back(Block{cap, block});
            st.held += cap;
            evict_locked(st, st.limit);
            return;
        }
    }
    std::free(block);
}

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

void pool_clear() {
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    evict_locked(st, 0);
}

}  // namespace pycauset::core
