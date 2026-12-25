#include "pycauset/core/BufferPool.hpp"

#include "pycauset/core/MemoryBudget.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <list>
#include <atomic>
#include <mutex>
#include <unordered_map>
#ifdef _WIN32
#include <malloc.h>  // _aligned_malloc
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>  // VirtualAlloc
#else
#include <pthread.h>
#include <sys/mman.h>
#endif

namespace pycauset::core {
namespace {

constexpr size_t kMinPooled = size_t{128} << 10;  // smaller blocks: the C library reuses them well
constexpr size_t kGranule = size_t{64} << 10;      // size classes
// Blocks from this size reserve twice their size (they can grow); smaller ones are one mapping of
// their own size, which the kernel merges with its neighbours. A reserve is a second mapping, and
// Linux's vm.max_map_count (65,530) stopped a process at 32,694 live 200 KB matrices.
constexpr size_t kGrowable = size_t{4} << 20;
// What the pool may keep whatever the room (within its limit), out of what the machine can still
// give (budget::machine_room: never past a cgroup's or the machine's memory): past the memory, or
// under a tight set_memory_limit, the room is near 0, and the I/O stripes and tile buffers of the very passes
// that run there were fresh pages each time (8 MiB zeroed stripes, 4 threads: 0.58 -> 4.45 ms;
// a 1 MiB tile 5 -> 752 us; `B + B.T` of a 72 MB file under a 40 MB limit 86 -> 120 ms). Two
// panels (ooc::kPanelBytes): at 64 MiB `B.T.copy()` there still faulted 2,500 more pages a call.
constexpr size_t kFloor = size_t{128} << 20;

// Blocks of the pooled sizes are the operating system's pages, on every system: page-aligned (so
// also the aligned requests' blocks) and given back whole when the pool lets one go. From the C
// library, glibc served them from its heaps once its mmap threshold had grown (it rises to the
// largest block freed, up to 32 MiB), and kept what was freed there, out of malloc_trim's reach
// (its heaps' tops, under a trim threshold raised with it): a researcher's hour (sprinkle, links,
// Pauli-Jordan, save, reload, union, delete) held 10 MB of live heap but 280 MB of freed memory
// in the worker threads' heaps, the process 306 MB and creeping, against 35 MB flat with the
// threshold pinned. Windows' heap gives back only its blocks from about 512 KiB.
//
// A block (from kGrowable) reserves twice its size of address space and commits what it is used for, so a freed
// block also serves a request of another size, its pages already set up, as glibc's heap served a
// result a little larger than the one just freed: `A + B` over 30 sizes from n = 1500 to 2600 in
// turn (1 GB of results, more than the pool holds) took 4.4 ms each from the heap, 7.4 ms from
// fresh pages of the exact size, 2.0 ms so. A block's pages past `committed` are inaccessible and
// were never written: zero when committed.
struct Block {
    char* base;
    size_t reserved;   // address space
    size_t committed;  // pages that may be resident (counted in the pool's figure while held)
};

// Address space for a block, its first `committed` bytes usable (all of it, or nothing).
char* reserve_pages(size_t reserved, size_t committed) {
#ifdef _WIN32
    const DWORD how = committed ? MEM_RESERVE | MEM_COMMIT : MEM_RESERVE;
    return static_cast<char*>(VirtualAlloc(nullptr, reserved, how, PAGE_READWRITE));
#else
    // A reserve is inaccessible until committed: not charged to the commit limit (strict overcommit
    // included). A block mapped whole is writable at once, one mapping with its neighbours.
    const int prot = committed ? PROT_READ | PROT_WRITE : PROT_NONE;
    void* p = mmap(nullptr, reserved, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? nullptr : static_cast<char*>(p);
#endif
}

bool commit_pages(char* p, size_t bytes) {
#ifdef _WIN32
    return VirtualAlloc(p, bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    return mprotect(p, bytes, PROT_READ | PROT_WRITE) == 0;
#endif
}

void release_pages(const Block& b) {
#ifdef _WIN32
    VirtualFree(b.base, 0, MEM_RELEASE);
#else
    munmap(b.base, b.reserved);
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

// The pool's state (one per process: defined here, not in a header), never destroyed: a matrix
// freed during interpreter shutdown, after static destructors ran, still finds it.
struct State {
    std::mutex mutex;
    std::list<Block> blocks;                    // held, in release order: the front is the oldest
    std::mutex lent_mutex;                      // the lent map's own: kept out of the pool's lock
    std::unordered_map<void*, Block> lent;      // handed out, by address
    size_t held = 0;                            // the held blocks' committed bytes
    size_t limit = size_t{256} << 20;
};

// fork: a parent's thread may hold `mutex` at the fork (give_back's set_pool_limit(0) frees every
// held block under it), which the child inherits locked with no thread to unlock it. The child
// starts from a new, empty pool, made at its first use, not in the fork handler (which may not
// allocate under AddressSanitizer: WriteBehind.cpp's state, the same way). The parent's blocks
// stay mapped in the child unused, as does a block lent before the fork and freed in the child
// (the new pool did not lend it: release leaves it).
std::atomic<bool> g_forked{false};
State& state() {
    static State* s = [] {
#ifndef _WIN32
        pthread_atfork(nullptr, nullptr, [] { g_forked.store(true, std::memory_order_relaxed); });
#endif
        return new State();
    }();
    if (g_forked.load(std::memory_order_relaxed)) [[unlikely]] {
        g_forked.store(false, std::memory_order_relaxed);
        s = new State();
    }
    return *s;
}

// Frees the oldest blocks until at most `limit` bytes are held. The caller holds the mutex.
void evict_locked(State& st, size_t limit) {
    while (st.held > limit && !st.blocks.empty()) {
        st.held -= st.blocks.front().committed;
        release_pages(st.blocks.front());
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
    if (cap < kMinPooled) return allocate_small(cap, zero, aligned);
    State& st = state();
    Block b{nullptr, 0, 0};
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        // An exact size first (the most recent); else the smallest whose committed pages cover
        // `cap` at most twice over (the rest lent with it); else the largest that can grow to it
        // from at least half (its first pages already set up). A block much larger than asked for
        // is not taken: it would hold its pages for a small object.
        auto best = st.blocks.end();
        int best_rank = 3;  // 0 exact, 1 covers, 2 grows
        for (auto it = st.blocks.end(); it != st.blocks.begin();) {
            --it;
            const size_t c = it->committed;
            int rank = 3;
            if (c == cap) rank = 0;
            else if (c > cap && c <= 2 * cap) rank = 1;
            else if (c < cap && it->reserved >= cap && c >= cap / 2) rank = 2;
            if (rank > best_rank || rank == 3) continue;
            if (rank < best_rank || (rank == 1 && c < best->committed) || (rank == 2 && c > best->committed)) {
                best = it;
                best_rank = rank;
                if (rank == 0) break;
            }
        }
        if (best != st.blocks.end()) {
            b = *best;
            st.held -= b.committed;
            st.blocks.erase(best);
        }
    }
    if (b.base == nullptr) {
        // Fresh pages: when the machine cannot spare them beside what the pool holds, the oldest
        // held blocks go back first (a 500 MB cgroup killed the process that kept 129 MB here).
        if (budget::known()) {
            const uint64_t spare = budget::machine_room();
            std::lock_guard<std::mutex> lock(st.mutex);
            if (st.held && spare < cap + st.held) evict_locked(st, spare > cap ? static_cast<size_t>(spare - cap) : 0);
        }
        b.reserved = cap >= kGrowable ? 2 * cap : cap;
        b.committed = b.reserved == cap ? cap : 0;
        b.base = reserve_pages(b.reserved, b.committed);
        if (b.base == nullptr) return nullptr;
    } else if (zero) {
        std::memset(b.base, 0, std::min(cap, b.committed));  // reused pages: no fault, a plain clear
    }
    if (b.committed < cap) {
        if (!commit_pages(b.base + b.committed, cap - b.committed)) {
            release_pages(b);
            return nullptr;
        }
        b.committed = cap;
    }
    {
        std::lock_guard<std::mutex> lock(st.lent_mutex);
        st.lent.emplace(b.base, b);
    }
    return b.base;
}

void release(void* block, size_t bytes, bool aligned) {
    if (!block) return;
    if (pool_capacity(bytes) < kMinPooled) {
        free_small(block, aligned);
        return;
    }
    // Above the floor the pool keeps at most the memory budget's room (MemoryBudget.hpp), which
    // already counts what it holds as taken: at most half of what PyCauset may still take, given
    // back as the room shrinks. At a fixed 256 MiB it held most of a 300 MB set_memory_limit, which
    // then sent every new object to a file. Without a figure from the system, the limit alone.
    const bool known = budget::known();
    const uint64_t room = known ? budget::room() : UINT64_MAX;
    const uint64_t floor = !known || room >= kFloor ? kFloor : std::min<uint64_t>(kFloor, budget::machine_room());
    State& st = state();
    Block b;
    {
        std::lock_guard<std::mutex> lock(st.lent_mutex);
        auto it = st.lent.find(block);
        if (it == st.lent.end()) return;  // not the pool's: only one lent before a fork (state())
        b = it->second;
        st.lent.erase(it);
    }
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        // At most half the limit per block: one very large freed matrix goes back to the system
        // at once instead of filling the pool (and its memory staying with the process).
        const size_t keep = static_cast<size_t>(std::min<uint64_t>(st.limit, std::max(room, floor)));
        if (b.committed <= st.limit / 2 && b.committed <= keep) {
            st.blocks.push_back(b);
            st.held += b.committed;
            evict_locked(st, keep);
            return;
        }
        evict_locked(st, keep);
    }
    release_pages(b);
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

void* pool_acquire(key::Scratch, size_t bytes, bool zero) { return counted(acquire(bytes, zero, false), bytes); }
void pool_release(void* block, size_t bytes) { uncount(block, bytes), release(block, bytes, false); }
void* pool_acquire_aligned(key::Scratch, size_t bytes, bool zero) { return counted(acquire(bytes, zero, true), bytes); }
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
