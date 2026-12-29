#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>
#include <future>
#include "pycauset/core/Doors.hpp"
#include "pycauset/core/MemoryMapper.hpp"

class PersistentObject;

namespace pycauset {
namespace core {

/**
 * @brief Handles OS-specific I/O optimization hints.
 *
 * This component is responsible for:
 * 1. Prefetching data into RAM before it is needed (hiding latency).
 * 2. Advising the OS to discard data we are done with (preventing thrashing).
 */
// Hints on a range of any memory a kernel reads (RAM or a mapped file; where the OS has no such
// hint, or the memory is RAM, they do nothing).
// Asks the OS to start reading [p, p + bytes) now (MADV_WILLNEED; PrefetchVirtualMemory).
PYCAUSET_DOOR(hint) void read_soon(const void* p, size_t bytes);
// Asks the OS for `count` runs of `bytes` bytes, `stride` bytes apart from p on (a column, a
// diagonal or a narrow window of a mapped file: one value or a short run of each stored row), and
// only for their pages. A fault on a page that is not in memory reads around it (Linux: 128 KB),
// so such a walk read about 32 times the pages it used (bug catalog 551: a column or the trace of
// a 17 GB file 6 GB and 4 s, against 188 MB and 0.25 s). Runs less than a page apart are one range
// (read_soon). Callers ask for a bounded number of runs ahead of their reads (kRunsAhead).
PYCAUSET_DOOR(hint) void read_soon_runs(const void* p, int64_t stride, size_t bytes, size_t count);
// The same for runs at any addresses (starts[0 .. count), in the walk's order): packed storage's
// rows are not one stride apart (catalog 566: the trace of a packed file read about half of it).
// Points (a gather's elements) are runs of their size; runs of their own lengths take `bytes` per run.
PYCAUSET_DOOR(hint) void read_soon_runs(const char* const* starts, size_t bytes, size_t count);
PYCAUSET_DOOR(hint) void read_soon_runs(const char* const* starts, const size_t* bytes, size_t count);
inline constexpr size_t kRunsAhead = 1024;
// A range a routine has asked for whole (a band of stored rows it then reads in narrow pieces): on
// this thread, while the scope lives, read_soon and read_soon_runs leave out what lies inside it.
// Each piece's own asks were runs of 1-5 KB of every row of the band: A + A.T of a 16 GB file made
// 9 million read-ahead calls, and the disk read it in 4-7 KB requests at 20% of its speed. Up to 4
// at once on a thread (more are not recorded: their runs are asked as before).
class PYCAUSET_DOOR(hint) AskedScope {
public:
    AskedScope(const void* p, size_t bytes);
    ~AskedScope();
    AskedScope(const AskedScope&) = delete;
    AskedScope& operator=(const AskedScope&) = delete;

private:
    bool pushed_ = false;
};
namespace detail {
bool in_file(const PersistentObject* storage);  // whether `storage` (null: none) is a mapped file
}
// f(k0, k1) over the runs [q0, q1) of such a walk (run k at p + k * stride) in chunks of
// kRunsAhead, each chunk's runs asked for first when `storage`, whose bytes they are, is a mapped
// file (null: nothing is asked for).
template <typename F>
void runs_ahead(const PersistentObject* storage, const void* p, int64_t stride, size_t bytes, size_t q0, size_t q1, F&& f) {
    if (!detail::in_file(storage)) return f(q0, q1);
    for (size_t k0 = q0; k0 < q1; k0 += kRunsAhead) {
        const size_t k1 = std::min(q1, k0 + kRunsAhead);
        read_soon_runs(static_cast<const char*>(p) + static_cast<int64_t>(k0) * stride, stride, bytes, k1 - k0);
        f(k0, k1);
    }
}
// Points scattered over [p, p + span) of `storage`: asks for the span whole, once, and returns true
// where there are as many points as pages and the span is in memory or planned to stay there (a
// call a point took longer than the reads: a quarter of 9 million values 1 s, against 20 ms).
// False: the points are asked for one by one (runs_ahead_at).
bool read_soon_whole(const PersistentObject& storage, const void* p, uint64_t span, uint64_t points);
// The same over runs at at(k) (a pointer for each k): each chunk's addresses gathered, then asked for.
template <typename At, typename F>
void runs_ahead_at(const PersistentObject* storage, At&& at, size_t bytes, size_t q0, size_t q1, F&& f) {
    if (!detail::in_file(storage)) return f(q0, q1);
    const char* starts[kRunsAhead];
    for (size_t k0 = q0; k0 < q1; k0 += kRunsAhead) {
        const size_t k1 = std::min(q1, k0 + kRunsAhead);
        for (size_t k = k0; k < k1; ++k) starts[k - k0] = reinterpret_cast<const char*>(at(k));
        read_soon_runs(starts, bytes, k1 - k0);
        f(k0, k1);
    }
}
// Tells the OS that [p, p + bytes) of a mapped file, read for now, leaves memory first: a pass
// that reads a file larger than the memory front to back, again and again, keeps a part of it
// in memory between passes this way, instead of the LRU evicting every page before its next use
// (Linux MADV_PAGEOUT; Windows: out of the working set, to the standby list).
// `evict`: a part of the walk's range is kept, and these pages must not push it out. A walk that
// keeps nothing has nothing to protect: on Linux its pages are left to the kernel, and the next pass
// finds them while the machine has memory, as on Windows. (Paged out at every pass, a 72 MB file the
// plan streamed was read from the disk by each product of eigvals_arnoldi.)
// Mapped file pages only: they stay valid, and a later read finds them or reads them back.
PYCAUSET_DOOR(hint) void read_done(const void* p, size_t bytes, bool evict = false);
// The bytes of [p, p + bytes) in memory now and outside the available figure: Linux and macOS
// mincore; Windows the range's pages in the process's working set (its standby pages are counted
// as available already), sampled.
PYCAUSET_DOOR(hint) uint64_t resident_bytes(const void* p, size_t bytes);
// Any whole page inside [p, p + bytes) in memory now, every page asked (not sampled; a partial
// first or last page, shared with a header or a neighbour, is left out: the sink writes those
// through the mapping on every route): Linux and macOS
// mincore (the file's cached pages), Windows the process's working set. A storage's mapping that
// was written has its written pages here until they are written back and dropped
// (MemoryMapper::bump_version_whole).
bool any_resident(const void* p, size_t bytes);

class IOAccelerator {
public:
    explicit IOAccelerator(MemoryMapper* mapper);
    ~IOAccelerator();

    /**
     * @brief Hints to the OS that the specified range will be accessed sequentially soon.
     * Triggers asynchronous prefetching from disk to RAM.
     * 
     * @param offset Byte offset relative to the start of the mapped data.
     * @param size Number of bytes to prefetch.
     */
    void prefetch(size_t offset, size_t size);

    /**
     * @brief Hints to the OS that the specified range is no longer needed.
     * The OS may discard these pages from RAM immediately.
     * 
     * @param offset Byte offset relative to the start of the mapped data.
     * @param size Number of bytes to discard.
     */
    void discard(size_t offset, size_t size);

private:
    MemoryMapper* mapper_;
    
    // Platform-specific implementation for scatter-gather prefetch
    void prefetch_impl(void* addr, size_t len);
    void discard_impl(void* addr, size_t len);
};

} // namespace core
} // namespace pycauset
