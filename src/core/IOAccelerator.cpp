#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include <algorithm>
#include <vector>

#include "pycauset/core/PageRange.hpp"
#include "pycauset/core/PersistentObject.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <memoryapi.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
// Link with kernel32.lib
#else
#include <sys/mman.h>
#endif

namespace pycauset {
namespace core {

bool detail::in_file(const PersistentObject* storage) { return storage && storage->is_file_backed(); }

bool read_soon_whole(const PersistentObject& storage, const void* p, uint64_t span, uint64_t points) {
    if (points < span / 4096 || !detail::in_file(&storage)) return false;
    if (resident_bytes(p, span) == span) return true;
    if (Plan::of(*storage.shared_mapper()) == Residency::Streamed) return false;
    read_soon(p, span);
    return true;
}

namespace {
// The ranges asked whole on this thread (AskedScope), innermost last.
struct Asked {
    const char* lo[4];
    const char* hi[4];
    int n = 0;
};
thread_local Asked t_asked;
bool inside_asked(const char* a, size_t len) {
    for (int k = 0; k < t_asked.n; ++k)
        if (a >= t_asked.lo[k] && a + len <= t_asked.hi[k]) return true;
    return false;
}

// Runs at(k), len(k) bytes long, k < count, one by one (`each(address, bytes)`), a run merged
// into the range before it when they are less than a page apart.
template <typename At, typename Len, typename Each>
void each_run(At&& at, Len&& len, size_t count, size_t page, Each&& each) {
    const char* lo = nullptr;
    const char* hi = nullptr;
    for (size_t k = 0; k < count; ++k) {
        const char* a = at(k);
        const size_t b = len(k);
        if (!b || inside_asked(a, b)) continue;
        if (lo && a + b + page > lo && a < hi + page) {
            lo = std::min(lo, a);
            hi = std::max(hi, a + b);
            continue;
        }
        if (lo) each(lo, static_cast<size_t>(hi - lo));
        lo = a;
        hi = a + b;
    }
    if (lo) each(lo, static_cast<size_t>(hi - lo));
}

}  // namespace

AskedScope::AskedScope(const void* p, size_t bytes) {
    if (!p || !bytes || t_asked.n == 4) return;
    t_asked.lo[t_asked.n] = static_cast<const char*>(p);
    t_asked.hi[t_asked.n] = static_cast<const char*>(p) + bytes;
    ++t_asked.n;
    pushed_ = true;
}
AskedScope::~AskedScope() {
    if (pushed_) --t_asked.n;
}

IOAccelerator::IOAccelerator(MemoryMapper* mapper) : mapper_(mapper) {}

IOAccelerator::~IOAccelerator() {}

void IOAccelerator::prefetch(size_t offset, size_t size) {
    pycauset::debug_trace::set_last_io("io.prefetch");
    if (!mapper_) return;
    
    uint8_t* base = static_cast<uint8_t*>(mapper_->get_data(PYCAUSET_RAW));
    if (!base) return;

    // Clamp to valid range
    size_t max_size = mapper_->get_data_size();
    if (offset >= max_size) return;
    size_t actual_size = std::min(size, max_size - offset);

    prefetch_impl(base + offset, actual_size);
}

void IOAccelerator::discard(size_t offset, size_t size) {
    pycauset::debug_trace::set_last_io("io.discard");
    if (!mapper_) return;
    // Only file-backed pages can be dropped (they reload from the file). For RAM-backed
    // storage the OS calls below would free the pages and the data read back as zeros.
    if (mapper_->get_filename() == ":memory:") return;
    // A loaded snapshot is mapped copy-on-write: its written pages exist only in memory, and
    // dropping them would throw the writes away.
    if (mapper_->is_private()) return;

    uint8_t* base = static_cast<uint8_t*>(mapper_->get_data(PYCAUSET_RAW));
    if (!base) return;

    size_t max_size = mapper_->get_data_size();
    if (offset >= max_size) return;
    size_t actual_size = std::min(size, max_size - offset);

    discard_impl(base + offset, actual_size);
}

// --- Platform Specific Implementations ---

#ifdef _WIN32

// Function pointer type for PrefetchVirtualMemory (in case we are on old Windows, though unlikely for C++20)
typedef BOOL (WINAPI *PPrefetchVirtualMemory)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);

void IOAccelerator::prefetch_impl(void* addr, size_t len) { read_soon(addr, len); }

void read_soon(const void* p, size_t bytes) {
    static PPrefetchVirtualMemory pPrefetch = (PPrefetchVirtualMemory)GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
    if (pPrefetch && bytes && !inside_asked(static_cast<const char*>(p), bytes)) {
        WIN32_MEMORY_RANGE_ENTRY entry;
        entry.VirtualAddress = const_cast<void*>(p);
        entry.NumberOfBytes = bytes;
        pPrefetch(GetCurrentProcess(), 1, &entry, 0);  // a hint: a failure only means no read-ahead
    }
}

namespace {
template <typename At, typename Len>
void ask_runs(At at, Len len, size_t count) {
    static PPrefetchVirtualMemory pPrefetch = (PPrefetchVirtualMemory)GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
    if (!pPrefetch) return;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    entries.reserve(std::min<size_t>(count, 256));
    auto flush = [&] {
        if (!entries.empty()) pPrefetch(GetCurrentProcess(), static_cast<ULONG_PTR>(entries.size()), entries.data(), 0);
        entries.clear();
    };
    each_run(at, len, count, 4096, [&](const char* a, size_t len) {
        WIN32_MEMORY_RANGE_ENTRY e;
        e.VirtualAddress = const_cast<char*>(a);
        e.NumberOfBytes = len;
        entries.push_back(e);
        if (entries.size() == 256) flush();
    });
    flush();  // a hint: a failure only means the OS's own read-around
}
}  // namespace

void read_done(const void* p, size_t bytes, bool /*evict*/) {
    // Whole pages inside the range only, as on Linux (a neighbouring panel's pages, and the
    // header's, are the next pass's). VirtualUnlock on pages that are not locked removes them
    // from the working set (and fails with ERROR_NOT_LOCKED, which is expected), as the
    // write-behind trims a range.
    const auto r = pages_inside(p, bytes);
    if (r.len) VirtualUnlock(r.addr, r.len);
}

// The range's pages in the process's working set (QueryWorkingSetEx; standby pages are counted
// as available already). At most 65,536 pages are asked, evenly spaced: an estimate (it moves
// reads, never values), a few milliseconds for a 12 GB range.
uint64_t resident_bytes(const void* p, size_t bytes) {
    if (!bytes) return 0;
    constexpr uint64_t kPage = 4096, kMost = 65536;
    const uint64_t a0 = reinterpret_cast<uintptr_t>(p) / kPage * kPage;
    const uint64_t pages = (reinterpret_cast<uintptr_t>(p) + bytes - a0 + kPage - 1) / kPage;
    const uint64_t step = (pages + kMost - 1) / kMost;
    thread_local std::vector<PSAPI_WORKING_SET_EX_INFORMATION> q;
    q.resize((pages + step - 1) / step);
    for (size_t i = 0; i < q.size(); ++i) q[i].VirtualAddress = reinterpret_cast<void*>(a0 + i * step * kPage);
    if (!QueryWorkingSetEx(GetCurrentProcess(), q.data(), static_cast<DWORD>(q.size() * sizeof q[0]))) return 0;
    uint64_t valid = 0;
    for (const auto& e : q) valid += e.VirtualAttributes.Valid;
    return std::min<uint64_t>(valid * step * kPage, bytes);
}

bool any_resident(const void* p, size_t bytes) {
    if (!bytes) return false;
    constexpr uint64_t kPage = 4096, kAsk = 65536;
    const auto r = pages_inside(p, bytes);
    const uint64_t a0 = reinterpret_cast<uintptr_t>(r.addr), pages = r.len / kPage;
    thread_local std::vector<PSAPI_WORKING_SET_EX_INFORMATION> q;
    for (uint64_t k0 = 0; k0 < pages; k0 += kAsk) {
        q.resize(std::min(kAsk, pages - k0));
        for (size_t i = 0; i < q.size(); ++i) q[i].VirtualAddress = reinterpret_cast<void*>(a0 + (k0 + i) * kPage);
        if (!QueryWorkingSetEx(GetCurrentProcess(), q.data(), static_cast<DWORD>(q.size() * sizeof q[0]))) return true;
        for (const auto& e : q)
            if (e.VirtualAttributes.Valid) return true;
    }
    return false;
}

void IOAccelerator::discard_impl(void* addr, size_t len) {
    // Shared file pages only (discard() checks), whole pages inside the range only, as on
    // Linux: written to the file, then taken out of the working set (to the file cache), so a
    // later access reads them back from the file. OfferVirtualMemory, used here before, is for
    // VirtualAlloc memory only: on a file view it failed, and discard did nothing.
    const auto r = pages_inside(addr, len);
    if (!r.len) return;
    FlushViewOfFile(r.addr, r.len);  // a hint as on Linux: on failure the pages stay, still correct
    VirtualUnlock(r.addr, r.len);
}

#else

void IOAccelerator::prefetch_impl(void* addr, size_t len) { read_soon(addr, len); }

void read_soon(const void* p, size_t bytes) {
    if (!bytes || inside_asked(static_cast<const char*>(p), bytes)) return;
    const auto r = pages_covering(const_cast<void*>(p), bytes);
    madvise(r.addr, r.len, MADV_WILLNEED);  // a hint: a failure only means no read-ahead
}

namespace {
template <typename At, typename Len>
void ask_runs(At at, Len len, size_t count) {
    // One madvise for each run's pages, the next run's merged in when it shares or abuts them
    // (a window's rows a few hundred bytes wide, a page or more apart, still one call a page).
    PageRange cur{nullptr, 0};
    each_run(at, len, count, page_size(), [&](const char* a, size_t len) {
        const auto r = pages_covering(const_cast<char*>(a), len);
        auto* ra = static_cast<char*>(r.addr);
        auto* ca = static_cast<char*>(cur.addr);
        if (cur.len && ra >= ca && ra <= ca + cur.len) {
            cur.len = std::max(cur.len, static_cast<size_t>(ra + r.len - ca));
            return;
        }
        if (cur.len) madvise(cur.addr, cur.len, MADV_WILLNEED);
        cur = r;
    });
    if (cur.len) madvise(cur.addr, cur.len, MADV_WILLNEED);  // a hint: a failure only means read-around
}
}  // namespace

void read_done(const void* p, size_t bytes, bool evict) {
    // Paged out (MADV_PAGEOUT, Linux 5.4) only to protect a kept part. Else nothing: marked
    // MADV_COLD instead, every page lost its accessed bit, and the next pass's reads each set it
    // again (eigvals_arnoldi of a 72 MB file with no room: 13.8 s against 8.0), for no fewer reads
    // with the memory short (a 648 MB file in a 400 MB cgroup: the same bytes; catalog 861).
    // (Never MADV_DONTNEED: a copy-on-write page of an opened file is nowhere else.)
    if (!evict) return;
#if defined(MADV_PAGEOUT)
    // Whole pages inside the range only (a neighbouring panel's pages are the next pass's).
    const auto r = pages_inside(p, bytes);
    if (r.len) madvise(r.addr, r.len, MADV_PAGEOUT);  // a hint: a failure only means plain LRU
#else
    (void)p, (void)bytes;
#endif
}

uint64_t resident_bytes(const void* p, size_t bytes) {
    if (!bytes) return 0;
    const auto r = pages_covering(p, bytes);
    const size_t page = page_size();
    std::vector<unsigned char> in((r.len + page - 1) / page);
#ifdef __APPLE__
    if (mincore(r.addr, r.len, reinterpret_cast<char*>(in.data())) != 0) return 0;
#else
    if (mincore(r.addr, r.len, in.data()) != 0) return 0;
#endif
    uint64_t pages = 0;
    for (const unsigned char c : in) pages += c & 1;
    return std::min<uint64_t>(pages * page, bytes);
}

bool any_resident(const void* p, size_t bytes) {
    if (!bytes) return false;
    const auto r = pages_inside(p, bytes);
    const size_t page = page_size(), kAsk = size_t{1} << 16;
    std::vector<unsigned char> in;
    for (size_t off = 0; off < r.len; off += kAsk * page) {
        const size_t len = std::min(r.len - off, kAsk * page);
        in.resize((len + page - 1) / page);
#ifdef __APPLE__
        if (mincore(static_cast<char*>(r.addr) + off, len, reinterpret_cast<char*>(in.data())) != 0) return true;
#else
        if (mincore(static_cast<char*>(r.addr) + off, len, in.data()) != 0) return true;
#endif
        for (const unsigned char c : in)
            if (c & 1) return true;
    }
    return false;
}

void IOAccelerator::discard_impl(void* addr, size_t len) {
    // Shared file pages only (discard() checks): they read back from the file. Whole pages
    // inside the range only, so a neighbouring object's or the header's pages stay.
    const auto r = pages_inside(addr, len);
    if (r.len) madvise(r.addr, r.len, MADV_DONTNEED);
}

#endif

void read_soon_runs(const void* p, int64_t stride, size_t bytes, size_t count) {
    ask_runs([c = static_cast<const char*>(p), stride](size_t k) { return c + static_cast<int64_t>(k) * stride; },
             [bytes](size_t) { return bytes; }, count);
}
void read_soon_runs(const char* const* starts, size_t bytes, size_t count) {
    ask_runs([starts](size_t k) { return starts[k]; }, [bytes](size_t) { return bytes; }, count);
}
void read_soon_runs(const char* const* starts, const size_t* bytes, size_t count) {
    ask_runs([starts](size_t k) { return starts[k]; }, [bytes](size_t k) { return bytes[k]; }, count);
}

} // namespace core
} // namespace pycauset
