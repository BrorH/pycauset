#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include <algorithm>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <memoryapi.h>
// Link with kernel32.lib
#else
#include <sys/mman.h>
#include "pycauset/core/PageRange.hpp"
#endif

namespace pycauset {
namespace core {

IOAccelerator::IOAccelerator(MemoryMapper* mapper) : mapper_(mapper) {}

IOAccelerator::~IOAccelerator() {}

void IOAccelerator::prefetch(size_t offset, size_t size) {
    pycauset::debug_trace::set_last_io("io.prefetch");
    if (!mapper_) return;
    
    uint8_t* base = static_cast<uint8_t*>(mapper_->get_data());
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
    // storage the OS calls below free the pages and the data reads back as zeros
    // (MADV_DONTNEED on anonymous memory; OfferVirtualMemory on VirtualAlloc memory).
    if (mapper_->get_filename() == ":memory:") return;
    // A loaded snapshot is mapped copy-on-write: its written pages exist only in memory, and
    // dropping them would throw the writes away.
    if (mapper_->is_private()) return;

    uint8_t* base = static_cast<uint8_t*>(mapper_->get_data());
    if (!base) return;

    size_t max_size = mapper_->get_data_size();
    if (offset >= max_size) return;
    size_t actual_size = std::min(size, max_size - offset);

    discard_impl(base + offset, actual_size);
}

// --- Platform Specific Implementations ---

#ifdef _WIN32

// Define VM_OFFER_PRIORITY if missing (e.g. older SDKs)
#ifndef VM_OFFER_PRIORITY
typedef enum _VM_OFFER_PRIORITY {
    VmOfferPriorityVeryLow = 1,
    VmOfferPriorityLow,
    VmOfferPriorityBelowNormal,
    VmOfferPriorityNormal
} VM_OFFER_PRIORITY;
#endif

// Function pointer type for PrefetchVirtualMemory (in case we are on old Windows, though unlikely for C++20)
typedef BOOL (WINAPI *PPrefetchVirtualMemory)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
typedef DWORD (WINAPI *POfferVirtualMemory)(PVOID, SIZE_T, VM_OFFER_PRIORITY);

void IOAccelerator::prefetch_impl(void* addr, size_t len) { read_soon(addr, len); }

void read_soon(const void* p, size_t bytes) {
    static PPrefetchVirtualMemory pPrefetch = (PPrefetchVirtualMemory)GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
    if (pPrefetch && bytes) {
        WIN32_MEMORY_RANGE_ENTRY entry;
        entry.VirtualAddress = const_cast<void*>(p);
        entry.NumberOfBytes = bytes;
        pPrefetch(GetCurrentProcess(), 1, &entry, 0);  // a hint: a failure only means no read-ahead
    }
}

void read_done(const void* p, size_t bytes) {
    // VirtualUnlock on pages that are not locked removes them from the working set (and fails
    // with ERROR_NOT_LOCKED, which is expected), as the write-behind trims a range.
    if (bytes) VirtualUnlock(const_cast<void*>(p), bytes);
}

uint64_t resident_bytes(const void*, size_t) { return 0; }

// (Windows reads a small cluster around a fault of a mapped data file: nothing to turn off.)
ReadAroundOff::ReadAroundOff(const void*, size_t) {}
ReadAroundOff::~ReadAroundOff() {}

void IOAccelerator::discard_impl(void* addr, size_t len) {
    // Flush first, so the file holds the data, then offer the pages to the OS: it may drop
    // them at once (VmOfferPriorityVeryLow). A later access to the range is served from the
    // file or the next mapping, never from stale memory, because the flush came first.
    static POfferVirtualMemory pOffer = (POfferVirtualMemory)GetProcAddress(GetModuleHandleA("kernel32.dll"), "OfferVirtualMemory");
    
    if (pOffer) {
        // 1 = VmOfferPriorityVeryLow
        pOffer(addr, len, (VM_OFFER_PRIORITY)1);
    } else {
        // Fallback: VirtualUnlock is mostly a no-op but better than nothing
        VirtualUnlock(addr, len);
    }
}

#else

void IOAccelerator::prefetch_impl(void* addr, size_t len) { read_soon(addr, len); }

void read_soon(const void* p, size_t bytes) {
    if (!bytes) return;
    const auto r = pages_covering(const_cast<void*>(p), bytes);
    madvise(r.addr, r.len, MADV_WILLNEED);  // a hint: a failure only means no read-ahead
}

void read_done(const void* p, size_t bytes) {
    // Whole pages inside the range only (a neighbouring panel's pages are the next pass's).
    // MADV_PAGEOUT (Linux 5.4) frees the clean pages at once; MADV_COLD only moved them to the
    // inactive list, and in a 512 MiB cgroup the kernel still evicted the kept part first (0 of
    // it in memory at each pass, against all of it with PAGEOUT: 151 GB read against 107).
#if defined(MADV_PAGEOUT)
    const auto r = pages_inside(p, bytes);
    if (r.len) madvise(r.addr, r.len, MADV_PAGEOUT);  // a hint: a failure only means plain LRU
#elif defined(MADV_COLD)
    const auto r = pages_inside(p, bytes);
    if (r.len) madvise(r.addr, r.len, MADV_COLD);
#else
    (void)p;
    (void)bytes;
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

ReadAroundOff::ReadAroundOff(const void* p, size_t bytes) {
    if (!bytes) return;
    const auto r = pages_covering(const_cast<void*>(p), bytes);
    if (madvise(r.addr, r.len, MADV_RANDOM) == 0) {
        addr_ = r.addr;
        len_ = r.len;
    }
}

ReadAroundOff::~ReadAroundOff() {
    if (len_) madvise(addr_, len_, MADV_NORMAL);
}

void IOAccelerator::discard_impl(void* addr, size_t len) {
    // Shared file pages only (discard() checks): they read back from the file. Whole pages
    // inside the range only, so a neighbouring object's or the header's pages stay.
    const auto r = pages_inside(addr, len);
    if (r.len) madvise(r.addr, r.len, MADV_DONTNEED);
}

#endif

} // namespace core
} // namespace pycauset
