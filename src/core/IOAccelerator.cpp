#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include <algorithm>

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

void IOAccelerator::prefetch_impl(void* addr, size_t len) {
    static PPrefetchVirtualMemory pPrefetch = (PPrefetchVirtualMemory)GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
    
    if (pPrefetch) {
        WIN32_MEMORY_RANGE_ENTRY entry;
        entry.VirtualAddress = addr;
        entry.NumberOfBytes = len;
        
        if (!pPrefetch(GetCurrentProcess(), 1, &entry, 0)) {
            // Failed
        }
    }
}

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

void IOAccelerator::prefetch_impl(void* addr, size_t len) {
    const auto r = pages_covering(addr, len);
    madvise(r.addr, r.len, MADV_WILLNEED);  // a hint: a failure only means no read-ahead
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
