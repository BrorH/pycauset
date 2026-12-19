#pragma once

#include <cstdint>
#include <vector>
#include <future>
#include "pycauset/core/MemoryMapper.hpp"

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
// While a ReadAroundOff is alive, a page fault in [p, p + bytes) reads that page only: a kernel
// that reads a file-backed matrix down its columns (a strip of each row) would otherwise read
// some 128 KB around every 4 KB it needs, most of it evicted unused when the file is larger than
// the memory (Linux MADV_RANDOM; nothing elsewhere).
class ReadAroundOff {
public:
    ReadAroundOff(const void* p, size_t bytes);
    ~ReadAroundOff();
    ReadAroundOff(const ReadAroundOff&) = delete;
    ReadAroundOff& operator=(const ReadAroundOff&) = delete;

private:
    void* addr_ = nullptr;
    size_t len_ = 0;
};
// Asks the OS to start reading [p, p + bytes) now (MADV_WILLNEED; PrefetchVirtualMemory).
void read_soon(const void* p, size_t bytes);
// Tells the OS that [p, p + bytes) of a mapped file, read for now, leaves memory first: a pass
// that reads a file larger than the memory front to back, again and again, keeps a part of it
// in memory between passes this way, instead of the LRU evicting every page before its next use
// (Linux MADV_PAGEOUT, else MADV_COLD; Windows: out of the working set, to the standby list).
// Mapped file pages only: they stay valid, and a later read finds them or reads them back.
void read_done(const void* p, size_t bytes);
// The bytes of [p, p + bytes) in memory now (Linux and macOS mincore; 0 on Windows, whose
// available figure counts a file's standby pages as available already).
uint64_t resident_bytes(const void* p, size_t bytes);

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
