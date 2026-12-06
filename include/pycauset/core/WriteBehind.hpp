#pragma once
// Write-behind for storage written through a file mapping (maintainer, 2026-12-03: a result
// larger than RAM froze the whole machine for minutes).
//
// Pages a kernel writes into a memory-mapped result stay in the process's memory until the
// operating system evicts them, and evicting a written page means writing it to disk first.
// A kernel that writes faster than the system evicts fills the free memory with them (measured
// on Windows: C @ C at n = 140,000 into a 39 GB file took the available memory from 26.7 to
// 1.2 GB in 163 s while the private memory and the modified list stayed flat), and then every
// program waits for the disk. The write-behind service keeps the memory reserve (the memory
// governor's safety margin: 10% of RAM, at most 2 GB; `pycauset.set_memory_reserve`) free for
// the rest of the machine:
// - while the mapped files could fill the memory left above the reserve (or the available
//   memory is below twice the reserve), a background thread writes the dirty pages of every
//   registered mapping to disk every half second and releases them from the process (they
//   stay in the system's file cache, reusable without a disk wait);
// - below the reserve itself, kernels also pause between chunks (ParallelFor) until the
//   writes have brought the available memory back.
// The machine then slows to the disk's speed instead of freezing. Values never depend on it.
//
// Reading counts too: pages read through a mapping stay in the process until something
// releases them, so a scan of a file larger than RAM fills the memory the same way (measured:
// two scans of an opened 62.5 GB causal matrix took the available memory to 0.1 GB). The
// passes release read pages as they release written ones, for opened (copy-on-write) files
// as well.
//
// The resident part: a cyclic scan of a file larger than RAM (an eigensolver's products) finds
// nothing of the last pass in memory, because the file cache holds the end of the file when
// the scan starts again. Each view therefore keeps its first bytes, as many as fit in three
// quarters of the available memory above twice the reserve when it is mapped, out of the
// release: every pass reads that part from memory and only the rest from disk. The part is
// halved whenever the available memory falls below the reserve. Not locked: where the system
// takes the pages anyway the scan reads them from disk again.
// The state lives in WriteBehind.cpp (one copy per process, CLAUDE.md's Windows rule).

#include <cstddef>
#include <cstdint>

namespace pycauset::core {

// A file mapping of `bytes` at `view` (MemoryMapper registers its file-backed views, not RAM
// storage). `writable`: a shared mapping, whose written pages go to the file; false for a
// copy-on-write mapping of an opened file, which is only released.
void write_behind_register(void* view, size_t bytes, bool writable = true);
// Before the view is unmapped (waits for a write-behind pass that is using it).
void write_behind_unregister(void* view);

// True while the available memory is below the reserve: kernels wait between chunks.
bool write_behind_throttled();
// Blocks while throttled (at most a few seconds at a time; returns when the flag clears).
void write_behind_wait();

// Read-ahead: asks the OS to start reading `bytes` at `p` (a range of a file mapping) into
// memory now, in large requests, so a kernel scanning rows in order finds them resident
// instead of faulting them in a page at a time (out of core, page faults kept the disk "100%
// busy" at a third of its bandwidth). A hint that never changes a value; on Windows it blocks
// its caller while it queues the reads (PrefetchVirtualMemory: ~1.8 s of a 3.1 s scan, session
// 13), which is one reason the long scans read explicitly (core/RangeReader.hpp).
void read_ahead(const void* p, size_t bytes);
// The bytes from `base` (a registered view's start) the write-behind keeps resident: its `keep`,
// rounded up to whole slices (a slice is kept when it starts below `keep`). 0 for an unknown view.
uint64_t write_behind_keep(const void* base);
// Writes every dirty page of the registered writable view at `base` to its file, for readers that
// bypass the file cache (direct explicit reads, core/RangeReader.hpp): under the write-behind's
// lock (no pass flushes it at the same time), FlushViewOfFile retried while another write of
// those pages holds them (ERROR_LOCK_VIOLATION); any other failure throws pycauset::io_error (OSError).
// A view that is not registered as writable (a copy-on-write file) has nothing to write.
void flush_view_for_reads(const void* base);

// Diagnostics: switch the write-behind passes, the read-ahead hints and the resident parts
// off or on (all on by default; measurements of their effect).
void set_io_hints(bool write_behind, bool read_ahead_hints, bool resident = true);
// The bytes the registered views keep resident in total (diagnostics and tests).
uint64_t resident_bytes();

// Write-behind passes run so far (diagnostics and tests).
uint64_t write_behind_passes();
// One pass now, whatever the available memory (tests).
void write_behind_flush_now();

}  // namespace pycauset::core
