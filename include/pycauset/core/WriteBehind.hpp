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
// The state lives in WriteBehind.cpp (one copy per process, CLAUDE.md's Windows rule).

#include <cstddef>
#include <cstdint>

namespace pycauset::core {

// A writable shared file mapping of `bytes` at `view` (MemoryMapper registers its file-backed
// views; RAM storage and private copy-on-write mappings are not registered).
void write_behind_register(void* view, size_t bytes);
// Before the view is unmapped (waits for a write-behind pass that is using it).
void write_behind_unregister(void* view);

// True while the available memory is below the reserve: kernels wait between chunks.
bool write_behind_throttled();
// Blocks while throttled (at most a few seconds at a time; returns when the flag clears).
void write_behind_wait();

// Read-ahead: asks the OS to start reading `bytes` at `p` (a range of a file mapping) into
// memory now, in large requests, so a kernel scanning rows in order finds them resident
// instead of faulting them in a page at a time (out of core, page faults kept the disk "100%
// busy" at a third of its bandwidth). A hint: returns at once, never changes a value.
void read_ahead(const void* p, size_t bytes);

// Diagnostics: switch the write-behind passes and the read-ahead hints off or on (both on by
// default; measurements of their effect).
void set_io_hints(bool write_behind, bool read_ahead_hints);

// Write-behind passes run so far (diagnostics and tests).
uint64_t write_behind_passes();
// One pass now, whatever the available memory (tests).
void write_behind_flush_now();

}  // namespace pycauset::core
