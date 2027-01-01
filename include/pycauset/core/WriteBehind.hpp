#pragma once
// Write-behind for storage written through a file mapping (a result larger than RAM
// froze the whole machine for minutes without it).
//
// Pages a kernel writes into a memory-mapped result stay in the process's memory until the
// operating system evicts them, and evicting a written page means writing it to disk first.
// A kernel that writes faster than the system evicts fills the free memory with them (measured
// on Windows: C @ C at n = 140,000 into a 39 GB file took the available memory from 26.7 to
// 1.2 GB in 163 s while the private memory and the modified list stayed flat), and then every
// program waits for the disk. The write-behind service keeps the memory reserve (the memory
// governor's safety margin: 10% of RAM, at most 2 GB; `pycauset.set_memory_reserve`) free for
// the rest of the machine:
// - while the mapped files could fill the memory left above the reserve, while memory is
//   short by the operating system's own measure (MemoryGovernor::read_pressure: Linux PSI and
//   MemAvailable, Windows its low-memory notification), and whenever writers have reported half
//   their dirty-data budget, a background thread writes the dirty pages of every registered
//   mapping to disk and releases them from the process (they stay in the system's file cache,
//   reusable without a disk wait);
// - writers that report their bytes (write_behind_account) wait while more than the budget is
//   unwritten, so unwritten data stays at about two seconds of the disk's writing;
// - while memory is short and PyCauset is what grows, kernels pause between chunks
//   (ParallelFor) until it is not; the resident parts (below) are released.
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
// release: every pass reads that part from memory and only the rest from disk. The part gives
// way to the rest of the machine: released whole while memory is short, halved while it is
// getting short, grown back a slice at a time once it is not. Not locked: where the system
// takes the pages anyway the scan reads them from disk again.
// The state lives in WriteBehind.cpp (one copy per process, CLAUDE.md's Windows rule).

#include "pycauset/core/Doors.hpp"
#include <cstddef>
#include <cstdint>

class MemoryMapper;

namespace pycauset::core {

// A file mapping of `bytes` at `view` (MemoryMapper registers its file-backed views, not RAM
// storage). `writable`: a shared mapping, whose written pages go to the file; false for a
// copy-on-write mapping of an opened file, which is only released.
void write_behind_register(void* view, size_t bytes, bool writable = true);
// Before the view is unmapped (waits for a write-behind pass that is using it).
void write_behind_unregister(void* view);

// True while PyCauset pauses its writers: memory is short by the OS's measure and PyCauset is
// what grows (MEMORY_SAFETY.md 3.5). Kernels wait between chunks (ParallelFor).
bool write_behind_throttled();
// Blocks while throttled, for as long as that holds; on the thread that called the operation
// (not a pool worker) a pending Ctrl-C ends it with pycauset::interrupted.
void write_behind_wait();

// The dirty-data budget (MEMORY_SAFETY.md 3.3). A kernel writing a large result reports the
// bytes it wrote and where (`p`, any byte of them; any thread, any step size: counted per file,
// reported per thread in steps of a quarter of the budget shared by the threads, 1-32 MB); past
// the budget the writer waits for the write-behind to write them out (about two seconds of the
// measured write speed, at least 256 MB, at most 1/16 of the RAM; 64 MB while memory is short).
// On the thread that called the operation a pending Ctrl-C ends the wait. Report only bytes
// written into a writable file mapping: `write_behind_tracks(p)` says whether `p` is in one.
PYCAUSET_DOOR(write_behind) bool write_behind_tracks(const void* p);
// `extent`: how far from `p` they reach, where they do not lie side by side (a tile of a wider matrix).
PYCAUSET_DOOR(write_behind) void write_behind_account(const void* p, uint64_t bytes, uint64_t extent = 0);

struct WriteBehindStats {
    uint64_t pending = 0;       // reported bytes no pass has written yet
    uint64_t budget = 0;        // the current budget
    uint64_t max_pending = 0;   // the most reported unwritten bytes since the last reset
    uint64_t pauses = 0;        // pauses since the last reset
    uint64_t budget_waits = 0;  // writers that waited for the budget since the last reset
    uint64_t passes = 0;
    bool throttled = false;
    double write_speed = 0;     // bytes / s, as the passes measured it (0: not yet)
};
WriteBehindStats write_behind_stats();
void reset_write_behind_stats();
// Tests: a fixed budget in bytes (0: the measured one again).
void set_write_budget_override(uint64_t bytes);

// Read-ahead: asks the OS to start reading `bytes` at `p` (a range of a file mapping) into
// memory now, in large requests, so a kernel scanning rows in order finds them resident
// instead of faulting them in a page at a time (out of core, page faults kept the disk "100%
// busy" at a third of its bandwidth). A hint that never changes a value; on Windows it blocks
// its caller while it queues the reads (PrefetchVirtualMemory: ~1.8 s of a 3.1 s scan), which is one reason the long scans read explicitly (core/ReadRoute.hpp).
PYCAUSET_DOOR(hint) void read_ahead(const void* p, size_t bytes);
// The random-access hint on a range of a file mapping (on), or back to the default (off): its
// page faults read no pages beside their own (RangeWriter's scattered route). Linux and macOS;
// Windows has no per-view hint (its faults read a small cluster).
void random_access(const void* p, size_t bytes, bool on);
// The bytes from `base` (a registered view's start) the write-behind keeps resident: its `keep`,
// rounded up to whole slices (a slice is kept when it starts below `keep`). 0 for an unknown view.
uint64_t write_behind_keep(const void* base);
// Tests: the view holding `p` keeps `bytes` resident (its part as if given when mapped), whatever
// the room: a runner's room or pressure can leave a new view none.
void write_behind_set_keep(const void* p, uint64_t bytes);
// Writes every dirty page of the registered writable view at `base` to its file, for readers that
// bypass the file cache (Windows' direct explicit reads, core/ReadRoute.hpp), outside the
// write-behind's lock. False when pages being written hold the flush off for longer than a second
// (FlushViewOfFile's ERROR_LOCK_VIOLATION): the reader must then read through the mapping. Any
// other failure throws pycauset::io_error (OSError). A view that is not registered as writable (a
// copy-on-write file) has nothing to write; POSIX has nothing to do (true).
bool flush_view_for_reads(const void* base);

// Diagnostics: switch the write-behind passes, the read-ahead hints and the resident parts
// off or on (all on by default; measurements of their effect).
void set_io_hints(bool write_behind, bool read_ahead_hints, bool resident = true);
// The bytes the registered views keep resident in total (diagnostics and tests).
PYCAUSET_DOOR(hint) uint64_t resident_bytes();
// The bytes of [p, p + bytes) inside the registered views' resident parts (Windows: the memory
// the ledger already holds for them as Held::resident; 0 elsewhere, where no view keeps one).
uint64_t resident_part(const void* p, size_t bytes);
// The same three asked of a storage's whole mapping (diagnostics and tests, outside core: they
// name the mapping without taking a pointer into it, which the read key guards).
void write_behind_set_keep(const ::MemoryMapper& m, uint64_t bytes);
uint64_t resident_part(const ::MemoryMapper& m);
PYCAUSET_DOOR(hint) uint64_t resident_bytes(const ::MemoryMapper& m);  // (IOAccelerator.hpp's resident_bytes, of the mapping)

// The resident parts given back (budget::give_back, before a call refuses): every view's kept
// part released from the process, its ledger entry (Held::resident) 0; regrown a slice at a time
// when memory is not short. True when any view kept one (Windows only: elsewhere none does).
bool write_behind_release_resident();

// Write-behind passes run so far (diagnostics and tests).
uint64_t write_behind_passes();
// Bytes the passes wrote and did not release because a running call's plan holds them resident
// (Plan::held; diagnostics and tests).
uint64_t write_behind_spared();
// One pass now, whatever the available memory (tests).
void write_behind_flush_now();
// PyCauset's own file pages back to the system now (budget::give_back, before a call refuses):
// every registered view written and released, resident parts included, its clean pages out of
// the page cache too. They count as used while mapped (the room is honest: in a cgroup the
// kernel reclaims them only under pressure, possibly by an OOM kill), so a call that needs the
// room gets it here. True when there was any view.
bool write_behind_give_back();

}  // namespace pycauset::core
