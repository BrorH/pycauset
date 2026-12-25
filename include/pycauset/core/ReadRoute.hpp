#pragma once

// The read route: how one operand's stored bytes arrive during a call (documentation/internals/Out
// of Core.md, "Explicit reads"; documentation/dev/design/EXPLICIT_READS.md). The reads themselves
// are the stored-rows source's (core/StoredRows.hpp, StoredRows::Cursor; ReadRoute.cpp).
//
// Reading a file through its memory mapping stops at ~2 GB/s on the maintainer's NVMe, which
// delivers ~3.45 GB/s to reads of 4 MB with ~20 in flight (benchmarks/disk_read_probe.py). A
// kernel scanning such storage asks the stored-rows source for its bytes piece by piece; it
// returns a pointer, into the mapping or into its own buffer, so the kernel's loop is the same
// for every route and its values never depend on it (the same bytes either way).
//
// The route is chosen once per operand per call, on the calling thread, from the storage alone
// (choose_read_route), and recorded in the kernel log for file-backed storage ("io.explicit",
// "io.mapped: <reason>"; pc.last_io_trace). One rule on every system; the lowest read differs:
// Windows overlapped direct ReadFile, POSIX pread through the page cache (a prefetch's on a thread of its own).

#include <cstddef>
#include <cstdint>

class MemoryMapper;

namespace pycauset::core {

// Off: always the mapped route. Auto: explicit for files that do not stay in memory. Always:
// explicit for every file with a read handle (tests).
enum class ExplicitReads { Off = 0, Auto = 1, Always = 2 };
void set_explicit_reads(ExplicitReads mode, uint64_t min_bytes);
ExplicitReads explicit_reads_mode();
// Files of at least this many bytes get a read handle when mapped (MemoryMapper::read_handle);
// smaller ones stay on the mapped route. 64 MiB by default.
uint64_t explicit_read_min_bytes();

// Where one operand's bytes come from during one call.
struct ReadRoute {
    const char* data = nullptr;   // the mapped data: the mapped route, and the resident part
    uint64_t size = 0;            // data bytes
    void* handle = nullptr;       // the read handle: non-null on the explicit route
    uint64_t file_offset = 0;     // file offset of data byte 0
    uint64_t resident = 0;        // data bytes [0, resident) are read through the mapping
    bool file_backed = false;     // read-ahead applies on the mapped route
    const char* reason = "";      // "explicit", or why the mapped route
    bool explicit_route() const { return handle != nullptr; }
};

// Explicit reads issued so far in the process (diagnostics: tests check a scan really read).
uint64_t explicit_reads_issued();

// Chooses and logs the route of `m`'s storage for one call. Call it on the calling thread before
// the kernel's parallel loop, and give every cursor of the call the same route.
ReadRoute choose_read_route(const MemoryMapper& m);

}  // namespace pycauset::core
