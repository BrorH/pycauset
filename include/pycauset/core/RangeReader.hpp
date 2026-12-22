#pragma once

// Explicit reads for kernels that scan large file-backed storage front to back
// (documentation/internals/Out of Core.md, "Explicit reads"; documentation/dev/design/EXPLICIT_READS.md).
//
// Reading a file through its memory mapping stops at ~2 GB/s on the maintainer's NVMe, which
// delivers ~3.45 GB/s to reads of 4 MB with ~20 in flight (benchmarks/disk_read_probe.py). A
// kernel scanning such storage asks a RangeReader for its bytes piece by piece; the reader
// returns a pointer, into the mapping or into its own buffer, so the kernel's loop is the same
// for every route and its values never depend on it (the same bytes either way).
//
// The route is chosen once per operand per call, on the calling thread, from the storage alone
// (choose_read_route), and recorded in the kernel log for file-backed storage ("io.explicit",
// "io.mapped: <reason>"; pc.last_io_trace). Windows only in R1: elsewhere the mapped route.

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

#ifndef _WIN32
// POSIX: a descriptor for explicit reads of the file open on `fd` (MemoryMapper, at map time),
// or -1. MemoryMapper::read_handle() holds it as fd + 1.
int open_read_fd(int fd);
#endif

// Explicit reads issued so far in the process (diagnostics: tests check a scan really read).
uint64_t explicit_reads_issued();

// Chooses and logs the route of `m`'s storage for one call. Call it on the calling thread before
// the kernel's parallel loop, and give every RangeReader of the call the same route.
ReadRoute choose_read_route(const MemoryMapper& m);

// Bytes [pos, pos + len) of the data, front to back. One per (worker, range): the pointer get()
// returns is valid until this reader's next get(). Reads that fail or come back short throw
// pycauset::io_error (OSError in Python; never stale bytes, never a switch of route).
class RangeReader {
public:
    explicit RangeReader(const ReadRoute& route);
    ~RangeReader();
    RangeReader(const RangeReader&) = delete;
    RangeReader& operator=(const RangeReader&) = delete;
    const char* get(uint64_t pos, uint64_t len);
    // Starts reading [pos, pos + len) now, for the next get() (which must ask for exactly that):
    // the read runs while the caller computes on the current piece, so every worker keeps a read
    // in flight (read-then-compute left ~7 of 20 workers reading: 2.3 GB/s of the drive's 3.45).
    // Nothing on the mapped route or inside the resident part.
    void prefetch(uint64_t pos, uint64_t len);

private:
    struct Buffer {
        char* p = nullptr;
        size_t cap = 0;
        void* event = nullptr;
        uint64_t delta = 0;  // the piece starts at p + delta (a read starts on a sector)
    };
    void ahead(uint64_t pos);  // read-ahead of the mapped bytes from pos (64 MB, renewed at half)
    void reserve(Buffer& b, uint64_t len);
    void start(Buffer& b, uint64_t pos, uint64_t len, bool ahead);  // issue the read(s) of [pos, pos + len)
    void finish(Buffer& b);  // wait for them; throw on failure or a short read
    void cancel();           // a pending read: cancel it and wait (before its buffer is freed)
    const ReadRoute& r_;
    Buffer buf_[2];
    int cur_ = 0;                 // buf_[cur_] holds the last get()'s bytes
    bool pending_ = false;        // buf_[1 - cur_] has a read in flight
    uint64_t pending_pos_ = 0, pending_len_ = 0;
    struct Op;                    // the OVERLAPPED records of a pending read (RangeReader.cpp)
    Op* ops_ = nullptr;
    uint64_t ahead_to_ = 0;
};

}  // namespace pycauset::core
