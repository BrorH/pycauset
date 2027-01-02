#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/AccessPaths.hpp"
#include "pycauset/core/IoLedger.hpp"

#include "pycauset/core/StoredRows.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <future>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/matrix/MatrixBase.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace pycauset::core {

namespace {

// Process-wide settings (here, not in the header: process-wide state is defined in a .cpp).
std::atomic<int> g_mode{static_cast<int>(ExplicitReads::Auto)};
std::atomic<uint64_t> g_min_bytes{uint64_t{64} << 20};
std::atomic<uint64_t> g_reads{0};
constexpr uint64_t kSector = 4096;  // direct reads: offsets, lengths and buffers in multiples of this

#ifdef _WIN32
// Reads in flight at once, over every reader: ~20 keep the NVMe at its ceiling (3.47 GB/s with
// 4 MB reads and compute between them); 32 fell to 3.1, 64 to 2.0 (disk_read_probe.py). The pool has as many workers as threads, so this binds only above 24 threads.
constexpr int kMaxInFlight = 24;
std::mutex g_slots_m;
std::condition_variable g_slots_cv;
int g_slots = kMaxInFlight;
#endif

constexpr uint64_t kAhead = uint64_t{64} << 20;     // mapped route: bytes requested ahead
constexpr uint64_t kMaxRead = uint64_t{64} << 20;   // one ReadFile (its length is a DWORD)
constexpr uint64_t kTail = 64;                      // readable bytes after a piece (StoredRows rule 5)
constexpr unsigned kLanes = 4;                      // reads of one piece side by side (pread_all, read_lanes)

#ifndef _WIN32
int fd_of(const ReadRoute& r) { return static_cast<int>(reinterpret_cast<intptr_t>(r.handle)) - 1; }

// want bytes from file offset at into p in one stream (the request's tail past the file's end is
// padding); a failed read, or fewer than need bytes, throws.
void pread_one(int fd, char* p, uint64_t at, uint64_t want, uint64_t need) {
    uint64_t got = 0;
    while (got < want) {
        const ssize_t k = pread(fd, p + got, static_cast<size_t>(want - got), static_cast<off_t>(at + got));
        if (k < 0 && errno == EINTR) continue;
        if (k < 0)
            throw pycauset::io_error("explicit read: pread failed at file offset " + std::to_string(at + got) + " (" +
                                     std::strerror(errno) + ")");
        if (k == 0) break;  // the file's end
        got += static_cast<uint64_t>(k);
    }
    if (got < need)
        throw pycauset::io_error("explicit read: " + std::to_string(got) + " of " + std::to_string(need) +
                                 " bytes at file offset " + std::to_string(at) + " (file changed or damaged?)");
}

// Which pages of [at, at + len) (file offsets, at on a page) were in the file cache before a read:
// mincore over the route's mapping (data: file offset off, size bytes). A page the mapping does not
// hold, or a failed query, counts as cached (never let go).
std::vector<unsigned char> cached_before(const ReadRoute& r, uint64_t at, uint64_t len) {
    const uint64_t pages = (len + kSector - 1) / kSector;
    std::vector<unsigned char> was(pages, 1);
    const uint64_t map_lo = r.file_offset - r.file_offset % kSector, map_hi = r.file_offset + r.size;
    const uint64_t lo = std::max(at, map_lo), hi = std::min(at + pages * kSector, map_hi / kSector * kSector);
    if (!r.data || lo >= hi) return was;
    void* addr = const_cast<char*>(r.data - (r.file_offset - lo));
    if (mincore(addr, static_cast<size_t>(hi - lo), was.data() + (lo - at) / kSector) != 0)
        std::fill(was.begin(), was.end(), static_cast<unsigned char>(1));
    return was;
}

// The file cache's pages of [at, at + len) that the read brought in (not in `was`, cached_before)
// and outside the kept file offsets [lo, hi), let go after their read: a page cached before stays
// (another reader of the file, or the mapped route's resident pages). posix_fadvise drops whole
// pages inside the range only; a hint: a failure only means plain LRU.
void let_go_read(int fd, uint64_t at, uint64_t len, uint64_t lo, uint64_t hi, const std::vector<unsigned char>& was) {
    const uint64_t end = at + len;
    auto drop = [&](uint64_t b, uint64_t e) {  // [b, e) outside [lo, hi)
        if (b < std::min(lo, e)) posix_fadvise(fd, static_cast<off_t>(b), static_cast<off_t>(std::min(lo, e) - b), POSIX_FADV_DONTNEED);
        if (std::max(hi, b) < e) posix_fadvise(fd, static_cast<off_t>(std::max(hi, b)), static_cast<off_t>(e - std::max(hi, b)), POSIX_FADV_DONTNEED);
    };
    for (uint64_t k = 0, n = was.size(); k < n;) {
        if (was[k] & 1) { ++k; continue; }
        uint64_t j = k;
        while (j < n && !(was[j] & 1)) ++j;
        drop(at + k * kSector, std::min(end, at + j * kSector));
        k = j;
    }
}

// pread_one of a piece as up to kLanes contiguous slices of at least kSlice bytes, read side by
// side: one pread stream of 64 MB got ~1 GB/s from a cloud disk that gives many 2 GB/s (C @ v of
// the 18.4 GB file: 24 s explicit, 17 mapped), and lanes taking interleaved 4 MB steps of one
// piece got 2.2-2.3 GB/s from a 3.0-3.3 GB/s disk (16 MB steps 2.9-3.0; each lane its own
// stretch, as the disk check reads, 3.0).
constexpr uint64_t kSlice = uint64_t{16} << 20;
void pread_all(int fd, char* p, uint64_t at, uint64_t want, uint64_t need) {
    const uint64_t slices = std::clamp<uint64_t>(want / kSlice, 1, kLanes);
    if (slices <= 1) return pread_one(fd, p, at, want, need);
    const uint64_t slice = ((want + slices - 1) / slices + 4095) / 4096 * 4096;  // (on a sector: direct reads)
    std::atomic<uint64_t> next{0};
    const auto lane = [&] {
        for (uint64_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < slices;) {
            const uint64_t b0 = k * slice;
            if (b0 >= want) return;
            const uint64_t len = std::min(slice, want - b0);
            pread_one(fd, p + b0, at + b0, len, need > b0 ? std::min(len, need - b0) : 0);
        }
    };
    std::vector<std::future<void>> lanes;
    for (unsigned l = 1; l < slices; ++l) lanes.push_back(std::async(std::launch::async, lane));
    std::exception_ptr failed;
    try {
        lane();
    } catch (...) {
        failed = std::current_exception();
        next.store(slices);  // (the other lanes stop after their slice)
    }
    for (auto& f : lanes) {
        try {
            f.get();
        } catch (...) {
            if (!failed) failed = std::current_exception();
        }
    }
    if (failed) std::rethrow_exception(failed);
}
#endif

}  // namespace

void set_explicit_reads(ExplicitReads mode, uint64_t min_bytes) {
    g_mode.store(static_cast<int>(mode));
    g_min_bytes.store(min_bytes);
}

ExplicitReads explicit_reads_mode() { return static_cast<ExplicitReads>(g_mode.load()); }

uint64_t explicit_read_min_bytes() { return g_min_bytes.load(); }

uint64_t explicit_reads_issued() { return g_reads.load(std::memory_order_relaxed); }

namespace {
// How a file's bytes are read, told to the I/O ledger (`data`: its storage's first byte) and the kernel log.
// (Not the call's kernel: get_last unchanged.)
void record_route(const void* data, const char* reason) {
    io_ledger::routed(data, reason);
    if (debug_trace::logging()) debug_trace::log_only((std::string("io.") + reason).c_str());
}

// The read route of `m`'s storage for one call, chosen and logged. (Here and nowhere else.)
ReadRoute route_of(const MemoryMapper& m) {
    ReadRoute r;
    r.data = static_cast<const char*>(m.get_data(PYCAUSET_READ));
    r.size = m.get_data_size();
    if (m.is_heap() || r.size == 0) {
        r.reason = "mapped: RAM";
        return r;  // not logged: RAM storage has no I/O
    }
    r.file_backed = true;
    io_ledger::sized(r.data, r.size);  // (the call boundary's check: reads per byte of it)
    const ExplicitReads mode = explicit_reads_mode();
    if (mode == ExplicitReads::Off) {
        r.reason = "mapped: explicit reads off";
    } else if (m.is_private() && m.written_since_mapped()) {
        // A loaded file written since: its written pages are private memory, not in the file.
        r.reason = "mapped: written copy-on-write file";
    } else if (mode == ExplicitReads::Auto && Plan::of(m) == Residency::Resident) {
        // It stays in memory (its call's plan's record: core::Plan::of): the mapping reads it from
        // the file cache at memory speed.
        r.reason = "mapped: fits in memory";
    } else if (!m.read_handle()) {
        const std::string why = m.no_read_handle_reason();
        r.reason = why == "sector size" ? "mapped: no read handle (sector size)"
                 : why == "reopen failed" ? "mapped: no read handle (reopen failed)"
                 : why == "renamed since mapped" ? "mapped: no read handle (renamed since mapped)"
                                          : "mapped: no read handle (small when mapped)";
    } else if (mode == ExplicitReads::Auto && r.size < explicit_read_min_bytes()) {
        r.reason = "mapped: small";
    } else if (!m.flush_for_reads()) {  // direct reads see the file, not the mapping's dirty pages
        r.reason = "mapped: being written (flush held off)";
    } else {
        r.handle = m.read_handle();
        r.file_offset = m.get_offset();
        r.resident = m.resident_data_bytes();
        r.reason = "explicit";
    }
    record_route(r.data, r.reason);
    return r;
}
}  // namespace

}  // namespace pycauset::core

// The path table read (core/AccessPaths.hpp).
namespace pycauset::io {

using namespace core;

namespace {

enum class How : uint8_t {
    InPlace,  // where the mapping has them, nothing asked for
    Ahead,    // the same, the next piece asked for while one is used, the used ones let go
    Read,     // pieces read into buffers of the walk's
    Runs,     // a tile's runs of each stored row read into a buffer of the tile's (HeldTiles)
};
enum class Passes : uint8_t { Once, Again };

struct Row {
    Style style;
    Passes passes;
    How mapping, file;
};
constexpr Row kPaths[] = {
#define PATH(style, passes, mapping, file, why) {Style::style, Passes::passes, How::mapping, How::file},
#include "pycauset/core/AccessPaths.inc"
#undef PATH
};
constexpr bool in_order() {
    for (size_t k = 0; k < std::size(kPaths); ++k)
        if (static_cast<size_t>(kPaths[k].style) != k) return false;
    return true;
}
static_assert(in_order() && std::size(kPaths) == static_cast<size_t>(Style::Mapped) + 1,
              "core/AccessPaths.inc has one row for each io::Style, in its order");

// Whether bytes [p, p + bytes) of a file stay in memory whole (core::Plan::keep), so that a walk uses them in
// place at once: each piece waits for its slowest thread (the packed product of a 1.02 GB file in the
// page cache: 25.8 ms by panels, 18.0 in one).
bool stays(const char* p, uint64_t bytes) { return core::Plan::keep(p, bytes, kInFlight) >= bytes; }

}  // namespace

void Path::of_file(const MemoryMapper* storage, const access::Layout& L, Style style, uint64_t r0, uint64_t r1) {
    const Row& row = kPaths[static_cast<size_t>(style)];
    again_ = row.passes == Passes::Again, ahead_ = row.mapping == How::Ahead;
    const char* const data = L.base ? L.base - L.origin : nullptr;
    route_.data = data, route_.size = L.bytes;
    const void* const first = storage ? storage->get_data(PYCAUSET_READ) : nullptr;
    const bool stays_mapped = row.file == How::Ahead;
    if (stays_mapped || !data || first != data) {
        // (Reached: a walk the value reader opens beside its others and may never take.)
        if (first && style != Style::Reached) record_route(first, stays_mapped ? "mapped: a walk that stays in the mapping" : "mapped: a window of the file");
        return;
    }
    route_ = route_of(*storage);
    if (row.file != How::Read) return;
    r1 = std::min(r1, L.stored_rows());
    const uint64_t at = L.offset(r0);
    whole_ = ahead_ && !reads() && stays(data + at, L.offset(r1) - at);
    pieces_ = reads() || (ahead_ && !whole_);
}

void Path::of_file(const MatrixBase* m, const access::Layout& L, Style style, uint64_t r0, uint64_t r1) {
    of_file(m ? m->shared_mapper().get() : nullptr, L, style, r0, r1);
}

// The stored-rows source's pull form (core/StoredRows.hpp): its reads, on either route.

// The one read in flight (a piece of at most kMaxRead bytes is one read; on Windows one ReadFile,
// with its buffer's event); `active` while it holds a slot.
struct StoredRows::Cursor::Op {
#ifdef _WIN32
    OVERLAPPED ov{};
#else
    std::future<void> job;  // a prefetch: its pread on a thread of its own (finish waits for it)
#endif
    uint64_t at = 0, want = 0, need = 0;
    uint64_t kept_lo = 0, kept_hi = UINT64_MAX;  // (POSIX: the file offsets kept in the file cache, [lo, hi))
    bool active = false;
    std::future<void> window;  // a windowed piece's prefetch: its reads on a job of their own (start_window)
};

#ifdef _WIN32
namespace {
void acquire_slot() {
    std::unique_lock<std::mutex> lk(g_slots_m);
    g_slots_cv.wait(lk, [] { return g_slots > 0; });
    --g_slots;
}
void release_slot() {
    {
        std::lock_guard<std::mutex> lk(g_slots_m);
        ++g_slots;
    }
    g_slots_cv.notify_one();
}
}  // namespace
#endif

namespace {
// want bytes (whole sectors) from file offset at (on a sector) into p, need of them inside the
// file; synchronous, on the calling thread (a tiled read's pieces are read by its workers side by
// side). Windows: an overlapped ReadFile of at most kMaxRead bytes at a time, waited for.
void read_sync(const ReadRoute& r, char* p, uint64_t at, uint64_t want, uint64_t need, uint64_t kept_lo, uint64_t kept_hi) {
    g_reads.fetch_add(1, std::memory_order_relaxed);
    io_ledger::read(r.data, want);
#ifdef _WIN32
    (void)kept_lo, (void)kept_hi;  // (direct reads: no file cache)
    const HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) throw pycauset::io_error("explicit read: CreateEvent failed (error " + std::to_string(GetLastError()) + ")");
    struct Close {
        HANDLE h;
        ~Close() { CloseHandle(h); }
    } close{ev};
    for (uint64_t done = 0; done < want;) {
        const uint64_t step = std::min(kMaxRead, want - done), pos = at + done;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFu), ov.OffsetHigh = static_cast<DWORD>(pos >> 32), ov.hEvent = ev;
        acquire_slot();
        DWORD got = 0;
        BOOL ok = ReadFile(r.handle, p + done, static_cast<DWORD>(step), nullptr, &ov);
        if (ok || GetLastError() == ERROR_IO_PENDING) ok = GetOverlappedResult(r.handle, &ov, &got, TRUE);
        const DWORD err = ok ? 0 : GetLastError();
        release_slot();
        if (!ok && err != ERROR_HANDLE_EOF)
            throw pycauset::io_error("explicit read: ReadFile failed at file offset " + std::to_string(pos) + " (error " +
                                     std::to_string(err) + ")");
        const uint64_t needed = need > done ? std::min(step, need - done) : 0;
        if (got < needed)
            throw pycauset::io_error("explicit read: " + std::to_string(got) + " of " + std::to_string(needed) +
                                     " bytes at file offset " + std::to_string(pos) + " (file changed or damaged?)");
        done += step;
    }
#else
    const std::vector<unsigned char> was = cached_before(r, at, want);
    pread_one(fd_of(r), p, at, want, need);
    let_go_read(fd_of(r), at, want, kept_lo, kept_hi, was);
#endif
}

// A windowed piece's reads (StoredRows::Cursor::start_window): sectors [at, end) of the file, into
// the buffer at file offset `origin`.
struct SectorRead {
    uint64_t at, end;
};
// Runs this close (in bytes between their sectors) are one read; 0: those whose sectors touch, as
// HeldPiece's (an I/O size, never a value boundary). Reading through gaps of 64 KB hid the
// windows of an n = 8,000 factor (its columns are 64 KB: every chunk read whole, inv's factor
// reads 1.76 GB against 1.01).
constexpr uint64_t kReadGap = 0;

// The reads into p (file offset origin at p), up to kLanes side by side (one request at a time
// left a chunk of 160 runs of 200 KB waiting on each in turn).
void read_lanes(const ReadRoute& r, char* p, uint64_t origin, const std::vector<SectorRead>& reads, uint64_t kept_lo,
                uint64_t kept_hi) {
    const uint64_t file_end = r.file_offset + r.size;
    std::atomic<size_t> next{0};
    const auto lane = [&] {
        for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < reads.size();) {
            const SectorRead& rd = reads[k];
            read_sync(r, p + (rd.at - origin), rd.at, rd.end - rd.at, std::min(rd.end, file_end) - rd.at, kept_lo, kept_hi);
        }
    };
    std::vector<std::future<void>> lanes;
    for (size_t l = 1; l < std::min<size_t>(kLanes, reads.size()); ++l) lanes.push_back(std::async(std::launch::async, lane));
    std::exception_ptr failed;
    try {
        lane();
    } catch (...) {
        failed = std::current_exception();
        next.store(reads.size());
    }
    for (auto& f : lanes) {
        try {
            f.get();
        } catch (...) {
            if (!failed) failed = std::current_exception();
        }
    }
    if (failed) std::rethrow_exception(failed);
}
}  // namespace

StoredRows::Cursor::Cursor(const StoredRows& rows, const Path& path)
    : s_(rows), r_([&] {
          core::ReadRoute r = path.route_;
          if (path.asked_ && !rows.layout_.file && !r.data && rows.layout_.base)  // (in memory: where the rows are)
              r.data = rows.layout_.base - rows.layout_.origin, r.size = rows.layout_.bytes;
          return r;
      }()) {
    if (rows.layout_.base && rows.layout_.base - rows.layout_.origin != r_.data)
        throw std::logic_error("StoredRows::Cursor: the route is another storage's");
#ifndef _WIN32
    if (r_.explicit_route()) {
        ops_ = new Op();
        // The reads pass through the file cache: their pages are let go past the walk's kept part,
        // as the mapped route's are (let_go): a forward walk's is the route's resident part (read
        // through the mapping: StoredRows), a backward one's its last rows (keep_from). Not let go,
        // the streamed part pushed the kept part out of the cache at every pass.
        if (rows.pieces_.backward) {
            const uint64_t k = rows.keep_from();
            if (k != UINT64_MAX) ops_->kept_lo = r_.file_offset + k;
        } else {
            ops_->kept_hi = r_.file_offset + r_.resident;
        }
    }
#else
    if (r_.explicit_route()) {
        ops_ = new Op();
        for (Buffer& b : buf_) {
            b.event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!b.event) {
                const DWORD err = GetLastError();
                for (Buffer& c : buf_)
                    if (c.event) CloseHandle(c.event);
                delete ops_;
                throw pycauset::io_error("explicit read: CreateEvent failed (error " + std::to_string(err) + ")");
            }
        }
    }
#endif
}

namespace {
// Direct reads need sector-aligned buffers: the pool's aligned blocks on every system
// (BufferPool.hpp; Windows took a fresh _aligned_malloc block per piece, its pages faulted in
// each time). Two per reader, grown to its largest piece.
char* acquire_buffer(size_t bytes) { return static_cast<char*>(pool_acquire_aligned(PYCAUSET_SCRATCH, bytes, false)); }
void release_buffer(char* p, size_t bytes) { pool_release_aligned(p, bytes); }
}  // namespace

StoredRows::Cursor::~Cursor() {
    cancel();
    for (Buffer& b : buf_) {
        if (b.p) release_buffer(b.p, b.cap);
#ifdef _WIN32
        if (b.event) CloseHandle(b.event);
#endif
    }
    delete ops_;
}

void StoredRows::Cursor::ahead(uint64_t pos) {
    // (On the explicit route only its resident part: the rest is read past the mapping, and pages
    // asked for there stayed in the cache beside the kept part.)
    const uint64_t end = r_.explicit_route() ? std::min(r_.resident, r_.size) : r_.size;
    if (!r_.file_backed || pos < ahead_to_ || pos >= end) return;
    const uint64_t bytes = std::min(kAhead, end - pos);
    read_ahead(r_.data + pos, static_cast<size_t>(bytes));
    ahead_to_ = pos + bytes / 2;  // the next request when half of these are read
}

void StoredRows::Cursor::reserve(Buffer& b, uint64_t len) {
    len = (len + kTail + 2 * kSector - 1) / kSector * kSector;  // room for the rounding to sectors at both ends, and the tail
    if (len <= b.cap) return;
    if (b.p) release_buffer(b.p, b.cap);
    b.p = acquire_buffer(static_cast<size_t>(len));
    b.cap = b.p ? static_cast<size_t>(len) : 0;
    if (!b.p) throw std::bad_alloc();
}

// One read of the data bytes [pos, pos + len) (len <= kMaxRead) into b: from the start of the
// sector holding the first byte, in whole sectors (a direct read on Windows; the same shape on
// POSIX); the piece is at b.p + b.delta. Windows issues an overlapped ReadFile; POSIX preads in
// finish, or for a prefetch (`ahead`) on a thread of its own from now.
void StoredRows::Cursor::start(Buffer& b, uint64_t pos, uint64_t len, bool ahead) {
#ifdef _WIN32
    (void)ahead;
    Op& op = *ops_;
    const uint64_t at = r_.file_offset + pos;
    b.delta = at % kSector;
    op.need = b.delta + len;  // the bytes the piece needs (a read may stop at the file's end past them)
    op.want = (op.need + kSector - 1) / kSector * kSector;
    op.at = at - b.delta;
    op.ov = OVERLAPPED{};
    op.ov.Offset = static_cast<DWORD>(op.at & 0xFFFFFFFFu);
    op.ov.OffsetHigh = static_cast<DWORD>(op.at >> 32);
    op.ov.hEvent = b.event;
    acquire_slot();
    op.active = true;
    g_reads.fetch_add(1, std::memory_order_relaxed);
    core::io_ledger::read(r_.data, op.want);
    if (!ReadFile(r_.handle, b.p, static_cast<DWORD>(op.want), nullptr, &op.ov) && GetLastError() != ERROR_IO_PENDING) {
        const DWORD err = GetLastError();
        op.active = false;
        release_slot();
        throw pycauset::io_error("explicit read: ReadFile failed at file offset " + std::to_string(op.at) + " (error " +
                                      std::to_string(err) + ")");
    }
#else
    Op& op = *ops_;
    const uint64_t at = r_.file_offset + pos;
    b.delta = at % kSector;
    op.need = b.delta + len;
    op.want = (op.need + kSector - 1) / kSector * kSector;
    op.at = at - b.delta;
    op.active = true;
    g_reads.fetch_add(1, std::memory_order_relaxed);
    core::io_ledger::read(r_.data, op.want);
    // A prefetch: its pread runs on a thread of its own while the caller computes, straight into
    // the buffer (the 18.4 GB file's sum: a hint and a pread in get read it at 2.2 GB/s, the disk
    // gives 2.7); get's own reads are synchronous.
    if (ahead)
        op.job = std::async(std::launch::async, [fd = fd_of(r_), r = r_, p = b.p, at = op.at, want = op.want, need = op.need,
                                                 lo = op.kept_lo, hi = op.kept_hi] {
            const std::vector<unsigned char> was = cached_before(r, at, want);
            pread_all(fd, p, at, want, need);
            let_go_read(fd, at, want, lo, hi, was);
        });
#endif
}

void StoredRows::Cursor::finish(Buffer& b) {
#ifdef _WIN32
    (void)b;
    Op& op = *ops_;
    if (!op.active) return;
    DWORD got = 0;
    const BOOL ok = GetOverlappedResult(r_.handle, &op.ov, &got, TRUE);
    const DWORD err = ok ? 0 : GetLastError();
    op.active = false;
    release_slot();
    if (!ok)
        throw pycauset::io_error("explicit read: ReadFile failed at file offset " + std::to_string(op.at) + " (error " +
                                      std::to_string(err) + ")");
    if (got < op.need)  // the data lies inside the file: a short read is an error, never stale bytes
        throw pycauset::io_error("explicit read: " + std::to_string(got) + " of " + std::to_string(op.need) +
                                      " bytes at file offset " + std::to_string(op.at) + " (file changed or damaged?)");
#else
    Op& op = *ops_;
    if (!op.active) return;
    op.active = false;
    if (op.job.valid()) return op.job.get();  // (its error is rethrown here)
    const std::vector<unsigned char> was = cached_before(r_, op.at, op.want);
    pread_all(fd_of(r_), b.p, op.at, op.want, op.need);
    let_go_read(fd_of(r_), op.at, op.want, op.kept_lo, op.kept_hi, was);
#endif
}

void StoredRows::Cursor::cancel() {
    if (ops_ && ops_->window.valid()) {  // (its reads cannot be called off: the buffer is free once they return)
        ops_->window.wait();
        ops_->window = {};
    }
#ifdef _WIN32
    pending_ = false;
    if (!ops_ || !ops_->active) return;
    Op& op = *ops_;
    CancelIoEx(r_.handle, &op.ov);
    DWORD got = 0;
    GetOverlappedResult(r_.handle, &op.ov, &got, TRUE);  // completed or cancelled: the buffer is free again
    op.active = false;
    release_slot();
#else
    pending_ = false;
    if (!ops_) return;
    ops_->active = false;
    if (ops_->job.valid()) ops_->job.wait();  // (a pread cannot be called off: its buffer is free once it returns)
    ops_->job = {};
#endif
}

// RowPiece p's bytes: [begin_of(r0), end_of(r0, r1)) of the storage.
void StoredRows::Cursor::prefetch(size_t q) {
    if (!s_.pieces_.cols.empty()) {
        const auto [a, z] = s_.span_of(q);
        if (!r_.explicit_route() || z <= a || z <= r_.resident || z > r_.size) return;
        cancel();
        start_window(buf_[1 - cur_], q, true);
        pending_ = true;
        pending_p_ = q;
        return;
    }
    const uint64_t pos = s_.begin_of(s_.pieces_.starts[q]), len = s_.end_of(s_.pieces_.starts[q], s_.pieces_.starts[q + 1]) - pos;
#ifdef _WIN32
    const bool one_read = len <= kMaxRead;  // (one ReadFile in flight: a larger piece is read when asked for)
#else
    const bool one_read = true;  // (pread_all reads any length)
#endif
    if (!r_.explicit_route() || len == 0 || !one_read || pos + len <= r_.resident || pos > r_.size ||
        len > r_.size - pos)
        return;
    cancel();  // (a prefetch never used)
    Buffer& b = buf_[1 - cur_];
    reserve(b, len);
    start(b, pos, len, true);
    pending_ = true;
    pending_p_ = q;
}

RowPiece StoredRows::Cursor::get(size_t p) {
    const uint64_t r0 = s_.pieces_.starts[p], r1 = s_.pieces_.starts[p + 1], pos = s_.begin_of(r0);
    const uint64_t len = s_.end_of(r0, r1) - pos;
    if ((unchecked_ += len) >= kCheckBytes) {
        unchecked_ = 0;
        core::check_interrupt();
    }
    if (!s_.pieces_.cols.empty()) {
        if (pending_ && pending_p_ == p) {
            pending_ = false;
            cur_ = 1 - cur_;
            ops_->window.get();  // (its error is rethrown here)
            return RowPiece{p, r0, r1, buf_[cur_].p + buf_[cur_].delta};
        }
        const auto [a, z] = s_.span_of(p);
        if (z > r_.size) throw pycauset::io_error("explicit read: a window past the storage's " + std::to_string(r_.size) + " bytes");
        if (!r_.explicit_route() || z <= a || z <= r_.resident) {  // (the mapping: its runs asked for)
            if (r_.file_backed && z > a) io_ledger::mapped_read(r_.data + a, z - a);
            if (r_.file_backed && z > a && z > r_.resident) s_.ask(p, 0, 0);
            return RowPiece{p, r0, r1, r_.data + pos};
        }
        cancel();
        start_window(buf_[cur_], p, false);
        return RowPiece{p, r0, r1, buf_[cur_].p + buf_[cur_].delta};
    }
    if (pending_ && pending_p_ == p) {  // the prefetched piece
        pending_ = false;
        cur_ = 1 - cur_;
        finish(buf_[cur_]);
        return RowPiece{p, r0, r1, buf_[cur_].p + buf_[cur_].delta};
    }
    return RowPiece{p, r0, r1, read_bytes(pos, len)};
}

// Piece p's window: its runs in the resident part copied from the mapping, the others' sectors
// read (runs less than kReadGap apart as one read), each at its place from row r0's start.
void StoredRows::Cursor::start_window(Buffer& b, size_t p, bool ahead) {
    const uint64_t pos = s_.begin_of(s_.pieces_.starts[p]);
    const uint64_t z = s_.span_of(p)[1];
    reserve(b, z - pos);
    b.delta = (r_.file_offset + pos) % kSector;
    const uint64_t origin = r_.file_offset + pos - b.delta;  // the file offset at b.p
    struct Copy {
        uint64_t at, bytes;
    };
    std::vector<Copy> copies;
    std::vector<SectorRead> reads;
    s_.window_runs(p, [&](uint64_t, uint64_t at, uint64_t bytes) {
        if (at + bytes <= r_.resident) return copies.push_back({at, bytes});
        const uint64_t lo = (r_.file_offset + at) / kSector * kSector;
        const uint64_t hi = (r_.file_offset + at + bytes + kSector - 1) / kSector * kSector;
        if (!reads.empty() && lo <= reads.back().end + kReadGap && hi - reads.back().at <= kMaxRead)
            reads.back().end = std::max(reads.back().end, hi);
        else
            reads.push_back({lo, hi});
    });
    auto job = [r = r_, buf = b.p, origin, copies = std::move(copies), reads = std::move(reads), lo = ops_->kept_lo,
                hi = ops_->kept_hi] {
        for (const Copy& c : copies) std::memcpy(buf + (r.file_offset + c.at - origin), r.data + c.at, static_cast<size_t>(c.bytes));
        read_lanes(r, buf, origin, reads, lo, hi);
    };
    if (ahead) ops_->window = std::async(std::launch::async, std::move(job));
    else job();
}

const char* StoredRows::Cursor::read_bytes(uint64_t pos, uint64_t len) {
    if (len == 0) return r_.data + pos;
    if (pos > r_.size || len > r_.size - pos)
        throw pycauset::io_error("explicit read: bytes [" + std::to_string(pos) + ", " + std::to_string(pos + len) +
                                      ") past the storage's " + std::to_string(r_.size));
    // The mapped route, and the resident part of the explicit one (in memory after the first
    // pass; read ahead there so that first pass does not fault it in 4 KB at a time).
    if (!r_.explicit_route() || pos + len <= r_.resident) {
        if (r_.file_backed) io_ledger::mapped_read(r_.data + pos, len);
        ahead(pos);
        return r_.data + pos;
    }
    cancel();
    Buffer& b = buf_[cur_];
    if (len <= kMaxRead) {
        reserve(b, len);
        start(b, pos, len, false);
        finish(b);
        return b.p + b.delta;
    }
    // A piece above kMaxRead (a row of more than 64 MB): in steps, each placed so its data lands
    // where the previous step's ended (a step re-reads the sector it starts in: the same bytes).
    reserve(b, len + kSector);
    const uint64_t delta0 = (r_.file_offset + pos) % kSector;
    for (uint64_t done = 0; done < len;) {
        const uint64_t want = std::min(kMaxRead, len - done);
        const uint64_t lead = (r_.file_offset + pos + done) % kSector;
        Buffer step{b.p + delta0 + done - lead, b.cap, b.event};
        start(step, pos + done, want, false);
        finish(step);
        done += want;
    }
    b.delta = delta0;
    return b.p + b.delta;
}

}  // namespace pycauset::io

// HeldPiece (core/StoredRows.hpp): a tiled read's piece, its runs read at once.
namespace pycauset::io {

using namespace core;


HeldPiece::HeldPiece(const Path& path, const access::Layout& L, const access::Region& g, const access::Piece& p)
    : at_(p.r1 - p.r0, nullptr) {
    const ReadRoute& route = path.route_;
    // The runs as file offsets, those in the resident part taken from the mapping; the others'
    // sectors grouped into reads (a group's sectors touch: a direct piece's rows are one read).
    struct Run {
        uint64_t k, pos, len;
    };
    std::vector<Run> runs;
    const char* const data = L.base - L.origin;
    if (data != route.data) throw std::logic_error("io::HeldPiece: the route is another storage's");
    access::piece_runs(L, g, p, [&](uint64_t r, const char* start, uint64_t bytes) {
        const uint64_t pos = static_cast<uint64_t>(start - data);
        if (pos + bytes <= route.resident) at_[r - p.r0] = start;
        else if (bytes) runs.push_back({r - p.r0, pos, bytes});
    });
    if (runs.empty()) return;
    struct Read {
        uint64_t at, end, first, last;  // file sectors [at, end); runs [first, last)
    };
    std::vector<Read> reads;
    uint64_t total = 0;
    for (uint64_t q = 0; q < runs.size(); ++q) {
        const uint64_t lo = (route.file_offset + runs[q].pos) / kSector * kSector;
        const uint64_t hi = (route.file_offset + runs[q].pos + runs[q].len + kSector - 1) / kSector * kSector;
        if (!reads.empty() && lo <= reads.back().end && reads.back().end - reads.back().at < kMaxRead) {
            total += hi > reads.back().end ? hi - reads.back().end : 0;
            reads.back().end = std::max(reads.back().end, hi), reads.back().last = q + 1;
        } else {
            total += hi - lo;
            reads.push_back({lo, hi, q, q + 1});
        }
    }
    cap_ = static_cast<size_t>(total + kSector);
    buf_ = acquire_buffer(cap_);
    if (!buf_) throw std::bad_alloc();
    const uint64_t file_end = route.file_offset + route.size;
    char* dst = buf_;
    for (const Read& rd : reads) {
        const uint64_t need = std::min(rd.end, file_end) - rd.at;
        read_sync(route, dst, rd.at, rd.end - rd.at, need, 0, route.file_offset + route.resident);  // (its resident part stays)
        for (uint64_t q = rd.first; q < rd.last; ++q) at_[runs[q].k] = dst + (route.file_offset + runs[q].pos - rd.at);
        dst += rd.end - rd.at;
    }
}

HeldPiece::~HeldPiece() {
    if (buf_) release_buffer(buf_, cap_);
}

// Whether piece p's runs are wide enough to read (their sectors at most an eighth more than their
// bytes): narrower runs (a 4 KB run of a tile's column, two sectors read for one) stay in the
// mapping, whose pages the neighbouring tiles share in the file cache.
namespace {
bool worth(const ReadRoute& route_, const access::Layout& L, const access::Region& g, const access::Piece& p) {
    uint64_t bytes = 0, sectors = 0;
    const char* const data = L.base - L.origin;
    access::piece_runs(L, g, p, [&](uint64_t, const char* start, uint64_t len) {
        const uint64_t at = route_.file_offset + static_cast<uint64_t>(start - data);
        bytes += len, sectors += (at + len + kSector - 1) / kSector - at / kSector;
    });
    return sectors * kSector * 8 <= bytes * 9;
}
}  // namespace

HeldTiles::Taken HeldTiles::take(const access::Layout& L, const access::Region& g, const access::Piece& p) {
    Taken t;
    // A pair: the region's own stored rows of a folded layout, its mirror runs inside its columns.
    const uint64_t d1 = std::min(g.i1, g.j1), m1 = std::min(g.j1, g.i1 - 1);
    const bool pair = L.folded() && g.j1 >= g.i1 && p.r0 >= std::max(g.i0, g.j0) && p.r0 < m1 && p.r0 < d1;
    if (!pair) {
        if (worth(path_.route_, L, g, p)) t.held = std::make_shared<const HeldPiece>(path_, L, g, p);
        return t;
    }
    const std::array<uint64_t, 4> key{g.i0, g.j0, g.j1, p.r0};
    std::shared_ptr<const HeldPiece> other;
    {
        std::lock_guard<std::mutex> lk(m_);
        if (auto it = waiting_.find(key); it != waiting_.end()) other = std::move(it->second), waiting_.erase(it);
    }
    // The direct rows held: the direct piece's own (the mirror piece's rows are among them), or the
    // mirror piece's rows when it comes first (a direct piece one row longer reads its own then).
    // (The last mirror piece ends at m1, a row before the direct rows' end d1.)
    const access::Piece direct{p.r0, p.mirror ? (p.r1 == m1 ? d1 : std::min(p.r1, d1)) : p.r1, false};
    if (!worth(path_.route_, L, g, direct)) return t;  // (both of the pair in the mapping)
    std::shared_ptr<const HeldPiece> held = other;
    const uint64_t other_rows = other ? other->rows() : 0;
    if (!held || (!p.mirror && other_rows < p.r1 - p.r0)) held = std::make_shared<const HeldPiece>(path_, L, g, direct);
    if (!other) {
        std::lock_guard<std::mutex> lk(m_);
        waiting_[key] = held;
    }
    t.held = held;
    if (p.mirror) {
        // Stored row r's mirror run starts at column mirror_first(r) = r + 1, its direct run at
        // max(g.j0, r).
        t.mirror.resize(p.r1 - p.r0);
        for (uint64_t r = p.r0; r < p.r1; ++r) {
            const char* d = held->runs()[r - p.r0];
            const uint64_t a = access::mirror_first(L, g, r), lo = std::max(g.j0, L.first(r));
            t.mirror[r - p.r0] = d && a < g.i1 ? d + (a - lo) * L.elem : nullptr;
        }
    }
    return t;
}

}  // namespace pycauset::io
