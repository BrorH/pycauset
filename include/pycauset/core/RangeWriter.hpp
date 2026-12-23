#pragma once

// The write half of the explicit I/O (documentation/internals/Out of Core.md, "Explicit writes";
// the mirror of core/ReadRoute.hpp): one sink every kernel writes a result through.
//
// A result written through its memory mapping past the memory ran at about half the disk's speed
// on Windows, with up to one extra pass of reading (40 GB into a mapped file: 0.53-0.73 GB/s and
// 15-40 GB read back, inside PyCauset or outside it; an unbuffered, write-through WriteFile of the
// same bytes 1.38 GB/s, nothing read: BUG_CATALOG.md on PR 258). So a kernel asks the call's
// RangeWriter where to put each piece it writes (get) and says when the piece is complete (put);
// its loop is the same for every route, and its values never depend on the route.
//
// The route is chosen once per call, on the calling thread, from the storage alone
// (choose_write_route), and logged ("io.write.explicit", "io.write.mapped: <reason>"):
// - mapped: get() is the mapping's own bytes; put() reports them to the write-behind
//   (write_behind_account: its budget and counters then hold for every kernel);
// - explicit, for a fresh file-backed result past the memory that the call writes whole: the
//   pieces go into stripes of the file (kStripe bytes, aligned in the file), each a buffer of its
//   own; a stripe whose bytes have all been put is written by the sink's writer threads in one
//   request (Windows: a direct, write-through WriteFile; POSIX: pwrite, on Linux written through
//   to the disk and dropped from the cache), its buffer freed. On
//   Windows the stripes are written in file order, by one writer, so each write starts where the
//   last one ended (a complete stripe waits for the earlier ones; a tile loop completes them out of
//   order): NTFS fills a gap below a write past the file's valid data with zeros first, and the
//   out-of-order stripes of `A + 1` wrote 44.6 GB to the disk for a 23.3 GB result (PC, PR 266).
//   POSIX files have no such fill: a complete stripe is queued at once, so the sink holds its open
//   stripes and the queue only (kWriters + kQueue stripes past the open ones, claimed from the
//   memory budget: fewer queued when it has less room). Whole
//   4 KiB units only: the data's partial first and last units go through the mapping, so no page
//   is ever written both ways (a page dirty in the mapping would be written over the direct
//   bytes later). Workers wait only while the writers are a queue's worth behind.
// Any order of pieces is correct and bounded (week-plan/shared-writer.md, rule 1): the bytes of
// the stripes the sink holds (open ones, and on Windows complete ones waiting for an earlier one)
// are counted against a bound, a floor of 256 MiB grown by claims from the memory budget (the
// floor claimed too, with the overshoot allowed: at most one stripe per worker past the bound, the
// stripe a worker opens while every other open stripe has a piece being written into it; the
// floor is held even when the claim is granted less, as the queue's least two stripes are). At the
// bound the sink makes room: on Windows the waiting complete stripes are written at once, out of
// file order, the file first marked sparse (no zero fill below them: PC, 2026-12-22, shuffled
// 8 MB writes 0.82 GB/s and 1.00x written sparse against 0.51 GB/s and 2.00x not); then the
// open stripes not being written are spilled, in file order: the pages pieces put bytes into go
// into the mapping (the rest are the fresh file's zeros: copied, they were written twice), and every
// later piece of a spilled stripe is the mapping's own bytes, reported to the write-behind. So a
// producer's order changes its speed only, never its bytes or whether it succeeds.
// A piece is written once: get() on a stripe already written is a logic_error (a kernel bug,
// never a silent rewrite). finish() writes the stripes not complete (their unwritten bytes are
// the fresh file's zeros) and rethrows a failed write as pycauset::io_error (OSError).

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

class MemoryMapper;

namespace pycauset::core {
namespace budget {
class Claim;
}

// Off: always the mapped route. Auto: explicit for fresh results past the memory. Always:
// explicit for every fresh result with a write handle (tests). Files of at least
// explicit_read_min_bytes() get a write handle (ReadRoute.hpp).
enum class ExplicitWrites { Off = 0, Auto = 1, Always = 2 };
void set_explicit_writes(ExplicitWrites mode);
ExplicitWrites explicit_writes_mode();
// Bytes written by explicit writes so far in the process (diagnostics and tests).
uint64_t explicit_write_bytes();
// Bytes of the sinks' stripe buffers alive now: given back as the workers complete them and the
// writers write them, so the write-behind's pause does not count them as growth.
uint64_t explicit_write_buffered_bytes();
// Stripes written by finish() with bytes no piece put, so far in the process (diagnostics and
// tests): a kernel that puts every byte of its result has at most its last stripe there; a stripe
// short of a byte stays in memory until finish().
uint64_t explicit_write_unfilled_stripes();
// Stripes spilled into the mapping at the bound, so far in the process (diagnostics and tests).
uint64_t explicit_write_spilled_stripes();
// The most bytes one sink held in stripes since the last call (which resets it; tests).
uint64_t explicit_write_held_peak();
// Tests: the bound on the bytes a sink holds in stripes, fixed (0: the default, 256 MiB grown by
// claims from the memory budget).
void set_explicit_write_bound(uint64_t bytes);

// Where one call's result bytes go.
struct WriteRoute {
    char* data = nullptr;       // the mapped data
    uint64_t size = 0;          // data bytes
    MemoryMapper* mapper = nullptr;  // the explicit route's storage (it gives the handle back)
    void* handle = nullptr;     // the write handle: non-null on the explicit route
    uint64_t file_offset = 0;   // file offset of data byte 0
    bool tracked = false;       // mapped route into a writable file mapping: put() reports the bytes
    bool random = false;        // scattered pieces into a file past the memory: no read-around while writing
    const char* reason = "";
    bool explicit_route() const { return handle != nullptr; }
};

// Chooses and logs the route for one call writing `m`'s storage. `whole`: the call writes every
// stored byte, each once, all through this sink (else the mapped route: a call that writes only
// part of a fresh file, or writes some bytes twice, or some outside the sink). `scattered`: its
// pieces come in no order of the storage (rows or points gathered in another order): the mapped
// route, as stripes would each stay open until spilled; past the memory with the random-access
// hint while it writes (random_access): a fault beside written pages that the write-behind paged
// out read them back with the read-around (S[p] of a 1.6 GB symmetric file into a 3.2 GB result
// under a 2 GB cgroup read 2.5-4.3 GB; with the hint 1.95).
WriteRoute choose_write_route(MemoryMapper& m, bool whole, bool scattered = false);

class RangeWriter {
public:
    static constexpr uint64_t kStripe = uint64_t{8} << 20;
    RangeWriter(MemoryMapper& m, bool whole, bool scattered = false);
    ~RangeWriter();  // without finish() (an exception): the buffers are freed, nothing written
    RangeWriter(const RangeWriter&) = delete;
    RangeWriter& operator=(const RangeWriter&) = delete;
    const WriteRoute& route() const { return r_; }
    bool explicit_route() const { return r_.explicit_route(); }
    // Where the data bytes [pos, pos + len) are to be written (any thread; pieces never overlap).
    char* get(uint64_t pos, uint64_t len);
    // The piece get() returned as `p` is written.
    void put(char* p, uint64_t pos, uint64_t len);
    // Writes what is left and waits for every write; on the calling thread, after the loop.
    void finish();
    // Memory the caller claimed for the stripes it holds (a band of the result's rows:
    // access::bands' claim), added to the bound (calling thread, before the loop).
    void widen(uint64_t bytes);

private:
    struct Stripe;
    // A stripe being spilled (its slot's value while spill() decides): pin() waits it out.
    static Stripe* busy() { return reinterpret_cast<Stripe*>(uintptr_t{1}); }
    Stripe* pin(uint64_t s);  // the open stripe s, opened if need be, held from spilling (null: spilled)
    void fill(Stripe* st, uint64_t s, uint64_t bytes);  // bytes of pinned stripe s put: queued when complete
    void make_room(uint64_t bytes);  // the held bytes kept under the bound with `bytes` more
    bool spill(uint64_t s);          // open stripe s into the mapping, if no piece is being written to it
    void to_mapping(const char* src, uint64_t pos, uint64_t len);  // data bytes through the mapping
    void write(Stripe& st);                 // the stripe to its file range (a writer thread)
    void writer();
    void stop();
    uint64_t stripe_begin(uint64_t s) const;  // data bytes of stripe s: [stripe_begin(s), stripe_begin(s + 1))
    WriteRoute r_;
    uint64_t first_ = 0;  // stripe index of data byte 0 (stripes are aligned in the file)
    std::vector<std::atomic<Stripe*>> stripes_;
    std::vector<std::atomic<uint8_t>> written_;  // per stripe: 1 once complete (a later get() is a bug)
    static constexpr size_t kOpening = 16;
    std::mutex opening_[kOpening];  // opening stripe k: opening_[k % kOpening]
    std::mutex m_;                // the queue
    std::condition_variable cv_, room_;
    std::deque<Stripe*> queue_;   // the next stripes for the writers (in file order on Windows)
    size_t queued_ = 0;
    // The queue's and the writers' stripes in the memory budget (a claim of up to kQueue + kWriters
    // stripes: 288 MB on Linux, beside the open stripes their caller claims, access::bands); the
    // queue holds what was granted (at least 2 stripes).
    std::unique_ptr<budget::Claim> claim_;
    size_t queue_cap_ = 0;
    std::vector<Stripe*> ready_;  // complete stripes waiting for an earlier one
    std::vector<uint8_t> early_;  // (m_ held) stripes queued before their turn to make room
    uint64_t next_ = 0;           // the next stripe to queue
    void queue_ready();           // (m_ held) ready stripes from next_ on, in order
    // The bound (rule 1): bytes held in stripes (open, and waiting in ready_), against bound_.
    std::vector<std::atomic<uint8_t>> spilled_;  // per stripe: its pieces go through the mapping
    std::vector<std::atomic<int>> pins_;         // per stripe: pieces being written into it (spill() leaves it)
    std::atomic<uint64_t> held_{0};
    std::atomic<uint64_t> bound_{0};
    bool fixed_bound_ = false;
    std::vector<std::unique_ptr<budget::Claim>> held_claims_;  // (relieve_ held) the bound's growth
    std::mutex relieve_;  // one thread makes room at a time
    bool sparse_ = false;  // (m_ held) Windows: the file marked sparse
    bool stopping_ = false;
    std::exception_ptr failed_;
    std::vector<std::thread> threads_;
};

}  // namespace pycauset::core
