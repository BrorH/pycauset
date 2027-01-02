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
//   to the disk and dropped from the cache), its buffer freed. A complete stripe is queued at
//   once, in any order, on every system: on Windows the file is marked sparse when the route is
//   picked (MemoryMapper::take_write_handle), so NTFS fills no gap below a write past the file's
//   valid data with zeros (a plain file: the out-of-order stripes of `A + 1` wrote 44.6 GB to the
//   disk for a 23.3 GB result, PC, PR 266), as POSIX files have none. The sink holds its open
//   stripes and the queue only (kWriters + kQueue stripes past the open ones, claimed from the
//   memory budget: fewer queued when it has less room). Whole 4 KiB units only: the data's
//   partial first and last units go through the mapping (take_write_handle allocated them), so
//   no page is ever written both ways (a page dirty in the mapping would be written over the
//   direct bytes later). Workers wait only while the writers are a queue's worth behind.
// Any order of pieces is correct and bounded (week-plan/shared-writer.md, rule 1): the bytes of
// the open stripes the sink holds are counted against a bound, a floor of 256 MiB grown by claims
// from the memory budget (the floor claimed too, with the overshoot allowed: at most one stripe
// per worker past the bound, the stripe a worker opens while every other open stripe has a piece
// being written into it; the floor is held even when the claim is granted less, as the queue's
// least two stripes are). At the bound the sink makes room: the open stripes not being written are
// spilled, in file order: written at once, as they are, through the file cache (coherent with the
// mapping: Windows writes them with the file's own handle), and every later piece of a spilled stripe
// is the mapping's own bytes over them, reported to the write-behind. So a producer's order
// changes its speed only, never its bytes or whether it succeeds.
// No byte goes through the mapping over a unit the sink did not write (or allocate) first: on a
// sparse file a write through the mapping into a hole on a full disk ends the process, where a
// failed write is an error (take_write_handle).
// A file that holds values already (A += x, A[...] = B) and is past the memory takes the same stripes, written over its
// bytes through the file cache (coherent with the mapping, which its readers may hold; Windows too:
// MemoryMapper::write_over_handle): through the mapping every page was read before it was written over (70 GB read
// for 46.7 on Windows). A stripe's old bytes are gone only when every new one is there, and bytes no piece puts keep
// their values: a stripe written early (the bound, finish()) puts its pieces into the mapping, where the file has no hole.
// A piece is written once: get() on a stripe already written is a logic_error (a kernel bug,
// never a silent rewrite). finish() writes every stripe not written yet, one no piece reached
// too (its unwritten bytes are the fresh file's zeros), and rethrows a failed write as
// pycauset::io_error (OSError).

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

class MemoryMapper;
struct WriteRun;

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
// Stripes spilled at the bound (written early, their later pieces through the mapping), so far in
// the process (diagnostics and tests).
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
    bool over = false;          // the explicit route over values the file holds already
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

// `bytes` from `src` into `m`'s data (from its first byte), through one sink: written whole (all of
// `m`'s data), a fresh file past the memory takes the explicit route; else the mapping, its bytes
// reported to the write-behind as they are written. A copy into a new storage (a copy of the
// same class, an unpickled payload) comes here: through the mapping, a fresh Windows file's first
// writes cost the zero fill below them (up to 2x its size written: catalog 537). So does the storage of its own
// that a write in part makes (PersistentObject::separate): left in the mapping for the write after it, a 23 GB copy
// read 37 GB and wrote 40 on Windows.
void copy_into(MemoryMapper& m, const void* src, size_t bytes);
// What that reading holds of a file of `bytes`, its caller's plan's to declare: a piece being written and the next one.
uint64_t copy_held(uint64_t bytes);
// The same of a copy of src: nothing of one in memory.
uint64_t copy_held(const MemoryMapper& src);

// A write into part of a storage whose bytes are copied first, put into each piece of the copy before the piece goes
// out: the new file is then written once. (Copied whole and written into after, a mask write over a loaded 23.3 GB file
// wrote it twice, the second time through the mapping.)
class CopyEdit {
public:
    virtual ~CopyEdit() = default;
    // Whether write() finds the values of a part without going through all of them (positions that rise with the
    // storage's bytes); else the copy is made whole and written into after.
    virtual bool by_parts() const = 0;
    // On the calling thread, parts in order: the values of the storage's bytes [b0, the returned end) can be written now.
    virtual uint64_t ready(uint64_t /*b0*/, uint64_t b1) { return b1; }
    // From any thread: the values that lie in the storage's bytes [b0, b1), whose copy is at p. b0 begins an element (a word).
    virtual void write(char* p, uint64_t b0, uint64_t b1) const = 0;
    uint64_t work = 0;  // what the write's plan granted of the work it stated itself
    bool done = false;  // the copy took them
};
// (All of m's bytes, from the first of src's, read as the stored-rows source reads a storage once, holding `held` of
// them: what the caller's plan granted of copy_held().)
void copy_into(MemoryMapper& m, const MemoryMapper& src, uint64_t held, CopyEdit* edit = nullptr);

class RangeWriter {
public:
    static constexpr uint64_t kStripe = uint64_t{8} << 20;
    // The stripes a sink holds however little room it is granted, for a result of `bytes`: one
    // open per worker (the slack it claims) and the queue's least two. What a call whose result
    // goes to a file holds beside its work (core::Plan). 0 for a file that is written through its mapping.
    static uint64_t least_held(uint64_t bytes);
    // The stripes a sink claims from the memory budget at once, with room for them, for a result of `bytes`: the
    // bound's floor, one open per worker past it, the full queue and the writers' own, no more than the file has.
    // The plan's peak names it (core::Decision::writing).
    static uint64_t most_held(uint64_t bytes);
    // The budget had less than least_held() for this sink: it queues nothing, so a producer that fills one stripe at a
    // time holds one.
    bool tight() const { return tight_; }
    // `scattered`: choose_write_route's. `read_back`: the caller reads bytes it has put (read());
    // the stripes are then written through the file cache (Windows: the file's own handle, as a
    // spill), coherent with the mapping.
    RangeWriter(MemoryMapper& m, bool whole, bool scattered = false, bool read_back = false);
    ~RangeWriter();  // without finish() (an exception): the buffers are freed, nothing written
    RangeWriter(const RangeWriter&) = delete;
    RangeWriter& operator=(const RangeWriter&) = delete;
    const WriteRoute& route() const { return r_; }
    bool explicit_route() const { return r_.explicit_route(); }
    // Where the data bytes [pos, pos + len) are to be written (any thread; pieces never overlap).
    char* get(uint64_t pos, uint64_t len);
    // The piece get() returned as `p` is written.
    void put(char* p, uint64_t pos, uint64_t len);
    // The mapped route: `places` values of each of r's runs are written. Counted as what goes to the disk for them
    // (WriteRun::disk_bytes).
    void wrote(const WriteRun& r, uint64_t places);
    // Data bytes [pos, pos + len) the caller has put (a read_back sink; any thread) into `dst`: from
    // the stripe's buffer while the sink holds it, else from the mapping (written through the cache).
    // A builder that reads its own rows back (a closure's row ORs the rows above it) writes through
    // the sink so: through the mapping, its rows written from the last up made Windows zero fill the
    // whole file below the first (4.95 GB written for a 2.50 GB causal matrix: catalog 744).
    void read(uint64_t pos, uint64_t len, char* dst);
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
    void fill(Stripe* st, uint64_t s, uint64_t lo, uint64_t hi);  // file bytes [lo, hi) of pinned stripe s put: queued when complete
    void queue(Stripe* st, uint64_t s, uint64_t bytes);           // (the same, counted only)
    void make_room(uint64_t bytes);  // the held bytes kept under the bound with `bytes` more
    bool spill(uint64_t s);          // open stripe s written early, if no piece is being written to it
    void to_mapping(const char* src, uint64_t pos, uint64_t len);  // data bytes through the mapping
    // The stripe to its file range (a writer thread): through `handle`, the write handle, or a
    // spill's handle through the file cache (spill()).
    void write(Stripe& st, void* handle);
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
    std::vector<Stripe*> queue_;  // the next stripes for the writers (a few; no deque: a writer in memory allocates nothing)
    size_t queued_ = 0;
    // The queue's and the writers' stripes in the memory budget (a claim of up to kQueue + kWriters
    // stripes: 288 MB on Linux, beside the open stripes their caller claims, access::bands); the
    // queue holds what was granted (at least 2 stripes; tight(): none).
    std::unique_ptr<budget::Claim> claim_;
    size_t queue_cap_ = 0;
    bool tight_ = false;
    // The bound (rule 1): bytes held in open stripes, against bound_.
    std::vector<std::atomic<uint8_t>> spilled_;  // per stripe: its pieces go through the mapping
    std::vector<std::atomic<int>> pins_;         // per stripe: pieces being written into it, or read (spill() leaves it)
    // read_back: per stripe, complete and not yet written through the cache (read() copies from it;
    // its writer frees it once no read holds a pin).
    bool read_back_ = false;
    std::vector<std::atomic<Stripe*>> parked_;
    std::atomic<uint64_t> held_{0};
    std::atomic<uint64_t> bound_{0};
    bool fixed_bound_ = false;
    std::vector<std::unique_ptr<budget::Claim>> held_claims_;  // (relieve_ held) the bound's growth
    std::mutex relieve_;  // one thread makes room at a time
    bool stopping_ = false;
    std::exception_ptr failed_;
    std::vector<std::thread> threads_;
};

}  // namespace pycauset::core
