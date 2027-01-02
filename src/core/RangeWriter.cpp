#include "pycauset/core/RangeWriter.hpp"
#include "pycauset/core/IoLedger.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/StoredRows.hpp"
#include "pycauset/core/WriteBehind.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace pycauset::core {

namespace {

// Process-wide settings (here, not in the header: process-wide state is defined in a .cpp).
std::atomic<int> g_mode{static_cast<int>(ExplicitWrites::Auto)};
std::atomic<uint64_t> g_written{0};
std::atomic<uint64_t> g_unfilled{0};  // stripes finish() wrote with bytes never put (diagnostics)
std::atomic<uint64_t> g_buffered{0};  // bytes of the sinks' stripe buffers alive now
std::atomic<uint64_t> g_spilled{0};   // stripes spilled into the mapping at the bound
std::atomic<uint64_t> g_held_peak{0}; // the most bytes one sink held in stripes (reset when read)
std::atomic<uint64_t> g_bound{0};     // tests: a fixed bound (0: the floor, grown by claims)
// The bound's floor: the stripes a producer in row bands holds (its band's, PR 445's queue apart)
// without a claim; past it the sink claims kGrow at a time from the budget.
constexpr uint64_t kHeldFloor = uint64_t{256} << 20;
constexpr uint64_t kGrow = uint64_t{256} << 20;
constexpr uint64_t kFloorStripes = kHeldFloor / RangeWriter::kStripe;
constexpr uint64_t kUnit = 4096;      // direct writes: offsets, lengths and buffers in whole units (a page, a sector)
// Writes in flight per sink (4 x 8 MB), in any order: a complete stripe is queued at once. The
// sink's file is sparse on Windows (MemoryMapper::take_write_handle), so NTFS fills no gap below
// a write past the valid data with zeros, as POSIX files have none: Windows had one writer, in
// file order, and held the stripes completed past a slower earlier one in memory (25-33 MB of
// anonymous memory at n = 3000 in tests/scale/test_no_quadratic_ram; catalog 594).
constexpr int kWriters = 4;
constexpr size_t kQueue = 32;         // complete stripes waiting for the writers before workers wait

uint64_t down(uint64_t x) { return x / kUnit * kUnit; }
uint64_t up(uint64_t x) { return (x + kUnit - 1) / kUnit * kUnit; }

// Stripe buffers come from the pool's aligned blocks on every system (BufferPool.hpp): zeroed,
// as bytes never put are the fresh file's zeros.
char* aligned_buffer(size_t bytes, bool zeros) {
    void* p = pool_acquire_aligned(PYCAUSET_SCRATCH, bytes, zeros);
    if (!p) throw std::bad_alloc();
    g_buffered.fetch_add(bytes, std::memory_order_relaxed);
    return static_cast<char*>(p);
}

void release_buffer(char* p, size_t bytes) {
    g_buffered.fetch_sub(bytes, std::memory_order_relaxed);
    pool_release_aligned(p, bytes);
}

}  // namespace

// (A file below the explicit writes' size, or with them off, is written through its mapping: no stripes.)
static bool by_mapping(uint64_t bytes) { return bytes < explicit_read_min_bytes() || explicit_writes_mode() == ExplicitWrites::Off; }

uint64_t RangeWriter::least_held(uint64_t bytes) {
    const uint64_t stripes = (bytes + kStripe - 1) / kStripe;
    if (by_mapping(bytes)) return 0;
    return std::min<uint64_t>(stripes, std::max<size_t>(ThreadPool::get_num_threads(), 1) + 2) * kStripe;
}

uint64_t RangeWriter::most_held(uint64_t bytes) {
    const uint64_t stripes = (bytes + kStripe - 1) / kStripe;
    if (by_mapping(bytes)) return 0;
    return std::min<uint64_t>(stripes, kFloorStripes + std::max<size_t>(ThreadPool::get_num_threads(), 1) + kQueue + kWriters) * kStripe;
}

void set_explicit_writes(ExplicitWrites mode) { g_mode.store(static_cast<int>(mode)); }
ExplicitWrites explicit_writes_mode() { return static_cast<ExplicitWrites>(g_mode.load()); }
uint64_t explicit_write_bytes() { return g_written.load(std::memory_order_relaxed); }
uint64_t explicit_write_buffered_bytes() { return g_buffered.load(std::memory_order_relaxed); }
uint64_t explicit_write_unfilled_stripes() { return g_unfilled.load(std::memory_order_relaxed); }
uint64_t explicit_write_spilled_stripes() { return g_spilled.load(std::memory_order_relaxed); }
uint64_t explicit_write_held_peak() { return g_held_peak.exchange(0); }
void set_explicit_write_bound(uint64_t bytes) { g_bound.store(bytes); }

WriteRoute choose_write_route(MemoryMapper& m, bool whole, bool scattered) {
    WriteRoute r;
    r.data = static_cast<char*>(m.get_data(PYCAUSET_RAW));
    r.size = m.get_data_size();
    if (m.is_heap() || r.size == 0) {
        r.reason = "mapped: RAM";
        return r;  // not logged: RAM storage has no I/O
    }
    r.tracked = write_behind_tracks(r.data);
    const ExplicitWrites mode = explicit_writes_mode();
    const bool fresh = m.is_fresh();
    const auto stays = [&] { return m.written_mapped() || (!fresh && Plan::of(m) == Residency::Resident); };
    // (Every branch but the explicit one ends the storage's freshness: this call writes it.)
    if (mode == ExplicitWrites::Off) {
        r.reason = "mapped: explicit writes off";
    } else if (!whole) {
        r.reason = "mapped: written in part";
    } else if (m.is_private()) {
        r.reason = "mapped: copy-on-write file";
    } else if (r.size < explicit_read_min_bytes()) {
        r.reason = "mapped: small";
    } else if (mode == ExplicitWrites::Auto && stays()) {
        // It stays in memory: the mapping's pages are written back once, at the system's pace
        // (its maker's plan's answer when it was mapped, core::Plan::writes; else, of one that holds values, this call's
        // plan's record, which its reads follow too).
        r.reason = "mapped: fits in memory";
    } else if (scattered) {
        r.reason = "mapped: scattered pieces";
        r.random = r.tracked;
    } else if (void* h = fresh ? m.take_write_handle() : m.write_over_handle()) {
        r.mapper = &m;
        r.handle = h;
        r.file_offset = m.get_offset();
        r.over = !fresh;
        r.reason = fresh ? "explicit" : "explicit, over the file's values";
    } else {
        r.reason = fresh ? "mapped: no write handle (no sparse file)" : "mapped: no write handle (none kept)";
    }
    if (!r.explicit_route()) m.end_fresh();
    debug_trace::log_only((std::string("io.write.") + r.reason).c_str());
    return r;
}

// A file's piece: a sixteenth of a small one (two are held, and the source reads none wider than an eighth explicitly).
// Whole pages: a piece begins an element.
static uint64_t copy_piece(uint64_t bytes) { return std::clamp<uint64_t>(down(bytes / 16), kUnit, io::kStreamPieceBytes); }
uint64_t copy_held(uint64_t bytes) { return 2 * copy_piece(bytes); }
uint64_t copy_held(const MemoryMapper& src) { return src.is_heap() ? 0 : copy_held(src.get_data_size()); }

// m's bytes [0, bytes) from `from`, up the file a piece at a time on the pool's threads (a new Windows file's first
// write far up fills the file below it with zeros, which are written, read back and written again). `src`: the storage
// `from` is the first byte of, none for memory of no storage: its pieces come from the stored-rows source, on its read route.
static void copy_into(MemoryMapper& m, const char* from, size_t bytes, const MemoryMapper* src, uint64_t held, CopyEdit* edit) {
    if (bytes == 0) return;
    RangeWriter w(m, bytes == m.get_data_size());
    const bool file = src && !src->is_heap();
    const access::Layout L = io::pitched_rows(from, bytes, 1, file);
    const io::Path path = io::path_of(src, L, io::Style::Stream);
    const uint64_t a = w.route().file_offset;
    constexpr uint64_t kPart = uint64_t{1} << 20;
    static_assert(RangeWriter::kStripe % kPart == 0);
    const uint64_t blocks = std::max<uint64_t>(32, 4 * ThreadPool::get_num_threads());  // (ParallelFor shares 32 or more)
    // (A tight sink's one stripe is held out of the copy's grant, and the next is opened when it is written.)
    const uint64_t stripe = w.tight() ? RangeWriter::kStripe : 0;
    const uint64_t piece = file ? std::min(copy_piece(bytes), std::max(down((held - std::min(held, stripe)) / 2), kPart)) : io::kStreamPieceBytes;
    io::StoredRows(L, io::pieces_by_bytes(L, 0, bytes, 1, piece), path).for_each([&](const io::RowPiece& q) {
        if (!w.explicit_route() && !edit) {
            char* const to = w.get(q.r0, q.r1 - q.r0);
            ParallelCopy(to, q.data, q.r1 - q.r0);
            return w.put(to, q.r0, q.r1 - q.r0);
        }
        // Parts of the file, none across two stripes: no buffer of its own. (1 MiB; enough of them for every thread where the
        // piece is small, a power of two.)
        for (uint64_t r0 = q.r0, r1; r0 < q.r1; r0 = r1) {
            r1 = stripe ? std::min<uint64_t>(q.r1, ((a + r0) / stripe + 1) * stripe - a) : q.r1;
            if (edit) r1 = edit->ready(r0, r1);
            const uint64_t part = std::bit_floor(std::clamp<uint64_t>((r1 - r0) / blocks, uint64_t{1} << 14, kPart)), k0 = (a + r0) / part;
            ParallelFor(0, static_cast<size_t>((a + r1 - 1) / part - k0 + 1), [&](size_t k) {
                const uint64_t lo = std::max(a + r0, (k0 + k) * part) - a, hi = std::min(a + r1, (k0 + k + 1) * part) - a;
                char* const p = w.get(lo, hi - lo);
                std::memcpy(p, q.data + (lo - q.r0), static_cast<size_t>(hi - lo));
                if (edit) edit->write(p, lo, hi);
                w.put(p, lo, hi - lo);
            });
        }
    });
    w.finish();
    if (edit) edit->done = true;
}

void copy_into(MemoryMapper& m, const MemoryMapper& src, uint64_t held, CopyEdit* edit) {
    copy_into(m, static_cast<const char*>(src.get_data(PYCAUSET_READ)), m.get_data_size(), &src, held, edit);
}
void copy_into(MemoryMapper& m, const void* src, size_t bytes) {
    copy_into(m, static_cast<const char*>(src), bytes, nullptr, UINT64_MAX, nullptr);
}

struct RangeWriter::Stripe {
    char* p = nullptr;          // file bytes [s * kStripe, ...) of the stripe
    size_t bytes = 0;           // p's size
    uint64_t s = 0;             // the stripe's index in the file
    uint64_t need = 0;          // its data bytes
    std::atomic<uint64_t> filled{0};
    // Over a file's values: the file bytes put so far, [first, second) each (finish and a spill write no others).
    std::mutex put_m;
    std::vector<std::pair<uint64_t, uint64_t>> put;
};


RangeWriter::RangeWriter(MemoryMapper& m, bool whole, bool scattered, bool read_back)
    : r_(choose_write_route(m, whole, scattered)), read_back_(read_back) {
    m.refuse_previewed_write();
    if (r_.random) random_access(r_.data, r_.size, true);
    if (!r_.explicit_route()) return;
    first_ = r_.file_offset / kStripe;
    const uint64_t count = (r_.file_offset + r_.size - 1) / kStripe - first_ + 1;
    stripes_ = std::vector<std::atomic<Stripe*>>(count);
    written_ = std::vector<std::atomic<uint8_t>>(count);
    spilled_ = std::vector<std::atomic<uint8_t>>(count);
    pins_ = std::vector<std::atomic<int>>(count);
    if (read_back_) parked_ = std::vector<std::atomic<Stripe*>>(count);
    // The bound's floor and the overshoot it allows (a stripe per worker past the bound, the one it
    // is opening while every other open stripe is pinned: make_room spills every stripe no piece is
    // being written into), claimed from the budget so the plan's room sees them. The floor is the
    // sink's least working set, as the queue's two stripes are: held when the claim is granted less
    // (under high pressure a claim is granted nothing: a bound of the grant alone was one stripe,
    // and W7's A @ A at n = 30 000 past RAM ran 857 s against 698 s, with 5 spills).
    fixed_bound_ = g_bound.load() != 0;
    bool roomy = true;  // (every claim granted whole)
    const uint64_t floor = std::min(kHeldFloor, count * kStripe);
    const uint64_t slack = std::max<size_t>(ThreadPool::get_num_threads(), 1) * kStripe;
    if (fixed_bound_) {
        bound_.store(g_bound.load());
    } else {
        held_claims_.push_back(std::make_unique<budget::Claim>(0, floor + slack));
        roomy = held_claims_.back()->bytes() >= floor + slack;
        tight_ = held_claims_.back()->bytes() < least_held(r_.size);
        bound_.store(std::max(floor, held_claims_.back()->bytes() > slack ? held_claims_.back()->bytes() - slack : 0));
    }
    // (No more than the file has past the open ones. All of both granted: the whole queue.)
    const uint64_t queued = most_held(r_.size) - std::min(most_held(r_.size), floor + slack);
    claim_ = std::make_unique<budget::Claim>(0, queued);
    // (Tight: a complete stripe is on the disk before its worker goes on, none waits in memory.)
    queue_cap_ = tight_ ? 1
                 : roomy && claim_->bytes() >= queued
                     ? kQueue
                     : std::clamp<size_t>(static_cast<size_t>(claim_->bytes() / kStripe), kWriters + 2, kQueue + kWriters) - kWriters;
    for (int t = 0; t < kWriters; ++t) threads_.emplace_back([this] { writer(); });
}

RangeWriter::~RangeWriter() {
    if (r_.random) random_access(r_.data, r_.size, false);
    if (!r_.explicit_route()) return;
    stop();
    auto drop = [](Stripe* st) {
        if (!st) return;
        release_buffer(st->p, st->bytes);
        delete st;
    };
    for (auto& a : stripes_) drop(a.load());
    r_.mapper->release_write_handle(r_.handle);
}

uint64_t RangeWriter::stripe_begin(uint64_t k) const {
    const uint64_t at = (first_ + k) * kStripe;
    return std::min(r_.size, at > r_.file_offset ? at - r_.file_offset : 0);
}

RangeWriter::Stripe* RangeWriter::pin(uint64_t k) {
    for (;;) {
        // The slot's pin is taken before the slot is read, and spill() reads the pins after taking the
        // slot: one of the two sees the other, and no stripe is touched before it is pinned.
        pins_[k].fetch_add(1);
        Stripe* st = stripes_[k].load();
        if (st && st != busy()) return st;
        pins_[k].fetch_sub(1);
        if (st == busy()) {
            std::this_thread::yield();
            continue;
        }
        if (spilled_[k].load(std::memory_order_acquire)) return nullptr;
        const uint64_t s0 = (first_ + k) * kStripe;
        const auto bytes = static_cast<size_t>(up(r_.file_offset + stripe_begin(k + 1)) - s0);
        make_room(bytes);
        // One lock per stripe (of a few): its buffer (8 MB, zeroed) is made under it. Made under the
        // sink's one lock, every worker reaching a new band of stripes waited for all the others'
        // (13% of A.T.copy()'s workers on Windows, PR 323).
        std::lock_guard<std::mutex> lk(opening_[k % kOpening]);
        if (stripes_[k].load(std::memory_order_acquire)) continue;
        if (spilled_[k].load(std::memory_order_acquire)) return nullptr;
        if (written_[k].load()) throw std::logic_error("RangeWriter: a piece of a stripe already written (a byte written twice)");
        auto made = std::make_unique<Stripe>();
        made->s = first_ + k;
        made->need = stripe_begin(k + 1) - stripe_begin(k);
        made->bytes = bytes;
        made->p = aligned_buffer(bytes, !r_.over);
        pins_[k].fetch_add(1);
        const uint64_t held = held_.fetch_add(bytes) + bytes;
        for (uint64_t peak = g_held_peak.load(); held > peak && !g_held_peak.compare_exchange_weak(peak, held);) {
        }
        stripes_[k].store(made.get(), std::memory_order_release);
        return made.release();
    }
}

void RangeWriter::to_mapping(const char* src, uint64_t pos, uint64_t len) {
    std::memcpy(r_.data + pos, src, static_cast<size_t>(len));
    if (r_.tracked) write_behind_account(r_.data + pos, len);
}

bool RangeWriter::spill(uint64_t k) {
    std::lock_guard<std::mutex> lk(opening_[k % kOpening]);
    Stripe* st = stripes_[k].load(std::memory_order_acquire);
    if (!st || st == busy() || !stripes_[k].compare_exchange_strong(st, busy())) return false;
    if (pins_[k].load() != 0) {  // a piece is being written into it
        stripes_[k].store(st, std::memory_order_release);
        return false;
    }
    // Written now, through the file cache (bytes no piece put are the fresh file's zeros); its
    // later pieces go into the mapping, over the clusters this write allocated: on a sparse file
    // (Windows) a write through the mapping into a hole on a full disk ends the process
    // (MemoryMapper::take_write_handle). Cached, not direct: a page of the stripe already in the
    // mapping (read as zeros) takes these bytes, where a direct write leaves it stale, and its
    // later write-back (a piece into the same page) would put zeros back over them.
    // (Over a file's values there is no such hole: its pieces so far go into the mapping, and the bytes between them stay.)
    if (r_.over) {
        const uint64_t at = st->s * kStripe;
        for (const auto& [lo, hi] : st->put) to_mapping(st->p + (lo - at), lo - r_.file_offset, hi - lo);
    } else try {
        void* cached = r_.mapper->cached_write_handle();
        write(*st, cached ? cached : r_.handle);
    } catch (...) {  // the stripe stays open (its pieces never reach the mapping); the sink has failed
        stripes_[k].store(st, std::memory_order_release);
        std::lock_guard<std::mutex> q(m_);
        if (!failed_) failed_ = std::current_exception();
        throw;
    }
    spilled_[k].store(1, std::memory_order_release);
    stripes_[k].store(nullptr, std::memory_order_release);
    held_.fetch_sub(st->bytes);
    release_buffer(st->p, st->bytes);
    delete st;
    g_spilled.fetch_add(1, std::memory_order_relaxed);
    debug_trace::log_only("io.write.explicit: a stripe spilled (the bound): written early, its later pieces through the mapping");
    return true;
}

void RangeWriter::make_room(uint64_t bytes) {
    if (held_.load() + bytes <= bound_.load()) return;
    // Every worker over the bound waits its turn (one that skipped while another made room opened
    // its stripe anyway: 1 GiB under a 64 MiB bound held up to 912 MiB from 16 workers), and finds
    // the room the one before it made.
    std::lock_guard<std::mutex> lk(relieve_);
    if (held_.load() + bytes <= bound_.load()) return;
    if (!fixed_bound_) {
        auto c = std::make_unique<budget::Claim>(0, kGrow);
        if (c->bytes() > 0) {
            bound_.fetch_add(c->bytes());
            held_claims_.push_back(std::move(c));
            if (held_.load() + bytes <= bound_.load()) return;
        }
    }
    // Open stripes in file order (a stripe is not dereferenced here: fill() may complete and queue
    // one meanwhile; spill() takes the slot before it looks).
    std::vector<uint64_t> open;
    for (uint64_t j = 0; j < stripes_.size(); ++j) {
        Stripe* st = stripes_[j].load(std::memory_order_acquire);
        if (st && st != busy()) open.push_back(j);
    }
    for (const uint64_t j : open) {
        if (held_.load() + bytes <= bound_.load()) break;
        spill(j);
    }
}

char* RangeWriter::get(uint64_t pos, uint64_t len) {
    if (!r_.explicit_route() || len == 0) return r_.data + pos;
    const uint64_t a = r_.file_offset + pos;
    const uint64_t k0 = a / kStripe - first_, k1 = (a + len - 1) / kStripe - first_;
    if (k0 == k1) {
        Stripe* st = pin(k0);
        return st ? st->p + (a - st->s * kStripe) : r_.data + pos;  // (spilled: the mapping's bytes)
    }
    return static_cast<char*>(pool_acquire(PYCAUSET_SCRATCH, static_cast<size_t>(len), false));  // across stripes: copied at put()
}

void RangeWriter::wrote(const WriteRun& r, uint64_t places) {
    if (r_.explicit_route()) throw std::logic_error("RangeWriter::wrote: pieces of the explicit route are put");
    const uint64_t bytes = r.disk_bytes(places);
    if (bytes == 0) return;
    io_ledger::put(r_.data, bytes);
    if (r_.tracked) write_behind_account(r_.data + r.offset, bytes, r.extent());
}

void RangeWriter::put(char* p, uint64_t pos, uint64_t len) {
    if (len == 0) return;
    io_ledger::put(r_.data, len);
    if (!r_.explicit_route()) {
        if (r_.tracked) write_behind_account(r_.data + pos, len);
        return;
    }
    const uint64_t a = r_.file_offset + pos;
    const uint64_t k0 = a / kStripe - first_, k1 = (a + len - 1) / kStripe - first_;
    if (k0 == k1) {
        if (p == r_.data + pos) {  // a spilled stripe's piece, in the mapping
            if (r_.tracked) write_behind_account(p, len);
            return;
        }
        Stripe* st;  // (pinned by get(): the slot holds it, or busy() while a spill gives up on it)
        while ((st = stripes_[k0].load(std::memory_order_acquire)) == busy()) std::this_thread::yield();
        return fill(st, k0, a, a + len);
    }
    for (uint64_t k = k0; k <= k1; ++k) {
        const uint64_t lo = std::max(a, (first_ + k) * kStripe), hi = std::min(a + len, (first_ + k + 1) * kStripe);
        Stripe* st = pin(k);
        if (!st) {
            to_mapping(p + (lo - a), lo - r_.file_offset, hi - lo);
            continue;
        }
        std::memcpy(st->p + (lo - st->s * kStripe), p + (lo - a), static_cast<size_t>(hi - lo));
        fill(st, k, lo, hi);
    }
    pool_release(p, static_cast<size_t>(len));
}

void RangeWriter::read(uint64_t pos, uint64_t len, char* dst) {
    if (len == 0) return;
    if (!r_.explicit_route()) {
        std::memcpy(dst, r_.data + pos, static_cast<size_t>(len));
        return;
    }
    if (!read_back_) throw std::logic_error("RangeWriter::read: a sink made without read_back");
    io_ledger::read(r_.data, len);  // (from its buffers or the file cache: counted as a read of the result)
    const uint64_t a = r_.file_offset + pos;
    const uint64_t k0 = a / kStripe - first_, k1 = (a + len - 1) / kStripe - first_;
    for (uint64_t k = k0; k <= k1; ++k) {
        const uint64_t lo = std::max(a, (first_ + k) * kStripe), hi = std::min(a + len, (first_ + k + 1) * kStripe);
        char* to = dst + (lo - a);
        for (;;) {
            // Pinned, the stripe is neither spilled (spill() leaves a pinned one) nor freed by its
            // writer (which waits for the pins once it is off parked_), and the bytes are put.
            pins_[k].fetch_add(1, std::memory_order_seq_cst);
            Stripe* st = stripes_[k].load(std::memory_order_seq_cst);
            if (st == busy()) {  // being spilled: then in the mapping
                pins_[k].fetch_sub(1);
                std::this_thread::yield();
                continue;
            }
            if (!st) st = parked_[k].load(std::memory_order_seq_cst);
            if (st) std::memcpy(to, st->p + (lo - st->s * kStripe), static_cast<size_t>(hi - lo));
            else std::memcpy(to, r_.data + (lo - r_.file_offset), static_cast<size_t>(hi - lo));  // written or spilled
            pins_[k].fetch_sub(1);
            break;
        }
    }
}

void RangeWriter::fill(Stripe* st, uint64_t k, uint64_t lo, uint64_t hi) {
    if (r_.over) {
        std::lock_guard<std::mutex> lk(st->put_m);
        if (!st->put.empty() && st->put.back().second == lo) st->put.back().second = hi;
        else st->put.emplace_back(lo, hi);
    }
    queue(st, k, hi - lo);
}

void RangeWriter::queue(Stripe* st, uint64_t k, uint64_t bytes) {
    if (st->filled.fetch_add(bytes, std::memory_order_acq_rel) + bytes != st->need) {
        pins_[k].fetch_sub(1);
        return;
    }
    if (read_back_) parked_[k].store(st, std::memory_order_release);  // (before its slot is cleared: read() finds it)
    written_[k].store(1);
    // Off its slot (a spill that took it meanwhile sees this pin and gives it back).
    for (Stripe* e = st; !stripes_[k].compare_exchange_weak(e, nullptr); e = st) std::this_thread::yield();
    pins_[k].fetch_sub(1);
    std::unique_lock<std::mutex> lk(m_);
    if (failed_) {
        held_.fetch_sub(st->bytes);
        if (read_back_) {
            parked_[k].store(nullptr, std::memory_order_seq_cst);
            while (pins_[k].load(std::memory_order_seq_cst) != 0) std::this_thread::yield();
        }
        release_buffer(st->p, st->bytes);
        delete st;
        std::rethrow_exception(failed_);  // the first error, its errno included
    }
    held_.fetch_sub(st->bytes);
    queue_.push_back(st);
    ++queued_;
    cv_.notify_one();
    room_.wait(lk, [&] { return queued_ < queue_cap_ || failed_; });
    if (failed_) std::rethrow_exception(failed_);  // the first error, its errno included
}

void RangeWriter::write(Stripe& st, void* handle) {
    const uint64_t s0 = st.s * kStripe;
    const uint64_t lo = std::max(s0, r_.file_offset), hi = r_.file_offset + stripe_begin(st.s - first_ + 1);
    // Whole units straight to the file; the data's partial first and last units through the mapping.
    const uint64_t da = std::max(lo, up(r_.file_offset)), db = std::max(da, std::min(hi, down(r_.file_offset + r_.size)));
    const auto mapped = [&](uint64_t x0, uint64_t x1) {
        if (x1 <= x0) return;
        std::memcpy(r_.data + (x0 - r_.file_offset), st.p + (x0 - s0), static_cast<size_t>(x1 - x0));
        if (r_.tracked) write_behind_account(r_.data + (x0 - r_.file_offset), x1 - x0);
    };
    mapped(lo, std::min(hi, da));
    mapped(std::max(lo, db), hi);
    if (db <= da) return;
    const char* src = st.p + (da - s0);
    const uint64_t len = db - da;
    io_ledger::written(r_.data, len);
#ifdef _WIN32
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) throw pycauset::io_error("explicit write: CreateEvent failed (error " + std::to_string(GetLastError()) + ")");
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(da & 0xFFFFFFFFu);
    ov.OffsetHigh = static_cast<DWORD>(da >> 32);
    ov.hEvent = ev;
    DWORD done = 0;
    BOOL ok = WriteFile(static_cast<HANDLE>(handle), src, static_cast<DWORD>(len), nullptr, &ov);
    if (ok || GetLastError() == ERROR_IO_PENDING) ok = GetOverlappedResult(static_cast<HANDLE>(handle), &ov, &done, TRUE);
    const DWORD err = ok ? 0 : GetLastError();
    CloseHandle(ev);
    if (!ok || done != len)
        throw pycauset::io_error("explicit write: WriteFile of " + std::to_string(len) + " bytes at file offset " +
                                 std::to_string(da) + " failed (error " + std::to_string(err) + ", " +
                                 std::to_string(done) + " written)",
                                 err == ERROR_DISK_FULL || err == ERROR_HANDLE_DISK_FULL ? ENOSPC : 0);  // (OSError's errno)
    // (Written through the file cache: on the disk before the writer takes the next, as below.)
    if (r_.over && !FlushViewOfFile(r_.data + (da - r_.file_offset), static_cast<SIZE_T>(len)))
        throw pycauset::io_error("explicit write: writing " + std::to_string(len) + " bytes at file offset " + std::to_string(da) +
                                 " to the disk failed (error " + std::to_string(GetLastError()) + ")");
#else
    const int fd = static_cast<int>(reinterpret_cast<intptr_t>(handle)) - 1;
    for (uint64_t off = 0; off < len;) {
        const ssize_t w = pwrite(fd, src + off, static_cast<size_t>(len - off), static_cast<off_t>(da + off));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            const int e = w < 0 ? errno : EIO;
            throw pycauset::io_error("explicit write: pwrite at file offset " + std::to_string(da + off) + " failed (" +
                                     std::strerror(e) + ")", e);
        }
        off += static_cast<uint64_t>(w);
    }
#ifdef __linux__
    // Written through, as on Windows: the stripe on the disk before the writer takes the next, its
    // pages out of the cache. Left as dirty cache, the result's own bytes were "PyCauset grows" to
    // the write-behind (the machine's unwritten data up 64 MB in a reading) while memory was short,
    // and every such reading paused the workers for 2 s: `K + 1` of a 4.2 GB antisymmetric float32
    // file past the memory ran 13-82 s, 28 of 44 s paused; the clean pages also pushed the
    // operand's out. (The queue already holds the workers to the disk's pace.)
    if (sync_file_range(fd, static_cast<off_t>(da), static_cast<off_t>(len),
                        SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER) != 0) {
        const int e = errno;
        throw pycauset::io_error("explicit write: writing " + std::to_string(len) + " bytes at file offset " +
                                 std::to_string(da) + " to the disk failed (" + std::strerror(e) + ")", e);
    }
    posix_fadvise(fd, static_cast<off_t>(da), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
#endif
#endif
    g_written.fetch_add(len, std::memory_order_relaxed);
}

void RangeWriter::writer() {
    for (;;) {
        Stripe* st = nullptr;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return !queue_.empty() || stopping_; });
            if (queue_.empty()) return;
            st = queue_.front();
            queue_.erase(queue_.begin());
        }
        std::exception_ptr err;
        try {
            // (read_back: through the file cache, so that read() may read it from the mapping after)
            void* cached = read_back_ ? r_.mapper->cached_write_handle() : nullptr;
            if (!failed_) write(*st, cached ? cached : r_.handle);
        } catch (...) {
            err = std::current_exception();
        }
        if (read_back_) {  // off parked_ (a read now goes to the mapping), then no read left copying from it
            const uint64_t k = st->s - first_;
            parked_[k].store(nullptr, std::memory_order_seq_cst);
            while (pins_[k].load(std::memory_order_seq_cst) != 0) std::this_thread::yield();
        }
        release_buffer(st->p, st->bytes);
        delete st;
        std::lock_guard<std::mutex> lk(m_);
        if (err && !failed_) failed_ = err;
        --queued_;
        room_.notify_all();
    }
}

void RangeWriter::stop() {
    {
        std::lock_guard<std::mutex> lk(m_);
        if (threads_.empty()) return;
        stopping_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
    threads_.clear();
}

void RangeWriter::widen(uint64_t bytes) {
    if (!fixed_bound_) bound_.fetch_add(bytes);
}

void RangeWriter::finish() {
    if (r_.random) random_access(r_.data, r_.size, false), r_.random = false;  // (later reads: the read-around again)
    if (!r_.explicit_route()) return;
    // Every stripe not written yet is written as it is (bytes no piece covered: the fresh file's
    // zeros), one no piece reached too: the file keeps no hole a later write through the mapping
    // could fall into (a sparse file on Windows: MemoryMapper::take_write_handle).
    for (uint64_t k = 0; k < stripes_.size() && !failed_; ++k) {
        if (written_[k].load() || spilled_[k].load()) continue;
        if (r_.over) {  // (what no piece put keeps its values)
            if (stripes_[k].load()) spill(k);
            continue;
        }
        Stripe* st = pin(k);
        if (!st) continue;
        g_unfilled.fetch_add(1, std::memory_order_relaxed);
        try {
            queue(st, k, st->need - st->filled.load());
        } catch (const pycauset::io_error&) {
            if (!failed_) throw;  // (failed: the first error is rethrown below)
        }
    }
    stop();
    if (failed_) std::rethrow_exception(failed_);
}

}  // namespace pycauset::core
