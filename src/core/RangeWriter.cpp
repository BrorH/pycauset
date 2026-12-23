#include "pycauset/core/RangeWriter.hpp"

#include <algorithm>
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
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/WriteBehind.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>  // FSCTL_SET_SPARSE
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
constexpr uint64_t kUnit = 4096;      // direct writes: offsets, lengths and buffers in whole units (a page, a sector)
#ifdef _WIN32
constexpr int kWriters = 1;           // one write in flight: each starts where the last ended (the header)
constexpr bool kFileOrder = true;
#else
constexpr int kWriters = 4;           // writes in flight per sink (4 x 8 MB)
// A POSIX file takes writes in any order (no zero fill below them): a complete stripe is queued
// at once. Held in file order, the stripes completed past a slower earlier one stayed in memory:
// the span of the workers' chunks (ParallelFor's: a 16th of the result) of anonymous memory, and
// tests/scale/test_no_quadratic_ram saw 25-33 MB of it at n = 3000.
constexpr bool kFileOrder = false;
#endif
constexpr size_t kQueue = 32;         // complete stripes waiting for the writers before workers wait

uint64_t down(uint64_t x) { return x / kUnit * kUnit; }
uint64_t up(uint64_t x) { return (x + kUnit - 1) / kUnit * kUnit; }

// Stripe buffers come from the pool's aligned blocks on every system (BufferPool.hpp): zeroed,
// as bytes never put are the fresh file's zeros.
char* aligned_buffer(size_t bytes) {
    void* p = pool_acquire_aligned(bytes, true);
    if (!p) throw std::bad_alloc();
    g_buffered.fetch_add(bytes, std::memory_order_relaxed);
    return static_cast<char*>(p);
}

void release_buffer(char* p, size_t bytes) {
    g_buffered.fetch_sub(bytes, std::memory_order_relaxed);
    pool_release_aligned(p, bytes);
}

#ifdef _WIN32
// The file marked sparse: a write past its valid data (the mapping's pages written back out of
// file order, a stripe written early) no longer makes NTFS fill the gap below it with zeros first
// (PC, 2026-12-22: shuffled 8 MB writes 1.00x written sparse, 2.00x not).
void mark_sparse(void* handle, const char* why) {
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    OVERLAPPED ov{};
    ov.hEvent = ev;
    DWORD ret = 0;
    if (ev && (DeviceIoControl(static_cast<HANDLE>(handle), FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ret, &ov) ||
               GetLastError() == ERROR_IO_PENDING))
        GetOverlappedResult(static_cast<HANDLE>(handle), &ov, &ret, TRUE);
    if (ev) CloseHandle(ev);
    debug_trace::log_only(why);
}
#endif

}  // namespace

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
    r.data = static_cast<char*>(m.get_data());
    r.size = m.get_data_size();
    if (m.is_heap() || r.size == 0) {
        r.reason = "mapped: RAM";
        return r;  // not logged: RAM storage has no I/O
    }
    r.tracked = write_behind_tracks(r.data);
    const ExplicitWrites mode = explicit_writes_mode();
    // (Every branch but the explicit one ends the storage's freshness: this call writes it.)
    if (mode == ExplicitWrites::Off) {
        r.reason = "mapped: explicit writes off";
    } else if (!whole) {
        r.reason = "mapped: written in part";
#ifdef _WIN32
        // A fresh file written in any order through its mapping (rows gathered out of order:
        // A.T[p]): the write-behind writes its pages back while the call runs, out of file order,
        // and each write past the valid data had NTFS zero fill the gap first (A.T[p] at
        // n = 40,000 past a 4 GB limit wrote 25.5 GB for its 12.8 GB, PC). Sparse, it has no fill.
        if (r.tracked)
            if (void* h = m.take_write_handle()) {
                mark_sparse(h, "io.write.mapped: the file marked sparse (written in any order)");
                m.release_write_handle(h);
            }
#endif
    } else if (m.is_private()) {
        r.reason = "mapped: copy-on-write file";
    } else if (r.size < explicit_read_min_bytes()) {
        r.reason = "mapped: small";
    } else if (mode == ExplicitWrites::Auto && m.written_mapped()) {
        // It stays in memory: the mapping's pages are written back once, at the system's pace
        // (its plan's answer when it was mapped: core::Plan::writes).
        r.reason = "mapped: fits in memory";
    } else if (scattered) {
        r.reason = "mapped: scattered pieces";
        r.random = r.tracked;
#ifdef _WIN32
        if (r.tracked)  // (written back out of file order: as a file written in part, above)
            if (void* h = m.take_write_handle()) {
                mark_sparse(h, "io.write.mapped: the file marked sparse (scattered pieces)");
                m.release_write_handle(h);
            }
#endif
    } else if (void* h = m.take_write_handle()) {
        r.mapper = &m;
        r.handle = h;
        r.file_offset = m.get_offset();
        r.reason = "explicit";
    } else {
        r.reason = "mapped: no write handle (written or not fresh)";
    }
    if (!r.explicit_route()) m.end_fresh();
    debug_trace::log_only((std::string("io.write.") + r.reason).c_str());
    return r;
}

struct RangeWriter::Stripe {
    char* p = nullptr;          // file bytes [s * kStripe, ...) of the stripe
    size_t bytes = 0;           // p's size
    uint64_t s = 0;             // the stripe's index in the file
    uint64_t need = 0;          // its data bytes
    std::atomic<uint64_t> filled{0};
    // Its 4 KiB pages that a piece has put bytes into: a spill copies those only (the others hold
    // the fresh file's zeros already). Copied whole, a stripe's 8 MiB went into the mapping with
    // the bytes no piece had put yet, and their pages, put later through the mapping, were read
    // back and written twice: S[p] of a 1.6 GB symmetric file into a 3.2 GB result under a 2 GB
    // cgroup read 7.2 GB and wrote 5.6 GB (W8, pieces_into), against 3.0 and 3.5 through the mapping.
    std::atomic<uint64_t> pages[kStripe / 4096 / 64] = {};
    void mark(uint64_t at, uint64_t len) {  // file bytes [at, at + len), inside the stripe
        const uint64_t u0 = (at - s * kStripe) / 4096, u1 = (at + len - 1 - s * kStripe) / 4096;
        for (uint64_t w = u0 / 64; w <= u1 / 64; ++w) {
            const uint64_t lo = std::max(u0, w * 64) - w * 64, hi = std::min(u1, w * 64 + 63) - w * 64;
            const uint64_t bits = (hi == 63 ? ~uint64_t{0} : (uint64_t{1} << (hi + 1)) - 1) & ~((uint64_t{1} << lo) - 1);
            pages[w].fetch_or(bits, std::memory_order_relaxed);
        }
    }
    bool marked(uint64_t u) const { return (pages[u / 64].load(std::memory_order_relaxed) >> (u % 64)) & 1; }
};


RangeWriter::RangeWriter(MemoryMapper& m, bool whole, bool scattered) : r_(choose_write_route(m, whole, scattered)) {
    if (r_.random) random_access(r_.data, r_.size, true);
    if (!r_.explicit_route()) return;
    first_ = r_.file_offset / kStripe;
    const uint64_t count = (r_.file_offset + r_.size - 1) / kStripe - first_ + 1;
    stripes_ = std::vector<std::atomic<Stripe*>>(count);
    written_ = std::vector<std::atomic<uint8_t>>(count);
    ready_.assign(count, nullptr);
    early_.assign(count, 0);
    spilled_ = std::vector<std::atomic<uint8_t>>(count);
    pins_ = std::vector<std::atomic<int>>(count);
    // The bound's floor and the overshoot it allows (a stripe per worker past the bound, the one it
    // is opening while every other open stripe is pinned: make_room spills every stripe no piece is
    // being written into), claimed from the budget so the plan's room sees them. The floor is the
    // sink's least working set, as the queue's two stripes are: held when the claim is granted less
    // (under high pressure a claim is granted nothing: a bound of the grant alone was one stripe,
    // and W7's A @ A at n = 30 000 past RAM ran 857 s against 698 s, with 5 spills).
    fixed_bound_ = g_bound.load() != 0;
    const uint64_t floor = std::min(kHeldFloor, count * kStripe);
    const uint64_t slack = std::max<size_t>(ThreadPool::get_num_threads(), 1) * kStripe;
    if (fixed_bound_) {
        bound_.store(g_bound.load());
    } else {
        held_claims_.push_back(std::make_unique<budget::Claim>(0, floor + slack, "explicit writes: held stripes"));
        bound_.store(std::max(floor, held_claims_.back()->bytes() > slack ? held_claims_.back()->bytes() - slack : 0));
    }
    claim_ = std::make_unique<budget::Claim>(0, (kQueue + kWriters) * kStripe, "explicit writes");
    queue_cap_ = std::clamp<size_t>(static_cast<size_t>(claim_->bytes() / kStripe), kWriters + 2, kQueue + kWriters) - kWriters;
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
    for (Stripe* st : ready_) drop(st);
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
        made->p = aligned_buffer(bytes);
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
    spilled_[k].store(1, std::memory_order_release);
    const uint64_t lo = stripe_begin(k), hi = stripe_begin(k + 1);  // (data bytes)
    const uint64_t base = st->s * kStripe;  // (file offset of st->p)
    for (uint64_t u = 0, units = kStripe / 4096; u < units;) {  // runs of the pages pieces put into
        if (!st->marked(u)) {
            ++u;
            continue;
        }
        uint64_t e = u + 1;
        while (e < units && st->marked(e)) ++e;
        const uint64_t f0 = std::max(base + u * 4096, r_.file_offset + lo), f1 = std::min(base + e * 4096, r_.file_offset + hi);
        if (f1 > f0) to_mapping(st->p + (f0 - base), f0 - r_.file_offset, f1 - f0);
        u = e;
    }
    stripes_[k].store(nullptr, std::memory_order_release);
    held_.fetch_sub(st->bytes);
    release_buffer(st->p, st->bytes);
    delete st;
    g_spilled.fetch_add(1, std::memory_order_relaxed);
    debug_trace::log_only("io.write.explicit: a stripe spilled into the mapping (the bound)");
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
        auto c = std::make_unique<budget::Claim>(0, kGrow, "explicit writes: held stripes");
        if (c->bytes() > 0) {
            bound_.fetch_add(c->bytes());
            held_claims_.push_back(std::move(c));
            if (held_.load() + bytes <= bound_.load()) return;
        }
    }
    if (kFileOrder) {  // complete stripes waiting for an earlier one: written now, out of file order
        std::lock_guard<std::mutex> q(m_);
        bool any = false;
        for (uint64_t j = next_; j < ready_.size(); ++j) {
            Stripe* st = ready_[j];
            if (!st) continue;
#ifdef _WIN32
            if (!sparse_) {  // no zero fill below a write past the valid data (NTFS)
                sparse_ = true;
                mark_sparse(r_.handle, "io.write.explicit: the file marked sparse (stripes out of file order)");
            }
#endif
            queue_.push_back(st);
            ready_[j] = nullptr;
            early_[j] = 1;
            held_.fetch_sub(st->bytes);
            ++queued_;
            any = true;
        }
        if (any) cv_.notify_all();
        if (held_.load() + bytes <= bound_.load()) return;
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
    return static_cast<char*>(pool_acquire(static_cast<size_t>(len), false));  // across stripes: copied at put()
}

void RangeWriter::put(char* p, uint64_t pos, uint64_t len) {
    if (len == 0) return;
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
        st->mark(a, len);
        return fill(st, k0, len);
    }
    for (uint64_t k = k0; k <= k1; ++k) {
        const uint64_t lo = std::max(a, (first_ + k) * kStripe), hi = std::min(a + len, (first_ + k + 1) * kStripe);
        Stripe* st = pin(k);
        if (!st) {
            to_mapping(p + (lo - a), lo - r_.file_offset, hi - lo);
            continue;
        }
        std::memcpy(st->p + (lo - st->s * kStripe), p + (lo - a), static_cast<size_t>(hi - lo));
        st->mark(lo, hi - lo);
        fill(st, k, hi - lo);
    }
    pool_release(p, static_cast<size_t>(len));
}

void RangeWriter::fill(Stripe* st, uint64_t k, uint64_t bytes) {
    if (st->filled.fetch_add(bytes, std::memory_order_acq_rel) + bytes != st->need) {
        pins_[k].fetch_sub(1);
        return;
    }
    written_[k].store(1);
    // Off its slot (a spill that took it meanwhile sees this pin and gives it back).
    for (Stripe* e = st; !stripes_[k].compare_exchange_weak(e, nullptr); e = st) std::this_thread::yield();
    pins_[k].fetch_sub(1);
    std::unique_lock<std::mutex> lk(m_);
    if (failed_) {
        held_.fetch_sub(st->bytes);
        release_buffer(st->p, st->bytes);
        delete st;
        throw pycauset::io_error("explicit write failed (see the first error)");
    }
    if (kFileOrder) {
        ready_[k] = st;  // (held until queued)
        queue_ready();
    } else {
        held_.fetch_sub(st->bytes);
        queue_.push_back(st);
        ++queued_;
        cv_.notify_one();
    }
    // Only the queued stripes count: a stripe waiting for an earlier one does not hold a worker
    // (the worker that completes the earlier one may be the one that would wait).
    room_.wait(lk, [&] { return queued_ < queue_cap_ || failed_; });
    if (failed_) throw pycauset::io_error("explicit write failed (see the first error)");
}

void RangeWriter::queue_ready() {
    bool any = false;
    for (; next_ < ready_.size() && (ready_[next_] || early_[next_]); ++next_) {
        if (!ready_[next_]) continue;  // (queued early, to make room)
        held_.fetch_sub(ready_[next_]->bytes);
        queue_.push_back(ready_[next_]);
        ready_[next_] = nullptr;
        ++queued_;
        any = true;
    }
    if (any) cv_.notify_all();
}

void RangeWriter::write(Stripe& st) {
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
#ifdef _WIN32
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) throw pycauset::io_error("explicit write: CreateEvent failed (error " + std::to_string(GetLastError()) + ")");
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(da & 0xFFFFFFFFu);
    ov.OffsetHigh = static_cast<DWORD>(da >> 32);
    ov.hEvent = ev;
    DWORD done = 0;
    BOOL ok = WriteFile(static_cast<HANDLE>(r_.handle), src, static_cast<DWORD>(len), nullptr, &ov);
    if (ok || GetLastError() == ERROR_IO_PENDING) ok = GetOverlappedResult(static_cast<HANDLE>(r_.handle), &ov, &done, TRUE);
    const DWORD err = ok ? 0 : GetLastError();
    CloseHandle(ev);
    if (!ok || done != len)
        throw pycauset::io_error("explicit write: WriteFile of " + std::to_string(len) + " bytes at file offset " +
                                 std::to_string(da) + " failed (error " + std::to_string(err) + ", " +
                                 std::to_string(done) + " written)");
#else
    const int fd = static_cast<int>(reinterpret_cast<intptr_t>(r_.handle)) - 1;
    for (uint64_t off = 0; off < len;) {
        const ssize_t w = pwrite(fd, src + off, static_cast<size_t>(len - off), static_cast<off_t>(da + off));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0)
            throw pycauset::io_error("explicit write: pwrite at file offset " + std::to_string(da + off) + " failed (" +
                                     std::strerror(w < 0 ? errno : EIO) + ")");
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
                        SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER) != 0)
        throw pycauset::io_error("explicit write: writing " + std::to_string(len) + " bytes at file offset " +
                                 std::to_string(da) + " to the disk failed (" + std::strerror(errno) + ")");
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
            queue_.pop_front();
        }
        std::exception_ptr err;
        try {
            if (!failed_) write(*st);
        } catch (...) {
            err = std::current_exception();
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
    // Stripes not complete (bytes no piece covered: the fresh file's zeros) are written as they are.
    {
        std::lock_guard<std::mutex> lk(m_);
        for (size_t k = 0; k < stripes_.size(); ++k) {
            if (Stripe* st = stripes_[k].exchange(nullptr)) {
                g_unfilled.fetch_add(1, std::memory_order_relaxed);
                written_[k].store(1);
                ready_[k] = st;
            }
        }
        // In file order; a stripe never opened (no byte put) holds the fresh file's zeros already.
        for (; next_ < ready_.size(); ++next_) {
            if (!ready_[next_]) continue;
            queue_.push_back(ready_[next_]);
            ready_[next_] = nullptr;
            ++queued_;
        }
    }
    cv_.notify_all();
    stop();
    if (failed_) std::rethrow_exception(failed_);
}

}  // namespace pycauset::core
