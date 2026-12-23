#include "pycauset/core/RangeWriter.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ReadRoute.hpp"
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

}  // namespace

void set_explicit_writes(ExplicitWrites mode) { g_mode.store(static_cast<int>(mode)); }
ExplicitWrites explicit_writes_mode() { return static_cast<ExplicitWrites>(g_mode.load()); }
uint64_t explicit_write_bytes() { return g_written.load(std::memory_order_relaxed); }
uint64_t explicit_write_buffered_bytes() { return g_buffered.load(std::memory_order_relaxed); }
uint64_t explicit_write_unfilled_stripes() { return g_unfilled.load(std::memory_order_relaxed); }

WriteRoute choose_write_route(MemoryMapper& m, bool whole) {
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
    } else if (m.is_private()) {
        r.reason = "mapped: copy-on-write file";
    } else if (r.size < explicit_read_min_bytes()) {
        r.reason = "mapped: small";
    } else if (mode == ExplicitWrites::Auto && budget::fits(r.size) && !m.is_section()) {
        // It stays in memory: the mapping's pages are written back once, at the system's pace.
        // (A section being saved is synced as soon as it is written and not read back: its
        // mapping's page faults buy nothing. A 1.15 GB save: 1.3-1.8 s mapped, 0.87 s explicit.)
        r.reason = "mapped: fits in memory";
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
};

RangeWriter::RangeWriter(MemoryMapper& m, bool whole) : r_(choose_write_route(m, whole)) {
    if (!r_.explicit_route()) return;
    first_ = r_.file_offset / kStripe;
    const uint64_t count = (r_.file_offset + r_.size - 1) / kStripe - first_ + 1;
    stripes_ = std::vector<std::atomic<Stripe*>>(count);
    written_ = std::vector<std::atomic<uint8_t>>(count);
    ready_.assign(count, nullptr);
    claim_ = std::make_unique<budget::Claim>(0, (kQueue + kWriters) * kStripe, "explicit writes");
    queue_cap_ = std::clamp<size_t>(static_cast<size_t>(claim_->bytes() / kStripe), kWriters + 2, kQueue + kWriters) - kWriters;
    for (int t = 0; t < kWriters; ++t) threads_.emplace_back([this] { writer(); });
}

RangeWriter::~RangeWriter() {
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

RangeWriter::Stripe* RangeWriter::open(uint64_t k) {
    if (Stripe* st = stripes_[k].load(std::memory_order_acquire)) return st;
    // One lock per stripe (of a few): its buffer (8 MB, zeroed) is made under it. Made under the
    // sink's one lock, every worker reaching a new band of stripes waited for all the others'
    // (13% of A.T.copy()'s workers on Windows, PR 323).
    std::lock_guard<std::mutex> lk(opening_[k % kOpening]);
    if (Stripe* st = stripes_[k].load(std::memory_order_acquire)) return st;
    if (written_[k].load()) throw std::logic_error("RangeWriter: a piece of a stripe already written (a byte written twice)");
    auto st = std::make_unique<Stripe>();
    st->s = first_ + k;
    st->need = stripe_begin(k + 1) - stripe_begin(k);
    st->bytes = static_cast<size_t>(up(r_.file_offset + stripe_begin(k + 1)) - st->s * kStripe);
    st->p = aligned_buffer(st->bytes);
    stripes_[k].store(st.get(), std::memory_order_release);
    return st.release();
}

char* RangeWriter::get(uint64_t pos, uint64_t len) {
    if (!r_.explicit_route() || len == 0) return r_.data + pos;
    const uint64_t a = r_.file_offset + pos;
    const uint64_t k0 = a / kStripe - first_, k1 = (a + len - 1) / kStripe - first_;
    if (k0 == k1) {
        Stripe* st = open(k0);
        return st->p + (a - st->s * kStripe);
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
    if (k0 == k1) return fill(k0, len);
    for (uint64_t k = k0; k <= k1; ++k) {
        Stripe* st = open(k);
        const uint64_t lo = std::max(a, st->s * kStripe), hi = std::min(a + len, (st->s + 1) * kStripe);
        std::memcpy(st->p + (lo - st->s * kStripe), p + (lo - a), static_cast<size_t>(hi - lo));
        fill(k, hi - lo);
    }
    pool_release(p, static_cast<size_t>(len));
}

void RangeWriter::fill(uint64_t k, uint64_t bytes) {
    Stripe* st = stripes_[k].load(std::memory_order_acquire);
    if (st->filled.fetch_add(bytes, std::memory_order_acq_rel) + bytes != st->need) return;
    written_[k].store(1);
    stripes_[k].store(nullptr, std::memory_order_release);
    std::unique_lock<std::mutex> lk(m_);
    if (failed_) {
        release_buffer(st->p, st->bytes);
        delete st;
        throw pycauset::io_error("explicit write failed (see the first error)");
    }
    if (kFileOrder) {
        ready_[k] = st;
        queue_ready();
    } else {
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
    for (; next_ < ready_.size() && ready_[next_]; ++next_) {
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

void RangeWriter::finish() {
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
