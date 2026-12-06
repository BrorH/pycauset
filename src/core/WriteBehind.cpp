// Write-behind for file-mapped storage: see include/pycauset/core/WriteBehind.hpp.
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/core/Errors.hpp"
#include <string>

#include "pycauset/core/MemoryGovernor.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace pycauset::core {

namespace {

struct View {
    void* p;
    size_t n;
    bool writable;  // a shared mapping: dirty pages are written to the file before the release
    size_t keep;    // the resident part: the first `keep` bytes are never released
};

// Allocated once and never freed: the background thread is detached and may still run while
// the library unloads at process exit, so the state must not be destroyed under it.
struct State {
    std::mutex m;  // the view list, and held for a whole pass (unregister waits for it)
    std::vector<View> views;
    std::condition_variable wake;
    bool started = false;
    std::mutex throttle_m;
    std::condition_variable throttle_cv;
    std::atomic<bool> throttled{false};
    std::atomic<uint64_t> passes{0};
    std::atomic<bool> passes_on{true}, read_ahead_on{true}, resident_on{true};  // diagnostics switches (tests)
};

State& state() {
    static State* s = new State();
    return *s;
}

// Writes the view's dirty pages to the file and releases its pages from the process: clean
// pages go to the system's file cache (standby), counted as available again.
// Slice by slice, each written and then released at once: a page written to between the two
// steps is released dirty, onto the system's modified list, which drains only at the disk's
// pace. Whole-view passes (a 62.5 GB causal matrix being sprinkled at ~600 MB/s) released
// gigabytes so: the modified list reached 19 GB and the available memory 0.46 GB.
// The resident part (the slices that start below `keep`) is written but not released: a scan
// that returns to it finds it in memory. A copy-on-write mapping (an opened file) has nothing
// to write: its untouched pages are released to the file cache, its written pages to the
// page file.
constexpr size_t kSlice = size_t{256} << 20;

void flush_view(const View& v, bool resident) {
    auto* base = static_cast<char*>(v.p);
    const size_t keep = resident ? v.keep : 0;
    for (size_t off = 0; off < v.n; off += kSlice) {
        const size_t len = std::min(kSlice, v.n - off);
        const bool release = off >= keep;
#ifdef _WIN32
        if (v.writable) FlushViewOfFile(base + off, len);
        // VirtualUnlock on pages that are not locked removes them from the working set (and
        // fails with ERROR_NOT_LOCKED, which is expected): the documented way to trim a range.
        if (release) VirtualUnlock(base + off, len);
#else
        if (v.writable) msync(base + off, len, MS_SYNC);
        if (release && v.writable) posix_madvise(base + off, len, POSIX_MADV_DONTNEED);
#endif
    }
}

// The resident part a new view gets: three quarters of the memory available above twice the
// reserve, less what earlier views were given (their parts may not be in memory yet, so the
// available figure still counts them). The rest stays free for the kernels'
// own memory and the file cache of the streamed part.
// Windows only: elsewhere the kernel's page cache decides what stays, and a pass releases
// the whole view (a part kept out of the release there only holds memory the reserve needs).
size_t resident_share(const State& s, size_t bytes) {
#ifndef _WIN32
    (void)s;
    (void)bytes;
    return 0;
#else
    auto& gov = MemoryGovernor::instance();
    const uint64_t avail = gov.get_available_system_ram(), reserve = gov.get_safety_margin();
    if (reserve > gov.get_total_system_ram() / 2 || avail <= 2 * reserve) return 0;
    uint64_t budget = (avail - 2 * reserve) / 4 * 3, given = 0;
    for (const View& v : s.views) given += v.keep;
    if (given >= budget) return 0;
    return static_cast<size_t>(std::min<uint64_t>(budget - given, bytes));
#endif
}

// One pass over every registered view, holding the list lock.
void pass_locked(State& s) {
    const bool resident = s.resident_on.load();
    for (const View& v : s.views) flush_view(v, resident);
    s.passes.fetch_add(1, std::memory_order_relaxed);
}

void set_throttled(State& s, bool on) {
    if (s.throttled.exchange(on) && !on) {
        std::lock_guard<std::mutex> lk(s.throttle_m);
        s.throttle_cv.notify_all();
    }
}

void run(State& s) {
    auto& gov = MemoryGovernor::instance();
    std::unique_lock<std::mutex> lk(s.m);
    bool armed = true;
    std::chrono::steady_clock::time_point since{}, started{};
    uint64_t best = 0;
    for (;;) {
        if (s.views.empty()) {
            set_throttled(s, false);
            s.wake.wait(lk, [&] { return !s.views.empty(); });
        }
        const uint64_t reserve = gov.get_safety_margin();
        uint64_t avail = gov.get_available_system_ram();
        // Passes run while the mapped files could fill the memory left above the reserve (a
        // result larger than that): early and often, so each pass has at most half a second of
        // writing to do. Started late, the first pass had ~20 GB of dirty pages to write (C @ C
        // at n = 140,000: tens of seconds) and the memory ran out during it. Smaller file-backed
        // work never triggers them. A pass costs in proportion to the resident pages, which the
        // passes keep small (a 3.2 GB view: 6.7 s with every page dirty, 0.07 s after).
        uint64_t mapped = 0;
        for (const View& v : s.views) mapped += v.n;
        const bool pressure = s.passes_on.load() && (mapped + reserve > avail || avail < 2 * reserve);
        if (pressure) {
            pass_locked(s);
            avail = gov.get_available_system_ram();
        }
        // Below the reserve: kernels pause, for at most a second without improvement (other
        // programs may hold the memory, which no write-behind frees); re-armed once the
        // available memory has come back above the headroom.
        // A pause ends after a second without real improvement (64 MB) and after 5 seconds in
        // any case: extending it on any uptick let the jitter of the free-memory figure renew it
        // forever (macOS CI hung so, with a test's reserve of 2^62). No pauses at all for a
        // reserve above half the RAM (a test setting or a mistake: no write-behind can meet it).
        const auto now = std::chrono::steady_clock::now();
        const bool can_pause = reserve <= gov.get_total_system_ram() / 2;
        // Below the reserve the resident parts give way too: halved (the next pass releases the
        // difference) until the memory is back. They do not grow again.
        if (avail < reserve && can_pause && pressure)
            for (View& v : s.views) v.keep = v.keep / 2 / kSlice * kSlice;
        if (avail < reserve && can_pause) {
            if (!s.throttled.load() && armed) {
                set_throttled(s, true);
                since = started = now;
                best = avail;
            } else if (s.throttled.load()) {
                if (avail > best + (uint64_t{64} << 20)) { best = avail; since = now; }
                if (now - since > std::chrono::seconds(1) || now - started > std::chrono::seconds(5)) {
                    set_throttled(s, false);
                    armed = false;
                }
            }
        } else {
            set_throttled(s, false);
            if (avail >= 2 * reserve) armed = true;
        }
        s.wake.wait_for(lk, std::chrono::milliseconds(pressure ? 500 : 200));
    }
}

}  // namespace

void write_behind_register(void* view, size_t bytes, bool writable) {
    if (view == nullptr || bytes == 0) return;
    State& s = state();
    std::lock_guard<std::mutex> lk(s.m);
    s.views.push_back(View{view, bytes, writable, resident_share(s, bytes)});
    if (!s.started) {
        s.started = true;
        std::thread([&s] { run(s); }).detach();
    }
    s.wake.notify_all();
}

void write_behind_unregister(void* view) {
    if (view == nullptr) return;
    State& s = state();
    std::lock_guard<std::mutex> lk(s.m);
    s.views.erase(std::remove_if(s.views.begin(), s.views.end(), [&](const View& v) { return v.p == view; }),
                  s.views.end());
}

bool write_behind_throttled() { return state().throttled.load(std::memory_order_relaxed); }

void write_behind_wait() {
    State& s = state();
    std::unique_lock<std::mutex> lk(s.throttle_m);
    // Re-checked every 200 ms: a missed notification costs at most that.
    while (s.throttled.load()) s.throttle_cv.wait_for(lk, std::chrono::milliseconds(200));
}

void read_ahead(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0 || !state().read_ahead_on.load(std::memory_order_relaxed)) return;
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY e;
    e.VirtualAddress = const_cast<void*>(p);
    e.NumberOfBytes = bytes;
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0);
#else
    const uintptr_t page = 4096, a = reinterpret_cast<uintptr_t>(p) & ~(page - 1);
    posix_madvise(reinterpret_cast<void*>(a), bytes + (reinterpret_cast<uintptr_t>(p) - a), POSIX_MADV_WILLNEED);
#endif
}

void set_io_hints(bool write_behind, bool read_ahead_hints, bool resident) {
    state().passes_on.store(write_behind);
    state().read_ahead_on.store(read_ahead_hints);
    state().resident_on.store(resident);
}

uint64_t write_behind_keep(const void* base) {
    State& s = state();
    if (!s.resident_on.load(std::memory_order_relaxed)) return 0;
    std::lock_guard<std::mutex> lk(s.m);
    for (const View& v : s.views) {
        if (v.p != base) continue;
        if (v.keep == 0) return 0;
        const uint64_t slices = (static_cast<uint64_t>(v.keep) + kSlice - 1) / kSlice;  // a slice starting below keep is kept
        return std::min<uint64_t>(slices * kSlice, v.n);
    }
    return 0;
}

void flush_view_for_reads(const void* base) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.m);
    for (const View& v : s.views) {
        if (v.p != base) continue;
        if (!v.writable) return;
#ifdef _WIN32
        auto* p = static_cast<char*>(v.p);
        for (size_t off = 0; off < v.n; off += kSlice) {
            const size_t len = std::min(kSlice, v.n - off);
            for (int attempt = 0;; ++attempt) {
                if (FlushViewOfFile(p + off, len)) break;
                const DWORD err = GetLastError();
                if (err == ERROR_LOCK_VIOLATION && attempt < 10000) {  // pages being written: wait for it
                    Sleep(1);
                    continue;
                }
                throw pycauset::io_error("flushing a file before explicit reads failed (error " + std::to_string(err) +
                                              ")");
            }
        }
#endif
        return;
    }
}

uint64_t resident_bytes() {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.m);
    uint64_t total = 0;
    for (const View& v : s.views) total += v.keep;
    return total;
}

uint64_t write_behind_passes() { return state().passes.load(std::memory_order_relaxed); }

void write_behind_flush_now() {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.m);
    pass_locked(s);
}

}  // namespace pycauset::core
