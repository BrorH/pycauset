// Write-behind for file-mapped storage: see include/pycauset/core/WriteBehind.hpp.
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/core/IoLedger.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include <string>

#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/RangeWriter.hpp"

#include <algorithm>
#include <cerrno>
#include <memory>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sys/mman.h>
#endif

namespace pycauset::core {

namespace {

// A pass works by slices of this size (flush_view), and a view remembers which of them were written.
constexpr size_t kSlice = size_t{256} << 20;

struct View {
    void* p;
    size_t n;
    bool writable;  // a shared mapping: dirty pages are written to the file before the release
    size_t keep;    // the resident part: the first `keep` bytes are never released
    size_t want;    // the resident part it was given when mapped: `keep` grows back to it
    // Bytes the writers reported into this view since a pass last wrote it (write_behind_account):
    // its share of State::pending, taken off when a pass writes the view or the view goes.
    std::shared_ptr<std::atomic<uint64_t>> reported = std::make_shared<std::atomic<uint64_t>>(0);
    // Whether writers reported bytes into each slice since a pass last wrote it: under pressure only those leave the
    // page cache (flush_view).
    std::shared_ptr<std::atomic<bool>[]> written{new std::atomic<bool>[(n + kSlice - 1) / kSlice]()};
    // Raised by write_behind_unregister before it waits for the pass (which holds State::m): the
    // pass leaves the view at its next slice. A pass wrote the whole of a file being freed (a
    // 3.6 GB temporary dropped after Ctrl-C: 1-2 s more in `del`, tens of seconds while the disk
    // was busy) and its owner waited for all of it, pages it was about to discard.
    std::shared_ptr<std::atomic<bool>> gone = std::make_shared<std::atomic<bool>>(false);
};

// Allocated once and never freed: the background thread is detached and may still run while
// the library unloads at process exit, so the state must not be destroyed under it.
struct State {
    std::mutex m;  // the view list, and held for a whole pass (unregister waits for it)
    std::vector<View> views;
    // The writable views' ranges and report counters, for write_behind_account: its own lock, so
    // a writer reporting its bytes never waits for a pass (which holds `m`).
    struct Range {
        const char* b;
        size_t n;
        std::shared_ptr<std::atomic<uint64_t>> reported;
        std::shared_ptr<std::atomic<bool>[]> written;
        std::shared_ptr<std::atomic<bool>> gone;  // the view's (View::gone)
        uint64_t id;  // unique per mapping: a freed file's address range is often the next one's
    };
    std::mutex ranges_m;
    std::vector<Range> ranges;
    // The resident parts [p, p + keep) as hold_resident last set them, for resident_part: its own
    // lock, so the budget's reading in a kernel never waits for a pass either.
    std::mutex kept_m;
    std::vector<std::pair<const char*, size_t>> kept;
    uint64_t next_range_id = 1;  // (ranges_m)
    std::condition_variable wake;
    bool started = false;
    std::mutex throttle_m;
    std::condition_variable throttle_cv;
    std::atomic<bool> throttled{false};
    std::atomic<uint64_t> passes{0};
    std::atomic<bool> passes_on{true}, read_ahead_on{true}, resident_on{true};  // diagnostics switches (tests)
    // The dirty-data budget (MEMORY_SAFETY.md 3.3): bytes written into writable views since the
    // last pass began, as the writers report them (write_behind_account), and the most that may
    // be unwritten before writers wait for a pass. The budget follows the measured speed of the
    // passes: about two seconds of writing, at most a quarter of the memory budget's room for
    // it, at least 256 MB (smaller ones only made the passes more frequent); 64 MB while memory is
    // short. The unwritten bytes are held in the budget's ledger (budget::Held::dirty,
    // MEMORY_PLAN.md §3.7).
    std::atomic<uint64_t> pending{0};
    std::atomic<uint64_t> budget{uint64_t{512} << 20};
    std::atomic<uint64_t> budget_override{0};  // tests: a fixed budget (0: the measured one)
    std::atomic<int> writable_views{0};
    double write_speed = 0;  // bytes / s of the passes' writing (s.m)
    std::atomic<uint64_t> pauses{0};          // pauses so far (diagnostics and tests)
    std::atomic<uint64_t> budget_waits{0};    // writers that waited for a pass (diagnostics)
    std::atomic<uint64_t> max_pending{0};     // the most unwritten bytes reported (diagnostics)
};

// fork: the child has no background thread, and the parent's may have held `m` (or any lock in
// the state) at the fork, which the child inherits locked with no thread to unlock it: its first
// unregister (a matrix freed at the child's exit) waited forever
// (test_a_forked_child_that_exits_leaves_the_parents_backing_files). The child starts from a new,
// empty state (the parent's views are the parent's to write: shared mappings need nothing from
// the child), made at its first use, not in the fork handler: under AddressSanitizer the handlers
// run with its allocator locked (a handler that allocated, or one that waited for the pass, which
// allocates while holding `m`, hung the fork). The old state is left as it is.
std::atomic<bool> g_forked{false};
State* g_state = nullptr;  // (written before any thread starts, and in a child before any runs)

State& state() {
    static const bool once = [] {
        g_state = new State();
#ifndef _WIN32
        pthread_atfork(nullptr, nullptr, [] { g_forked.store(true, std::memory_order_relaxed); });
#endif
        return true;
    }();
    (void)once;
    if (g_forked.load(std::memory_order_relaxed)) [[unlikely]] {
        g_forked.store(false, std::memory_order_relaxed);
        g_state = new State();
        budget::hold(budget::Held::dirty, 0);  // (the parent's views, not the child's)
        budget::hold(budget::Held::resident, 0);
    }
    return *g_state;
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
// Writes [p, p + len) of a shared view to its file; false (and the system's error code in
// `error`) when it was not written. Windows' FlushViewOfFile fails with ERROR_LOCK_VIOLATION
// while workers are writing the pages: retried `attempts` times, 1 ms apart. One definition for
// the passes and the flush before explicit reads: a pass that ignored the failure released the
// slice's pages dirty and took its bytes off the unwritten count (and its quick return
// inflated the measured write speed, hence the dirty budget).
bool flush_range(char* p, size_t len, int attempts, unsigned long& error) {
#ifdef _WIN32
    for (int attempt = 0;; ++attempt) {
        if (FlushViewOfFile(p, len)) return true;
        error = GetLastError();
        if (error != ERROR_LOCK_VIOLATION || attempt >= attempts) return false;
        Sleep(1);
    }
#else
    (void)attempts;
    if (msync(p, len, MS_SYNC) == 0) return true;
    error = static_cast<unsigned long>(errno);
    return false;
#endif
}

bool release_resident_locked(State& s);  // (below: the one release of the resident parts)

// Bytes a pass would have released and did not, because a running call's plan holds them.
std::atomic<uint64_t> s_spared{0};

// False when a slice could not be written: it is left in place (not released) for the next pass.
bool flush_view(const View& v, bool resident, bool drop, bool release_ok, bool evict = false) {
    auto* base = static_cast<char*>(v.p);
    const size_t keep = resident ? v.keep : 0;
    bool all = true;
    for (size_t off = 0; off < v.n; off += kSlice) {
        if (v.gone->load(std::memory_order_relaxed)) return false;  // being unmapped (its owner waits): unregister takes its bytes off
        const size_t len = std::min(kSlice, v.n - off);
        unsigned long error = 0;
        std::atomic<bool>& mark = v.written[off / kSlice];
        const bool reported = mark.exchange(false);  // (taken before its flush: bytes reported meanwhile mark it again)
        const bool written = !v.writable || flush_range(base + off, len, 50, error);
        all = all && written;
        if (!written && reported) mark.store(true);
        // Never a range a running call's plan holds resident (Plan::held): only the plan decides
        // what of a call's memory stays. Written, its pages stay where the kernel uses them.
        const bool planned = release_ok && off >= keep && written && Plan::held(base + off, len) != 0;
        if (planned) s_spared.fetch_add(len, std::memory_order_relaxed);
        const bool release = release_ok && off >= keep && written && !planned;
#ifdef _WIN32
        (void)drop;
        // VirtualUnlock on pages that are not locked removes them from the working set (and
        // fails with ERROR_NOT_LOCKED, which is expected): the documented way to trim a range.
        if (release) VirtualUnlock(base + off, len);
#else
        // madvise, not posix_madvise: glibc ignores POSIX_MADV_DONTNEED (Linux's MADV_DONTNEED
        // discards private pages, which POSIX's must not), so the passes released nothing and a
        // sprinkle into a 24 GB file kept 12.6 GB of mapped pages in the process; allocations
        // elsewhere then waited for reclaim (PSI "full" 2-12%, a 32 MB allocation up to 1.5 s).
        // On a shared mapping MADV_DONTNEED only unmaps: the written pages are in the file and
        // stay in the page cache, clean and free to reclaim. A copy-on-write mapping (an opened
        // file) is never discarded: its written pages exist nowhere else. Its pages are only
        // marked as the first to reclaim (MADV_COLD, Linux 5.4).
        // `drop`, and `evict` for every slice: they leave the page cache too (MADV_PAGEOUT, Linux 5.4: written
        // already, so they are freed at once), and other programs find free memory instead of waiting for the kernel
        // to reclaim it. Only pages still mapped here go: before the unmapping below.
#ifdef MADV_PAGEOUT
        if (release && v.writable && (evict || (drop && reported))) madvise(base + off, len, MADV_PAGEOUT);
#endif
        if (release && v.writable) madvise(base + off, len, MADV_DONTNEED);
#ifdef MADV_PAGEOUT
        // (Given back for a call's room, budget::give_back, only: its clean file pages leave too. A
        // dirty copy-on-write page has no file to go to and stays. Not in a pass under pressure:
        // a running call's operand is such a view, and paged out under it every slab came back
        // from the disk, review part 16: B.T.astype(int8) past RAM 2.1x reads to 38.9x.)
        else if (release && evict) madvise(base + off, len, MADV_PAGEOUT);
#endif
#ifdef MADV_COLD
        else if (release) madvise(base + off, len, MADV_COLD);
#endif
#endif
    }
    return all;
}

// The resident parts in the budget's ledger (budget::Held::resident): what the views keep.
void hold_resident(State& s) {
    uint64_t kept = 0;
    std::vector<std::pair<const char*, size_t>> parts;
    for (const View& v : s.views) {
        kept += v.keep;
        if (v.keep) parts.emplace_back(static_cast<const char*>(v.p), v.keep);
    }
    {
        std::lock_guard<std::mutex> kl(s.kept_m);
        s.kept.swap(parts);
    }
    budget::hold(budget::Held::resident, kept);
}

// The resident part a new view gets: three quarters of the budget's room for held memory (the
// room with the resident parts and the dirty budget given back) less what earlier views were
// given, and nothing while memory is getting short. The rest stays free for the kernels' own
// memory and the file cache of the streamed part. Held in the ledger from then on.
// Windows only: elsewhere the kernel's page cache decides what stays, and a pass releases
// the whole view (a part kept out of the release there only holds memory the reserve needs).
size_t resident_share(const State& s, size_t bytes) {
#ifndef _WIN32
    (void)s;
    (void)bytes;
    return 0;
#else
    if (MemoryGovernor::instance().pressure() != MemoryPressure::none) return 0;  // getting short
    // (Switched off, none: the ledger held 743 MB of parts that resident_bytes reported as 0.)
    if (!s.resident_on.load(std::memory_order_relaxed)) return 0;
    uint64_t given = 0;
    for (const View& v : s.views) given += v.keep;
    const uint64_t share = budget::room_for_held() / 4 * 3;
    if (given >= share) return 0;
    return static_cast<size_t>(std::min<uint64_t>(share - given, bytes));
#endif
}

constexpr uint64_t kMiB = uint64_t{1} << 20;

// The budget from the measured write speed, the budget's room and the pressure; what of it is
// unwritten is held in the ledger.
void update_budget(State& s, MemoryPressure level) {
    uint64_t b = s.budget_override.load();
    if (b == 0) {
        b = s.write_speed > 0 ? static_cast<uint64_t>(2.0 * s.write_speed) : 512 * kMiB;
        if (budget::known()) b = std::min<uint64_t>(b, budget::room_for_held() / 4);
        b = std::max<uint64_t>(b, 256 * kMiB);
        if (level == MemoryPressure::high) b = 64 * kMiB;
    }
    s.budget.store(b);
    // Held: the unwritten bytes the writers reported (at most the budget), not the whole budget:
    // a budget held while nothing is written took a small room from the calls that needed it.
    budget::hold(budget::Held::dirty, s.writable_views.load() > 0 ? std::min(s.pending.load(), b) : 0);
}

// One pass over every registered view, holding the list lock. The bytes the writers reported
// before it began are written by it; their count over its time is the write speed.
void take_off_pending(State& s, uint64_t bytes) {
    uint64_t cur = s.pending.load();
    while (!s.pending.compare_exchange_weak(cur, cur - std::min(cur, bytes))) {
    }
}

void pass_locked(State& s, bool drop = false, bool release = true, bool evict = false) {
    const bool resident = s.resident_on.load();
    uint64_t reported = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const View& v : s.views) {
        const uint64_t r = v.reported->load();  // reported before this view's flush: written by it
        // Under pressure only the slices written since their last pass leave the page cache (drop): a clean one, paged
        // out under a call that reads it, came back from the disk after every pass, and those stalls held the level up
        // (Out of Core.md). Given back for a call's room (evict), once and before the call, the clean ones leave too.
        if (!flush_view(v, resident, drop, release, evict)) continue;  // still unwritten: counted, and the speed left alone
        v.reported->fetch_sub(r);
        take_off_pending(s, r);
        reported += r;
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (reported >= 64 * kMiB && dt > 0.01) {
        const double speed = static_cast<double>(reported) / dt;
        s.write_speed = s.write_speed > 0 ? 0.7 * s.write_speed + 0.3 * speed : speed;
    }
    s.passes.fetch_add(1, std::memory_order_relaxed);
    budget::hold(budget::Held::dirty, std::min(s.pending.load(), s.budget.load()));  // (what is still unwritten)
    {
        std::lock_guard<std::mutex> lk(s.throttle_m);
        s.throttle_cv.notify_all();
    }
}

// Waits until `done()`, re-checking every 50 ms. Ctrl-C ends the wait with pycauset::interrupted: a
// pause may last as long as memory is short.
template <class Done>
void wait_until(State& s, Done done) {
    std::unique_lock<std::mutex> lk(s.throttle_m);
    while (!done()) {
        s.throttle_cv.wait_for(lk, std::chrono::milliseconds(50));
        lk.unlock();
        check_interrupt();
        lk.lock();
    }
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
    std::chrono::steady_clock::time_point paused_since{};
    uint64_t last_private = 0, last_reported = 0, last_dirty = 0;
    bool have_last = false;
    for (;;) {
        if (s.views.empty()) {
            set_throttled(s, false);
            have_last = false;
            s.wake.wait(lk, [&] { return !s.views.empty(); });
        }
        PressureReading r = gov.read_pressure();
        const uint64_t reserve = r.floor;
        const bool high = r.level == MemoryPressure::high, rising = r.level != MemoryPressure::none;
        update_budget(s, r.level);
        // Passes run while the mapped files could fill the memory left above the reserve (a
        // result larger than that), while memory is short by the OS's measure, and whenever the
        // writers have reported half their budget: early and often, so each pass has little to
        // write. Started late, the first pass had ~20 GB of dirty pages to write (C @ C at
        // n = 140,000: tens of seconds) and the memory ran out during it. A pass costs in
        // proportion to the resident pages, which the passes keep small.
        uint64_t mapped = 0;
        for (const View& v : s.views) mapped += v.n;
        const uint64_t reported_now = s.pending.load();
        // (Getting short by unwritten data or stalls alone, with the memory itself plentiful, is
        // left to the kernel's own writeback until it is high: a pass then made a product that
        // rewrites its file-backed result fault on every page it had written, 30 s for 17.)
        // Only the part of the mappings not yet in memory can still fill it: the resident pages
        // are already outside `available` (Windows' available list; MemoryGovernor takes them off
        // Linux's MemAvailable and a cgroup's clean cache, which count them in). Counted whole, a product whose files fit ran 126 passes and wrote its result
        // three times (bug catalog 521: n = 16,000 under 12 GB, 57.9 s against 33.6 s).
        // The room is the budget's (budget::room_for_files: the one figure, the cap included).
        // One reading on every system (MemoryGovernor): Linux statm's shared pages, Windows the
        // working set above the private one. (Windows walked every view's pages instead, each
        // reading, while its figure was the commit: counted whole, an 11.7 GB file with 24 GB
        // free was released past its resident part at every pass, eigvalsh(S, k=4) 501 s against 170.)
        const uint64_t in_memory = r.process_file_resident;
        const uint64_t to_come = mapped - std::min(mapped, in_memory);
        const bool short_now = to_come > budget::room_for_files() || r.available < 2 * reserve || r.os_low;
        const bool need = s.passes_on.load() &&
                          (short_now || high || (rising && r.available < 3 * reserve) ||
                           reported_now >= s.budget.load() / 2);
        // PyCauset grows: its private memory, the bytes its writers reported, or (for writers
        // that report nothing) the machine's unwritten data while it holds writable files rose
        // by 64 MB since the last reading.
        // (Not the explicit sinks' stripe buffers: a pause cannot give them back, only the workers
        // completing them can, and the sink holds the workers to the disk's pace itself. Counted, a
        // band of stripes opening after the last one's were written read as 80 MB of growth: a
        // 2 s pause each time, a third of `K + 1` of a 4.2 GB file past the memory.)
        const uint64_t private_now = r.process_private - std::min(r.process_private, explicit_write_buffered_bytes());
        const bool grew_dirty = have_last && s.writable_views.load() > 0 && r.system_dirty > last_dirty + 64 * kMiB;
        const bool grew = grew_dirty || (have_last && (private_now > last_private + 64 * kMiB ||
                                                       reported_now > last_reported + 64 * kMiB));
        // The resident parts give way (MEMORY_SAFETY.md 3.4): released whole while memory is
        // short, halved while it is getting short, grown back a slice at a time when it is not.
        if (s.resident_on.load()) {
            for (View& v : s.views) {
                if (high) v.keep = 0;
                else if (rising) v.keep = v.keep / 2 / kSlice * kSlice;
                // (Regrown within the share a new view gets, resident_share: the engine's limit
                // too. Past it, an operand written under set_memory_limit(1G) on Windows regrew to
                // ~700 MB held, and every slab call after it was refused, catalog 831.)
                else if (v.keep < v.want && r.available > 3 * reserve)
                    v.keep = std::min(v.want, v.keep + resident_share(s, std::min(kSlice, v.want - v.keep)));
            }
            hold_resident(s);
        }
        // Pages are released only while the memory itself is short (short_now: the mapped files
        // could fill what is left above the reserve, or less than twice the reserve is available,
        // or the OS says it is low). Unwritten data or stalls alone are met by writing: releasing then
        // gained no memory, and the product reading those pages faulted them back from disk,
        // whose stalls kept the level up (a 1.15 GB file-backed dgemm took 236 s for 17).
        if (need) pass_locked(s, rising && short_now, short_now);
        // The pause (MEMORY_SAFETY.md 3.5): writers wait between chunks while memory is short
        // and PyCauset is what grows, for as long as that holds (no time limit: it let a run with
        // an 8 GiB reserve carry on writing until the machine had 2 GB left). The passes go on
        // meanwhile, writing and releasing what PyCauset holds. When that gave back all it can
        // (nothing unwritten reported, no resident part) and memory is still short two seconds
        // later, the shortage is another program's: the writers go on, taking nothing more
        // than the minimal budget, and pause again as soon as PyCauset grows. (A reserve above
        // half the RAM, a test setting or a mistake, never makes memory "short": MemoryGovernor.)
        // A pause only while it can give something back: unwritten data (the writers' reported
        // pages, the machine's growing while PyCauset holds writable files: the pause lets the
        // disk catch up) or a resident part. Growth of private memory alone, with nothing
        // unwritten or kept, waited out its two seconds and gave back nothing. A call that
        // writes through the explicit sink and reads a file past the memory keeps the level high
        // by itself (PSI: the page cache it streams through is reclaimed all the time), and its
        // private memory grows a band at a time: A + A.T of a 16 GB file stood still about a
        // second a band, 12 of its 26 s.
        // Given back: nothing left that PyCauset could still give. Unwritten bytes count only
        // while passes run to write them: with the passes switched off nothing ever took them
        // off, so a pause that began under a lasting shortage never ended (inv at n = 54,000 on
        // Windows with _set_io_hints(False, True, False): 2.5 hours at 0 CPU and 0 I/O, every
        // worker waiting here; bug catalog 855).
        const auto now = std::chrono::steady_clock::now();
        uint64_t kept = 0;
        for (const View& v : s.views) kept += v.keep;
        const bool given_back = (s.pending.load() == 0 || !s.passes_on.load()) && kept == 0;
        if (!s.throttled.load()) {
            if (high && (grew_dirty || (grew && !given_back))) {
                set_throttled(s, true);
                s.pauses.fetch_add(1, std::memory_order_relaxed);
                paused_since = now;
            }
        } else if (!high || (given_back && now - paused_since > std::chrono::seconds(2))) {
            set_throttled(s, false);
        }
        last_private = private_now;
        last_reported = s.pending.load();
        last_dirty = r.system_dirty;
        have_last = true;
        s.wake.wait_for(lk, std::chrono::milliseconds(need || s.throttled.load() ? 200 : 500));
    }
}

}  // namespace

void write_behind_register(void* view, size_t bytes, bool writable) {
    if (view == nullptr || bytes == 0) return;
    State& s = state();
    std::lock_guard<std::mutex> lk(s.m);
    const size_t share = resident_share(s, bytes);
    s.views.push_back(View{view, bytes, writable, share, share});
    hold_resident(s);
    if (writable) {
        s.writable_views.fetch_add(1);
        std::lock_guard<std::mutex> rl(s.ranges_m);
        s.ranges.push_back(State::Range{static_cast<const char*>(view), bytes, s.views.back().reported,
                                         s.views.back().written, s.views.back().gone, s.next_range_id++});
    }
    if (!s.started) {
        s.started = true;
        std::thread([&s] {
            Plan::serve_only();
            run(s);
        }).detach();
    }
    s.wake.notify_all();
}

void write_behind_unregister(void* view) {
    if (view == nullptr) return;
    State& s = state();
    {  // a pass writing this view stops at its next slice (View::gone), before `m` is waited for
        std::lock_guard<std::mutex> rl(s.ranges_m);
        for (const State::Range& r : s.ranges)
            if (r.b == static_cast<const char*>(view)) r.gone->store(true, std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> lk(s.m);
    {
        std::lock_guard<std::mutex> rl(s.ranges_m);
        s.ranges.erase(std::remove_if(s.ranges.begin(), s.ranges.end(),
                                      [&](const State::Range& r) { return r.b == static_cast<const char*>(view); }),
                       s.ranges.end());
    }
    // An unmapped view's pages are the OS's: its reported bytes leave the unwritten count. They
    // stayed counted when the file was freed before a pass: the next file's writers waited on
    // them, and a pause could not see that PyCauset had given back all it holds (nothing
    // unwritten), which is what lets it end when another program is short. (Read before the
    // removal: remove_if leaves moved-from elements behind it.)
    for (const View& v : s.views) {
        if (v.p != view) continue;
        if (v.writable) s.writable_views.fetch_sub(1);
        take_off_pending(s, v.reported->exchange(0));
    }
    s.views.erase(std::remove_if(s.views.begin(), s.views.end(), [&](const View& v) { return v.p == view; }),
                  s.views.end());
    hold_resident(s);
    // (Held at once: with another writable view left, the freed file's unwritten bytes stayed held
    // until the next pass, ~1 s, and a call under the limit right after was refused: catalog 660.)
    budget::hold(budget::Held::dirty, s.writable_views.load() > 0 ? std::min(s.pending.load(), s.budget.load()) : 0);
}

bool write_behind_throttled() { return state().throttled.load(std::memory_order_relaxed); }

void write_behind_wait() {
    State& s = state();
    wait_until(s, [&] { return !s.throttled.load(); });
}

bool write_behind_tracks(const void* p) {
    State& s = state();
    if (p == nullptr || s.writable_views.load() == 0) return false;
    std::lock_guard<std::mutex> lk(s.m);
    const auto* q = static_cast<const char*>(p);
    for (const View& v : s.views) {
        const auto* b = static_cast<const char*>(v.p);
        if (v.writable && q >= b && q < b + v.n) return true;
    }
    return false;
}

void write_behind_account(const void* p, uint64_t bytes, uint64_t extent) {
    io_ledger::mapped_written(p, bytes);  // (the I/O ledger: bytes written through a file's mapping)
    // Reported in steps per thread: one atomic add per step, not per row. The step is a quarter
    // of the budget shared by the threads (1-32 MB): bytes a thread has not reported yet are
    // invisible to the budget, so with fixed 32 MB steps 20 threads hid 640 MB and a sprinkle
    // of 156 MB never reported at all. The bytes a thread holds back belong to the file they were
    // written into: writing into another one drops them (at most a step; that file's own passes
    // or its unmapping write them), where they were added to the next file's count.
    struct Held {
        const char* b = nullptr;
        size_t n = 0;
        uint64_t bytes = 0;
        uint64_t id = 0;  // the mapping the bytes went into (checked at each step: see Range::id)
        std::shared_ptr<std::atomic<bool>[]> written;
        // The slices [q, q + extent) reaches are written (a load each, a store the first time after a pass).
        void mark(const char* q, uint64_t extent) const {
            const uint64_t first = static_cast<uint64_t>(q - b), end = std::min<uint64_t>(n, first + extent);
            for (uint64_t k = first / kSlice; k * kSlice < end; ++k)
                if (!written[k].load(std::memory_order_relaxed)) written[k].store(true);
        }
    };
    thread_local Held held;
    const auto* q = static_cast<const char*>(p);
    if (held.b == nullptr || q < held.b || q >= held.b + held.n) held = Held{};
    held.bytes += bytes;
    extent = std::max(extent, bytes);
    if (held.b != nullptr) held.mark(q, extent);
    State& s = state();
    const uint64_t threads = std::max<uint64_t>(ThreadPool::get_num_threads(), 1);
    const uint64_t step = std::clamp<uint64_t>(s.budget.load(std::memory_order_relaxed) / (4 * threads), kMiB, 32 * kMiB);
    if (held.bytes < step && held.b != nullptr) return;
    uint64_t add = 0;
    {
        // Counted against the view the bytes went into (looked up once a step, and on the first
        // bytes of a file to learn its range); a pointer in no writable view (its file was freed
        // meanwhile) counts nothing.
        std::lock_guard<std::mutex> rl(s.ranges_m);
        const auto it = std::find_if(s.ranges.begin(), s.ranges.end(),
                                     [q](const State::Range& r) { return q >= r.b && q < r.b + r.n; });
        if (it == s.ranges.end()) {
            held = Held{};
            return;
        }
        if (held.id != 0 && held.id != it->id) held.bytes = bytes;  // the rest went into a freed file
        held.b = it->b;
        held.n = it->n;
        held.id = it->id;
        held.written = it->written;
        held.mark(q, extent);
        if (held.bytes < step) return;
        add = held.bytes;
        held.bytes = 0;
        it->reported->fetch_add(add);
    }
    const uint64_t now = s.pending.fetch_add(add) + add;
    uint64_t seen = s.max_pending.load(std::memory_order_relaxed);
    while (now > seen && !s.max_pending.compare_exchange_weak(seen, now)) {
    }
    if (now < s.budget.load() / 2) return;
    s.wake.notify_all();  // a pass now, not at the next half second
    if (now <= s.budget.load() || !s.passes_on.load() || s.writable_views.load() == 0) return;
    s.budget_waits.fetch_add(1, std::memory_order_relaxed);
    wait_until(s, [&] {
        return s.pending.load() <= s.budget.load() || !s.passes_on.load() || s.writable_views.load() == 0;
    });
}

WriteBehindStats write_behind_stats() {
    State& s = state();
    WriteBehindStats st;
    st.pending = s.pending.load();
    st.budget = s.budget.load();
    st.max_pending = s.max_pending.load();
    st.pauses = s.pauses.load();
    st.budget_waits = s.budget_waits.load();
    st.throttled = s.throttled.load();
    st.passes = s.passes.load();
    {
        std::lock_guard<std::mutex> lk(s.m);
        st.write_speed = s.write_speed;
    }
    return st;
}

void set_write_budget_override(uint64_t bytes) {
    State& s = state();
    s.budget_override.store(bytes);
    if (bytes != 0) s.budget.store(bytes);
}

void reset_write_behind_stats() {
    State& s = state();
    s.max_pending.store(s.pending.load());
    s.pauses.store(0);
    s.budget_waits.store(0);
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

void random_access(const void* p, size_t bytes, bool on) {
#ifndef _WIN32
    if (p == nullptr || bytes == 0) return;
    const uintptr_t page = 4096, a = reinterpret_cast<uintptr_t>(p) & ~(page - 1);
    posix_madvise(reinterpret_cast<void*>(a), bytes + (reinterpret_cast<uintptr_t>(p) - a), on ? POSIX_MADV_RANDOM : POSIX_MADV_NORMAL);
#else
    (void)p, (void)bytes, (void)on;
#endif
}

void set_io_hints(bool write_behind, bool read_ahead_hints, bool resident) {
    State& s = state();
    s.passes_on.store(write_behind);
    s.read_ahead_on.store(read_ahead_hints);
    // Switched off, the resident parts go (the held step's release): kept, they stayed in the
    // ledger and in the views while write_behind_keep, resident_bytes and resident_part read 0,
    // and the passes, which only change them while switched on, never let them go. A pause then
    // waited for them forever (bug catalog 855). Switched on again, they regrow a slice at a time.
    std::lock_guard<std::mutex> lk(s.m);
    s.resident_on.store(resident);
    if (!resident) release_resident_locked(s);
}

void write_behind_set_keep(const void* p, uint64_t bytes) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.m);
    const auto* q = static_cast<const char*>(p);
    for (View& v : s.views) {
        const auto* b = static_cast<const char*>(v.p);
        if (q >= b && q < b + v.n) v.keep = v.want = static_cast<size_t>(std::min<uint64_t>(bytes, v.n));
    }
    hold_resident(s);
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

bool flush_view_for_reads(const void* base) {
#ifdef _WIN32
    // The view found under the list lock, flushed outside it: held for the flush, every storage
    // made or freed meanwhile (write_behind_register / unregister) and every pass waited for the
    // whole write of the view's dirty pages (seconds for a few GB). The caller's storage keeps the
    // view mapped for the call; a pass may flush the same pages at the same time (each then sees
    // the other's lock, ERROR_LOCK_VIOLATION, and retries).
    State& s = state();
    char* p = nullptr;
    size_t n = 0;
    {
        std::lock_guard<std::mutex> lk(s.m);
        for (const View& v : s.views) {
            if (v.p != base) continue;
            if (!v.writable) return true;
            p = static_cast<char*>(v.p);
            n = v.n;
            break;
        }
    }
    if (!p) return true;
    // Pages being written now (workers writing this file while it is read) hold the flush off: it
    // is retried while the waits for locked pages add up to less than kFlushWait, then the reader
    // is told to read through the mapping, which sees those writes (10,000 retries of a 1 ms Sleep
    // per 256 MB slice, up to 15.6 ms each at the default timer resolution, then OSError: a read
    // Linux never refuses). Only the waits count: the flushes' own writing time does not (a large
    // dirty view takes longer than kFlushWait to write and is still flushed).
    constexpr auto kFlushWait = std::chrono::seconds(1);
    std::chrono::steady_clock::duration waited{};
    for (size_t off = 0; off < n; off += kSlice) {
        for (;;) {
            unsigned long err = 0;
            if (flush_range(p + off, std::min(kSlice, n - off), 0, err)) break;
            if (err != ERROR_LOCK_VIOLATION)
                throw pycauset::io_error("flushing a file before explicit reads failed (error " + std::to_string(err) + ")");
            if (waited >= kFlushWait) return false;
            const auto t0 = std::chrono::steady_clock::now();
            Sleep(1);
            waited += std::chrono::steady_clock::now() - t0;
        }
    }
#else
    (void)base;  // (explicit reads go through the file cache, coherent with the mapping)
#endif
    return true;
}

uint64_t resident_bytes() {
    State& s = state();
    if (!s.resident_on.load(std::memory_order_relaxed)) return 0;  // (switched off: nothing is kept, as write_behind_keep says)
    std::lock_guard<std::mutex> lk(s.m);
    uint64_t total = 0;
    for (const View& v : s.views) total += v.keep;
    return total;
}

uint64_t resident_part(const void* p, size_t bytes) {
    State& s = state();
    if (!s.resident_on.load(std::memory_order_relaxed)) return 0;
    std::lock_guard<std::mutex> kl(s.kept_m);
    const auto* a = static_cast<const char*>(p);
    uint64_t total = 0;
    for (const auto& [k0, keep] : s.kept) {
        const char* lo = std::max(a, k0);
        const char* hi = std::min(a + bytes, k0 + keep);
        if (hi > lo) total += static_cast<uint64_t>(hi - lo);
    }
    return total;
}

uint64_t write_behind_passes() { return state().passes.load(std::memory_order_relaxed); }

namespace {
// (Holding the list lock: the one release of the resident parts, for give_back's held step and any
// later step that goes further, such as writing and dropping the pages.)
bool release_resident_locked(State& s) {
    bool any = false;
    for (View& v : s.views) {
        if (v.keep == 0) continue;
#ifdef _WIN32
        // (Out of the working set, VirtualUnlock as a pass: to the standby or modified list, so a
        // call reading them again takes them back without the disk.) Never a slice a running
        // call's plan holds resident (Plan::held, as the passes): it leaves the ledger's hold, and
        // its pages stay where the call uses them (the OS's figure counts them once).
        for (size_t off = 0; off < v.keep; off += kSlice) {
            const size_t len = std::min(kSlice, v.keep - off);
            char* p = static_cast<char*>(v.p) + off;
            if (Plan::held(p, len) != 0) s_spared.fetch_add(len, std::memory_order_relaxed);
            else VirtualUnlock(p, len);
        }
#endif
        v.keep = 0;
        any = true;
    }
    if (any) hold_resident(s);
    return any;
}
}  // namespace

bool write_behind_release_resident() {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.m);
    return release_resident_locked(s);
}

uint64_t write_behind_spared() { return s_spared.load(std::memory_order_relaxed); }

void write_behind_flush_now() {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.m);
    pass_locked(s);
}

bool write_behind_give_back() {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.m);
    if (s.views.empty()) return false;
    // Every view's pages, its resident part too (the held step's release, regrown a slice at a
    // time when memory is not short): written, unmapped, and out of the page cache where clean.
    release_resident_locked(s);
    pass_locked(s, true, true, true);
    return true;
}

void write_behind_set_keep(const ::MemoryMapper& m, uint64_t bytes) {
    write_behind_set_keep(m.get_data(PYCAUSET_READ), bytes);
}
uint64_t resident_part(const ::MemoryMapper& m) { return resident_part(m.get_data(PYCAUSET_READ), m.get_data_size()); }
uint64_t resident_bytes(const ::MemoryMapper& m) { return resident_bytes(m.get_data(PYCAUSET_READ), m.get_data_size()); }

}  // namespace pycauset::core
