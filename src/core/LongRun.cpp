// Long calls: Ctrl-C and progress; see include/pycauset/core/LongRun.hpp.
#include "pycauset/core/LongRun.hpp"

#include "pycauset/core/Errors.hpp"

#include <atomic>

namespace pycauset::core {

namespace {
std::atomic<InterruptPoll> g_poll{nullptr};
std::atomic<ProgressReport> g_report{nullptr};
// The last tick that did any work (ns since the clock's epoch): one check per 100 ms for the
// process (ticks of concurrent operations share it).
std::atomic<int64_t> g_last_ns{0};

constexpr int64_t kTickNs = 100'000'000;     // 100 ms between checks
std::atomic<double> g_report_after{5.0};     // a loop reports progress once it ran this long
}  // namespace

void set_interrupt_poll(InterruptPoll poll) { g_poll.store(poll); }
void set_progress_report(ProgressReport report) { g_report.store(report); }
void set_progress_after(double seconds) { g_report_after.store(seconds); }

void long_run_tick(std::chrono::steady_clock::time_point now, size_t done, size_t total,
                   std::chrono::steady_clock::time_point started, bool& reported) {
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    int64_t last = g_last_ns.load(std::memory_order_relaxed);
    if (now_ns - last < kTickNs) return;
    if (!g_last_ns.compare_exchange_strong(last, now_ns, std::memory_order_relaxed)) return;
    if (const InterruptPoll poll = g_poll.load(); poll && poll()) throw interrupted("pycauset: interrupted");
    const ProgressReport report = g_report.load();
    if (!report || total == 0) return;
    const double elapsed = std::chrono::duration<double>(now - started).count();
    if (elapsed < g_report_after.load() || done == 0) return;
    const double f = static_cast<double>(done) / static_cast<double>(total);
    report(f, elapsed, elapsed * (1.0 - f) / f, false);
    reported = true;
}

void long_run_check_interrupt() {
    if (const InterruptPoll poll = g_poll.load(); poll && poll()) throw interrupted("pycauset: interrupted");
}

void long_run_finish(std::chrono::steady_clock::time_point started) {
    if (const ProgressReport report = g_report.load()) {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        report(1.0, elapsed, 0.0, true);
    }
}

}  // namespace pycauset::core
