// Long calls: Ctrl-C and progress; see include/pycauset/core/LongRun.hpp.
#include "pycauset/core/LongRun.hpp"

#include "pycauset/core/Errors.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <mutex>
#include <thread>

namespace pycauset::core {

namespace {
std::atomic<InterruptPoll> g_poll{nullptr};
std::atomic<ProgressReport> g_report{nullptr};
std::atomic<NoticeReport> g_notice{nullptr};
// The last tick that did any work (ns since the clock's epoch): one check per 100 ms for the
// process (ticks of concurrent operations share it).
std::atomic<int64_t> g_last_ns{0};

constexpr int64_t kTickNs = 100'000'000;     // 100 ms between checks
std::atomic<double> g_report_after{5.0};     // a loop reports progress once it ran this long
std::atomic<double> g_inline_below{1.0};     // long_call runs calls estimated under this inline
}  // namespace

void set_interrupt_poll(InterruptPoll poll) { g_poll.store(poll); }
void set_progress_report(ProgressReport report) { g_report.store(report); }
void set_notice_report(NoticeReport report) { g_notice.store(report); }
void set_progress_after(double seconds) { g_report_after.store(seconds); }
void set_long_call_inline_below(double seconds) { g_inline_below.store(seconds); }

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

void long_call(const char* what, double estimate_s, const std::function<void()>& work) {
    if (estimate_s >= 0.0 && estimate_s < g_inline_below.load()) {
        work();
        return;
    }
    std::mutex m;
    std::condition_variable cv;
    bool finished = false;
    std::exception_ptr error;
    std::thread worker([&] {
        try {
            work();
        } catch (...) {
            error = std::current_exception();
        }
        std::lock_guard<std::mutex> lk(m);
        finished = true;
        cv.notify_all();
    });
    const auto started = std::chrono::steady_clock::now();
    bool stopping = false, reported = false;
    {
        std::unique_lock<std::mutex> lk(m);
        while (!cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return finished; })) {
            lk.unlock();
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            // Past the estimate: a tenth of the time so far still to go (the estimate is rough).
            const double total = std::max(estimate_s, 1.1 * elapsed);
            const double left = estimate_s > 0.0 ? total - elapsed : -1.0;
            if (!stopping) {
                if (const InterruptPoll poll = g_poll.load(); poll && poll()) {
                    stopping = true;
                    if (const NoticeReport notice = g_notice.load()) {
                        char text[256];
                        if (left > 0.0)
                            std::snprintf(text, sizeof text,
                                          "pycauset: Ctrl-C: %s is one LAPACK call, which cannot stop inside; "
                                          "it stops when that ends (about %.0f s left)", what, left);
                        else
                            std::snprintf(text, sizeof text,
                                          "pycauset: Ctrl-C: %s is one LAPACK call, which cannot stop inside; "
                                          "it stops when that ends", what);
                        notice(text);
                    }
                }
            }
            const ProgressReport report = g_report.load();
            if (report && estimate_s > 0.0 && elapsed >= g_report_after.load()) {
                report(elapsed / total, elapsed, left, false);
                reported = true;
            }
            lk.lock();
        }
    }
    worker.join();
    if (reported) long_run_finish(started);
    if (error) std::rethrow_exception(error);
    if (stopping) throw interrupted("pycauset: interrupted");
}

}  // namespace pycauset::core
