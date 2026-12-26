// Long calls: Ctrl-C and the progress bar; see include/pycauset/core/LongRun.hpp.
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/IoLedger.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/TimeLeft.hpp"

#include <cstring>

#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/WriteBehind.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

namespace pycauset::core {

namespace {
using Clock = std::chrono::steady_clock;

std::atomic<InterruptPoll> g_poll{nullptr};
std::atomic<ProgressReport> g_report{nullptr};
std::atomic<NoticeReport> g_notice{nullptr};
// Outside an operation: the last tick that did any work (ns since the clock's epoch), one check
// per 100 ms for the process (ticks of concurrent loops share it).
std::atomic<int64_t> g_last_ns{0};

constexpr int64_t kTickNs = 100'000'000;  // 100 ms between checks
std::atomic<double> g_report_after{5.0};  // an operation shows its line once it ran this long
std::atomic<double> g_watch_from{262144.0};

int64_t ns_of(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

// What the operation's threads share; the watch fields (below `phase`) only its watching thread
// touches.
struct OpState {
    const char* name = "working";
    Clock::time_point start;
    std::atomic<double> fraction{-1.0};       // the running loop's, < 0: none
    std::atomic<int64_t> step_start_ns{0};    // when the running loop or step began
    std::atomic<double> step_estimate{-1.0};  // a blocking step's seconds, < 0: none
    std::atomic<bool> step_checks{false};     // the blocking step checks for Ctrl-C itself
    std::atomic<bool> stop{false};            // Ctrl-C seen: loops throw at their next check
    std::atomic<bool> owned{false};           // an OwnProgress reports the fraction, not the loops
    std::atomic<bool> owned_reports{false};   // ... and will report it (expect_progress)
    std::atomic<double> work_done{-1.0};      // an OwnProgress's units done and forecast in all
    std::atomic<double> work_total{-1.0};     // (report_work), < 0: none
    std::atomic<const char*> phase{nullptr};  // OperationPhase: shown after the name
    int64_t polled_ns = 0;                    // the last Ctrl-C check
    int64_t seen_ns = 0, gap_ns = 0;          // the last look, the longest stretch without one (watch_record)
    bool shown = false;                       // the line is drawn
    Clock::time_point last_draw;
    // The line's fraction never goes back within a phase: a phase made of several loops drew each
    // from 0 to 100% ("the percentage jumps all over the place"); from the first loop that would
    // go back, the line shows the time spent alone, until the phase changes.
    double shown_max = -1.0;
    bool several_loops = false;
    const char* drawn_phase = nullptr;
    // The time left of the running loop or owned progress (TimeLeft.hpp): its history restarts
    // with each loop or step (step_start_ns), phase, or a fraction that goes back.
    TimeLeft time_left;
    int64_t time_left_source = -1;
    double time_left_done = -1.0;
};

thread_local OpState* t_op = nullptr;       // set on the threads doing an operation's work
thread_local bool t_watching = false;       // this thread watches t_op (the one that started it)
thread_local const char* t_name = nullptr;  // OperationName
thread_local const char* t_phase = nullptr;  // OperationPhase before an operation starts

void say(const char* text) {
    if (const NoticeReport notice = g_notice.load()) notice(text);
}
void watch(OpState& st, Clock::time_point now);  // below

std::mutex g_watch_m;
WatchRecord g_watch;  // (watch_record)
}  // namespace

WatchRecord watch_record(bool reset) {
    std::lock_guard<std::mutex> lk(g_watch_m);
    return reset ? std::exchange(g_watch, WatchRecord{}) : g_watch;
}

void TimeLeft::reset() {
    samples_.clear();
    shown_ = -1.0;
    shown_t_ = 0.0;
}

double TimeLeft::at(double t) const {
    if (t <= samples_.front().first) return samples_.front().second;
    for (size_t k = 1; k < samples_.size(); ++k) {
        const auto& [b, db] = samples_[k];
        if (b < t) continue;
        const auto& [a, da] = samples_[k - 1];
        return b > a ? da + (db - da) * (t - a) / (b - a) : db;
    }
    return samples_.back().second;
}

double TimeLeft::raw(double total) const {
    constexpr double kMinWindow = 10.0;
    const auto [t, d] = samples_.back();
    const double rest = std::max(0.0, total - d);
    const double average = t * rest / d;
    const double window = std::max(kMinWindow, 0.5 * t);
    if (t < 2.0 * kMinWindow) return average;
    const double t0 = t - window, d0 = at(t0);
    if (d <= d0) {  // nothing done in the window: the rate since the last gain
        for (size_t k = samples_.size(); k-- > 0;)
            if (samples_[k].second < d) {
                const auto [tk, dk] = samples_[k];
                return rest * (t - tk) / (d - dk);
            }
        return average;
    }
    const double recent = rest * window / (d - d0);
    const double half = at(t - 0.5 * window), older = half - d0, newer = d - half;
    if (d0 > 0.0 && newer > 0.0 && newer < older) {  // slowing: d ~ t^p over the window
        const double p = std::log(d / d0) / std::log(t / t0);
        if (p > 0.0 && p < 1.0) {
            const double model = std::clamp(t * std::pow(total / d, 1.0 / p) - t, recent, 4.0 * recent);
            return std::sqrt(recent * model);
        }
    }
    return recent;
}

double TimeLeft::update(double t, double done, double total) {
    if (!(done > 0.0) || !(t > 0.0) || !(total > 0.0)) return -1.0;
    if (!samples_.empty() && t <= samples_.back().first) samples_.back() = {t, done};
    else samples_.emplace_back(t, done);
    if (samples_.size() > kMaxSamples) {  // thinned to every other sample, the last kept
        size_t out = 0;
        for (size_t k = 0; k < samples_.size(); k += 2) samples_[out++] = samples_[k];
        if (samples_[out - 1] != samples_.back()) samples_[out++] = samples_.back();
        samples_.resize(out);
    }
    const double r = std::max(0.0, raw(total));
    if (shown_ < 0.0) {
        shown_ = r;
    } else {
        // Counted down by the time passed; a higher figure approached over tau, a lower one over a
        // quarter of it (the end came closer: a lag there said "14 s left" at 99%).
        const double dt = std::max(0.0, t - shown_t_);
        const double predicted = std::max(0.0, shown_ - dt);
        const double tau = std::max(5.0, 0.1 * t) * (r < predicted ? 0.25 : 1.0);
        const double a = std::min(1.0, dt / tau);
        shown_ = predicted + a * (r - predicted);
    }
    shown_t_ = t;
    return shown_;
}

void set_interrupt_poll(InterruptPoll poll) { g_poll.store(poll); }

namespace {
std::atomic<GilProbe> g_gil_probe{nullptr};
std::atomic<bool> g_gil_audit{false};
}  // namespace
void set_gil_probe(GilProbe probe) { g_gil_probe.store(probe); }
void set_gil_audit(bool on) { g_gil_audit.store(on, std::memory_order_relaxed); }
void gil_audit_point(const char* where) {
    if (!g_gil_audit.load(std::memory_order_relaxed)) return;
    if (const GilProbe probe = g_gil_probe.load()) probe(where);
}
void set_progress_report(ProgressReport report) { g_report.store(report); }
void set_notice_report(NoticeReport report) { g_notice.store(report); }
void set_progress_after(double seconds) { g_report_after.store(seconds); }
void set_watch_from_elements(double elements) { g_watch_from.store(elements); }
double watch_from_elements() { return g_watch_from.load(); }

OperationName::OperationName(const char* name) noexcept : previous_(t_name) {
    if (!t_name) {
        t_name = name;
        io_ledger::call_begin(name);  // (the call boundary's I/O check: core/IoLedger.hpp)
        if (io_ledger::g_on.load(std::memory_order_relaxed)) {
            try {
                io_ledger::seen(name);
            } catch (...) {  // (noexcept: a name not recorded only narrows the coverage report)
            }
        }
    }
}
namespace {
std::atomic<OperationEndHook> g_operation_end{nullptr};
}  // namespace
void set_operation_end_hook(OperationEndHook hook) { g_operation_end.store(hook, std::memory_order_release); }
OperationName::~OperationName() {
    t_name = previous_;
    if (!previous_) io_ledger::call_end();
    if (!previous_)
        if (const OperationEndHook hook = g_operation_end.load(std::memory_order_acquire)) hook();
}
const char* operation_name() { return t_name; }

OperationPhase::OperationPhase(const char* phase) noexcept {
    if (OpState* op = t_op) {
        previous_ = op->phase.exchange(phase);
        on_operation_ = true;
    } else {
        previous_ = t_phase;
        t_phase = phase;
    }
}
OperationPhase::~OperationPhase() {
    if (on_operation_) {
        if (OpState* op = t_op) op->phase.store(previous_);
    } else {
        t_phase = previous_;
    }
}

bool in_watched_operation() { return t_op != nullptr; }

const std::atomic<bool>* stop_flag() { return t_op ? &t_op->stop : nullptr; }

void throw_if_stopped(const std::atomic<bool>* flag) {
    if (flag && flag->load(std::memory_order_relaxed)) throw interrupted("pycauset: interrupted");
}

void begin_blocking_step(double seconds, bool checks_ctrl_c) {
    if (OpState* op = t_op; op && !op->owned.load(std::memory_order_relaxed)) {
        op->step_checks.store(checks_ctrl_c, std::memory_order_relaxed);
        op->fraction.store(-1.0, std::memory_order_relaxed);
        op->step_start_ns.store(ns_of(Clock::now()), std::memory_order_relaxed);
        op->step_estimate.store(seconds, std::memory_order_relaxed);
    }
}

OwnProgress::OwnProgress() noexcept {
    if (OpState* op = t_op; op && !op->owned.load(std::memory_order_relaxed)) {
        op->fraction.store(-1.0, std::memory_order_relaxed);
        op->step_estimate.store(-1.0, std::memory_order_relaxed);
        op->step_start_ns.store(ns_of(Clock::now()), std::memory_order_relaxed);
        op->work_done.store(-1.0, std::memory_order_relaxed);
        op->work_total.store(-1.0, std::memory_order_relaxed);
        op->owned_reports.store(false, std::memory_order_relaxed);
        op->owned.store(true, std::memory_order_relaxed);
        active_ = true;
    }
}
OwnProgress::~OwnProgress() {
    if (active_)
        if (OpState* op = t_op) op->owned.store(false, std::memory_order_relaxed);
}
void report_progress(double fraction) { report_work(fraction, 1.0); }
void report_work(double done, double total) {
    if (OpState* op = t_op; op && op->owned.load(std::memory_order_relaxed) && done >= 0.0 && total > 0.0) {
        op->work_done.store(done, std::memory_order_relaxed);
        op->work_total.store(total, std::memory_order_relaxed);
        // The bar never goes back (a forecast that grows holds it).
        op->fraction.store(std::max(op->fraction.load(std::memory_order_relaxed), std::min(done / total, 0.99)),
                           std::memory_order_relaxed);
        op->owned_reports.store(true, std::memory_order_relaxed);
    }
}
void expect_progress() {
    if (OpState* op = t_op; op && op->owned.load(std::memory_order_relaxed))
        op->owned_reports.store(true, std::memory_order_relaxed);
}

void long_run_tick(Clock::time_point now, size_t done, size_t total, Clock::time_point started, bool& reported) {
    // Every long loop slows down while memory is short and PyCauset is what grows (the
    // write-behind's pause, as ParallelFor's chunks): the loops that are not ParallelFor (the
    // product panels, the tiled GEMM, save) waited for nothing and could take the machine's
    // memory to 0 between two passes.
    if (write_behind_throttled()) write_behind_wait();
    if (OpState* op = t_op) {
        if (t_watching) watch(*op, now);
        if (op->stop.load(std::memory_order_relaxed)) throw interrupted("pycauset: interrupted");
        if (total != 0 && !op->owned.load(std::memory_order_relaxed)) {
            op->fraction.store(static_cast<double>(done) / static_cast<double>(total), std::memory_order_relaxed);
            op->step_start_ns.store(ns_of(started), std::memory_order_relaxed);
            op->step_estimate.store(-1.0, std::memory_order_relaxed);
        }
        return;
    }
    const int64_t now_ns = ns_of(now);
    int64_t last = g_last_ns.load(std::memory_order_relaxed);
    if (now_ns - last < kTickNs) return;
    if (!g_last_ns.compare_exchange_strong(last, now_ns, std::memory_order_relaxed)) return;
    if (const InterruptPoll poll = g_poll.load(); poll && poll()) throw interrupted("pycauset: interrupted");
    const ProgressReport report = g_report.load();
    if (!report || total == 0) return;
    const double elapsed = std::chrono::duration<double>(now - started).count();
    if (elapsed < g_report_after.load() || done == 0) return;
    const double f = static_cast<double>(done) / static_cast<double>(total);
    report(t_name ? t_name : "working", f, elapsed, elapsed * (1.0 - f) / f, false);
    reported = true;
}

void long_run_check_interrupt() {
    if (OpState* op = t_op) {
        if (t_watching) watch(*op, Clock::now());
        if (op->stop.load(std::memory_order_relaxed)) throw interrupted("pycauset: interrupted");
        return;
    }
    if (const InterruptPoll poll = g_poll.load(); poll && poll()) throw interrupted("pycauset: interrupted");
}

void long_run_finish(Clock::time_point started) {
    if (t_op) return;  // the operation's watcher erases its line
    if (const ProgressReport report = g_report.load()) {
        const double elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        report(t_name ? t_name : "working", 1.0, elapsed, 0.0, true);
    }
}

namespace {

// The watcher's turn, on the operation's own thread between pieces of its work (long_run_tick,
// long_run_check_interrupt) or while a blocking step runs on a thread of its own: every 100 ms
// the Ctrl-C check, from 5 s on the progress line, twice a second.
void watch(OpState& st, Clock::time_point now) {
    const int64_t now_ns = ns_of(now);
    st.gap_ns = std::max(st.gap_ns, now_ns - st.seen_ns);
    st.seen_ns = now_ns;
    if (now_ns - st.polled_ns < kTickNs) return;
    st.polled_ns = now_ns;
    const double elapsed = std::chrono::duration<double>(now - st.start).count();
    const double step_elapsed = std::max(0.0, (now_ns - st.step_start_ns.load()) * 1e-9);
    const double f = st.fraction.load(), est = st.step_estimate.load();
    if (!st.stop.load()) {
        if (const InterruptPoll poll = g_poll.load(); poll && poll()) {
            st.stop.store(true);
            if (st.shown) {  // the notice on a line of its own, the bar redrawn below it
                if (const ProgressReport report = g_report.load()) report(st.name, 0.0, elapsed, 0.0, true);
                st.shown = false;
            }
            char text[200];
            if (est > 0.0 && !st.step_checks.load())
                std::snprintf(text, sizeof text,
                              "pycauset %s: stopping (Ctrl-C) when its current BLAS / LAPACK step ends, "
                              "in about %.0f s", st.name, std::max(est - step_elapsed, 1.0));
            else
                std::snprintf(text, sizeof text, "pycauset %s: stopping (Ctrl-C)", st.name);
            say(text);
        }
    }
    const ProgressReport report = g_report.load();
    // After Ctrl-C the line is not drawn again: the notice above stays the last line (a bar
    // ticking on under it said the work went on, and drew itself below it).
    if (!report || st.stop.load() || elapsed < g_report_after.load() || now - st.last_draw < std::chrono::milliseconds(500))
        return;
    const char* phase = st.phase.load();
    if (phase != st.drawn_phase) {  // a new phase: its own bar
        st.drawn_phase = phase;
        st.shown_max = -1.0;
        st.several_loops = false;
        st.time_left_source = -1;
    }
    const bool owned = st.owned.load();
    double fraction = -1.0, left = owned && !st.owned_reports.load() ? -2.0 : -1.0;
    if (f > 0.0) {
        fraction = f;
        // Owned progress in units of work (report_work: a solver's block products done and
        // forecast); a loop's items as their fraction.
        const double total = owned ? st.work_total.load() : -1.0;
        const double done = total > 0.0 ? st.work_done.load() : f;
        const int64_t source = st.step_start_ns.load();
        if (source != st.time_left_source || done < st.time_left_done) {
            st.time_left.reset();
            st.time_left_source = source;
        }
        st.time_left_done = done;
        left = st.time_left.update(step_elapsed, done, total > 0.0 ? total : 1.0);
    } else if (est > 0.0) {
        // Past the estimate: a tenth of the time so far still to go (it is rough).
        const double total = std::max(est, 1.1 * step_elapsed);
        fraction = step_elapsed / total;
        left = total - step_elapsed;
    }
    if (!owned && fraction >= 0.0) {
        if (!st.several_loops && fraction < st.shown_max - 0.02) st.several_loops = true;
        if (st.several_loops) {
            fraction = -1.0;
            left = -2.0;
        } else {
            st.shown_max = std::max(st.shown_max, fraction);
        }
    }
    char label[128];
    const bool named_phase = phase && std::strcmp(phase, st.name) != 0;
    if (named_phase) std::snprintf(label, sizeof label, "%s: %s", st.name, phase);
    report(named_phase ? label : st.name, fraction, elapsed, left, false);
    st.shown = true;
    st.last_draw = now;
}

}  // namespace

void run_watched(const std::function<void()>& work) {
    if (t_op) {  // an inner call of an operation: already watched
        work();
        return;
    }
    OpState st;
    st.name = t_name ? t_name : "working";
    st.phase.store(t_phase);
    st.drawn_phase = t_phase;
    st.start = Clock::now();
    st.step_start_ns.store(ns_of(st.start));
    st.polled_ns = st.seen_ns = ns_of(st.start);
    st.last_draw = st.start - std::chrono::seconds(1);
    struct End {
        OpState& st;
        ~End() {
            t_op = nullptr;
            t_watching = false;
            const Clock::time_point now = Clock::now();
            const double gap = static_cast<double>(std::max(st.gap_ns, ns_of(now) - st.seen_ns)) * 1e-9;
            {
                std::lock_guard<std::mutex> lk(g_watch_m);
                g_watch.seconds += std::chrono::duration<double>(now - st.start).count();
                if (gap > g_watch.longest_gap) g_watch.longest_gap = gap, g_watch.name = st.name;
            }
            if (st.shown)
                if (const ProgressReport report = g_report.load())
                    report(st.name, 1.0, std::chrono::duration<double>(now - st.start).count(), 0.0, true);
        }
    } end{st};
    t_op = &st;
    t_watching = true;
    work();
    if (st.stop.load()) throw interrupted("pycauset: interrupted");
}

void run_step_watched(const std::function<void()>& step) {
    OpState* op = t_op;
    if (!op || !t_watching) {
        gil_audit_point("blocking step");
        step();
        return;
    }
    std::mutex m;
    std::condition_variable cv;
    bool finished = false;
    std::exception_ptr error;
    // The calling thread's per-thread settings and records the step must see: its kernel / IO
    // traces (written for the caller to read), its placement request (MemoryBudget.hpp) and its plan.
    void* trace_state = debug_trace::current_state();
    const int64_t request = core::budget::thread_request();
    const char* name = t_name;
    core::Plan::State* const plan = core::Plan::governing_state();
    std::thread worker([&] {
        t_op = op;
        t_name = name;
        debug_trace::use_state(trace_state);
        core::budget::set_thread_request(request);
        const core::Plan::OnWorker carried(plan);
        try {
            step();
        } catch (...) {
            error = std::current_exception();
        }
        t_op = nullptr;
        debug_trace::use_state(nullptr);
        std::lock_guard<std::mutex> lk(m);
        finished = true;
        cv.notify_all();
    });
    {
        std::unique_lock<std::mutex> lk(m);
        while (!cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return finished; })) {
            lk.unlock();
            watch(*op, Clock::now());
            lk.lock();
        }
    }
    worker.join();
    if (error) std::rethrow_exception(error);
    throw_if_stopped(&op->stop);
}

}  // namespace pycauset::core
