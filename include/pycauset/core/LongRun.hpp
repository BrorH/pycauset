#pragma once
// Long calls: Ctrl-C and the progress bar (maintainer, 2026-12-03; every operation, 2026-12-08).
//
// An operation is one call from Python (a function, an operator, a method), named by the
// bindings or the Python layer (OperationName: "eigenvalues", "matrix product"). The bindings run
// its engine work through run_watched: the work on a thread of its own, the calling thread
// watching it. Every 100 ms the watcher asks the registered poll function whether Ctrl-C is
// pending (the bindings check Python's signals); if so it raises the operation's stop flag and
// shows a notice. The engine's loops check that flag between their pieces (ParallelFor's chunks,
// long_run_check_interrupt in other loops) and throw pycauset::interrupted, which reaches Python
// as KeyboardInterrupt; a blocking BLAS / LAPACK call ends its step first. From 5 s on the
// watcher draws one progress line (the registered report function), twice a second: the
// operation's name, a bar, the time spent and the time left. The fraction comes from the loop
// running now (ParallelFor reports it) or from a blocking step's estimate
// (begin_blocking_step); with neither, the line shows the time spent alone. The line is erased
// when the operation ends. Calls on threads outside an operation (C++-only use) keep the older
// direct path: the loop's thread polls and reports itself.
// The core library knows nothing of Python: the poll, report and notice functions are set by
// the bindings (none in C++-only use). Values never depend on any of it. State in LongRun.cpp.

#include <chrono>
#include <cstddef>
#include <functional>

namespace pycauset::core {

// True when an interrupt is pending (called on the thread that started the operation).
using InterruptPoll = bool (*)();
// One progress line: `name` (never null), `fraction` in [0, 1] or < 0 when unknown, seconds
// spent, estimated seconds left (< 0 when unknown); `done` erases the line.
using ProgressReport = void (*)(const char* name, double fraction, double elapsed_s, double remaining_s, bool done);
// One line of its own (a notice during a long call).
using NoticeReport = void (*)(const char* text);

void set_interrupt_poll(InterruptPoll poll);
void set_progress_report(ProgressReport report);
void set_notice_report(NoticeReport report);
// Seconds an operation runs before its progress line shows (default 5; tests lower it).
void set_progress_after(double seconds);

// Names the operation a progress line reports, on this thread, for as long as it lives; the
// outermost name stays (an operation's inner calls do not rename it). `name` must outlive it.
class OperationName {
public:
    explicit OperationName(const char* name) noexcept;
    ~OperationName();
    OperationName(const OperationName&) = delete;
    OperationName& operator=(const OperationName&) = delete;

private:
    const char* previous_;
};
const char* operation_name();  // this thread's, or nullptr

// Runs `work` as a watched operation (above): on a thread of its own, the calling thread polling
// for Ctrl-C and drawing the progress line. Its exception is rethrown here; after Ctrl-C,
// pycauset::interrupted (once the work has stopped). Inside an operation already (on its worker
// thread) it runs `work` inline.
void run_watched(const std::function<void()>& work);
// True on a thread doing an operation's work.
bool in_watched_operation();

// A blocking step (one BLAS / LAPACK call) of about `seconds` starts on this thread: the progress
// line's fraction and time left come from it until a loop reports again; a Ctrl-C notice says
// the step ends first.
// `checks_ctrl_c`: the step itself stops at Ctrl-C (it checks between its own BLAS calls): the
// notice then says only that the operation stops.
void begin_blocking_step(double seconds, bool checks_ctrl_c = false);

// An operation whose overall progress its own algorithm knows (an iterative solver: its passes
// are many loops, each of which would draw the bar from 0 to 100%). While one lives on the
// operation's thread, the loops inside no longer set the line's fraction; report_progress does
// (< 0, the start: unknown, the line shows the time spent alone). No effect outside an
// operation, or inside another OwnProgress.
class OwnProgress {
public:
    OwnProgress() noexcept;
    ~OwnProgress();
    OwnProgress(const OwnProgress&) = delete;
    OwnProgress& operator=(const OwnProgress&) = delete;

private:
    bool active_ = false;
};
// The overall fraction done, in [0, 1), of the operation an OwnProgress on this thread holds.
void report_progress(double fraction);

// ParallelFor's calling thread, after one of its chunks, at time `now`: `done` of `total` items
// finished, the loop started at `started`. Throws pycauset::interrupted after Ctrl-C. Outside an
// operation: rate-limited, polls and reports itself; `reported` is the loop's own flag.
void long_run_tick(std::chrono::steady_clock::time_point now, size_t done, size_t total,
                   std::chrono::steady_clock::time_point started, bool& reported);
// Throws pycauset::interrupted after Ctrl-C (loops outside ParallelFor call it between their
// pieces; waits that may last, such as the memory pause, every ~200 ms).
void long_run_check_interrupt();
// At the end of a loop that reported progress (outside an operation): closes the report.
void long_run_finish(std::chrono::steady_clock::time_point started);

// One blocking call of about `estimate_s` as a step of the current operation (run_watched when
// there is none). Kept for the eigensolvers' call sites.
void long_call(const char* what, double estimate_s, const std::function<void()>& work);
// Bindings run an engine call watched only from this many operand elements on (default 2^18:
// smaller calls take milliseconds, and a thread costs ~30 us); tests set 0.
void set_watch_from_elements(double elements);
double watch_from_elements();

}  // namespace pycauset::core
