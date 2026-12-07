#pragma once
// Long calls: Ctrl-C and progress (maintainer, 2026-12-03).
//
// Every long kernel runs its work through ParallelFor, whose calling thread processes chunks
// too (on one thread: the loop itself, in 16 parts). After each of its chunks it calls `tick`,
// which at most every 100 ms
// - asks the registered poll function whether an interrupt is pending (the bindings register
//   one that checks Python's signals); if so it throws pycauset::interrupted, which stops the
//   other chunks through ParallelFor's error path and reaches Python as KeyboardInterrupt;
// - reports the loop's progress (the fraction of items done and an estimate of the time left)
//   to the registered progress function, once the loop has run for 5 seconds.
// The core library knows nothing of Python: both functions are set by the bindings (none in
// C++-only use). Values never depend on any of it. State in LongRun.cpp (one copy per process).

#include <chrono>
#include <cstddef>

namespace pycauset::core {

// True when an interrupt is pending (called on the thread that started the operation).
using InterruptPoll = bool (*)();
// fraction in [0, 1], seconds elapsed, estimated seconds left; `done` closes the report.
using ProgressReport = void (*)(double fraction, double elapsed_s, double remaining_s, bool done);

void set_interrupt_poll(InterruptPoll poll);
void set_progress_report(ProgressReport report);
// Seconds a loop runs before it reports progress (default 5; tests lower it).
void set_progress_after(double seconds);

// ParallelFor's calling thread, after one of its chunks, at time `now`: `done` of `total` items
// finished, the loop started at `started`. Rate-limited; throws pycauset::interrupted on a
// pending interrupt. `reported` is the loop's own flag: set once a progress line was shown.
void long_run_tick(std::chrono::steady_clock::time_point now, size_t done, size_t total,
                   std::chrono::steady_clock::time_point started, bool& reported);
// Throws pycauset::interrupted when an interrupt is pending (on the thread that started the
// operation: waits that may last, such as the memory pause, call it every ~200 ms).
void long_run_check_interrupt();
// At the end of a loop that reported progress: closes the report.
void long_run_finish(std::chrono::steady_clock::time_point started);

}  // namespace pycauset::core
