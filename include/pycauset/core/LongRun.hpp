#pragma once
// Long calls: Ctrl-C and the progress bar.
//
// An operation is one call from Python (a function, an operator, a method), named by the
// bindings or the Python layer (OperationName: "eigenvalues", "matrix product"). The bindings run
// its engine work through run_watched, on the calling thread: no thread is started for it. That
// thread watches its own operation between pieces of the work, in one function, check_interrupt:
// the pool's loops call it between their pieces on every path (ParallelUtils.cpp) and the stored
// rows' walks before each piece (StoredRows). Every 100 ms it asks the registered poll function
// whether Ctrl-C is pending (the bindings check Python's signals); if so it raises the operation's
// stop flag, shows a notice and throws pycauset::interrupted, which reaches Python as
// KeyboardInterrupt. On a pool worker the same function reads its loop's flag, raised when the
// calling thread (or any chunk) threw. The promise: a call says it is stopping within 1 s of Ctrl-C
// (the calling thread's own pieces are shorter than that) and has stopped within 5 s (a worker's
// are). A blocking BLAS / LAPACK call has no pieces: a step estimated at half a
// second or more runs on a thread of its own (run_step_watched, through cpu::blocking) while the
// calling thread watches, and ends its step first. From 5 s on the watcher draws one progress
// line (the registered report function), twice a second: the operation's name, a bar, the time
// spent and the time left. The fraction comes from the loop running now (ParallelFor reports it)
// or from a blocking step's estimate (begin_blocking_step); with neither, the line shows the time
// spent alone. The line is erased when the operation ends. Outside an operation (a call below the
// watch threshold, C++-only use) the loop's thread polls and reports itself.
// The core library knows nothing of Python: the poll, report and notice functions are set by
// the bindings (none in C++-only use). Values never depend on any of it. State in LongRun.cpp.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace pycauset_bindings {
std::string build_notice_text(uint64_t n, uint64_t bytes, const char* from);
void gil_probe(const char* where);
struct PlanRecords;
}

namespace pycauset::core {
class Plan;
[[noreturn]] void refuse_claim(uint64_t bytes);  // MemoryPlan.cpp
[[noreturn]] void refuse_uint64_past_int64();   // PromotionResolver.cpp

// True when an interrupt is pending (called on the thread that started the operation).
using InterruptPoll = bool (*)();
// One progress line: `name` (never null; with its phase, "save: writing"), `fraction` in [0, 1]
// or < 0 when unknown, seconds spent, estimated seconds left: -1 while there is no estimate yet,
// -2 when there will be none (an iterative solve without one, several loops in one phase);
// `done` erases the line.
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
// The key to the running operation's name: only its friends make one, and they refuse, trace or
// report a call. A routine or a shared piece cannot ask which operation runs it, so no path can
// depend on it (the path rule); a shared entry takes no operation's name either.
class NameKey {
    NameKey() {}
    friend class Plan;                                       // the plan's refusals, trace and I/O check
    friend void refuse_claim(uint64_t bytes);                 // a claim past the room
    friend void refuse_uint64_past_int64();                  // a value past its dtype
    friend std::string pycauset_bindings::build_notice_text(uint64_t n, uint64_t bytes, const char* from);
    friend void pycauset_bindings::gil_probe(const char* where);  // the GIL audit
    friend struct pycauset_bindings::PlanRecords;             // a finished plan's records, for the tests
};
const char* operation_name(NameKey);  // this thread's, or nullptr
// Called on the calling thread when its outermost operation name ends (the bindings: notices
// raised on the thread pool during the operation become Python warnings). Must not throw.
using OperationEndHook = void (*)();
void set_operation_end_hook(OperationEndHook hook);

// The phase of the operation a progress line names after it ("save: computing a lazy result",
// "save: writing", "load: verifying"), for as long as it lives: one Python call is often several
// engine calls or stages, each drawing its own bar, and a bar starting again under the same name
// read as a bug. Inside an operation's work (its threads) it renames the running
// operation's phase; before one (the calling thread) the next operation starts with it. The
// innermost phase shows. `phase` must outlive it.
class OperationPhase {
public:
    explicit OperationPhase(const char* phase) noexcept;
    ~OperationPhase();
    OperationPhase(const OperationPhase&) = delete;
    OperationPhase& operator=(const OperationPhase&) = delete;

private:
    const char* previous_ = nullptr;
    bool on_operation_ = false;
};

// Runs `work` as a watched operation (above), on this thread. After Ctrl-C it throws
// pycauset::interrupted (the work's own throw, or here once the work has returned). Inside an
// operation already it runs `work` as it is.
void run_watched(const std::function<void()>& work);
// One blocking step of the running operation on a thread of its own, this thread watching it
// (Ctrl-C's notice, the progress line); its exception is rethrown here, and after Ctrl-C
// pycauset::interrupted once it has ended. Outside an operation, or on a thread that does not
// watch it, it runs `step` as it is.
void run_step_watched(const std::function<void()>& step);
// True on a thread doing an operation's work.
bool in_watched_operation();

// The one check for Ctrl-C, on any thread: throws pycauset::interrupted when the work is to stop.
// The calling thread asks Python (at most every 100 ms: a call costs a clock read, or none with `now`
// given); a pool worker reads its loop's flag. Called by the pool's loops and the stored rows' walks,
// and inside one item where an item can last (a worker's over 5 s, the calling thread's over 1 s).
void check_interrupt();
void check_interrupt(std::chrono::steady_clock::time_point now);
// Whether check_interrupt has something to look at on this thread besides Python itself: it does an
// operation's work, or a parallel loop's. (False: a call of microseconds, whose small loops do not check.)
bool interruptible();

// While one lives on the calling thread no loop it starts stops at Ctrl-C: for a step that changes stored values in
// their place and leaves wrong ones if it ends half way (fold_view). The operation stops once it has ended.
class Unbroken {
public:
    Unbroken() noexcept;
    ~Unbroken();
    Unbroken(const Unbroken&) = delete;
    Unbroken& operator=(const Unbroken&) = delete;
};

// The pool's worker runs a loop's chunks while one lives: `stopped` is the loop's flag, raised when it
// failed or was interrupted.
class LoopOnWorker {
public:
    explicit LoopOnWorker(const std::atomic<bool>& stopped) noexcept;
    ~LoopOnWorker();
    LoopOnWorker(const LoopOnWorker&) = delete;
    LoopOnWorker& operator=(const LoopOnWorker&) = delete;
};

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
// The same in units of work: `done` of a forecast `total` (an iterative solver's block products
// done, and done plus those its convergence trend says are left). The bar shows done / total,
// never going back; the time left is the units' recent rate over the units left (TimeLeft.hpp).
void report_work(double done, double total);
// The OwnProgress on this thread will report: until it does, the line says "estimating time
// left..." rather than "time left unknown".
void expect_progress();

// A long loop's share of the progress line, held by the thread that runs it. After each piece,
// check_interrupt(done) checks for Ctrl-C and says that `done` of the `total` items are finished; it also
// waits while memory is short (the write-behind's pause). Outside an operation the loop draws its own line,
// erased here at the end.
class LoopProgress {
public:
    using Clock = std::chrono::steady_clock;
    explicit LoopProgress(size_t total, Clock::time_point started = Clock::now()) noexcept : total_(total), started_(started) {}
    ~LoopProgress();
    LoopProgress(const LoopProgress&) = delete;
    LoopProgress& operator=(const LoopProgress&) = delete;
    void check_interrupt(size_t done, Clock::time_point now = Clock::now());

private:
    const size_t total_;
    const Clock::time_point started_;
    bool drawn_ = false;
};

// The GIL audit (tests, bug catalog 632): every engine call that does real work releases the GIL
// and runs watched (the bindings' one adapter, without_gil / watched). A
// binding that forgot it held the GIL, and Ctrl-C and the progress line, for the whole call
// (`A.copy()`, `A == B`, `v @ C`, `fill`, `outer`, `flip`: seconds past the memory). While the
// audit is on, the points where work fans out (a parallel loop on the pool, a large copy, a
// blocking step) call the bindings' probe, which records the Python caller when this thread
// holds the GIL. Off: one relaxed load per point.
using GilProbe = void (*)(const char* where);
void set_gil_probe(GilProbe probe);
void set_gil_audit(bool on);
void gil_audit_point(const char* where);

// Bindings release the GIL and watch an engine call only from this many operand elements on
// (default 2^18: smaller calls take less than the release and re-acquire); tests set 0.
void set_watch_from_elements(double elements);
double watch_from_elements();

}  // namespace pycauset::core
