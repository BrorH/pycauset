// Fork and exit safety of the engine's BLAS calls (Blas.hpp's BlasCall).
//
// OpenBLAS stops its worker threads in two places: in a pthread_atfork "prepare" handler
// (before every fork) and in its library destructor (at exit). Either one, while another
// thread of the process is inside a threaded BLAS call, leaves that call waiting for workers
// that are gone: after os.fork() the calling thread spun forever in exec_blas_async (NumPy's
// OpenBLAS does the same: np.linalg.solve in a thread, fork in another, 5 of 6 runs hang), and
// at exit the destructor joined a worker still serving a daemon thread's dgemm (1 run in 3).
//
// So every BLAS call marks its thread busy (one flag per thread: no shared counter, whose cache
// line the parallel kernels' short calls would fight over), and before a fork, and at exit
// before OpenBLAS's destructor, the engine waits until no thread is busy and holds new calls:
// until the fork is done, or for good at exit (the thread that exits may still call BLAS).
// Windows has no fork, and its exit ends the other threads before any library is unloaded.
//
// The process-wide BLAS thread count (set_num_threads, init_thread_budget) is set here too, and
// the turn that factorizations and products from several Python threads take (BlasTurn).
#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/ParallelUtils.hpp"

#include <condition_variable>
#include <mutex>

namespace pycauset {
namespace {
// One engine call at a time on the BLAS budget (BlasTurn, ParallelUtils.hpp). OpenBLAS's count is
// process-wide and its sums are split by it (?gemv, ?getrf, ?gelsd), so a count that followed the
// calls running at once would make a call's bits depend on the other threads' timing; it stays
// the budget, and calls that would take it at once take turns instead. The turn is a flag under a
// short-held mutex, not a mutex held for the call: a fork's child makes a fresh one (the threads
// that held or waited for the parent's are gone), and a thread already in its turn (a Python
// signal handler run inside a long call's interrupt poll) runs its nested calls in that turn.
struct Turn {
    std::mutex m;
    std::condition_variable cv;
    bool busy = false;
};
Turn* g_turn = new Turn;  // (never freed: a fork's child replaces it, and exit may still use it)
thread_local int t_turn_depth = 0;
// Below this work (rows x cols x min(rows, cols), about a 256 x 256 factorization: a millisecond)
// a call takes no turn: it would wait behind a long one for longer than it runs (review of PR 598:
// a 120 x 120 det beside three eigvals of 1,500 waited up to 1.7 s). It runs at once; its bits
// are the same either way (the count never changes), only the cores are briefly shared.
constexpr double kTurnFromWork = double(1u << 24);
}  // namespace

// On a budget of one thread the calls cannot take each other's threads: no turn, they run at once.
BlasTurn::BlasTurn(double work) : held_(blas_threads() > 1 && work >= kTurnFromWork && t_turn_depth == 0) {
    if (!held_) return;
    Turn& t = *g_turn;
    std::unique_lock<std::mutex> lock(t.m);
    t.cv.wait(lock, [&] { return !t.busy; });
    t.busy = true;
    t_turn_depth = 1;
}
BlasTurn::~BlasTurn() {
    if (!held_) return;
    t_turn_depth = 0;
    Turn& t = *g_turn;
    {
        std::lock_guard<std::mutex> lock(t.m);
        t.busy = false;
    }
    t.cv.notify_one();
}

#ifndef _WIN32
// The fork's child: only the forking thread is left, so its turn (if it is inside a call) is the
// only one, and nobody waits.
void reset_turn_after_fork() {
    Turn* fresh = new Turn;
    fresh->busy = t_turn_depth > 0;
    g_turn = fresh;
}
#endif
}  // namespace pycauset

#ifndef _WIN32
#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace pycauset {
namespace {

struct BusyFlag {
    std::atomic<int> busy{0};
};

std::mutex g_registry_mutex;  // the flags; held across a fork (prepare to parent / child)
std::vector<BusyFlag*>& registry() {
    static auto* flags = new std::vector<BusyFlag*>();  // never destroyed: used at exit
    return *flags;
}

// 0: calls run; 1: a fork is in progress; 2: the process is exiting.
std::atomic<int> g_hold{0};
thread_local bool t_exiting_thread = false;

struct ThreadFlag {
    BusyFlag flag;
    ThreadFlag() {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        registry().push_back(&flag);
    }
    ~ThreadFlag() {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        auto& r = registry();
        r.erase(std::remove(r.begin(), r.end(), &flag), r.end());
    }
};
thread_local ThreadFlag t_flag;

// Every registered thread out of BLAS (the registry mutex held by the caller). A busy thread
// is inside one BLAS call, which ends by itself.
void wait_until_idle() {
    for (BusyFlag* f : registry())
        while (f->busy.load(std::memory_order_seq_cst) != 0) std::this_thread::yield();
}

// The turn is not taken here: its holder may be waiting for the GIL this thread holds (its
// interrupt poll), and the BLAS hold below already waits only for calls in flight.
void before_fork() {
    g_registry_mutex.lock();
    g_hold.store(1, std::memory_order_seq_cst);
    wait_until_idle();
}
void after_fork() {  // parent and child: the forking thread holds the mutex in both
    g_hold.store(0, std::memory_order_seq_cst);
    g_registry_mutex.unlock();
}
void after_fork_child() {
    reset_turn_after_fork();
    after_fork();
}
void at_exit() {
    t_exiting_thread = true;
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    g_hold.store(2, std::memory_order_seq_cst);
    wait_until_idle();
}

}  // namespace

void blas_call_begin() {
    BusyFlag& f = t_flag.flag;
    for (;;) {
        // The flag before the hold, the forking / exiting thread the hold before the flags
        // (both sequentially consistent): one of the two sees the other.
        f.busy.store(1, std::memory_order_seq_cst);
        const int hold = g_hold.load(std::memory_order_seq_cst);
        if (hold == 0 || (hold == 2 && t_exiting_thread)) return;
        f.busy.store(0, std::memory_order_seq_cst);
        while (g_hold.load(std::memory_order_seq_cst) == 1) std::this_thread::sleep_for(std::chrono::microseconds(50));
        while (g_hold.load(std::memory_order_seq_cst) == 2 && !t_exiting_thread)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));  // exiting: until the process ends
    }
}

void blas_call_end() { t_flag.flag.busy.store(0, std::memory_order_release); }

void install_blas_guard() {
    // Registered after OpenBLAS's own handler (its constructor ran when the library loaded):
    // a prepare handler registered later runs first, and atexit handlers run before the
    // libraries' destructors.
    static std::once_flag once;
    std::call_once(once, [] {
        pthread_atfork(before_fork, after_fork, after_fork_child);
        std::atexit(at_exit);
    });
}

}  // namespace pycauset
#else
namespace pycauset {
void install_blas_guard() {}
}  // namespace pycauset
#endif

namespace pycauset {

void set_num_threads(size_t n) {
    ThreadPool::set_num_threads(n);
    openblas_set_num_threads(static_cast<int>(blas_threads()));
}

void init_thread_budget() {
    // One count for every BLAS call, set here and by set_num_threads only:
    // the budget (OPENBLAS_NUM_THREADS / OMP_NUM_THREADS, else the CPUs this process may
    // use), as NumPy's OpenBLAS uses. The count is never changed around a call: a process-wide
    // setting changed while other Python threads (the GIL is released) are inside OpenBLAS is
    // not supported by OpenBLAS.
    // At most the physical cores (blas_threads, ParallelUtils.hpp).
    openblas_set_num_threads(static_cast<int>(blas_threads()));
}

}  // namespace pycauset
