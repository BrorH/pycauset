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
// The process-wide BLAS thread count (set_num_threads, init_thread_budget, SharedBudget) is set
// here too.
#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/ParallelUtils.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>

namespace pycauset {
namespace {
// The engine calls running with the GIL released (SharedBudget) and the count OpenBLAS was given.
std::atomic<size_t> g_calls{0};
std::atomic<int> g_blas_count{0};
std::mutex g_count_mutex;

// OpenBLAS's count for the calls running now: the budget shared among them. Setting it while
// other threads are inside OpenBLAS is a store to its blas_cpu_number and no more, for every
// count from 1 to the one it started with (goto_set_num_threads in driver/others/blas_server.c
// and blas_server_win32.c, 0.3.30-0.3.34; NO_AFFINITY in scipy-openblas's builds): a call reads
// it once, when it starts, and its workers and their buffers exist from the start. So a call in
// flight keeps the threads it began with and the next one takes the new count.
// The library's own symbol (Blas.hpp: scipy_ + name + 64_), not its wrapper: setting the count is
// no BLAS call, and it must not wait while a fork or the exit holds the calls (below).
void set_blas_count(int n) {
    scipy_openblas_set_num_threads64_(n);
    g_blas_count.store(n, std::memory_order_release);
}

void share_budget() {
    const size_t calls = std::max<size_t>(1, g_calls.load(std::memory_order_acquire));
    const int want = static_cast<int>(std::max<size_t>(1, blas_threads() / calls));
    if (g_blas_count.load(std::memory_order_acquire) == want) return;
    std::lock_guard<std::mutex> lock(g_count_mutex);
    const size_t now = std::max<size_t>(1, g_calls.load(std::memory_order_acquire));
    const int count = static_cast<int>(std::max<size_t>(1, blas_threads() / now));
    if (g_blas_count.load(std::memory_order_relaxed) == count) return;
    set_blas_count(count);
}
}  // namespace

SharedBudget::SharedBudget() {
    g_calls.fetch_add(1, std::memory_order_acq_rel);
    share_budget();
}
SharedBudget::~SharedBudget() {
    g_calls.fetch_sub(1, std::memory_order_acq_rel);
    share_budget();
}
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

// OpenBLAS restarts its workers in the child with the count it has at the fork: the whole budget
// (one shared among calls in flight in the parent would stay, those calls are not in the child).
void before_fork() {
    g_registry_mutex.lock();
    g_hold.store(1, std::memory_order_seq_cst);
    wait_until_idle();
    g_count_mutex.lock();
    set_blas_count(static_cast<int>(blas_threads()));
}
void after_fork_parent() {  // the forking thread holds both mutexes in the parent and the child
    g_count_mutex.unlock();
    share_budget();
    g_hold.store(0, std::memory_order_seq_cst);
    g_registry_mutex.unlock();
}
void after_fork_child() {
    g_calls.store(0);
    g_count_mutex.unlock();
    g_hold.store(0, std::memory_order_seq_cst);
    g_registry_mutex.unlock();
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
        pthread_atfork(before_fork, after_fork_parent, after_fork_child);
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
    share_budget();
}

void init_thread_budget() {
    // The budget (OPENBLAS_NUM_THREADS / OMP_NUM_THREADS, else the CPUs this process may use), as
    // NumPy's OpenBLAS uses, at most the physical cores (blas_threads, ParallelUtils.hpp); shared
    // by the calls running at once (SharedBudget).
    share_budget();
}

}  // namespace pycauset
