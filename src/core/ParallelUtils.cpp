#include "pycauset/core/ParallelUtils.hpp"

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#endif

#include <chrono>
#include <cstdlib>

#include <fstream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sched.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace pycauset {

namespace {
size_t env_threads() {
    for (const char* name : {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"}) {
        if (const char* v = std::getenv(name)) {
            char* end = nullptr;
            const long n = std::strtol(v, &end, 10);
            if (end != v && n > 0) return static_cast<size_t>(n);
        }
    }
    return 0;
}
size_t affinity_cpus() {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        const int c = CPU_COUNT(&set);
        if (c > 0) return static_cast<size_t>(c);
    }
#endif
    const unsigned h = std::thread::hardware_concurrency();
    return h ? h : 1;
}
size_t default_threads() {
    const size_t e = env_threads();
    return e ? e : affinity_cpus();
}
std::atomic<bool> g_threads_limited{env_threads() != 0};
}  // namespace

std::atomic<size_t> ThreadPool::global_num_threads{default_threads()};

size_t physical_cores() {
    static const size_t cores = [] {
        const size_t logical = affinity_cpus();
        size_t n = 0;
#if defined(_WIN32)
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        std::vector<char> buf(len);
        auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
        if (len && GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) {
            for (DWORD off = 0; off < len;) {
                auto* e = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (e->Relationship == RelationProcessorCore) ++n;
                off += e->Size;
            }
        }
#elif defined(__linux__)
        // (package, core) of every CPU in the affinity mask, from sysfs.
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) == 0) {
            std::set<std::pair<long, long>> seen;
            bool ok = true;
            for (int c = 0; c < CPU_SETSIZE && ok; ++c) {
                if (!CPU_ISSET(c, &set)) continue;
                const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
                long core = -1, pkg = -1;
                std::ifstream(base + "core_id") >> core;
                std::ifstream(base + "physical_package_id") >> pkg;
                if (core < 0 || pkg < 0) ok = false;
                else seen.insert({pkg, core});
            }
            if (ok) n = seen.size();
        }
#elif defined(__APPLE__)
        int v = 0;
        size_t sz = sizeof(v);
        if (sysctlbyname("hw.physicalcpu", &v, &sz, nullptr, 0) == 0 && v > 0) n = static_cast<size_t>(v);
#endif
        if (n == 0 || n > logical) n = logical;
        return n;
    }();
    return cores;
}

size_t blas_threads() {
    const size_t budget = ThreadPool::get_num_threads();
    if (ThreadPool::threads_limited()) return budget;
    return std::max<size_t>(1, std::min(budget, physical_cores()));
}

namespace {
thread_local bool t_is_pool_worker = false;
}

void ThreadPool::set_num_threads(size_t n) {
    if (n == 0) n = 1;
    global_num_threads.store(n);
    g_threads_limited.store(true);
}

bool ThreadPool::threads_limited() {
    return g_threads_limited.load();
}

size_t ThreadPool::get_num_threads() {
    return global_num_threads.load();
}

bool ThreadPool::on_worker_thread() {
    return t_is_pool_worker;
}

namespace {
long current_pid() {
#ifdef _WIN32
    return static_cast<long>(_getpid());
#else
    return static_cast<long>(getpid());
#endif
}
std::atomic<ThreadPool*> g_pool{nullptr};
std::atomic<long> g_pool_pid{0};
std::mutex g_pool_mu;
}  // namespace

ThreadPool& ThreadPool::instance() {
    // One pool per process. A forked child (multiprocessing's fork start method) inherits the
    // pool object but not its worker threads: tasks queued there never ran and the first
    // parallel kernel waited forever. The pool records the pid that built it;
    // in a child a new pool is built, and the parent's is abandoned (its std::thread objects
    // cannot be joined or destroyed there). The pool is never destroyed: at exit its idle
    // workers end with the process.
    const long pid = current_pid();
    ThreadPool* pool = g_pool.load(std::memory_order_acquire);
    if (pool != nullptr && g_pool_pid.load(std::memory_order_acquire) == pid) return *pool;
    std::lock_guard<std::mutex> lock(g_pool_mu);
    pool = g_pool.load(std::memory_order_acquire);
    if (pool == nullptr || g_pool_pid.load(std::memory_order_acquire) != pid) {
        pool = new ThreadPool();
        g_pool_pid.store(pid, std::memory_order_release);
        g_pool.store(pool, std::memory_order_release);
    }
    return *pool;
}

namespace {
// A pause hint for spin loops (the core runs its sibling hyperthread meanwhile).
inline void cpu_relax() {
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
    asm volatile("yield");
#endif
}

// How long an idle worker looks for new work before it sleeps. Waking a sleeping worker takes
// ~25-35 us, the whole of a parallel loop at n = 1024 (50-150 us): a loop that follows another
// (an iterative solver's next product, element-wise steps in a row) found the workers asleep
// and ran mostly on the calling thread. OpenBLAS's and OpenMP's workers spin the same way.
constexpr auto kIdleSpin = std::chrono::microseconds(200);
}  // namespace

ThreadPool::ThreadPool(size_t threads) : stop(false) {
    // Ensure at least one thread
    if (threads == 0) threads = 1;

    for(size_t i = 0; i < threads; ++i)
        workers.emplace_back(
            [this] {
                t_is_pool_worker = true;
                for(;;) {
                    std::function<void()> task;
                    if (this->queued.load(std::memory_order_acquire) == 0) {
                        const auto until = std::chrono::steady_clock::now() + kIdleSpin;
                        for (unsigned k = 1; this->queued.load(std::memory_order_acquire) == 0; ++k) {
                            cpu_relax();
                            if (k % 64 == 0 && std::chrono::steady_clock::now() >= until) break;
                        }
                    }
                    {
                        std::unique_lock<std::mutex> lock(this->queue_mutex);
                        this->condition.wait(lock,
                            [this]{ return this->stop || !this->tasks.empty(); });
                        
                        if(this->stop && this->tasks.empty())
                            return;
                        
                        task = std::move(this->tasks.front());
                        this->tasks.pop();
                        this->queued.fetch_sub(1, std::memory_order_relaxed);
                    }

                    task();
                }
            }
        );
}

ThreadPool::~ThreadPool() {
    {
        std::unique_lock<std::mutex> lock(queue_mutex);
        stop = true;
    }
    condition.notify_all();
    for(std::thread &worker: workers)
        worker.join();
}

} // namespace pycauset
