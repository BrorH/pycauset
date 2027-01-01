#include "pycauset/core/ParallelUtils.hpp"

#include "pycauset/core/MemoryPlan.hpp"

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#endif

#include <algorithm>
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
#ifdef _WIN32
// f(part) for each of the processor's parts of one kind (its cores, its caches).
template <typename F>
void each_processor_part(LOGICAL_PROCESSOR_RELATIONSHIP kind, const F& f) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(kind, nullptr, &len);
    std::vector<char> buf(len);
    if (!len || !GetLogicalProcessorInformationEx(kind, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &len)) return;
    for (DWORD off = 0; off < len;) {
        const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (e->Relationship == kind) f(*e);
        off += e->Size;
    }
}
#endif
size_t default_threads() {
    const size_t e = env_threads();
    return e ? e : affinity_cpus();
}
}  // namespace

std::atomic<size_t> ThreadPool::global_num_threads{default_threads()};

size_t physical_cores() {
    static const size_t cores = [] {
        const size_t logical = affinity_cpus();
        size_t n = 0;
#if defined(_WIN32)
        each_processor_part(RelationProcessorCore, [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX&) { ++n; });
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

size_t last_cache_bytes() {
    static const size_t bytes = [] {
        size_t most = 0;
#if defined(_WIN32)
        each_processor_part(RelationCache, [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX& e) { most = std::max<size_t>(most, e.Cache.CacheSize); });
#elif defined(__linux__)
        for (const int level : {_SC_LEVEL2_CACHE_SIZE, _SC_LEVEL3_CACHE_SIZE}) most = std::max(most, static_cast<size_t>(std::max(0L, sysconf(level))));
#elif defined(__APPLE__)
        for (const char* name : {"hw.l2cachesize", "hw.l3cachesize"}) {
            uint64_t v = 0;
            size_t sz = sizeof(v);
            if (sysctlbyname(name, &v, &sz, nullptr, 0) == 0) most = std::max<size_t>(most, v);
        }
#endif
        return most;
    }();
    return bytes;
}

// OpenBLAS's count: the budget, at most the physical cores, an explicit count too. Past them
// its workers oversubscribe the CPUs: qr at n = 1500 took 0.27 s on 4 threads of a 4-core VM,
// 3.2 s on 8 and 6.6 s on 16; on a 10-core / 20-thread CPU 0.19 s on 16 and 5.6 s on 19-20
// (`set_num_threads(get_num_threads())` fell off that cliff).
size_t blas_threads() {
    const size_t budget = ThreadPool::get_num_threads();
    return std::max<size_t>(1, std::min(budget, physical_cores()));
}

namespace {
thread_local bool t_is_pool_worker = false;
}

void ThreadPool::set_num_threads(size_t n) {
    if (n == 0) n = 1;
    global_num_threads.store(n);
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

ThreadPool::ThreadPool(size_t threads) {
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
                            [this]{ return !this->tasks.empty(); });

                        task = std::move(this->tasks.front());
                        this->tasks.pop();
                        this->queued.fetch_sub(1, std::memory_order_relaxed);
                    }

                    task();
                }
            }
        );
}

void ThreadPool::post(std::function<void()> task) {
    {
        std::unique_lock<std::mutex> lock(queue_mutex);

        tasks.emplace(std::move(task));
        queued.fetch_add(1, std::memory_order_release);
    }
    condition.notify_one();
}

namespace detail {
namespace {
using SteadyClock = std::chrono::steady_clock;

// A loop on the thread that calls it, in pieces with the check for Ctrl-C between them
// (core/LongRun.hpp), as the calling thread of the parallel loop does. Without it a long call on one
// thread could not be stopped. The first piece is one item, as in run_chunks (1/64 of the loop was 3 s of
// 1,920 items of 100 ms), and a piece grows while it is short of ~25 ms: a loop of microseconds reads the
// clock a few times, and items that cost more towards the end still make short pieces. A pool worker reads
// its loop's flag alone, no clock, kWorkerPieces times. The check comes before the first piece too: a routine that
// calls short loops one after another is asked at each. `report`: the loop's share goes to the progress line.
void on_this_thread(size_t start, size_t end, ChunkFn chunk, const void* ctx, bool report) {
    const bool worker = ThreadPool::on_worker_thread();
    const size_t range = end - start;
    constexpr size_t kWorkerPieces = 64;
    size_t piece = worker ? std::max<size_t>(1, range / kWorkerPieces) : 1;
    auto last = worker ? SteadyClock::time_point{} : SteadyClock::now();
    pycauset::core::LoopProgress progress(report ? range : 0, last);
    for (size_t at = start; at < end;) {
        progress.check_interrupt(at - start, last);
        const size_t stop = at + std::min(piece, end - at);
        chunk(ctx, at, stop);
        at = stop;
        if (worker || at == end) continue;
        const auto now = SteadyClock::now();
        if (now - last < std::chrono::milliseconds(6)) piece *= 4;
        else if (now - last > std::chrono::milliseconds(100)) piece = std::max<size_t>(1, piece / 4);
        last = now;
    }
}

// What the calling thread and the workers of one loop share. The workers hold it alive; `ctx`
// is the caller's and is only reached for a claimed chunk, which the caller waits for.
struct Shared {
    std::atomic<size_t> next;
    std::atomic<size_t> in_flight{0};  // threads between a claim attempt and its chunk's end
    std::atomic<size_t> done{0};       // items finished (progress)
    std::atomic<bool> failed{false};   // (the workers' check_interrupt reads it: LoopOnWorker)
    std::mutex error_mutex;
    std::exception_ptr error;
    size_t start, end, grain_size;
    ChunkFn chunk;
    const void* ctx;
    pycauset::core::Plan::State* plan = nullptr;  // the caller's governing plan, for the workers' chunks
};

// One loop for workers and the caller. Seq-cst: a worker that announces itself (in_flight)
// after the caller saw no worker in flight also sees every chunk claimed, or `failed`.
// `progress`: the calling thread's (it checks for Ctrl-C and reports); null for workers.
void run_chunks(Shared& st, pycauset::core::LoopProgress* progress) {
    for (;;) {
        // While memory is short and PyCauset is what grows, wait for the write-behind before
        // taking more work (core/WriteBehind.hpp: the machine stays usable under results larger
        // than RAM). The wait lasts as long as that holds; Ctrl-C ends it, which stops the loop as a
        // failed chunk would.
        if (pycauset::core::write_behind_throttled()) {
            try {
                pycauset::core::write_behind_wait();
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lock(st.error_mutex);
                    if (!st.error) st.error = std::current_exception();
                }
                st.failed.store(true);
                return;
            }
        }
        st.in_flight.fetch_add(1);
        if (st.failed.load()) {
            st.in_flight.fetch_sub(1);
            return;
        }
        const size_t chunk_start = st.next.fetch_add(st.grain_size);
        if (chunk_start >= st.end) {
            st.in_flight.fetch_sub(1);
            return;
        }
        const size_t chunk_end = std::min(st.end, chunk_start + st.grain_size);
        // A worker runs its claimed chunk under the caller's plan (the caller waits for it: in_flight).
        const pycauset::core::Plan::OnWorker carried(progress ? pycauset::core::Plan::governing_state() : st.plan);
        try {
            // In pieces that double while they take under 10 ms: between pieces a worker sees a
            // failed loop (Ctrl-C on the calling thread) and leaves its chunk, and the items done
            // count for the progress line. Items of very different cost (row i of a triangular
            // product costs (n - i)^2) made a chunk of the first rows run 12 s past Ctrl-C.
            size_t piece = 1;
            for (size_t a = chunk_start; a < chunk_end;) {
                if (st.failed.load(std::memory_order_relaxed)) break;
                const size_t b = std::min(chunk_end, a + piece);
                const auto t0 = SteadyClock::now();
                st.chunk(st.ctx, a, b);
                const auto t1 = SteadyClock::now();
                const size_t done = st.done.fetch_add(b - a) + (b - a);
                if (progress) progress->check_interrupt(done, t1);
                if (t1 - t0 < std::chrono::milliseconds(10)) piece *= 2;
                a = b;
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(st.error_mutex);
                if (!st.error) st.error = std::current_exception();
            }
            st.failed.store(true);
        }
        st.in_flight.fetch_sub(1);
    }
}
}  // namespace

// Loops handed to the pool's workers (more than one thread) so far: _pool_loops, a test that a
// call with microseconds of work runs inline, never waking the pool.
std::atomic<uint64_t> g_pool_loops{0};
uint64_t pool_loops() { return g_pool_loops.load(std::memory_order_relaxed); }

void few_on_this_thread(size_t start, size_t end, ChunkFn chunk, const void* ctx) {
    on_this_thread(start, end, chunk, ctx, false);
}

void parallel_for_chunks(size_t start, size_t end, size_t num_threads, ChunkFn chunk, const void* ctx) {
    pycauset::core::gil_audit_point("parallel loop");
    num_threads = std::min(num_threads, pycauset::core::Plan::side_by_side());  // (each part's buffers are in its claim)
    if (num_threads == 1 || ThreadPool::on_worker_thread()) {
        on_this_thread(start, end, chunk, ctx, true);
        return;
    }
    g_pool_loops.fetch_add(1, std::memory_order_relaxed);
    // Dynamic scheduling: chunks handed out by an atomic counter (a page fault in one chunk
    // does not stall the rest). The calling thread takes chunks too and waits only for chunks
    // in flight, not for every worker: a worker wakes ~25-35 us after the hand-off, and
    // waiting for all of them put that latency on every parallel loop (an n = 1024
    // element-wise op is 50-150 us). A worker that wakes once every chunk is claimed leaves
    // without calling `chunk`, so nothing touches the caller's stack after this returns
    // (`ctx` is the caller's function object, which usually captures its stack by reference).
    // ~16 chunks per thread: the calling thread checks for Ctrl-C and reports progress after
    // each of its chunks (core/LongRun.hpp), so a chunk is the latency of both (4 per thread
    // made a chunk ~13 s in C @ C at n = 200,000). A claim is one atomic add.
    const size_t range = end - start;
    auto shared = std::make_shared<Shared>();
    shared->next.store(start);
    shared->start = start;
    shared->end = end;
    shared->grain_size = std::max(size_t(1), range / (num_threads * 16));
    shared->chunk = chunk;
    shared->ctx = ctx;
    shared->plan = pycauset::core::Plan::governing_state();
    pycauset::core::LoopProgress progress(range);
    ThreadPool& pool = ThreadPool::instance();
    for (size_t i = 0; i + 1 < num_threads; ++i) pool.post([shared] {
        const pycauset::core::LoopOnWorker on(shared->failed);
        run_chunks(*shared, nullptr);
    });
    run_chunks(*shared, &progress);
    // Every chunk is claimed (or a chunk failed): wait for the ones still running elsewhere,
    // checking for Ctrl-C and reporting progress meanwhile (a worker's last chunk can be the
    // long one); after Ctrl-C the workers leave at their next piece.
    auto last_tick = SteadyClock::now();
    while (shared->in_flight.load() != 0) {
        std::this_thread::yield();
        const auto now = SteadyClock::now();
        if (now - last_tick < std::chrono::milliseconds(50) || shared->failed.load()) continue;
        last_tick = now;
        try {
            progress.check_interrupt(shared->done.load(), now);
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(shared->error_mutex);
                if (!shared->error) shared->error = std::current_exception();
            }
            shared->failed.store(true);
        }
    }
    if (shared->failed.load()) {
        std::lock_guard<std::mutex> lock(shared->error_mutex);
        std::rethrow_exception(shared->error);
    }
}
}  // namespace detail

} // namespace pycauset
