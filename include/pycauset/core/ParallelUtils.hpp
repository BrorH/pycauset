#pragma once
#include "pycauset/core/LongRun.hpp"
#include <chrono>
#include "pycauset/core/WriteBehind.hpp"

#include <vector>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>

namespace pycauset {

class ThreadPool {
public:
    // Singleton access
    static ThreadPool& instance();

    // Delete copy/move
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Enqueue a task
    template<class F, class... Args>
    auto enqueue(F&& f, Args&&... args) 
        -> std::future<typename std::invoke_result<F, Args...>::type>;

    // Destructor
    ~ThreadPool();

    // Global concurrency control. The default is OPENBLAS_NUM_THREADS / OMP_NUM_THREADS when
    // set, else the CPUs this process may run on (the affinity mask, not the host's count).
    static void set_num_threads(size_t n);
    static size_t get_num_threads();
    // True once the user limited threads (set_num_threads, or one of those variables).
    static bool threads_limited();

    // True on threads owned by the pool. Parallel helpers called from a worker run
    // inline instead of enqueueing: a worker blocking on tasks queued behind it can
    // deadlock a fixed-size pool (nested ParallelFor).
    static bool on_worker_thread();

private:
    // Private constructor for Singleton
    ThreadPool(size_t threads = std::thread::hardware_concurrency());

    // Worker threads
    std::vector<std::thread> workers;
    
    // Task queue
    std::queue<std::function<void()>> tasks;
    
    // Synchronization
    std::mutex queue_mutex;
    std::condition_variable condition;
    bool stop;
    // Tasks queued and not yet taken: an idle worker spins on it briefly before sleeping.
    std::atomic<size_t> queued{0};
    
    // Concurrency setting (read concurrently by every ParallelFor caller)
    static std::atomic<size_t> global_num_threads;
};

// One thread budget: pycauset.set_num_threads caps the pool and OpenBLAS
// (products, every LAPACK kernel). Defined with the BLAS kernels (CpuMatmul.cpp).
void set_num_threads(size_t n);
// Called once when the extension loads: OpenBLAS gets blas_threads() (one count for every call).
void init_thread_budget();
// Physical cores among the CPUs this process may run on (hyperthread siblings counted once);
// the logical count where the topology cannot be read.
size_t physical_cores();
// OpenBLAS's thread count: the budget when the user set one (set_num_threads, the environment
// variables), else the budget capped at the physical cores. The engine's own kernels use every
// logical CPU (path counts, reductions gain from them); OpenBLAS's GEMM and LAPACK do not, and
// LAPACK slows down past them (the Windows run: solve / det at n = 1024 3x slower on 20 threads
// of a 10-core CPU than on 6, GEMM 8-23%), as Intel MKL defaults to physical cores too.
size_t blas_threads();

// Template implementation must be in header
template<class F, class... Args>
auto ThreadPool::enqueue(F&& f, Args&&... args) 
    -> std::future<typename std::invoke_result<F, Args...>::type>
{
    using return_type = typename std::invoke_result<F, Args...>::type;

    auto task = std::make_shared<std::packaged_task<return_type()>>(
        std::bind(std::forward<F>(f), std::forward<Args>(args)...)
    );
        
    std::future<return_type> res = task->get_future();
    {
        std::unique_lock<std::mutex> lock(queue_mutex);

        // Don't allow enqueueing after stopping
        if(stop)
            throw std::runtime_error("enqueue on stopped ThreadPool");

        tasks.emplace([task](){ (*task)(); });
        queued.fetch_add(1, std::memory_order_release);
    }
    condition.notify_one();
    return res;
}

// func(begin, end) over [start, end) in blocks of `block`, in parallel: for kernels that
// write their own inner loop. A per-element lambda reaches its pointers through captured
// references; for char-typed elements (int8 / uint8 / bool) every store may alias those, so
// such loops do not vectorize. Inside func, copy the pointers to __restrict locals.
template <typename Func>
void ParallelForRange(size_t start, size_t end, Func func, size_t block = size_t{1} << 14);

// ParallelFor Helper
// Executes func(i) for i in [start, end) in parallel
template<typename Func>
void ParallelFor(size_t start, size_t end, Func func) {
    size_t range = end - start;
    if (range == 0) return;

    size_t num_threads = ThreadPool::get_num_threads();
    if (num_threads == 0) num_threads = 1;

    // Run sequentially if the range is small, one thread was requested, or we are
    // already inside a pool worker (nested parallelism would deadlock the pool). "Small":
    // fewer than 32 items; handing a 4-row loop to the pool cost more (futures, a mutex, a
    // wake-up per worker: ~10-20 us) than the work. Callers that loop over
    // heavy items in small numbers block them coarser (rows, not elements).
    constexpr size_t kMinParallelRange = 32;
    if (range < std::max(num_threads, kMinParallelRange) || ThreadPool::on_worker_thread()) {
        for (size_t i = start; i < end; ++i) {
            func(i);
        }
        return;
    }
    if (num_threads == 1) {
        // One thread (set_num_threads(1), OMP_NUM_THREADS=1): the same loop in 16 parts, with
        // the check for Ctrl-C and the progress report between parts, as the calling thread
        // of the parallel loop below does after each of its chunks (core/LongRun.hpp). Without
        // it a long call on one thread could not be stopped. While the parts are short the
        // clock is read once per ~25 ms of them: a loop of microseconds reads it twice.
        using clock = std::chrono::steady_clock;
        constexpr int64_t kQuietNs = 25'000'000;
        const size_t part = range / 16;  // range >= 32
        const auto started = clock::now();
        bool reported = false;
        size_t quiet = 0;  // parts to run before the next clock read
        for (size_t at = start;;) {
            const size_t stop = end - at < 2 * part ? end : at + part;
            for (size_t i = at; i < stop; ++i) func(i);
            at = stop;
            if (at == end) break;
            if (quiet != 0) {
                --quiet;
                continue;
            }
            const auto now = clock::now();
            const int64_t per_part = std::chrono::duration_cast<std::chrono::nanoseconds>(now - started).count() /
                                     static_cast<int64_t>((at - start) / part);
            if (per_part < kQuietNs) quiet = static_cast<size_t>(std::min<int64_t>(16, kQuietNs / std::max<int64_t>(per_part, 1))) - 1;
            pycauset::core::long_run_tick(now, at - start, range, started, reported);
        }
        if (reported) pycauset::core::long_run_finish(started);
        return;
    }

    // Dynamic scheduling: chunks handed out by an atomic counter (a page fault in one chunk
    // does not stall the rest), ~4 per thread. The calling thread takes chunks too and waits
    // only for chunks in flight, not for every worker's future: a worker wakes ~25-35 us after
    // the hand-off, and waiting for all of them put that latency on every parallel
    // loop (an n = 1024 element-wise op is 50-150 us). A worker that wakes once every chunk is
    // claimed leaves without calling `func`, so nothing touches the caller's stack after this
    // returns (`func` usually captures it by reference).
    // ~16 chunks per thread: the calling thread checks for Ctrl-C and reports progress after
    // each of its chunks (core/LongRun.hpp), so a chunk is the latency of both (4 per thread
    // made a chunk ~13 s in C @ C at n = 200,000). A claim is one atomic add.
    const size_t grain_size = std::max(size_t(1), range / (num_threads * 16));
    const auto started = std::chrono::steady_clock::now();
    bool reported = false;
    struct Shared {
        std::atomic<size_t> next;
        std::atomic<size_t> in_flight{0};  // workers between a claim attempt and its chunk's end
        std::atomic<size_t> done{0};       // items finished (progress)
        std::atomic<bool> failed{false};
        std::mutex error_mutex;
        std::exception_ptr error;
    };
    auto shared = std::make_shared<Shared>();
    shared->next.store(start);
    // One loop for workers and the caller. Seq-cst: a worker that announces itself (in_flight)
    // after the caller saw no worker in flight also sees every chunk claimed, or `failed`.
    // `reported`: the calling thread's (it ticks); null for workers.
    auto run_chunks = [shared, grain_size, start, end, started](const Func& f, bool* reported) {
        Shared& st = *shared;
        for (;;) {
            // Below the memory reserve, wait for the write-behind before taking more work
            // (core/WriteBehind.hpp: the machine stays responsive under results larger than RAM).
            if (pycauset::core::write_behind_throttled()) pycauset::core::write_behind_wait();
            st.in_flight.fetch_add(1);
            if (st.failed.load()) {
                st.in_flight.fetch_sub(1);
                return;
            }
            const size_t chunk_start = st.next.fetch_add(grain_size);
            if (chunk_start >= end) {
                st.in_flight.fetch_sub(1);
                return;
            }
            const size_t chunk_end = std::min(end, chunk_start + grain_size);
            try {
                for (size_t j = chunk_start; j < chunk_end; ++j) f(j);
                const size_t done = st.done.fetch_add(chunk_end - chunk_start) + (chunk_end - chunk_start);
                if (reported) pycauset::core::long_run_tick(std::chrono::steady_clock::now(), done, end - start, started, *reported);
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lock(st.error_mutex);
                    if (!st.error) st.error = std::current_exception();
                }
                st.failed.store(true);
            }
            st.in_flight.fetch_sub(1);
        }
    };
    for (size_t i = 0; i + 1 < num_threads; ++i) {
        ThreadPool::instance().enqueue([run_chunks, func]() { run_chunks(func, nullptr); });  // (its future is not waited for)
    }
    run_chunks(func, &reported);
    // Every chunk is claimed (or a chunk failed): wait for the ones still running elsewhere.
    while (shared->in_flight.load() != 0) std::this_thread::yield();
    if (reported) pycauset::core::long_run_finish(started);
    if (shared->failed.load()) {
        std::lock_guard<std::mutex> lock(shared->error_mutex);
        std::rethrow_exception(shared->error);
    }
}

// memcpy of `bytes` on about one worker per 2 MiB (at most the budget), each copying one
// contiguous slice. A copy is memory-bound: past a few workers it gains nothing, and on fresh
// memory more workers only contend on first-touch page faults (the Windows run: an 8 MiB import
// took 0.88 ms on 4 threads and 1.59 ms on 20, NumPy's copy 1.27 ms; 32 MiB and more gain to
// ~8 workers). Below 4 MiB, one memcpy.
inline void ParallelCopy(void* dst, const void* src, size_t bytes) {
    constexpr size_t kPerWorker = size_t{2} << 20;
    size_t workers = std::min(bytes / kPerWorker, ThreadPool::get_num_threads());
    if (workers < 2 || ThreadPool::on_worker_thread()) {
        std::memcpy(dst, src, bytes);
        return;
    }
    const size_t slice = ((bytes / workers) + 63) & ~size_t{63};
    std::vector<std::future<void>> futures;
    futures.reserve(workers - 1);
    for (size_t w = 1; w < workers; ++w) {
        const size_t off = w * slice;
        if (off >= bytes) break;
        futures.emplace_back(ThreadPool::instance().enqueue([=] {
            std::memcpy(static_cast<char*>(dst) + off, static_cast<const char*>(src) + off, std::min(slice, bytes - off));
        }));
    }
    std::memcpy(dst, src, std::min(slice, bytes));  // the caller copies the first slice
    for (auto& f : futures) f.get();
}

// ParallelBlockMap Helper
// Iterates over a 2D range [0, rows) x [0, cols) in blocks
// Kernel signature: void(size_t i_start, size_t i_end, size_t j_start, size_t j_end)
template<typename Kernel>
void ParallelBlockMap(size_t rows, size_t cols, size_t block_size, Kernel kernel) {
    size_t num_block_rows = (rows + block_size - 1) / block_size;
    
    ParallelFor(0, num_block_rows, [&](size_t bi) {
        size_t i_start = bi * block_size;
        size_t i_end = std::min(i_start + block_size, rows);
        
        for (size_t j_start = 0; j_start < cols; j_start += block_size) {
            size_t j_end = std::min(j_start + block_size, cols);
            
            // Execute kernel on the block [i_start, i_end) x [j_start, j_end)
            kernel(i_start, i_end, j_start, j_end);
        }
    });
}

template <typename Func>
void ParallelForRange(size_t start, size_t end, Func func, size_t block) {
    if (end <= start) return;
    const size_t blocks = (end - start + block - 1) / block;
    ParallelFor(0, blocks, [&](size_t b) {
        const size_t begin = start + b * block;
        func(begin, std::min(end, begin + block));
    });
}

} // namespace pycauset
