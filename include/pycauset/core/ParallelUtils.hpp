#pragma once
#include "pycauset/core/Doors.hpp"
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
#include <limits>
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
    PYCAUSET_DOOR(loop) static ThreadPool& instance();

    // Delete copy/move
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Enqueue a task
    template<class F, class... Args>
    auto enqueue(F&& f, Args&&... args) 
        -> std::future<typename std::invoke_result<F, Args...>::type>;

    // Queue a task nobody waits for through a future (it must not throw).
    void post(std::function<void()> task);

    // The pool is never destroyed: instance() leaks it on purpose, so no worker thread is
    // joined while it still runs at process exit.

    // Global concurrency control. The default is OPENBLAS_NUM_THREADS / OMP_NUM_THREADS when
    // set, else the CPUs this process may run on (the affinity mask, not the host's count).
    static void set_num_threads(size_t n);
    static size_t get_num_threads();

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
    // Tasks queued and not yet taken: an idle worker spins on it briefly before sleeping.
    std::atomic<size_t> queued{0};
    
    // Concurrency setting (read concurrently by every ParallelFor caller)
    static std::atomic<size_t> global_num_threads;
};

// One thread budget: pycauset.set_num_threads caps the pool and OpenBLAS
// (products, every LAPACK kernel). Defined in compute/cpu/BlasGuard.cpp (the BLAS process state).
void set_num_threads(size_t n);
// Called once when the extension loads: OpenBLAS gets blas_threads() (one count for every call).
void init_thread_budget();
// Factorizations and products from several Python threads take turns (bindings_common.hpp's
// Work::Cubic calls, with the GIL released): each runs on the whole budget, one at a time, so four
// threads each calling det take the cores once, not four times over (bug catalog 680: 4 x det of
// 600 x 600 at once 4.5x slower than in a row), and a call's bits never depend on what else is
// running (OpenBLAS splits its sums by its count, which therefore never changes: catalog 698).
// On a budget of one thread (pycauset.set_num_threads(1)) there are no turns: the calls run at once,
// each on one thread; nor for a call of little work (about a 256 x 256 factorization), nor for a
// call nested in its thread's turn. Defined in BlasGuard.cpp.
class BlasTurn {
public:
    explicit BlasTurn(double work);
    ~BlasTurn();
    BlasTurn(const BlasTurn&) = delete;
    BlasTurn& operator=(const BlasTurn&) = delete;

private:
    bool held_;
};
// Physical cores among the CPUs this process may run on (hyperthread siblings counted once);
// the logical count where the topology cannot be read.
size_t physical_cores();
// The bytes of the processor's last-level cache (the largest one's); 0 where the system does not say
// (a result is then taken as larger than it).
size_t last_cache_bytes();
// OpenBLAS's thread count: the budget (set_num_threads, the environment variables, else the
// CPUs this process may use) capped at the physical cores. The engine's own kernels use every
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
    post([task](){ (*task)(); });
    return res;
}

// func(begin, end) over [start, end) in blocks of `block`, in parallel: for kernels that
// write their own inner loop. A per-element lambda reaches its pointers through captured
// references; for char-typed elements (int8 / uint8 / bool) every store may alias those, so
// such loops do not vectorize. Inside func, copy the pointers to __restrict locals.
template <typename Func>
PYCAUSET_DOOR(loop) void ParallelForRange(size_t start, size_t end, Func func, size_t block = size_t{1} << 14);

namespace detail {
// func(j) for j in [begin, end): the one function a parallel loop compiles per call site.
// `ctx` is the caller's `func`.
using ChunkFn = void (*)(const void* ctx, size_t begin, size_t end);
template <typename Func>
void run_chunk(const void* ctx, size_t begin, size_t end) {
    const Func& f = *static_cast<const Func*>(ctx);
    for (size_t j = begin; j < end; ++j) f(j);
}
// The loop over [start, end) once it is known not to run inline: on one thread (or a pool worker) in
// pieces, else in chunks on the pool and the calling thread. Not a template: compiled per call site
// (some 4,600 instantiations, each with its own task, bound call, future and shared state),
// this loop was 46 of the Windows core library's 65 MB (24 MB of it the type names of those
// classes) and over half of the build's compile time.
PYCAUSET_DOOR(loop) void parallel_for_chunks(size_t start, size_t end, size_t num_threads, ChunkFn chunk, const void* ctx);
// The loop on the thread that calls it (a few items, or a pool worker), with a check for Ctrl-C between
// pieces of it (core/LongRun.hpp).
void few_on_this_thread(size_t start, size_t end, ChunkFn chunk, const void* ctx);
}  // namespace detail

// ParallelFor Helper
// Executes func(i) for i in [start, end) in parallel. `func` is called through a const
// reference, from several threads at once.
template<typename Func>
PYCAUSET_DOOR(loop) void ParallelFor(size_t start, size_t end, Func func) {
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
        if (core::interruptible()) return detail::few_on_this_thread(start, end, &detail::run_chunk<Func>, &func);
        for (size_t i = start; i < end; ++i) func(i);  // (a call of microseconds)
        return;
    }
    // The rest is compiled once (ParallelUtils.cpp): only the chunk's loop knows `func`.
    detail::parallel_for_chunks(start, end, num_threads, &detail::run_chunk<Func>, &func);
}

// func(i) for i in [0, count) on the pool even when there are fewer than ParallelFor's 32 items
// (ParallelFor runs those inline, on the calling thread alone):
// for a few heavy items, such as ranges of a row cut in one per thread. `most`: the threads that
// may take items side by side (each holds memory of its own, or the disk is the limit). Inline
// only for one item, one thread, or on a pool worker (as ParallelFor).
template <typename Func>
PYCAUSET_DOOR(loop) void ParallelForFew(size_t count, const Func& func, size_t most = std::numeric_limits<size_t>::max()) {
    const size_t threads = std::min({std::max<size_t>(ThreadPool::get_num_threads(), 1), count, most});
    if (threads < 2 || ThreadPool::on_worker_thread()) {
        ParallelFor(0, count, func);
        return;
    }
    detail::parallel_for_chunks(0, count, threads, &detail::run_chunk<Func>, &func);
}

// memcpy of `bytes` on about one worker per 2 MiB (at most the budget), each copying one
// contiguous slice. A copy is memory-bound: past a few workers it gains nothing, and on fresh
// memory more workers only contend on first-touch page faults (the Windows run: an 8 MiB import
// took 0.88 ms on 4 threads and 1.59 ms on 20, NumPy's copy 1.27 ms; 32 MiB and more gain to
// ~8 workers). Below 4 MiB, one memcpy.
// (One memcpy per worker could not be stopped: a.copy() of a 3.2 GB file-backed matrix ran
// 3.5 s past Ctrl-C, with the GIL held. A copy past kCopySegment is copied a segment at a time,
// Ctrl-C checked between them.)
inline void ParallelCopySegment(void* dst, const void* src, size_t bytes);
PYCAUSET_DOOR(loop) inline void ParallelCopy(void* dst, const void* src, size_t bytes) {
    constexpr size_t kCopySegment = size_t{64} << 20;
    if (bytes >= (size_t{4} << 20)) core::gil_audit_point("copy");
    if (bytes <= kCopySegment) {
        ParallelCopySegment(dst, src, bytes);
        return;
    }
    for (size_t off = 0; off < bytes; off += kCopySegment) {
        if (off != 0) core::check_interrupt();
        ParallelCopySegment(static_cast<char*>(dst) + off, static_cast<const char*>(src) + off,
                            std::min(kCopySegment, bytes - off));
    }
}
inline void ParallelCopySegment(void* dst, const void* src, size_t bytes) {
    constexpr size_t kPerWorker = size_t{2} << 20;
    size_t workers = std::min(bytes / kPerWorker, ThreadPool::get_num_threads());
    if (workers < 2 || ThreadPool::on_worker_thread()) {
        std::memcpy(dst, src, bytes);
        return;
    }
    // Rounded up twice: to cover `bytes` (a floored bytes / workers that was already a multiple
    // of 64 left the last `bytes % workers` bytes uncopied: the last element of a matrix), then
    // to a cache line.
    const size_t slice = (((bytes + workers - 1) / workers) + 63) & ~size_t{63};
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
PYCAUSET_DOOR(loop) void ParallelBlockMap(size_t rows, size_t cols, size_t block_size, Kernel kernel) {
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
PYCAUSET_DOOR(loop) void ParallelForRange(size_t start, size_t end, Func func, size_t block) {
    if (end <= start) return;
    const size_t blocks = (end - start + block - 1) / block;
    ParallelFor(0, blocks, [&](size_t b) {
        const size_t begin = start + b * block;
        func(begin, std::min(end, begin + block));
    });
}

// Below this many elementary steps (an element copied, a bit word shifted counts 8) a loop runs
// on the calling thread: a pool hand-off (~10-20 us, a worker waking 25-35 us later) costs more.
inline constexpr size_t kParallelBlocksWork = size_t{1} << 17;

// func(begin, end) over [0, n) items of about `work_per_item` elementary steps each: the one
// scheduling rule of the copy kernels (indexing's gathers and scatters, window copies). On the
// calling thread when the whole loop is under kParallelBlocksWork steps (or one item); otherwise in
// max(32, 4 x threads) blocks (at most n) handed out dynamically, the calling thread taking blocks
// too, or taking them all (one thread, a pool worker), with the check for Ctrl-C between them. The
// decision is on the total work, not on the item count: ParallelFor runs inline below 32 items, so
// 16 heavy items (a 2,000-row transpose in 128-row tiles) or rows blocked 2^14 elements a block
// stayed on one thread. func(begin, end) is called from several threads at once on disjoint ranges.
template <typename Func>
PYCAUSET_DOOR(loop) void ParallelBlocks(size_t n, size_t work_per_item, Func func) {
    if (n == 0) return;
    const size_t threads = std::max<size_t>(ThreadPool::get_num_threads(), 1);
    const size_t w = std::max<size_t>(work_per_item, 1);
    // n * w < kParallelBlocksWork, without the product (it can overflow).
    const bool small_work = n < 2 || (w < kParallelBlocksWork && n < (kParallelBlocksWork + w - 1) / w);
    const bool here = threads == 1 || ThreadPool::on_worker_thread();
    if (small_work || (here && !core::interruptible())) {
        func(size_t{0}, n);
        return;
    }
    const size_t blocks = std::min(n, std::max<size_t>(32, 4 * threads));
    const size_t block = (n + blocks - 1) / blocks;
    const size_t count = (n + block - 1) / block;
    const auto body = [&](size_t b) {
        const size_t begin = b * block;
        func(begin, std::min(n, begin + block));
    };
    detail::parallel_for_chunks(0, count, threads, &detail::run_chunk<decltype(body)>, &body);
}

} // namespace pycauset
