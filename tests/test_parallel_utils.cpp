#include <gtest/gtest.h>
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/LongRun.hpp"
#include <vector>
#include <atomic>
#include <thread>
#include <chrono>
#include <numeric>

using namespace pycauset;

TEST(ParallelUtilsTest, BasicRange) {
    const size_t N = 1000;
    std::vector<int> data(N, 0);
    
    ParallelFor(0, N, [&](size_t i) {
        data[i] = 1;
    });
    
    for (size_t i = 0; i < N; ++i) {
        EXPECT_EQ(data[i], 1) << "Index " << i << " was not processed";
    }
}

TEST(ParallelUtilsTest, UnevenWorkload) {
    const size_t N = 100;
    std::atomic<int> completed{0};
    
    ParallelFor(0, N, [&](size_t i) {
        if (i % 10 == 0) {
            // Simulate heavy work
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        completed++;
    });
    
    EXPECT_EQ(completed.load(), N);
}

TEST(ParallelUtilsTest, ExceptionPropagation) {
    const size_t N = 100;
    
    EXPECT_THROW({
        ParallelFor(0, N, [&](size_t i) {
            if (i == 50) {
                throw std::runtime_error("Test Exception");
            }
        });
    }, std::runtime_error);
}

TEST(ParallelUtilsTest, NestedParallelism) {
    // ParallelFor should handle nested calls (though it might serialize them or use the pool)
    const size_t N = 10;
    std::atomic<int> count{0};
    
    ParallelFor(0, N, [&](size_t i) {
        ParallelFor(0, N, [&](size_t j) {
            count++;
        });
    });
    
    EXPECT_EQ(count.load(), N * N);
}

TEST(ParallelUtilsTest, ExceptionWaitsForAllWorkers) {
    // When a chunk throws, ParallelFor must not return (rethrow) while other
    // workers are still running the body, which references this stack frame.
    const size_t N = 4000;
    std::atomic<int> running{0};
    std::atomic<int> max_after_return{0};
    try {
        ParallelFor(0, N, [&](size_t i) {
            running++;
            if (i == 0) {
                running--;
                throw std::runtime_error("boom");
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            running--;
        });
        FAIL() << "expected exception";
    } catch (const std::runtime_error&) {
        max_after_return = running.load();
    }
    EXPECT_EQ(max_after_return.load(), 0) << "workers still running after ParallelFor rethrew";
}

TEST(ParallelUtilsTest, NestedParallelismManyLevels) {
    // Nesting must never deadlock, even three levels deep.
    std::atomic<int> count{0};
    ParallelFor(0, 8, [&](size_t) {
        ParallelFor(0, 8, [&](size_t) {
            ParallelFor(0, 8, [&](size_t) { count++; });
        });
    });
    EXPECT_EQ(count.load(), 8 * 8 * 8);
}

// A pending interrupt stops a long loop on one thread too, between its parts (core/LongRun.hpp):
// the one-thread loop ran without a single check, so Ctrl-C arrived when the call had finished.
namespace {
std::atomic<bool> g_interrupt_now{false};
bool interrupt_pending() { return g_interrupt_now.load(); }
}  // namespace

TEST(ParallelUtilsTest, InterruptStopsALoopOnEveryThreadCount) {
    const size_t before = ThreadPool::get_num_threads();
    pycauset::core::set_interrupt_poll(&interrupt_pending);
    for (size_t threads : {size_t{1}, size_t{2}}) {
        ThreadPool::set_num_threads(threads);
        g_interrupt_now.store(false);
        std::atomic<size_t> ran{0};
        const size_t n = 400;  // 2 ms each: 0.8 s on one thread
        auto start = std::chrono::steady_clock::now();
        EXPECT_THROW(ParallelFor(0, n, [&](size_t) {
                         if (ran.fetch_add(1) == 20) g_interrupt_now.store(true);
                         std::this_thread::sleep_for(std::chrono::milliseconds(2));
                     }),
                     pycauset::interrupted)
            << threads << " thread(s)";
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        EXPECT_LT(ran.load(), n) << threads << " thread(s): the loop ran to its end (" << s << " s)";
    }
    g_interrupt_now.store(false);
    pycauset::core::set_interrupt_poll(nullptr);
    ThreadPool::set_num_threads(before);
}

// Inside a watched operation Ctrl-C reaches every path of the pool: a few items on the calling thread, one item
// at a time, and items that last (a worker's own check_interrupt reads the loop's flag; it never asks Python).
TEST(ParallelUtilsTest, InterruptReachesEveryPath) {
    const size_t before = ThreadPool::get_num_threads();
    pycauset::core::set_interrupt_poll(&interrupt_pending);
    const auto wait = [](std::chrono::steady_clock::duration d) { std::this_thread::sleep_for(d); };
    const auto long_item = [&](size_t) {
        for (int k = 0; k < 5000; ++k) wait(std::chrono::milliseconds(1)), pycauset::core::check_interrupt();
    };
    const auto one_at_a_time = [&] {
        for (int k = 0; k < 5000; ++k) ParallelForFew(1, [&](size_t) { wait(std::chrono::milliseconds(1)); });
    };
    const std::vector<std::function<void()>> paths = {
        [&] { ParallelFor(0, 20, [&](size_t) { wait(std::chrono::milliseconds(250)); }); },
        [&] { ParallelBlocks(20, kParallelBlocksWork, [&](size_t b, size_t e) { wait(std::chrono::milliseconds(250) * (e - b)); }); },
        [&] { ParallelFor(0, 1920, [&](size_t) { wait(std::chrono::milliseconds(100)); }); },  // (a first piece is one item)
        [&] { ParallelForFew(4, long_item); }, [&] { ParallelFor(0, 4, [&](size_t) { ParallelFor(0, 2, long_item); }); }, one_at_a_time};
    for (size_t threads : {size_t{1}, size_t{4}})
        for (size_t p = 0; p < paths.size(); ++p) {
            ThreadPool::set_num_threads(threads);
            g_interrupt_now.store(false);
            const auto start = std::chrono::steady_clock::now();
            std::thread press([&] { wait(std::chrono::milliseconds(150)), g_interrupt_now.store(true); });
            EXPECT_THROW(pycauset::core::run_watched(paths[p]), pycauset::interrupted) << "path " << p << ", " << threads;
            press.join();
            EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(1)) << "path " << p << ", " << threads;
        }
    pycauset::core::set_interrupt_poll(nullptr);
    ThreadPool::set_num_threads(before);
}
