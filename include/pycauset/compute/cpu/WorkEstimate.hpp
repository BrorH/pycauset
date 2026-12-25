#pragma once
// Estimates for the blocking BLAS / LAPACK calls, so the progress line can show the time left of
// an operation that is one call (core/LongRun.hpp: begin_blocking_step). Work is the routine's
// own count (blas::cost in Blas.hpp, multiply-adds, 4x for complex values: the figure its call
// adds to core/WorkCount.hpp, so the estimate and the count are one formula); its seconds are the work
// over this machine's matrix-product rate (one 1024^3 dgemm, timed the first time an estimate is
// asked for) times a factor per kind of call: measured once on the development machine, then
// replaced by each call's own (its time at its size).

#include "pycauset/core/LongRun.hpp"

#include <chrono>
#include <type_traits>
#include <utility>

namespace pycauset::cpu {

enum class Work : int {
    Lu,            // LU factorization (solve, det)
    Cholesky,
    Qr,
    SvdValues,
    SvdVectors,
    EighValues,
    EighVectors,
    EigValues,
    EigVectors,
    Lstsq,
    Triangular,    // a triangular inverse or solve (and a triangular Sylvester equation)
    Schur,         // a Schur decomposition (?gees, with its vectors)
    Count
};

double estimate_seconds(Work kind, double work);
void learn(Work kind, double work, double seconds);

// `f` (one blocking call of `work`) as a step of the current operation, learning its rate.
template <typename F>
decltype(auto) blocking_step(Work kind, double work, double seconds, F&& f) {
    core::begin_blocking_step(seconds, kind == Work::Lu);  // the LU checks between its BLAS calls
    struct Learn {
        Work kind;
        double work;
        std::chrono::steady_clock::time_point t0;
        ~Learn() { learn(kind, work, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); }
    } learner{kind, work, std::chrono::steady_clock::now()};
    return std::forward<F>(f)();
}

// The same as a step of the running operation (one starts outside one): a step estimated at half
// a second or more runs on a thread of its own while this one watches it (core::run_step_watched),
// so no long BLAS / LAPACK call runs without Ctrl-C's notice and the progress line.
template <typename F>
auto blocking(Work kind, double work, F&& f) {
    const double seconds = estimate_seconds(kind, work);
    using R = decltype(f());
    if (seconds < 0.5) return blocking_step(kind, work, seconds, std::forward<F>(f));
    if constexpr (std::is_void_v<R>) {
        core::run_watched([&] { core::run_step_watched([&] { blocking_step(kind, work, seconds, f); }); });
    } else {
        R out{};
        core::run_watched([&] { core::run_step_watched([&] { out = blocking_step(kind, work, seconds, f); }); });
        return out;
    }
}

}  // namespace pycauset::cpu
