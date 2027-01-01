// Estimates for blocking BLAS / LAPACK calls; see include/pycauset/compute/cpu/WorkEstimate.hpp.
#include "pycauset/compute/cpu/WorkEstimate.hpp"

#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/math/EntryPlan.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>

namespace pycauset::cpu {

namespace {
// Multiply-adds (blas::cost, the count's own formula) per (rate x second), measured on the
// development machine (i9-10850K, 20 threads, a dgemm at 243 GFLOP/s) at the sizes where a call
// takes seconds (n = 3000-16,000: small calls use the machine worse): the first estimate of each
// kind, until a call of it has run. (Measured against n^3 of work; rescaled by the formula's
// ratio to n^3 for a square matrix.)
constexpr double kFirstFactor[] = {
    1.3 / 3,          // Lu (n = 16,000: 13 s); getrf n^3 / 3
    2.0 / 6,          // Cholesky (n = 14,000: 4.8 s); potrf n^3 / 6
    0.23 * 2 / 3,     // Qr (9000: 13 s a step); geqrf 2 n^3 / 3
    0.016 * 4 / 3,    // SvdValues (5000-6000: 31-56 s); gesdd 4 n^3 / 3
    0.0125 * 10.5,    // SvdVectors (4000: 21 s); gesdd with vectors 10.5 n^3
    0.12 * 2 / 3,     // EighValues (complex 6000: 30 s); heevd 2 n^3 / 3
    0.04 * 8 / 3,     // EighVectors; heevd with vectors 8 n^3 / 3
    0.014 * 5,        // EigValues; geev 5 n^3
    0.011 * 13,       // EigVectors (3000: 10 s); geev with vectors 13 n^3
    0.014 * 7 / 3,    // Lstsq (9000 x 6000: 95 s); gelsd, as many right-hand sides as columns
    0.3 / 2,          // Triangular; trtri n^3 / 6 (was n^3 / 3)
    0.011 * 12.5,     // Schur (as EigVectors until measured); gees 12.5 n^3
};
static_assert(sizeof(kFirstFactor) / sizeof(double) == static_cast<size_t>(Work::Count),
              "one first factor per kind of Work, in the enum's order");

// The factors in use: kFirstFactor's until a call of the kind has run (0: not learned yet).
std::array<std::atomic<double>, static_cast<int>(Work::Count)> g_factor{};

double factor_of(Work kind) {
    const double f = g_factor[static_cast<int>(kind)].load(std::memory_order_relaxed);
    return f > 0.0 ? f : kFirstFactor[static_cast<int>(kind)];
}

std::once_flag g_rate_once;
double g_rate = 0.0;  // 2 n^3 / seconds of a 1024^3 dgemm

double rate() {
    std::call_once(g_rate_once, [] {
        constexpr int n = 1024;
        constexpr size_t count = size_t{n} * n;
        const core::Plan plan = entry_plan(EntryCost({}, 2 * count * sizeof(double), pycauset::Work::wanted));
        if (plan.working() < 2 * count * sizeof(double)) {  // (no room to measure in: a rate of the right order)
            g_rate = 1e11;
            return;
        }
        const core::PoolScratch<double> a(count), c(count);  // (a times itself)
        std::fill_n(a.get(), count, 0.5), std::fill_n(c.get(), count, 0.5);
        const auto t0 = std::chrono::steady_clock::now();
        blas::raw::cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, a.get(), n, a.get(), n, 0.0, c.get(), n);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        g_rate = s > 0.0 ? 2.0 * n * double(n) * n / s : 1e11;
    });
    return g_rate;
}
}  // namespace

double estimate_seconds(Work kind, double work) {
    if (work < 1e9) return 0.0;  // a fraction of a second: no line will show
    return work / (rate() * factor_of(kind));
}

void learn(Work kind, double work, double seconds) {
    if (work < 1e9 || seconds < 0.2) return;  // too short to say much
    g_factor[static_cast<int>(kind)].store(work / (rate() * seconds), std::memory_order_relaxed);
}

}  // namespace pycauset::cpu
