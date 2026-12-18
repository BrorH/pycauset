// Estimates for blocking BLAS / LAPACK calls; see include/pycauset/compute/cpu/WorkEstimate.hpp.
#include "pycauset/compute/cpu/WorkEstimate.hpp"

#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h>

#include <array>
#include <atomic>
#include <mutex>
#include <vector>

namespace pycauset::cpu {

namespace {
// n^3 of work per (rate x second), measured on the development machine (i9-10850K, 20 threads, a
// dgemm at 243 GFLOP/s) at the sizes where a call takes seconds (n = 3000-16,000: small calls
// use the machine worse): the first estimate of each kind, until a call of it has run.
constexpr double kFirstFactor[] = {
    1.3,     // Lu (n = 16,000: 13 s)
    2.0,     // Cholesky (n = 14,000: 4.8 s)
    0.23,    // Qr (9000: 13 s a step)
    0.016,   // SvdValues (5000-6000: 31-56 s)
    0.0125,  // SvdVectors (4000: 21 s)
    0.12,    // EighValues (complex 6000: 30 s)
    0.04,    // EighVectors
    0.014,   // EigValues
    0.011,   // EigVectors (3000: 10 s)
    0.014,   // Lstsq (9000 x 6000: 95 s)
    0.3,     // Triangular
    0.011,   // Schur (as EigVectors until measured)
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
        std::vector<double> a(static_cast<size_t>(n) * n, 0.5), b(a), c(a);
        const auto t0 = std::chrono::steady_clock::now();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, a.data(), n, b.data(), n, 0.0, c.data(), n);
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
