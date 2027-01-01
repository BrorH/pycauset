#include "pycauset/causet/Sprinkler.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <span>
#include <stdexcept>

namespace pycauset {

namespace {

// Deterministic per-block seed (splitmix64 of the stream's seed and the block). The stream's
// seed is the sprinkle's own (python/pycauset/causet.py: from the user's seed, n and the space,
// so sprinkles of different sizes are independent).
uint64_t block_seed(uint64_t seed, uint64_t block_idx) {
    uint64_t z = seed + block_idx * 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

// Generate all n points and return their time-sorted order (ascending
// coordinate 0). `order[k]` is the generation index of the k-th point in time
// order, so the causal matrix (which stores the strictly-upper triangle) is
// indexed by time, matching the causal-set labelling convention.
//
// This is essential: a causal relation u < v requires u[0] < v[0], so sorting
// by coordinate 0 guarantees every relation lands in the upper triangle.
// Without the sort, relations whose past endpoint happened to be generated
// later are silently dropped (they would be in the lower triangle).
std::vector<uint64_t> generate_time_sorted(
    const CausalSpacetime& spacetime,
    uint64_t n,
    uint64_t seed,
    uint64_t d,
    double* coords  // out: point i's d coordinates at coords[i d]
) {
    const uint64_t BLOCK_SIZE = 10000;
    const uint64_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (uint64_t b = 0; b < num_blocks; ++b) {
        core::check_interrupt();  // Ctrl-C while the points are drawn
        const uint64_t start = b * BLOCK_SIZE;
        const uint64_t end = std::min(start + BLOCK_SIZE, n);
        std::mt19937_64 rng(block_seed(seed, b));
        for (uint64_t i = start; i < end; ++i) {
            std::copy_n(spacetime.generate_point(rng).data(), d, coords + i * d);
        }
    }

    core::check_interrupt();
    std::vector<uint64_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
        return coords[a * d] < coords[b * d];
    });
    return order;
}

} // namespace

std::vector<double> Sprinkler::sprinkle_points(const CausalSpacetime& spacetime, uint64_t n, uint64_t seed) {
    const uint64_t d = static_cast<uint64_t>(spacetime.dimension());
    // The call's plan: its working memory (wanted, never refused), the points as they are drawn, their order (and the
    // sort's copy of it) and the points returned.
    const uint64_t work = n * (2 * d + 2) * sizeof(double);
    const core::Plan plan = entry_plan(EntryCost({}, work, Work::wanted));
    const core::Plan least = past_work(work, plan.working());
    const core::PoolScratch<double> coords(n * d);
    const std::vector<uint64_t> order = generate_time_sorted(spacetime, n, seed, d, coords.get());
    // The time-sorted points, coordinate-major (the layout EmbeddedPoints reads).
    std::vector<double> pts(n * d);
    for (uint64_t k = 0; k < n; ++k) {
        const double* p = coords.get() + order[k] * d;
        for (uint64_t c = 0; c < d; ++c) pts[c * n + k] = p[c];
    }
    return pts;
}

} // namespace pycauset
