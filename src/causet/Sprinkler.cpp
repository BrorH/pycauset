#include "pycauset/causet/Sprinkler.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace pycauset {

namespace {

// Distinct message used to signal an interrupt request up to the Python binding
// (which then translates it into KeyboardInterrupt).
constexpr const char* kInterrupted = "pycauset: interrupted";

// Deterministic per-block seed (identical to the original scheme, so the RNG
// stream for a given (spacetime, seed) is unchanged).
uint64_t block_seed(uint64_t seed, uint64_t block_idx) {
    uint64_t z = seed + block_idx * 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

void check_abort(const Sprinkler::AbortCheck& should_abort) {
    if (should_abort && should_abort()) {
        throw pycauset::interrupted(kInterrupted);
    }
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
    std::vector<std::vector<double>>& coords,
    const Sprinkler::AbortCheck& should_abort
) {
    const uint64_t BLOCK_SIZE = 10000;
    const uint64_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    coords.resize(n);
    for (uint64_t b = 0; b < num_blocks; ++b) {
        check_abort(should_abort);
        const uint64_t start = b * BLOCK_SIZE;
        const uint64_t end = std::min(start + BLOCK_SIZE, n);
        std::mt19937_64 rng(block_seed(seed, b));
        for (uint64_t i = start; i < end; ++i) {
            coords[i] = spacetime.generate_point(rng);
        }
    }

    std::vector<uint64_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
        return coords[a][0] < coords[b][0];
    });
    return order;
}

} // namespace

std::unique_ptr<MatrixBase> Sprinkler::sprinkle(
    const CausalSpacetime& spacetime,
    uint64_t n,
    uint64_t seed,
    const std::string& saveas,
    const AbortCheck& should_abort
) {
    // The matrix's storage first: a sprinkle too large for the RAM or the backing disk fails
    // before the points are drawn (n = 10^8 failed after 68 s of drawing, VERIFY 100).
    auto matrix = std::make_unique<TriangularMatrix<bool>>(n, saveas);
    uint64_t* const words = matrix->data();
    const TriangularMatrix<bool>& m = *matrix;

    std::vector<std::vector<double>> coords;
    const std::vector<uint64_t> order = generate_time_sorted(spacetime, n, seed, coords, should_abort);

    // The time-sorted points, coordinate-major (the layout causal_row reads).
    const uint64_t d = static_cast<uint64_t>(spacetime.dimension());
    std::vector<double> pts(n * d);
    for (uint64_t k = 0; k < n; ++k) {
        const std::vector<double>& p = coords[order[k]];
        for (uint64_t c = 0; c < d; ++c) pts[c * n + k] = p[c];
    }
    coords.clear();
    coords.shrink_to_fit();

    // Rows in parallel, each written whole (its own words, so no two threads share one). Row i
    // costs n - i - 1 pairs: the visiting order i = 0, n-1, 1, n-2, ... gives every run of
    // consecutive slots about the same work. Rounds of ~2^25 pairs keep Ctrl-C responsive: the
    // abort hook runs between rounds, on this thread (it may need the GIL).
    const auto row_of = [n](uint64_t r) { return (r & 1) ? n - 1 - r / 2 : r / 2; };
    // Into a file: each row's bytes are reported to the write-behind's dirty-data budget, so
    // unwritten rows stay at a few seconds of the disk's writing however many threads write
    // (a round of the 2,000,000-element sprinkle wrote ~15 GB between two checks).
    const bool to_file = core::write_behind_tracks(words);
    const uint64_t round = std::max<uint64_t>(256, (uint64_t{1} << 25) / std::max<uint64_t>(n, 1));
    for (uint64_t r0 = 0; r0 < n; r0 += round) {
        check_abort(should_abort);
        const uint64_t r1 = std::min(n, r0 + round);
        ParallelFor(r0, r1, [&](size_t r) {
            const uint64_t i = row_of(r);
            if (i + 1 < n) {
                spacetime.causal_row(pts.data(), n, i, words + m.get_row_offset(i) / 8);
                if (to_file) core::write_behind_account(words + m.get_row_offset(i) / 8, (n - i - 1 + 63) / 64 * 8);
            }
        });
    }
    return matrix;
}

std::vector<std::vector<double>> Sprinkler::make_coordinates(
    const CausalSpacetime& spacetime,
    uint64_t n,
    uint64_t seed,
    std::vector<uint64_t> indices,
    const AbortCheck& should_abort
) {
    std::vector<std::vector<double>> coords;
    const std::vector<uint64_t> order = generate_time_sorted(spacetime, n, seed, coords, should_abort);

    std::vector<std::vector<double>> results;
    results.reserve(indices.size());
    for (const uint64_t idx : indices) {
        // An index out of range was dropped silently (three asked, two rows returned).
        if (idx >= n) {
            throw std::out_of_range("element " + std::to_string(idx) + " is out of range for a causal set of " +
                                    std::to_string(n) + " elements");
        }
        results.push_back(coords[order[idx]]);
    }
    return results;
}

} // namespace pycauset
