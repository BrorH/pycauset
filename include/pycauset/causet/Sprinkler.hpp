#pragma once
#ifndef PYCAUSET_SPRINKLER_HPP
#define PYCAUSET_SPRINKLER_HPP

#include "pycauset/causet/Spacetime.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include <memory>
#include <string>
#include <vector>

namespace pycauset {

class Sprinkler {
public:
    // Ctrl-C: both functions poll core::long_run_check_interrupt() while the points are drawn
    // and between rounds of rows, and throw pycauset::interrupted (the bindings translate it
    // into KeyboardInterrupt). Called inside a watched operation the poll reads its stop flag.

    static std::unique_ptr<TriangularBitMatrix> sprinkle(
        const CausalSpacetime& spacetime,
        uint64_t n,
        uint64_t seed
    );

    // The points sprinkle() relates: n points of the region from `seed`, sorted by time,
    // coordinate-major (pts[c * n + k]: coordinate c of the k-th point in natural labelling).
    static std::vector<double> sprinkle_points(const CausalSpacetime& spacetime, uint64_t n, uint64_t seed);

    static std::vector<std::vector<double>> make_coordinates(
        const CausalSpacetime& spacetime,
        uint64_t n,
        uint64_t seed,
        std::vector<uint64_t> indices
    );
};


}

#endif // PYCAUSET_SPRINKLER_HPP
