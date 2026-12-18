#pragma once
#ifndef PYCAUSET_SPRINKLER_HPP
#define PYCAUSET_SPRINKLER_HPP

#include "pycauset/causet/Spacetime.hpp"
#include <vector>

namespace pycauset {

class Sprinkler {
public:
    // The sampler's revision: which points a (spacetime, n, seed) gives. Bump it with any change
    // to the points a seed draws (the random stream, the draw order, the seed's mixing): saved
    // files record it (pc.info's writer.sampler), and a set saved by seed is only the same set
    // under the same revision.
    static constexpr int kVersion = 1;

    // Ctrl-C: polls core::long_run_check_interrupt() while the points are drawn and throws
    // pycauset::interrupted (the bindings translate it into KeyboardInterrupt). Called inside a
    // watched operation the poll reads its stop flag.
    //
    // A sprinkle: n points of the region from `seed`, sorted by time, coordinate-major
    // (pts[c * n + k]: coordinate c of the k-th point in natural labelling).
    static std::vector<double> sprinkle_points(const CausalSpacetime& spacetime, uint64_t n, uint64_t seed);
};


}

#endif // PYCAUSET_SPRINKLER_HPP
