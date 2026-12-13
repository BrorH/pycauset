#pragma once
#ifndef PYCAUSET_SPRINKLER_HPP
#define PYCAUSET_SPRINKLER_HPP

#include "pycauset/causet/Spacetime.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include <memory>
#include <string>

namespace pycauset {

class Sprinkler {
public:
    // Ctrl-C: both functions poll core::long_run_check_interrupt() while the points are drawn
    // and between rounds of rows, and throw pycauset::interrupted (the bindings translate it
    // into KeyboardInterrupt). Called inside a watched operation the poll reads its stop flag.

    static std::unique_ptr<MatrixBase> sprinkle(
        const CausalSpacetime& spacetime,
        uint64_t n,
        uint64_t seed
    );

    // The n points of the sprinkle (the same points as sprinkle() relates), in time order, row-
    // major: points[k * d + c] is coordinate c of the k-th point. No causal matrix.
    static std::vector<double> points(const CausalSpacetime& spacetime, uint64_t n, uint64_t seed);

    static std::vector<std::vector<double>> make_coordinates(
        const CausalSpacetime& spacetime,
        uint64_t n,
        uint64_t seed,
        std::vector<uint64_t> indices
    );
};


}

#endif // PYCAUSET_SPRINKLER_HPP
