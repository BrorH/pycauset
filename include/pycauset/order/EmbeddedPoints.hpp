#pragma once
// Embedded points, the order layer's second representation (documentation/internals/Order
// Layer.md, "Relations and representations"; M3, #10): n points of a space in natural labelling
// (sorted by the space's time key), and the space, whose pair test is the relation. Nothing is
// stored per pair: row blocks are made on demand by the space's row test (row_test, the
// conformance suite holds it to the pair test bit for bit), into a buffer of the source's own.
// The relation is the strict upper triangle in the layout stored bits use, so every family reads
// it unchanged, and gives exactly the bits a sprinkle of the same points stores (invariant 1).
#include <memory>
#include <vector>

#include "pycauset/order/Relation.hpp"

namespace pycauset {
class CausalSpacetime;
}

namespace pycauset::order {

class EmbeddedPoints final : public Relation {
public:
    // n points, coordinate-major (coords[c * n + k]: coordinate c of point k; d = the space's
    // dimension), sorted by time: coordinate 0 never decreases (std::invalid_argument otherwise:
    // a pair i < j with t_j < t_i would be left out of the triangle).
    // use_chart = false leaves out the space's dominance chart (the tests' second route).
    EmbeddedPoints(std::shared_ptr<const CausalSpacetime> space, std::vector<double> coords, uint64_t n,
                   bool use_chart = true);

    bool pair(uint64_t i, uint64_t j) const override;  // i < j and the space's pair test
    std::unique_ptr<RowPass> pass() const override;
    std::unique_ptr<RowCursor> cursor() const override;
    // resident(): null (rows are made on demand).
    const DominanceChart* dominance() const override { return chart_.get(); }
    std::unique_ptr<PairProbe> probe() const override;  // the space's any_precedes over copied points

    const CausalSpacetime& space() const { return *space_; }
    const double* coords() const { return coords_.data(); }

private:
    std::shared_ptr<const CausalSpacetime> space_;
    std::vector<double> coords_;
    std::vector<uint64_t> offsets_;  // the triangle layout's row offsets in bytes
    std::unique_ptr<DominanceChart> chart_;  // where the space has one
};

}  // namespace pycauset::order
