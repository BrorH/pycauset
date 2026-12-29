#pragma once
// Edges, the order layer's third representation (documentation/internals/Order Layer.md,
// "Relations and representations"; M5, #12): a sparse strict upper triangle as sorted adjacency
// lists (CSR), for relations with few pairs: the links of a causal set (158 an element
// in a 4D sprinkle of 40,000, where stored bits take n / 16 = 2,500 bytes an element), the layer relations, data posets.
// Row blocks are expanded from the lists, so every family reads it unchanged; the lists are a
// capability (sparse()) the families' shortcuts use for O(edges) work.
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "pycauset/core/Doors.hpp"
#include "pycauset/order/Relation.hpp"

namespace pycauset::order {

class Edges final : public Relation {
public:
    // n elements; row i's columns cols[ptr[i] .. ptr[i + 1]), strictly increasing, each in (i, n)
    // (std::invalid_argument otherwise). n < 2^32.
    Edges(uint64_t n, std::vector<uint64_t> ptr, std::vector<uint32_t> cols);

    PYCAUSET_DOOR(element) bool pair(uint64_t i, uint64_t j) const override;  // a binary search in row i
    std::unique_ptr<RowPass> pass() const override;
    std::unique_ptr<RowCursor> cursor() const override;
    PYCAUSET_DOOR(order) const SparseRows* sparse() const override { return &lists_; }
    PYCAUSET_DOOR(order) const SparseRows* sparse_transposed() const override;  // made once, on the first call

    uint64_t edges() const { return lists_.edges(); }
    uint64_t bytes() const;  // the lists' memory (both directions once the transpose exists)

private:
    std::vector<uint64_t> ptr_;
    std::vector<uint32_t> cols_;
    SparseRows lists_;
    mutable std::once_flag transposed_once_;
    mutable std::vector<uint64_t> tptr_;
    mutable std::vector<uint32_t> trows_;
    mutable SparseRows transposed_;
};

// Builds an Edges relation row by row from ranges of rows made in parallel: rows [i0, i1) give
// their columns through `emit` in row order. Collects each range's lists and joins them in order.
class EdgesBuilder {
public:
    explicit EdgesBuilder(uint64_t n);
    // A range's lists: counts per row and the columns, row after row.
    struct Range {
        uint64_t i0 = 0;
        std::vector<uint32_t> counts;  // one per row of the range
        std::vector<uint32_t> cols;
    };
    void add(Range&& r);  // thread-safe
    std::shared_ptr<const Edges> finish();

private:
    uint64_t n_;
    std::mutex mu_;
    std::vector<Range> ranges_;
};

}  // namespace pycauset::order
