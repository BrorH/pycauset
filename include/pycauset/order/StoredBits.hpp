#pragma once
// Stored bits, the order layer's first representation (documentation/internals/Order Layer.md,
// "Relations and representations"): the storage of a DenseMatrix<bool> or TriangularMatrix<bool>,
// in storage orientation (views are the caller's: a transpose picks the other direction of a
// family). Its row blocks point into the storage, so the stored route copies nothing: in RAM
// and mapped storage directly, a file on the explicit read route through the stored-rows cursor (core/StoredRows.hpp),
// pieces of whole rows (about 4 MB, at least the family's block) with the next piece read ahead.
#include <memory>
#include <optional>

#include "pycauset/core/Doors.hpp"
#include "pycauset/order/Relation.hpp"

class MemoryMapper;

namespace pycauset {
class MatrixBase;
}

namespace pycauset::order {

class StoredBits final : public Relation {
public:
    // The stored bits of a DenseMatrix<bool> / TriangularMatrix<bool>; nullopt for any other class.
    static std::optional<StoredBits> of(const MatrixBase& m);

    PYCAUSET_DOOR(element) bool pair(uint64_t i, uint64_t j) const override;
    std::unique_ptr<RowPass> pass() const override;
    std::unique_ptr<RowCursor> cursor() const override;
    PYCAUSET_DOOR(order) const BitRows* resident() const override { return &all_; }
    const MemoryMapper* storage() const override { return mapper_.get(); }

private:
    StoredBits() = default;
    BitRows all_;  // every row: the layout with base at the storage's first byte
    std::shared_ptr<const MemoryMapper> mapper_;  // (held: the matrix may be written or closed meanwhile, catalog 866)
};

}  // namespace pycauset::order
