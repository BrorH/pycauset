#pragma once
// What a pending storage will hold (LAZY.md L3, "deferred storage"): the recipe of a lazy result.
// Consumers that can use it (a product's matrix-vector product, sum, trace, diagonal) read it
// from the storage before touching any element; everything else touches the elements, which
// computes them once (MemoryMapper::ensure). The concrete recipes live with their operations
// (ProductRecipe in math/LinearAlgebra.hpp).

class MemoryMapper;

namespace pycauset {

struct LazyRecipe {
    virtual ~LazyRecipe() = default;
    // Nesting depth (an operand's recipe counts): deep trees are computed at once (LAZY.md §7).
    int depth = 1;
    // Called on the thread that first reads the storage, before it is computed (and again by a
    // read after a failed attempt). Throwing stops the computation: the storage stays pending.
    virtual void before_realize() const {}
    // Called once the storage holds its values, before the recipe is dropped. Every recipe answers
    // it (no default: a new recipe cannot drop a cheaper form of its values by silence). A recipe
    // that is a representation of the values (a causal matrix's points or lists:
    // order/RelationMatrix.hpp) keeps itself in the storage's derived-value cache here, so its
    // shortcuts still answer after the build (catalog 854, "the Christmas miracle"). One that
    // holds operands as large as its result keeps nothing, and says why. The version is current.
    virtual void realized(MemoryMapper& storage) const = 0;
};

}  // namespace pycauset
