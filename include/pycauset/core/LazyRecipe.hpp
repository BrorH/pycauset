#pragma once
// What a pending storage will hold (LAZY.md L3, "deferred storage"): the recipe of a lazy result.
// Consumers that can use it (a product's matrix-vector product, sum, trace, diagonal) read it
// from the storage before touching any element; everything else touches the elements, which
// computes them once (MemoryMapper::ensure). The concrete recipes live with their operations
// (ProductRecipe in math/LinearAlgebra.hpp).

namespace pycauset {

struct LazyRecipe {
    virtual ~LazyRecipe() = default;
    // Nesting depth (an operand's recipe counts): deep trees are computed at once (LAZY.md §7).
    int depth = 1;
    // Called on the thread that first reads the storage, before it is computed (and again by a
    // read after a failed attempt). Throwing stops the computation: the storage stays pending.
    virtual void before_realize() const {}
};

}  // namespace pycauset
