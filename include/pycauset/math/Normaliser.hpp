#pragma once
// The operand normaliser (review/features/NORMALISER.md): an operand brought,
// once, to the cheapest form the kernels of an operation read in bulk. The entry functions call
// it; kernels state the forms they take and throw on anything else (no element-by-element path).

#include <memory>

#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

// An operand as the kernels see it: the original, or a copy it owns.
class Operand {
public:
    explicit Operand(const MatrixBase& m) : m_(&m) {}
    Operand(const MatrixBase& original, std::unique_ptr<MatrixBase> copy)
        : m_(copy ? copy.get() : &original), held_(std::move(copy)) {}
    const MatrixBase& operator*() const { return *m_; }
    const MatrixBase* operator->() const { return m_; }

private:
    const MatrixBase* m_;
    std::unique_ptr<MatrixBase> held_;
};

// For kernels that read rows (element-wise ops, comparisons, reductions), in cost order:
//   - a view over causal bits not materialized (k * C, C +- C^T, ...): its packed class, one
//     parallel pass (read through the view, element-wise ops cost more than the packing), unless
//     `keep_bit_views` (a kernel reads the bits themselves, e.g. two closures);
//   - anything else as it is (the readers apply transposition, factors and conjugation).
Operand rows_operand(const MatrixBase& m, bool keep_bit_views = false);

// The orientation rule of every element-wise operation of two operands (+ - * /, comparisons,
// bitwise): A^T op B^T = (A op B)^T. True when the entry should run on the transposes and
// return the result transposed (an O(1) view): some operand is a transposed dense or triangular
// matrix (read in storage order once flipped; a lower triangle becomes the upper one the
// structure rules know) and no operand loses by the flip: an upper triangle (its structure) or
// another untransposed matrix (read across its rows). Diagonals, identities and dense rows,
// columns and 1 x 1 operands read the same either way. `absorbs`: the op's zero wins (multiply), so a lower
// triangle keeps the result lower whatever the other operand is. No windows.
bool runs_transposed(const MatrixBase& a, const MatrixBase& b, bool absorbs);

}  // namespace pycauset
