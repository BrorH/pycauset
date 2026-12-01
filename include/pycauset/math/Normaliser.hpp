#pragma once
// The operand normaliser (review PLAN N.1b, review/features/NORMALISER.md): an operand brought,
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
    bool converted() const { return held_ != nullptr; }

private:
    const MatrixBase* m_;
    std::unique_ptr<MatrixBase> held_;
};

// For kernels that read rows (element-wise ops, comparisons, reductions), in cost order:
//   - a view over causal bits not materialized (k * C, C +- C^T, ...): its packed class, one
//     parallel pass (read through the view, element-wise ops cost more than the packing), unless
//     `keep_bit_views` (a kernel reads the bits themselves, e.g. two closures);
//   - an operand no row reader reads (a window of a structured or bit class): written out to
//     dense storage of its dtype (logical values, typed);
//   - anything else as it is (the readers apply transposition, factors and conjugation).
Operand rows_operand(const MatrixBase& m, bool keep_bit_views = false);

}  // namespace pycauset
