// Internal to src/math: the scalar kernels' exact entry, shared by ScalarOps.cpp (its
// definition) and Conversions.cpp (a conversion is a multiply by one in the target dtype).
#pragma once

#include <memory>

#include "pycauset/math/ScalarOps.hpp"

namespace pycauset::detail {

// a op s computed in the dtype `out` (exact: no value bounds, no widening); keep_structure keeps
// the operand's class where the op preserves it, else the result is dense.
std::unique_ptr<MatrixBase> run_exact(const MatrixBase& a, DataType out, ScalarOpKind op, const ScalarArg& s,
                                      bool keep_structure = true);

}  // namespace pycauset::detail
