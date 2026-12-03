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

// The kernels for one result element type each (ScalarKernels.hpp; defined in ScalarKernels*.cpp,
// split for build time).
std::unique_ptr<MatrixBase> scalar_kernels_i8(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_i16(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_i32(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_i64(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_u8(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_u16(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_u32(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_u64(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_f32(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_f64(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_c64(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_c128(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_f32_structured(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_f64_structured(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_c64_structured(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);
std::unique_ptr<MatrixBase> scalar_kernels_c128_structured(const MatrixBase& a, ScalarOpKind op, const ScalarArg& s, bool keep_structure);

}  // namespace pycauset::detail
