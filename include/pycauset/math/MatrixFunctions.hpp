#pragma once
// Matrix functions, scipy.linalg's expm / sqrtm / logm (math/MatrixFunctions.cpp; the kernels
// are compute/cpu/CpuMatrixFunctions.cpp).
//
// Result dtype: expm and sqrtm compute in NumPy's LAPACK dtype (integers and bool in float64,
// float16 / float32 in float32, complex in complex64 / complex128), as scipy; logm in float64 /
// complex128 (scipy's logm returns double precision for every input). sqrtm and logm of a real
// matrix are complex where an eigenvalue is a negative real number (the principal branch), real
// otherwise. Classes: a diagonal or identity matrix maps its diagonal (an identity keeps its
// class); a real symmetric or Hermitian matrix is V f(L) V^H by eigh and keeps its class (with
// complex values a real symmetric one stays symmetric, a Hermitian one is dense); a triangle stays
// a triangle (e^C of a strictly triangular C, such as a causal matrix, is the finite series of
// C^k / k!); everything else is dense.

#include <memory>

#include "pycauset/matrix/MatrixBase.hpp"

namespace pycauset {

struct MatrixFunctionResult {
    std::unique_ptr<MatrixBase> value;
    // sqrtm through a Schur form only (scipy's LinAlgWarning): an eigenvalue is exactly 0, or a
    // Sylvester solve of the recursion was perturbed. The value is returned either way.
    bool singular = false;
    bool ill_conditioned = false;
};

std::unique_ptr<MatrixBase> expm(const MatrixBase& a);
MatrixFunctionResult sqrtm(const MatrixBase& a);
// Raises linalg_error for a singular matrix (an exact zero eigenvalue): it has no logarithm.
std::unique_ptr<MatrixBase> logm(const MatrixBase& a);

}  // namespace pycauset
