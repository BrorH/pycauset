// svd / svdvals with k (L11): the entry's checks; the solver is cpu::svd_topk (CpuSvdTopk.cpp).
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/Types.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace pycauset {

std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> svd_topk(
    const MatrixBase& a, int k, int m, double tol, bool vectors) {
    const char* op = vectors ? "svd" : "svdvals";
    const uint64_t mn = std::min(a.rows(), a.cols());
    if (k <= 0) throw std::invalid_argument(std::string(op) + ": k must be positive, got " + std::to_string(k));
    if (static_cast<uint64_t>(k) > mn)
        throw std::invalid_argument(std::string(op) + ": k (" + std::to_string(k) + ") exceeds min(m, n) (" +
                                    std::to_string(mn) + ")");
    if (m < 0) throw std::invalid_argument(std::string(op) + ": m must be positive, got " + std::to_string(m));
    if (!(tol > 0.0) || !(tol < 1.0))
        throw std::invalid_argument(std::string(op) + ": tol must be in (0, 1), got " + std::to_string(tol));
    // The solver works in real arithmetic (the Jordan-Wielandt operator of a complex matrix is
    // Hermitian, not real symmetric).
    if (is_complex_dtype(a.get_data_type()))
        throw dtype_error(std::string(op) + " with k: real matrices (the top-k solver works in real arithmetic); "
                          "without k: every singular value of a complex matrix");
    return cpu::svd_topk(a, k, m, tol, vectors, op);
}

}  // namespace pycauset
