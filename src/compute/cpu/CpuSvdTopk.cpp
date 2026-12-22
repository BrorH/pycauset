// The k largest singular triplets of a real matrix by block Krylov-Schur on A^T A (svd / svdvals
// with k; L11). Internal to src/compute/cpu: the entry is
// math/SvdTopk.cpp, which takes the dense route where it is measured faster.
//
// Why it holds: G = A^T A (or A A^T for a wide A, the smaller side) is symmetric with the
// eigenvalues sigma_i^2 of A's singular values and the right (left) singular vectors as its
// eigenvectors, so the symmetric solver (every value checked by a fresh product of its vector,
// CpuBlockKrylov.cpp) gives the k largest, and u = A v / sigma the other side. G is never formed:
// a block product is A then A^T (the shared product, dispatch_matmul: a file-backed or lazy A
// stays as it is). This is SciPy's svds (ARPACK on A^H A). The values' residual tolerance is
// relative to sigma^2 (so a sigma is accurate to about tol / 2 of itself, and the squaring costs
// digits only for sigma below about 1e-4 of the largest). The Jordan-Wielandt operator
// [[0, A], [A^T, 0]] (no squaring) needed 2k values from a spectrum of +-pairs and converged
// 3-8x slower on random dense matrices (run 20261222T102342Z).

#include "CpuKernelsCommon.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace pycauset {

namespace {
// The dense route's rule: at most kDenseBelow singular values in all, or k from these shares of
// min(m, n). Measured on random dense n x n (benchmarks/svd_topk.py, runs 20261222T102504Z and
// 102610Z, the iterative route forced): values cross over near k = n / 40 (n = 4,000, k = 100:
// 7.96 s vs 8.05 s), triplets near k = n / 15 (the dense svd with vectors costs 1.5x more).
constexpr uint64_t kDenseBelow = 64;
constexpr double kDenseValuesFrom = 0.025, kDenseVectorsFrom = 0.067;
}  // namespace

std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> cpu::svd_topk(
    const MatrixBase& a, int k, int m, double tol, bool vectors, const char* op) {
    const uint64_t rows = a.rows(), cols = a.cols();
    const uint64_t kk = static_cast<uint64_t>(k);
    if (k <= 0 || kk > std::min(rows, cols)) throw std::invalid_argument(std::string(op) + ": k must be in [1, min(m, n)]");
    auto S = std::make_unique<DenseVector<double>>(kk, std::string());
    std::unique_ptr<DenseMatrix<double>> Uo, VTo;
    if (vectors) {
        Uo = std::make_unique<DenseMatrix<double>>(rows, kk, std::string());
        VTo = std::make_unique<DenseMatrix<double>>(kk, cols, std::string());
    }
    // The dense route: where the basis would reach J's size (the whole space), and where the
    // dense SVD is measured faster (a fixed rule of the shape and k, so the route and the values
    // do not depend on the machine; SvdTopk measurements in benchmarks/db, svd_topk). Its
    // leading k triplets, in float64 as the iterative route's.
    const uint64_t mn = std::min(rows, cols);
    const double dense_from = vectors ? kDenseVectorsFrom * static_cast<double>(mn) : kDenseValuesFrom * static_cast<double>(mn);
    if (mn <= kDenseBelow || static_cast<double>(k) >= dense_from ||
        cpu_detail::block_krylov_subspace(mn, 4, k, m) >= mn) {
        auto [u, s, vt] = pycauset::svd(a, false, vectors);
        std::vector<double> sv(mn);
        read_rows(*as_row_matrix(*s), 0, 1, sv.data());
        std::copy(sv.begin(), sv.begin() + k, S->data());
        if (vectors) {
            std::vector<double> row(std::max(mn, cols));
            for (uint64_t i = 0; i < rows; ++i) {
                read_rows(*u, i, i + 1, row.data());
                std::copy(row.begin(), row.begin() + k, Uo->data() + i * kk);
            }
            read_rows(*vt, 0, kk, VTo->data());
        }
        return std::make_tuple(std::move(Uo), std::move(S), std::move(VTo));
    }
    DenseVector<double>* sv = S.get();
    DenseMatrix<double>* u = Uo.get();
    DenseMatrix<double>* vt = VTo.get();
    const auto at = a.transpose();
    // G = A^T A (m >= n) or A A^T (m < n), the smaller side: Y = G X for X, Y p x w row-major,
    // two products a step.
    const bool tall = rows >= cols;
    const uint64_t p = tall ? cols : rows, q = tall ? rows : cols;
    const MatrixBase& first = tall ? a : *at;    // p -> q
    const MatrixBase& second = tall ? *at : a;   // q -> p
    cpu_detail::BlockOperator G;
    G.n = p;
    G.width = 4;
    G.matrix = nullptr;
    G.dtype = a.get_data_type();
    G.apply = [&](const double* x, uint64_t w, double* y) {
        DenseMatrix<double> xm(p, w, std::string());
        std::copy(x, x + p * w, xm.data());
        const auto z = dispatch_matmul(first, xm);  // q x w
        const auto yz = dispatch_matmul(second, *z);  // p x w
        read_rows(*yz, 0, p, y);
    };
    cpu_detail::BlockVectors bv;
    const std::vector<std::complex<double>> vals =
        cpu_detail::block_krylov_schur(G, false, k, m, tol, vectors ? &bv : nullptr, op);
    // G's eigenvalues sigma^2 >= 0, descending (|value| order; ties may add a few past k).
    if (vals.size() < static_cast<size_t>(k)) throw std::logic_error(std::string(op) + ": the solver returned too few values");
    const double top = std::sqrt(std::max(vals[0].real(), 0.0));
    const double tiny = 64.0 * std::numeric_limits<double>::epsilon() * std::sqrt(static_cast<double>(p)) * top;
    for (int t = 0; t < k; ++t) sv->data()[t] = std::sqrt(std::max(vals[static_cast<size_t>(t)].real(), 0.0));
    if (!vectors) return std::make_tuple(std::move(Uo), std::move(S), std::move(VTo));
    // The side the solver gave (G's unit eigenvectors) and the other one by one product: A v / sigma
    // (or A^T u / sigma), normalized.
    DenseMatrix<double> W(p, kk, std::string());
    for (int t = 0; t < k; ++t) {
        if (!(sv->data()[t] > tiny))
            throw std::invalid_argument(std::string(op) + ": the singular value " + std::to_string(t) +
                                        " is 0 to rounding (k exceeds the rank): its singular vectors are not "
                                        "determined by the iterative solver; a smaller k, or the dense svd (no k)");
        const double* x = bv.X.data() + static_cast<uint64_t>(bv.col[static_cast<size_t>(t)]) * bv.n;
        for (uint64_t i = 0; i < p; ++i) W.data()[i * kk + static_cast<uint64_t>(t)] = x[i];
    }
    const auto Z = dispatch_matmul(first, W);  // q x k
    std::vector<double> z(q * kk);
    read_rows(*Z, 0, q, z.data());
    for (uint64_t t = 0; t < kk; ++t) {
        double nz = 0.0;
        for (uint64_t i = 0; i < q; ++i) nz += z[i * kk + t] * z[i * kk + t];
        nz = std::sqrt(nz);
        for (uint64_t i = 0; i < q; ++i) z[i * kk + t] /= nz;
    }
    // tall: W holds V (n x k), z holds U (m x k); wide: W holds U, z holds V.
    const double* uu = tall ? z.data() : W.data();
    const double* vv = tall ? W.data() : z.data();
    std::copy(uu, uu + rows * kk, u->data());
    for (uint64_t i = 0; i < cols; ++i)
        for (uint64_t t = 0; t < kk; ++t) vt->data()[t * cols + i] = vv[i * kk + t];
    return std::make_tuple(std::move(Uo), std::move(S), std::move(VTo));
}

}  // namespace pycauset
