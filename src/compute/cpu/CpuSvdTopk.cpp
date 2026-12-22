// The k largest singular triplets of a real matrix by block Krylov-Schur on its Jordan-Wielandt
// operator (svd / svdvals with k; L11). Internal to src/compute/cpu: the entry is
// math/SvdTopk.cpp, which takes the dense route where it is measured faster.
//
// Why it holds: J = [[0, A], [A^T, 0]] ((m + n) x (m + n), symmetric) has the eigenvalues
// +-sigma_i of A's singular values and |m - n| zeros; the eigenvector of +sigma is
// [u; v] / sqrt(2) for A v = sigma u, A^T u = sigma v. Its 2k eigenvalues of largest magnitude
// are the pairs of A's k largest singular values, so the symmetric solver (every value checked
// by a fresh product of its vector, CpuBlockKrylov.cpp) gives them, and the vectors' halves
// give u and v. J is never formed: a block product is A times the lower half and A^T times
// the upper half (the shared product, dispatch_matmul: a file-backed or lazy A stays as it is),
// so one step costs a product with A and one with A^T, as ARPACK's svds on A^T A, without
// squaring A's condition. (Golub-Kahan bidiagonalization is the same Krylov space; this one
// reuses the solver whose residual checks, restarts and plans are proved.)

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
// The dense route's rule (measured: benchmarks/svd_topk.py, see svd_topk): at most kDenseBelow
// singular values in all, or k from these shares of min(m, n).
constexpr uint64_t kDenseBelow = 64;
constexpr double kDenseValuesFrom = 0.05, kDenseVectorsFrom = 0.05;
}  // namespace

std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> cpu::svd_topk(
    const MatrixBase& a, int k, int m, double tol, bool vectors, const char* op) {
    const uint64_t rows = a.rows(), cols = a.cols(), n = rows + cols;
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
        cpu_detail::block_krylov_subspace(n, 4, 2 * k, m) >= n) {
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
    // Y = J X for X, Y n x w row-major: the upper m rows A X_low, the lower n rows A^T X_up.
    cpu_detail::BlockOperator J;
    J.n = n;
    J.width = 4;
    J.matrix = nullptr;
    J.dtype = a.get_data_type();
    J.apply = [&](const double* x, uint64_t w, double* y) {
        DenseMatrix<double> xl(cols, w, std::string()), xu(rows, w, std::string());
        std::copy(x + rows * w, x + n * w, xl.data());
        std::copy(x, x + rows * w, xu.data());
        const auto yu = dispatch_matmul(a, xl);   // m x w
        const auto yl = dispatch_matmul(*at, xu); // n x w
        read_rows(*yu, 0, rows, y);
        read_rows(*yl, 0, cols, y + rows * w);
    };
    cpu_detail::BlockVectors bv;
    const bool want = vectors;
    const std::vector<std::complex<double>> vals =
        cpu_detail::block_krylov_schur(J, false, 2 * k, m, tol, want ? &bv : nullptr, op);
    // The k largest values (the + members; ties and pairs may make more than 2k values).
    std::vector<size_t> idx(vals.size());
    std::iota(idx.begin(), idx.end(), size_t{0});
    std::stable_sort(idx.begin(), idx.end(), [&](size_t x, size_t y) { return vals[x].real() > vals[y].real(); });
    if (idx.size() < static_cast<size_t>(k)) throw std::logic_error(std::string(op) + ": the solver returned too few values");
    const double top = std::abs(vals[idx[0]].real());
    const double tiny = 64.0 * std::numeric_limits<double>::epsilon() * std::sqrt(static_cast<double>(n)) * top;
    for (int t = 0; t < k; ++t) {
        const size_t j = idx[static_cast<size_t>(t)];
        const double sigma = vals[j].real();
        sv->data()[t] = std::max(sigma, 0.0);
        if (!want) continue;
        if (!(sigma > tiny))
            throw std::invalid_argument(std::string(op) + ": the singular value " + std::to_string(t) +
                                        " is 0 to rounding (k exceeds the rank): its singular vectors are not "
                                        "determined by the iterative solver; a smaller k, or the dense svd (no k)");
        // [u; v] / sqrt(2): each half normalized (both of norm 1 / sqrt(2) exactly; here to rounding).
        const double* x = bv.X.data() + static_cast<uint64_t>(bv.col[j]) * bv.n;
        double nu = 0.0, nv = 0.0;
        for (uint64_t i = 0; i < rows; ++i) nu += x[i] * x[i];
        for (uint64_t i = rows; i < n; ++i) nv += x[i] * x[i];
        nu = std::sqrt(nu);
        nv = std::sqrt(nv);
        if (u)
            for (uint64_t i = 0; i < rows; ++i) u->data()[i * static_cast<uint64_t>(k) + t] = x[i] / nu;
        if (vt)
            for (uint64_t i = 0; i < cols; ++i) vt->data()[static_cast<uint64_t>(t) * cols + i] = x[rows + i] / nv;
    }
    return std::make_tuple(std::move(Uo), std::move(S), std::move(VTo));
}

}  // namespace pycauset
