// CpuSolver: iterative eigen solvers (Spectra) and batched gemv (split from CpuSolver.cpp).
#include <Spectra/GenEigsSolver.h>
#include <Spectra/Util/SimpleRandom.h>
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include <algorithm>
#include <complex>
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Float16.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/UnitVector.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/math/Eigen.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/MemoryHints.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/core/Nvtx.hpp"
#include <Eigen/Dense>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <bit>
#include <filesystem>
#include <vector>
#include <cstring>
#include <atomic>
#include <functional>
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include <iostream>
#include <limits>
#include <random>
#include "CpuKernelsCommon.hpp"

namespace pycauset {
using namespace cpu_detail;

namespace {
std::vector<double> to_memory_flat_real_square(const MatrixBase& m) {
    const uint64_t rows = m.rows();
    const uint64_t cols = m.cols();
    if (rows != cols) {
        throw std::runtime_error("Operation requires square matrix");
    }

    const uint64_t n = rows;
    std::vector<double> mat(n * n);
    // The typed row reader (no per-element virtual call); the accessor only where it can't read.
    if (pycauset::read_rows(m, 0, n, mat.data())) return mat;
    ParallelFor(0, n, [&](size_t i) {
        for (size_t j = 0; j < n; ++j) {
            mat[i * n + j] = m.get_element_as_double(static_cast<uint64_t>(i), static_cast<uint64_t>(j));
        }
    });
    return mat;
}

} // namespace

namespace {

// y = A x through the matvec entry (math/LinearAlgebra.cpp), so every structure, dtype and
// storage (RAM or disk-backed) works here. Spectra drives it.
class MatVecOperator {
public:
    using Scalar = double;
    MatVecOperator(CpuSolver& solver, const MatrixBase& a)
        : solver_(solver), a_(a), n_(a.rows()), x_(n_, "") {}
    Eigen::Index rows() const { return static_cast<Eigen::Index>(n_); }
    Eigen::Index cols() const { return static_cast<Eigen::Index>(n_); }
    void perform_op(const double* x_in, double* y_out) const {
        std::memcpy(x_.data(), x_in, n_ * sizeof(double));
        auto y = pycauset::matrix_vector_multiply(a_, x_);
        if (auto* d = dynamic_cast<const DenseVector<double>*>(y.get()); d && d->get_scalar() == 1.0) {
            std::memcpy(y_out, d->data(), n_ * sizeof(double));
        } else {
            for (uint64_t i = 0; i < n_; ++i) y_out[i] = y->get_element_as_double(i);
        }
        // An inf or nan in the matrix: Spectra's Schur step failed with an unrelated message, or
        // the values came back nan (as the block solver, which checks its products too).
        if (!std::all_of(y_out, y_out + n_, [](double v) { return std::isfinite(v); }))
            throw std::runtime_error("eigvals_arnoldi: a matrix-vector product is not finite (inf or nan in the matrix)");
        if (products_++ == 0) first_zero_ = std::all_of(y_out, y_out + n_, [](double v) { return v == 0.0; });
        // Spectra squares its vectors' entries (norms, its Schur step): for a matrix scaled by
        // 1e-200 they underflowed ("a matrix-vector product is not finite"), by 1e160 overflowed
        // ("Schur decomposition failed"). The first nonzero product fixes a power of two that
        // brings its largest entry near 1 when that lies outside [2^-400, 2^400] (else 1); every
        // product is multiplied by it and the eigenvalues divided: exact, so a matrix in the
        // normal range gives the same values as without it.
        if (scale_ == 0.0) {
            double mx = 0.0;
            for (uint64_t i = 0; i < n_; ++i) mx = std::max(mx, std::abs(y_out[i]));
            if (mx > 0.0) {
                const int e = std::ilogb(mx);
                scale_ = (e < -400 || e > 400) ? std::ldexp(1.0, -e) : 1.0;
            }
        }
        if (scale_ != 0.0 && scale_ != 1.0)
            for (uint64_t i = 0; i < n_; ++i) y_out[i] *= scale_;
    }
    // Whether the first product since the last reset (the solver's A v0) was exactly zero.
    bool first_product_zero() const { return first_zero_; }
    void reset_count() { products_ = 0; first_zero_ = false; scale_ = 0.0; }
    // The factor every product was multiplied by (1 when none).
    double scale() const { return scale_ == 0.0 ? 1.0 : scale_; }

private:
    CpuSolver& solver_;
    const MatrixBase& a_;
    uint64_t n_;
    mutable DenseVector<double> x_;
    mutable uint64_t products_ = 0;
    mutable bool first_zero_ = false;
    mutable double scale_ = 0.0;  // 0: not yet fixed
};

std::string tol_str(double tol) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3g", tol);
    return b;
}

// LAPACK's skew solve of eigvals_skew (below): mu ascending, -iA's eigenvalues.
std::vector<double> skew_hermitian_solve(const MatrixBase& a, std::vector<std::complex<double>>& h, bool vectors,
                                         const char* op);

// Spectra's init() starts from v = A v0 / ||A v0|| (v0 its fixed-seed random vector) without a
// guard: for the zero matrix that is 0 / 0, every Ritz value was nan and the solver raised
// ("TridiagEigen: eigen decomposition failed"). The first product is checked; only when it is
// exactly zero is `a` read, row by row. All zero: returns false (every eigenvalue is 0, exactly).
// Otherwise a column j holding a nonzero gives the start v0 + e_j, whose product A v0 + A e_j
// = A e_j is that column: not zero.
template <class Solver>
bool start_krylov(Solver& eigs, MatVecOperator& op, const MatrixBase& a) {
    eigs.init();
    if (!op.first_product_zero()) return true;
    const uint64_t n = a.rows();
    std::vector<double> row(n);
    uint64_t col = n;
    for (uint64_t i = 0; i < n && col == n; ++i) {
        if (!read_rows(a, i, i + 1, row.data())) {
            for (uint64_t j = 0; j < n; ++j) row[j] = a.get_element_as_double(i, j);
        }
        for (uint64_t j = 0; j < n; ++j) {
            if (row[j] != 0.0) {
                col = j;
                break;
            }
        }
    }
    if (col == n) return false;
    Eigen::VectorXd v0 = Spectra::SimpleRandom<double>(0).random_vec(static_cast<Eigen::Index>(n));
    v0(static_cast<Eigen::Index>(col)) += 1.0;
    op.reset_count();
    eigs.init(v0.data());
    if (op.first_product_zero()) {
        throw std::runtime_error("eigvals_arnoldi: the starting vector's product is zero for a nonzero matrix");
    }
    return true;
}

}  // namespace


// Top-k eigenvalues by magnitude: symmetric and antisymmetric (`skew`) input -> block
// Krylov-Schur (block_krylov_schur, CpuBlockKrylov.cpp; every value checked with a fresh product), otherwise
// implicitly restarted Arnoldi (Spectra, complex). Convergence is checked against `tol`;
// non-convergence raises instead of returning approximations. Small problems where Krylov
// parameters can't be satisfied use a dense eigensolver. `out` is DenseVector<double> for the
// symmetric path and DenseVector<complex<double>> otherwise.
// The convergence test is a residual one: ||A x - theta x|| <= tol * max(|theta|,
// eps^(2/3)) for a unit Ritz vector x, so theta is an exact eigenvalue of a matrix within that
// distance of A. For a normal A that bounds theta's error; for a non-normal A no residual test
// does (the causal matrix, nilpotent, gave "converged" values of modulus 0.09-6.4, each an
// eigenvalue of a matrix within about 1e-15 ||A|| of it). The docstring says so.
void CpuSolver::eigvals_arnoldi(const MatrixBase& a, VectorBase& out, int k, int m, double tol, bool skew) {
    if (k <= 0 || m < 0) {
        throw std::invalid_argument("CpuSolver::eigvals_arnoldi requires a positive k and m >= 0");
    }
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("CpuSolver::eigvals_arnoldi requires a square matrix");
    }
    const int64_t n = static_cast<int64_t>(a.rows());
    if (k > n) {
        throw std::invalid_argument("CpuSolver::eigvals_arnoldi: k exceeds the matrix size");
    }
    if (out.size() < static_cast<uint64_t>(k)) {
        throw std::invalid_argument("CpuSolver::eigvals_arnoldi output vector is too small");
    }
    auto* out_real = dynamic_cast<DenseVector<double>*>(&out);
    auto* out_cplx = dynamic_cast<DenseVector<std::complex<double>>*>(&out);
    if (!out_real && !out_cplx) {
        throw std::runtime_error("CpuSolver::eigvals_arnoldi output must be a float64 or complex128 vector");
    }
    const bool symmetric = out_real != nullptr;
    constexpr int kMaxRestarts = 1000;

    // Sort by |lambda| descending; ties broken by real then imaginary part (deterministic).
    auto write_sorted = [&](std::vector<std::complex<double>> vals) {
        std::stable_sort(vals.begin(), vals.end(), [](const auto& x, const auto& y) {
            if (std::abs(x) != std::abs(y)) return std::abs(x) > std::abs(y);
            if (x.real() != y.real()) return x.real() > y.real();
            return x.imag() > y.imag();
        });
        for (int i = 0; i < k; ++i) {
            if (symmetric) out_real->set(i, vals[i].real());
            else out_cplx->set(i, vals[i]);
        }
    };

    // Structure rule (as eigvals): a triangular (either orientation), diagonal or identity
    // matrix's eigenvalues are its diagonal entries, exactly, with no iteration. The causal
    // matrix is strictly triangular: Arnoldi's values for it were far from its eigenvalues (all
    // 0), see above. As in eigvals, an inf or nan element (or scale) skips the rule: NumPy
    // raises there, and the iteration does too; the diagonal alone would hide it.
    {
        const Structure st = a.get_structure();
        if ((st == Structure::TRIANGULAR || st == Structure::DIAGONAL || st == Structure::IDENTITY) &&
            !a.is_subview()) {
            const std::complex<double> f = a.get_scalar();
            bool finite = std::isfinite(f.real()) && std::isfinite(f.imag());
            if (finite && st == Structure::TRIANGULAR && !is_integer_or_bit(a.get_data_type())) {
                std::vector<double> row(static_cast<size_t>(n));
                for (int64_t i = 0; i < n && finite; ++i) {
                    finite = read_rows(a, static_cast<uint64_t>(i), static_cast<uint64_t>(i) + 1, row.data()) &&
                             std::all_of(row.begin(), row.end(), [](double v) { return std::isfinite(v); });
                }
            }
            std::vector<std::complex<double>> d(static_cast<size_t>(n));
            if (finite && read_diagonal(a, d.data()) &&
                std::all_of(d.begin(), d.end(), [](const std::complex<double>& z) {
                    return std::isfinite(z.real()) && std::isfinite(z.imag());
                })) {
                write_sorted(std::move(d));
                return;
            }
        }
    }

    // Single-precision input is multiplied in single precision (its products are rounded to
    // float32): a residual below its eps of the largest value is out of reach, and asking for
    // one ran every restart before "did not converge" (minutes at m = 150). Checked
    // before the dense route for small input too, so the documented error does not depend on n
    // (round 26: n = 20 symmetric float32 accepted tol=1e-8).
    if (a.get_data_type() == DataType::FLOAT32 && tol < static_cast<double>(std::numeric_limits<float>::epsilon())) {
        throw std::invalid_argument("eigvals_arnoldi: tol=" + tol_str(tol) +
                                    " is below float32's precision (1.19e-07): float32 input is multiplied in "
                                    "single precision; a larger tol, or the input as float64 for more digits");
    }

    // Krylov constraints (the sizes from which the iteration runs; below them a dense solver):
    // k < m <= n for symmetric input, k + 2 <= m <= n otherwise (Arnoldi's; the antisymmetric
    // solver keeps it). m = 0: the default (max(2k + 1, 30); the block solver's its own).
    const int64_t m_given = m > 0 ? m : std::max<int64_t>(2 * static_cast<int64_t>(k) + 1, 30);
    const int64_t min_ncv = symmetric ? k + 1 : k + 2;
    const int64_t ncv = std::min<int64_t>(n, std::max<int64_t>(m_given, std::max<int64_t>(min_ncv, 2 * k + 1)));
    // The block solver's basis reaching n (k about n / 2 or more, or n below its default
    // subspace) spans the whole space: the dense solver is exact there and needs less memory than
    // the basis and its products (n = 600, k = 300: 67 s against 0.2).
    if (ncv < min_ncv || n <= 2 ||
        ((symmetric || skew) && block_krylov_subspace(a, k, m) >= static_cast<uint64_t>(n))) {
        // Too small for a Krylov method: dense eigensolver on the materialized matrix.
        // The typed reader in one call (it read each element virtually).
        auto plain = convert(a, DataType::FLOAT64);
        const Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> dense(
            static_cast<const DenseMatrix<double>&>(*plain).data(), n, n);
        // As the iterative solvers (their products are checked): Eigen returned nan values.
        if (!dense.allFinite()) throw std::runtime_error("eigvals_arnoldi: the matrix has an inf or nan element");
        std::vector<std::complex<double>> vals;
        // Symmetric and antisymmetric: LAPACK, as eigvalsh and eigvals_skew (Eigen's solvers here
        // took 6-15x their time once the basis reached n: n = 2000, k = 1000 19-23 s against
        // 1.3-3.4; round 21).
        if (symmetric) {
            DenseVector<double> w(static_cast<uint64_t>(n), std::string());
            eigvalsh(*plain, w);  // ascending
            for (int64_t i = 0; i < n; ++i) vals.emplace_back(w.data()[i], 0.0);
        } else if (skew) {
            // -iA is Hermitian: its real eigenvalues mu give A's i mu, real parts 0. The spectrum is
            // +- pairs exactly (and 0 for odd n), the solver's mu only to rounding: the ascending
            // mu_i and mu_(n-1-i) give the pair +-(mu_(n-1-i) - mu_i) / 2, so the order is +i mu
            // before -i mu as from the block solver (-4.358898943540673 sorted before +...672).
            std::vector<std::complex<double>> h;
            const std::vector<double> mu = skew_hermitian_solve(*plain, h, false, "eigvals_arnoldi");  // ascending
            for (int64_t i = 0; i < n / 2; ++i) {
                const double p = 0.5 * (mu[static_cast<size_t>(n - 1 - i)] - mu[static_cast<size_t>(i)]);
                vals.emplace_back(0.0, p);
                vals.emplace_back(0.0, -p);
            }
            if (n % 2) vals.emplace_back(0.0, 0.0);
        } else {
            Eigen::EigenSolver<Eigen::MatrixXd> es(dense, false);
            for (int64_t i = 0; i < n; ++i) vals.push_back(es.eigenvalues()(i));
        }
        write_sorted(std::move(vals));
        return;
    }
    if (symmetric || skew) {
        write_sorted(block_krylov_schur(a, skew, k, m, tol));
        return;
    }

    MatVecOperator op(*this, a);
    std::vector<std::complex<double>> vals;
    Spectra::GenEigsSolver<MatVecOperator> eigs(op, k, ncv);
    if (!start_krylov(eigs, op, a)) {
        write_sorted(std::vector<std::complex<double>>(static_cast<size_t>(k)));  // the zero matrix
        return;
    }
    eigs.compute(Spectra::SortRule::LargestMagn, kMaxRestarts, tol, Spectra::SortRule::LargestMagn);
    if (eigs.info() != Spectra::CompInfo::Successful) {
        throw std::runtime_error("eigvals_arnoldi did not converge to tol=" + tol_str(tol) +
                                 " (Arnoldi, k=" + std::to_string(k) + ", m=" + std::to_string(ncv) +
                                 "); increase m or tol");
    }
    const Eigen::VectorXcd ev = eigs.eigenvalues();
    for (Eigen::Index i = 0; i < ev.size(); ++i) vals.push_back(ev(i) / op.scale());
    write_sorted(std::move(vals));
}

namespace {

// A real skew-symmetric A: M = -iA is Hermitian, and LAPACK's Hermitian solver gives its real
// eigenvalues mu with orthonormal eigenvectors u, A u = i mu u: exact +- pairs in real-arithmetic
// accuracy (?geev's eigenvectors were not orthogonal within a repeated eigenvalue, so the
// Sorkin-Johnston W built from them was wrong). The row-major buffer of iA,
// read column-major, is (iA)^T = -iA. `vectors`: also compute u (columns of `h`, column-major).
std::vector<double> skew_hermitian_solve(const MatrixBase& a, std::vector<std::complex<double>>& h, bool vectors,
                                         const char* op) {
    const uint64_t n = a.rows();
    auto data = to_memory_flat_real_square(a);  // folds in the matrix scalar
    // ?heevd returns nan for an infinite element with info 0 (an exactly skew-symmetric matrix has
    // no nan: nan != -nan fails the check). NumPy's eigvalsh / eigh raise here.
    if (!std::all_of(data.begin(), data.end(), [](double x) { return std::isfinite(x); }))
        throw linalg_error("Eigenvalues did not converge");
    h.assign(n * n, {});
    for (uint64_t idx = 0; idx < n * n; ++idx) h[idx] = std::complex<double>(0.0, data[idx]);
    data.clear();
    data.shrink_to_fit();
    std::vector<double> mu(n);
    lapack_int info = LAPACKE_zheevd(LAPACK_COL_MAJOR, vectors ? 'V' : 'N', 'U', static_cast<lapack_int>(n),
        reinterpret_cast<lapack_complex_double*>(h.data()), static_cast<lapack_int>(n), mu.data());
    if (info > 0) throw std::runtime_error(std::string(op) + " failed to converge");
    if (info < 0) throw std::runtime_error(std::string(op) + ": illegal argument");
    return mu;
}

// The order of the eigenvalues i*mu, shared by eigvals_skew and eig_skew: descending |mu|;
// values whose |mu| agree to 1e-12 of the largest are one pair (or cluster) and go +i first.
// (The two functions used different orders, and the pair loop skipped pairs it did not swap.)
std::vector<size_t> skew_order(const std::vector<double>& mu) {
    const size_t n = mu.size();
    std::vector<size_t> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t x, size_t y) { return std::abs(mu[x]) > std::abs(mu[y]); });
    double scale = 0.0;
    for (double m : mu) scale = std::max(scale, std::abs(m));
    const double tol = 1e-12 * scale;
    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && std::abs(mu[idx[i]]) - std::abs(mu[idx[j]]) <= tol) ++j;
        std::stable_sort(idx.begin() + i, idx.begin() + j, [&](size_t x, size_t y) { return mu[x] > mu[y]; });
        i = j;
    }
    return idx;
}

}  // namespace

void CpuSolver::eigvals_skew(const MatrixBase& a, VectorBase& out, int k) {
    if (k <= 0) {
        throw std::invalid_argument("CpuSolver::eigvals_skew requires positive k");
    }
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("CpuSolver::eigvals_skew requires a square matrix");
    }

    auto* out_c = dynamic_cast<DenseVector<std::complex<double>>*>(&out);
    if (!out_c) {
        throw std::runtime_error("CpuSolver::eigvals_skew output must be DenseVector<complex<double>>");
    }

    const uint64_t n = a.rows();
    const int kk = std::min(k, static_cast<int>(n));
    std::vector<std::complex<double>> h;
    const std::vector<double> mu = skew_hermitian_solve(a, h, false, "eigvals_skew");
    const std::vector<size_t> order = skew_order(mu);
    for (int t = 0; t < kk; ++t) out_c->set(t, std::complex<double>(0.0, mu[order[t]]));
}

void CpuSolver::eig_skew(const MatrixBase& a, VectorBase& eigenvalues, MatrixBase& eigenvectors, int k) {
    if (k <= 0) {
        throw std::invalid_argument("CpuSolver::eig_skew requires positive k");
    }
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("CpuSolver::eig_skew requires a square matrix");
    }

    auto* out_w = dynamic_cast<DenseVector<std::complex<double>>*>(&eigenvalues);
    auto* out_v = dynamic_cast<DenseMatrix<std::complex<double>>*>(&eigenvectors);
    if (!out_w || !out_v) {
        throw std::runtime_error("CpuSolver::eig_skew output must be complex<double> vector + matrix");
    }

    const uint64_t n = a.rows();
    const int kk = std::min(k, static_cast<int>(n));
    if (eigenvectors.rows() != n || eigenvectors.cols() != static_cast<uint64_t>(kk)) {
        throw std::invalid_argument("CpuSolver::eig_skew eigenvectors matrix bad shape");
    }

    std::vector<std::complex<double>> h;
    const std::vector<double> mu = skew_hermitian_solve(a, h, true, "eig_skew");
    const std::vector<size_t> order = skew_order(mu);
    for (int t = 0; t < kk; ++t) {
        const size_t src = order[t];
        out_w->set(t, std::complex<double>(0.0, mu[src]));
        for (uint64_t r = 0; r < n; ++r) out_v->set(r, t, h[src * n + r]);
    }
}

} // namespace pycauset
