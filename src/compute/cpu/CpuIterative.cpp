// cpu::eig_topk (the top-k eigenpairs: structure rules, the dense route, the block solver
// call, Spectra Arnoldi for general input), eigvals_arnoldi (a forwarder to it), and the dense
// skew solvers.
#include "pycauset/core/ClassQuestions.hpp"
#include <Spectra/GenEigsSolver.h>
#include <Spectra/Util/SimpleRandom.h>
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryPlan.hpp"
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
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/matrix/DiagonalMatrix.hpp"
#include "pycauset/matrix/IdentityMatrix.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/math/ViewValue.hpp"
#include <Eigen/Dense>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>
#include <cstring>
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include <limits>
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
    pycauset::read_rows(m, 0, n, mat.data());
    return mat;
}

} // namespace

namespace {

// y = A x through the matvec entry (math/MatVec.cpp), so every structure, dtype and
// storage (RAM or disk-backed) works here. Spectra drives it.
class MatVecOperator {
public:
    using Scalar = double;
    MatVecOperator(const MatrixBase& a, const char* op)
        : a_(a), n_(a.rows()), x_(n_, ""), op_(op) {}
    Eigen::Index rows() const { return static_cast<Eigen::Index>(n_); }
    Eigen::Index cols() const { return static_cast<Eigen::Index>(n_); }
    void perform_op(const double* x_in, double* y_out) const {
        core::long_run_check_interrupt();  // Ctrl-C between Arnoldi's steps (small products are no long loop)
        std::memcpy(x_.data(), x_in, n_ * sizeof(double));
        auto y = pycauset::matrix_vector_multiply(a_, x_);
        if (const double* d = cls::data<double>(*y); d && y->get_scalar() == 1.0) {
            std::memcpy(y_out, d, n_ * sizeof(double));
        } else {
            for (uint64_t i = 0; i < n_; ++i) y_out[i] = y->get_element_as_double(i);
        }
        // An inf or nan in the matrix: Spectra's Schur step failed with an unrelated message, or
        // the values came back nan (as the block solver, which checks its products too).
        if (!std::all_of(y_out, y_out + n_, [](double v) { return std::isfinite(v); }))
            throw std::runtime_error(std::string(op_) + ": a matrix-vector product is not finite (inf or nan in the matrix)");
        if (products_++ == 0) first_zero_ = std::all_of(y_out, y_out + n_, [](double v) { return v == 0.0; });
        // Spectra squares its vectors' entries (norms, its Schur step): for a matrix scaled by
        // 1e-200 they underflow ("a matrix-vector product is not finite"), by 1e160 overflow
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
    const MatrixBase& a_;
    uint64_t n_;
    mutable DenseVector<double> x_;
    mutable uint64_t products_ = 0;
    mutable bool first_zero_ = false;
    mutable double scale_ = 0.0;  // 0: not yet fixed
    const char* op_;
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
// guard: for the zero matrix that is 0 / 0, every Ritz value is nan and the solver raises
// ("TridiagEigen: eigen decomposition failed"). The first product is checked; only when it is
// exactly zero is `a` read, row by row. All zero: returns false (every eigenvalue is 0, exactly).
// Otherwise a column j holding a nonzero gives the start v0 + e_j, whose product A v0 + A e_j
// = A e_j is that column: not zero.
template <class Solver>
bool start_krylov(Solver& eigs, MatVecOperator& mv, const MatrixBase& a, const char* op) {
    eigs.init();
    if (!mv.first_product_zero()) return true;
    const uint64_t n = a.rows();
    std::vector<double> row(n);
    uint64_t col = n;
    for (uint64_t i = 0; i < n && col == n; ++i) {
        read_rows(a, i, i + 1, row.data());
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
    mv.reset_count();
    eigs.init(v0.data());
    if (mv.first_product_zero()) {
        throw std::runtime_error(std::string(op) + ": the starting vector's product is zero for a nonzero matrix");
    }
    return true;
}

}  // namespace


namespace {

// The order of top-k results: |value| descending; values whose magnitudes agree to 1e-12 of the
// largest are ties (a +- pair of a symmetric matrix agrees only to rounding: -5.0000000000002
// came before +5), ordered by the larger real part, then the larger imaginary part. The indices
// of `vals` in that order (as skew_order: sorted by magnitude, then each run of ties re-sorted).
std::vector<size_t> topk_order(const std::vector<std::complex<double>>& vals) {
    const size_t n = vals.size();
    std::vector<size_t> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t p, size_t q) { return std::abs(vals[p]) > std::abs(vals[q]); });
    const double tie = n ? 1e-12 * std::abs(vals[idx[0]]) : 0.0;
    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && std::abs(vals[idx[i]]) - std::abs(vals[idx[j]]) <= tie) ++j;
        std::stable_sort(idx.begin() + static_cast<std::ptrdiff_t>(i), idx.begin() + static_cast<std::ptrdiff_t>(j),
                         [&](size_t p, size_t q) {
                             if (vals[p].real() != vals[q].real()) return vals[p].real() > vals[q].real();
                             return vals[p].imag() > vals[q].imag();
                         });
        i = j;
    }
    return idx;
}

// The outputs of a top-k solve: the values (float64 or complex128) and, when asked for, the
// n x k eigenvector matrix (float64 or complex128, row-major, new storage).
struct TopkOut {
    DenseVector<double>* wr = nullptr;
    DenseVector<std::complex<double>>* wc = nullptr;
    DenseMatrix<double>* vr = nullptr;
    DenseMatrix<std::complex<double>>* vc = nullptr;
    uint64_t n = 0;
    uint64_t k = 0;
    bool vectors() const { return vr != nullptr || vc != nullptr; }
    void value(uint64_t t, std::complex<double> z) {
        if (wr) wr->set(t, z.real());
        else wc->set(t, z);
    }
    // Column t from g(i), component i of the vector (double or complex<double>).
    template <class G>
    void column(uint64_t t, const G& g) {
        if (vr) {
            double* d = vr->data();
            ParallelFor(0, n, [&](size_t i) { d[i * k + t] = std::real(g(i)); });
        } else if (vc) {
            std::complex<double>* d = vc->data();
            ParallelFor(0, n, [&](size_t i) { d[i * k + t] = std::complex<double>(g(i)); });
        }
    }
};

// Writes the k leading candidates: value j is vals[j] times `factor`, its vector component i
// vec(j, i).
template <class Vec>
void finish_topk(TopkOut& out, std::vector<std::complex<double>> vals, std::complex<double> factor, const Vec& vec) {
    if (factor != std::complex<double>(1.0, 0.0))
        for (std::complex<double>& z : vals) z *= factor;
    const std::vector<size_t> order = topk_order(vals);
    for (uint64_t t = 0; t < out.k; ++t) {
        const size_t j = order[t];
        out.value(t, vals[j]);
        if (out.vectors()) out.column(t, [&](size_t i) { return vec(j, i); });
    }
}

}  // namespace

// The k eigenvalues of largest magnitude and, when `vectors` is given, their unit eigenvectors
// (eigh / eig / eigvalsh / eigvals with k, eigvals_arnoldi). Symmetric and antisymmetric input
// (`kind`, decided exactly by the caller) -> block Krylov-Schur (block_krylov_schur,
// CpuBlockKrylov.cpp; every value checked with a fresh product of its vector), otherwise
// implicitly restarted Arnoldi (Spectra, complex; its vectors checked the same way here).
// Convergence is checked against `tol`; non-convergence raises instead of returning
// approximations. Small problems where Krylov parameters can't be satisfied use a dense
// eigensolver. The values are multiplied by `factor` before they are ordered (i for iD = i B,
// computed on B); the order is topk_order's.
// The convergence test is a residual one: ||A x - theta x|| <= tol * max(|theta|,
// eps^(2/3)) for a unit Ritz vector x, so theta is an exact eigenvalue of a matrix within that
// distance of A. For a normal A that bounds theta's error, and x's error by that over the gap to
// the next eigenvalue; for a non-normal A no residual test does (the causal matrix, nilpotent,
// gave "converged" values of modulus 0.09-6.4, each an eigenvalue of a matrix within about
// 1e-15 ||A|| of it). The docstrings say so.
void cpu::eig_topk(const MatrixBase& a, VectorBase& values, MatrixBase* vectors, int k, int m, double tol,
                         TopkKind kind, std::complex<double> factor, const char* op) {
    if (k <= 0 || m < 0) {
        throw std::invalid_argument("eig_topk: requires a positive k and m >= 0");
    }
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("eig_topk: requires a square matrix");
    }
    const int64_t n = static_cast<int64_t>(a.rows());
    if (k > n) {
        throw std::invalid_argument(std::string(op) + ": k exceeds the matrix size");
    }
    if (values.size() < static_cast<uint64_t>(k)) {
        throw std::invalid_argument("eig_topk: output vector is too small");
    }
    TopkOut out;
    out.n = static_cast<uint64_t>(n);
    out.k = static_cast<uint64_t>(k);
    // The outputs the entry made: a float64 or complex128 vector, and matrix (cls::expect throws
    // for another class).
    const bool complex_out = values.get_data_type() == DataType::COMPLEX_FLOAT64;
    if (complex_out) out.wc = &cls::expect<DenseVector<std::complex<double>>>(values);
    else out.wr = &cls::expect<DenseVector<double>>(values);
    if (vectors) {
        if (vectors->get_data_type() == DataType::COMPLEX_FLOAT64) out.vc = &cls::expect<DenseMatrix<std::complex<double>>>(*vectors);
        else out.vr = &cls::expect<DenseMatrix<double>>(*vectors);
        if (vectors->rows() != out.n || vectors->cols() != out.k || vectors->is_subview() || vectors->is_transposed())
            throw std::runtime_error("eig_topk: eigenvectors must be a new n x k float64 or complex128 matrix");
    }
    const bool want = out.vectors();
    // The progress line: the block solver reports its convergence; Arnoldi's is unknown (the
    // time spent alone), not each pass's loop from 0 to 100%.
    const core::OwnProgress progress;
    const bool symmetric = kind == TopkKind::Symmetric;
    const bool skew = kind == TopkKind::Antisymmetric;
    constexpr int kMaxRestarts = 1000;

    // Structure rule (as eigvals): a triangular (either orientation), diagonal or identity
    // matrix's eigenvalues are its diagonal entries, exactly, with no iteration. The causal
    // matrix is strictly triangular: Arnoldi's values for it were far from its eigenvalues (all
    // 0), see above. As in eigvals, an inf or nan element (or scale) skips the rule: NumPy
    // raises there, and the iteration does too; the diagonal alone would hide it. A diagonal's
    // eigenvectors are the unit vectors; a triangular matrix's are not computed here.
    {
        const Structure st = a.get_structure();
        if ((st == Structure::TRIANGULAR || st == Structure::DIAGONAL || st == Structure::IDENTITY) &&
            !a.is_subview()) {
            if (want && st == Structure::TRIANGULAR)
                throw std::invalid_argument(
                    std::string(op) + ": the eigenvectors of a triangular matrix are not computed by the top-k "
                    "solver (its eigenvalues are its diagonal: the values alone, without the vectors; all the "
                    "eigenpairs without k)");
            const std::complex<double> f = a.get_scalar();
            bool finite = std::isfinite(f.real()) && std::isfinite(f.imag());
            if (finite && st == Structure::TRIANGULAR && !is_integer_or_bit(a.get_data_type())) {
                std::vector<double> row(static_cast<size_t>(n));
                for (int64_t i = 0; i < n && finite; ++i) {
                    read_rows(a, static_cast<uint64_t>(i), static_cast<uint64_t>(i) + 1, row.data());
                    finite = std::all_of(row.begin(), row.end(), [](double v) { return std::isfinite(v); });
                }
            }
            std::vector<std::complex<double>> d(static_cast<size_t>(n));
            if (finite) read_diagonal(a, d.data());
            if (finite &&
                std::all_of(d.begin(), d.end(), [](const std::complex<double>& z) {
                    return std::isfinite(z.real()) && std::isfinite(z.imag());
                })) {
                finish_topk(out, std::move(d), factor, [](size_t j, size_t i) { return i == j ? 1.0 : 0.0; });
                return;
            }
        }
    }

    // Single-precision input is multiplied in single precision (its products are rounded to
    // float32): a residual below its eps of the largest value is out of reach, and asking for
    // one would run every restart before "did not converge". Checked before the dense route for
    // small input too, so the documented error does not depend on n.
    if (a.get_data_type() == DataType::FLOAT32 && tol < static_cast<double>(std::numeric_limits<float>::epsilon())) {
        throw std::invalid_argument(std::string(op) + ": tol=" + tol_str(tol) +
                                    " is below float32's precision (1.19e-07): float32 input is multiplied in "
                                    "single precision; a larger tol, or the input as float64 for more digits");
    }

    // Krylov constraints (the sizes from which the iteration runs; below them a dense solver):
    // k < m <= n for symmetric input, k + 2 <= m <= n otherwise (Arnoldi's; the antisymmetric
    // solver keeps it). m = 0: the default (the block solver's its own; Arnoldi max(2k + 1, 60):
    // with 30 a random n = 6000 matrix did not converge in 1000 restarts, n = 3000 took 16.8 s
    // against 3.6 s with 60).
    const int64_t m_given = m > 0 ? m : std::max<int64_t>(2 * static_cast<int64_t>(k) + 1, kind == TopkKind::General ? 60 : 30);
    const int64_t min_ncv = symmetric ? k + 1 : k + 2;
    const int64_t ncv = std::min<int64_t>(n, std::max<int64_t>(m_given, std::max<int64_t>(min_ncv, 2 * k + 1)));
    // The block solver's basis reaching n (k about n / 2 or more, or n below its default
    // subspace) spans the whole space: the dense solver is exact there and needs less memory than
    // the basis and its products (n = 600, k = 300: 67 s against 0.2).
    // And where the dense solve is measured faster (an n of at most 8192: its copy about 1 GB;
    // a fixed rule, so the route and the values do not depend on the machine): an iterative solve
    // pays per expansion for its projected problem and residuals, a cost that grows with k. In
    // RAM, k from max(20, n / 90) for a stored matrix (n = 2000, k = 100: 7.8 s against 0.53 for
    // every eigenpair; k = 20 1.0x), k from n^2 / 12,500 for a causal closure, whose products
    // are bit operations (n = 2000: k = 200 0.56x, k = 400 1.18x; n = 4000: k = 400 0.51x).
    // Values only, the dense solve is 4-8x cheaper (LAPACK's values-only mode), so it pays from a
    // far smaller k (measured, eigvalsh: a closure from about n / 35 (2D n / 27, 4D n / 45), a
    // stored matrix from n / 115; the vectors' threshold would make k = 300 at n = 5000 run 4-8x
    // the dense solve).
    const bool closure = cls::closure(a) != nullptr;
    const double nd = static_cast<double>(n);
    const double dense_from = want ? (closure ? nd * nd / 12500.0 : std::max(20.0, nd / 90.0))
                                   : (closure ? nd / 35.0 : std::max(8.0, nd / 115.0));
    const bool dense_faster = n <= 8192 && static_cast<double>(k) >= dense_from;
    if (ncv < min_ncv || n <= 2 || dense_faster ||
        ((symmetric || skew) && block_krylov_subspace(a, k, m) >= static_cast<uint64_t>(n))) {
        // Too small for a Krylov method: dense eigensolver on the materialized matrix.
        // The typed reader reads the matrix in one call. Planned as the LAPACK entries (a basis
        // that reaches n comes here at any n): past RAM refused before the copy is written.
        const cpu::LapackWork work = symmetric || skew ? (want ? cpu::LapackWork::Eigh : cpu::LapackWork::Eigvalsh)
                                                       : (want ? cpu::LapackWork::Eig : cpu::LapackWork::Eigvals);
        const core::Plan plan(cpu::lapack_cost(work, static_cast<uint64_t>(n), static_cast<uint64_t>(n), 0,
                                               skew ? DataType::COMPLEX_FLOAT64 : DataType::FLOAT64));
        auto plain = convert(a, DataType::FLOAT64);
        const Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> dense(
            static_cast<const DenseMatrix<double>&>(*plain).data(), n, n);
        // As the iterative solvers (their products are checked): Eigen would return nan values.
        if (!dense.allFinite()) throw std::runtime_error(std::string(op) + ": the matrix has an inf or nan element");
        const size_t nn = static_cast<size_t>(n);
        std::vector<std::complex<double>> vals;
        // Symmetric and antisymmetric: LAPACK, as eigvalsh and eigvals_skew (Eigen's solvers here
        // take 6-15x their time once the basis reaches n). The vectors only when asked for: LAPACK's values-only mode is 2-5x
        // faster and rounds differently, so here eigvalsh(a, k) and eigh(a, k) agree to rounding
        // (documented), not bit for bit as on the iterative routes.
        if (symmetric) {
            DenseVector<double> w(static_cast<uint64_t>(n), std::string());
            std::unique_ptr<DenseMatrix<double>> V;
            if (want) {
                V = std::make_unique<DenseMatrix<double>>(static_cast<uint64_t>(n), static_cast<uint64_t>(n), std::string());
                eigh(*plain, w, *V);  // ascending; V's columns the vectors (row-major)
            } else {
                eigvalsh(*plain, w);
            }
            for (int64_t i = 0; i < n; ++i) vals.emplace_back(w.data()[i], 0.0);
            const double* v = want ? V->data() : nullptr;
            finish_topk(out, std::move(vals), factor, [&](size_t j, size_t i) { return v[i * nn + j]; });
        } else if (skew) {
            // -iA is Hermitian: its real eigenvalues mu give A's i mu, real parts 0. The spectrum is
            // +- pairs exactly (and 0 for odd n), the solver's mu only to rounding: the ascending
            // mu_i and mu_(n-1-i) give the pair +-(mu_(n-1-i) - mu_i) / 2, so the order is +i mu
            // before -i mu as from the block solver (-4.358898943540673 sorted before +...672).
            // The vector of +i mu is u_(n-1-i), that of -i mu its conjugate (A is real): an exact
            // conjugate pair, as from the block solver. Not for mu at rounding level (a zero
            // eigenvalue): there u's conjugate can be u itself (a real null vector), and the k
            // vectors were not orthonormal; those take LAPACK's own u_i and u_(n-1-i).
            std::vector<std::complex<double>> h;
            const std::vector<double> mu = skew_hermitian_solve(*plain, h, want, op);  // ascending
            const double top = n ? std::max(std::abs(mu.front()), std::abs(mu.back())) : 0.0;
            const double tiny = 64.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(n) * top;
            std::vector<std::pair<size_t, int>> src;  // (column of h, +1 as is / -1 conjugated)
            for (int64_t i = 0; i < n / 2; ++i) {
                const size_t hi = static_cast<size_t>(n - 1 - i), lo = static_cast<size_t>(i);
                const double p = 0.5 * (mu[hi] - mu[lo]);
                const bool zero = p <= tiny;
                vals.emplace_back(0.0, p);
                src.emplace_back(hi, 1);
                vals.emplace_back(0.0, -p);
                src.emplace_back(zero ? lo : hi, zero ? 1 : -1);
            }
            if (n % 2) {
                vals.emplace_back(0.0, 0.0);
                src.emplace_back(static_cast<size_t>(n / 2), 1);
            }
            finish_topk(out, std::move(vals), factor, [&](size_t j, size_t i) {
                const std::complex<double> z = h[src[j].first * nn + i];  // column-major
                return src[j].second > 0 ? z : std::conj(z);
            });
        } else {
            // LAPACK's ?geev, as eig / eigvals (Eigen's solver runs on one thread).
            DenseVector<std::complex<double>> w(static_cast<uint64_t>(n), std::string());
            std::unique_ptr<DenseMatrix<std::complex<double>>> V;
            if (want) {
                V = std::make_unique<DenseMatrix<std::complex<double>>>(static_cast<uint64_t>(n), static_cast<uint64_t>(n),
                                                                        std::string());
                eig(*plain, w, *V);  // unit columns, row-major
            } else {
                eigvals(*plain, w);
            }
            for (int64_t i = 0; i < n; ++i) vals.push_back(w.data()[i]);
            const std::complex<double>* v = want ? V->data() : nullptr;
            finish_topk(out, std::move(vals), factor, [&](size_t j, size_t i) { return v[i * nn + j]; });
        }
        return;
    }
    // The working set, planned in RAM (core/MemoryPlan.hpp) and refused up front with the sizes
    // (an allocation past the overcommit limit raised std::bad_alloc; one below it but past RAM
    // was OOM-killed mid-run). The block solver: its basis V and products W (n x m each) and
    // projection (m x m), at most two more n x m temporaries (a restart's V Y and W Y, or the Ritz
    // vectors X, A X and their fresh products), the n x k result and its copy. Arnoldi (Spectra):
    // its basis (n x m) and projection, the complex Ritz vectors (n x k) and the result.
    const double nd8 = 8.0 * nd, kd = static_cast<double>(k), out_bytes = want ? nd * kd * (out.vc ? 16.0 : 8.0) : 0.0;
    const uint64_t basis = symmetric || skew ? block_krylov_subspace(a, k, m) : static_cast<uint64_t>(ncv);
    const double md = static_cast<double>(basis);
    const double bytes = out_bytes + (symmetric || skew ? 4.0 * nd8 * md + 8.0 * md * md + (want ? nd8 * (kd + 2.0) : 0.0)
                                                        : nd8 * md + 8.0 * md * md + 2.0 * nd8 * kd);
    const std::string why = "the top-k solver's working set, k=" + std::to_string(k) + ": a Krylov basis of m=" +
                            std::to_string(basis) + " vectors of length n=" + std::to_string(n) +
                            (symmetric || skew ? ", their products and the Ritz vectors" : " and the Ritz vectors");
    core::Cost cost;
    cost.op = op;
    const uint64_t need = bytes >= 1.8e19 ? UINT64_MAX : static_cast<uint64_t>(bytes);
    cost.routes[0] = core::Route{"ram.topk", need, need, 0, 1.0, false};
    cost.bound_storage = false;
    cost.why = why.c_str();
    cost.hint = "A smaller k (and m) fits: the basis holds about 2 k columns";
    const core::Plan plan(cost);
    if (symmetric || skew) {
        BlockVectors bv;
        std::vector<std::complex<double>> vals = block_krylov_schur(a, skew, k, m, tol, want ? &bv : nullptr, op);
        finish_topk(out, std::move(vals), factor, [&](size_t j, size_t i) {
            const uint64_t c = static_cast<uint64_t>(bv.col[j]);
            const double re = bv.X[c * bv.n + i];
            if (bv.sign[j] == 0) return std::complex<double>(re, 0.0);
            const double im = bv.X[(c + 1) * bv.n + i];
            return std::complex<double>(re, bv.sign[j] > 0 ? im : -im);
        });
        return;
    }

    MatVecOperator mv(a, op);
    std::vector<std::complex<double>> vals;
    Spectra::GenEigsSolver<MatVecOperator> eigs(mv, k, ncv);
    if (!start_krylov(eigs, mv, a, op)) {  // the zero matrix: every value 0, the unit vectors
        finish_topk(out, std::vector<std::complex<double>>(static_cast<size_t>(k)), factor,
                    [](size_t j, size_t i) { return i == j ? 1.0 : 0.0; });
        return;
    }
    eigs.compute(Spectra::SortRule::LargestMagn, kMaxRestarts, tol, Spectra::SortRule::LargestMagn);
    if (eigs.info() != Spectra::CompInfo::Successful) {
        throw std::runtime_error(std::string(op) + " did not converge to tol=" + tol_str(tol) +
                                 " (Arnoldi, k=" + std::to_string(k) + ", m=" + std::to_string(ncv) +
                                 "); increase m or tol");
    }
    const Eigen::VectorXcd ev = eigs.eigenvalues();  // of the scaled operator
    Eigen::MatrixXcd X;
    if (want) {
        // The vectors checked as the block solver's: each multiplied afresh (its real and imaginary
        // parts, the same scaled operator), the residual within twice Spectra's own test plus the
        // products' rounding. Arnoldi's vectors come from its basis, not from a product of their own.
        X = eigs.eigenvectors();
        const double eps = std::numeric_limits<double>::epsilon();
        const double eps23 = std::pow(eps, 2.0 / 3.0);
        const double top = ev.size() ? std::abs(ev(0)) : 0.0;
        Eigen::VectorXd xr(n), xi(n), yr(n), yi(n);
        for (Eigen::Index j = 0; j < X.cols(); ++j) {
            xr = X.col(j).real();
            xi = X.col(j).imag();
            mv.perform_op(xr.data(), yr.data());
            mv.perform_op(xi.data(), yi.data());
            const Eigen::VectorXcd r = (yr.cast<std::complex<double>>() + std::complex<double>(0.0, 1.0) * yi.cast<std::complex<double>>()) -
                                       ev(j) * X.col(j);
            const double res = r.norm() / X.col(j).norm();
            const double thr = 2.0 * tol * std::max(eps23, std::abs(ev(j))) + 64.0 * eps * std::sqrt(static_cast<double>(n)) * top;
            if (!(res <= thr)) {
                char msg[320];
                std::snprintf(msg, sizeof msg,
                              "%s: the eigenvalue (%.17g%+.17gj) failed its residual check (||a x - w x|| = %.3g > "
                              "%.3g with a fresh product)",
                              op, ev(j).real() / mv.scale(), ev(j).imag() / mv.scale(), res / mv.scale(), thr / mv.scale());
                throw std::runtime_error(msg);
            }
        }
    }
    for (Eigen::Index i = 0; i < ev.size(); ++i) vals.push_back(ev(i) / mv.scale());
    finish_topk(out, std::move(vals), factor, [&](size_t j, size_t i) {
        return X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
    });
}

void cpu::eigvals_arnoldi(const MatrixBase& a, VectorBase& out, int k, int m, double tol, bool skew) {
    // Symmetric input has a float64 output (real values), everything else complex128.
    const bool symmetric = out.get_data_type() == DataType::FLOAT64;
    eig_topk(a, out, nullptr, k, m, tol,
             symmetric ? TopkKind::Symmetric : skew ? TopkKind::Antisymmetric : TopkKind::General,
             std::complex<double>(1.0, 0.0), "eigvals_arnoldi");
}

namespace {

// A real skew-symmetric A: M = -iA is Hermitian, and LAPACK's Hermitian solver gives its real
// eigenvalues mu with orthonormal eigenvectors u, A u = i mu u: exact +- pairs in real-arithmetic
// accuracy (?geev's eigenvectors are not orthogonal within a repeated eigenvalue, so a
// Sorkin-Johnston W built from them would be wrong). The row-major buffer of iA,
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

void cpu::eigvals_skew(const MatrixBase& a, VectorBase& out, int k) {
    if (k <= 0) {
        throw std::invalid_argument("eigvals_skew: requires positive k");
    }
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("eigvals_skew: requires a square matrix");
    }

    auto* out_c = &cls::expect<DenseVector<std::complex<double>>>(out);  // the entry made it

    const uint64_t n = a.rows();
    const int kk = std::min(k, static_cast<int>(n));
    std::vector<std::complex<double>> h;
    const std::vector<double> mu = skew_hermitian_solve(a, h, false, "eigvals_skew");
    const std::vector<size_t> order = skew_order(mu);
    for (int t = 0; t < kk; ++t) out_c->set(t, std::complex<double>(0.0, mu[order[t]]));
}

void cpu::eig_skew(const MatrixBase& a, VectorBase& eigenvalues, MatrixBase& eigenvectors, int k) {
    if (k <= 0) {
        throw std::invalid_argument("eig_skew: requires positive k");
    }
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("eig_skew: requires a square matrix");
    }

    auto* out_w = &cls::expect<DenseVector<std::complex<double>>>(eigenvalues);  // the entry made both
    auto* out_v = &cls::expect<DenseMatrix<std::complex<double>>>(eigenvectors);

    const uint64_t n = a.rows();
    const int kk = std::min(k, static_cast<int>(n));
    if (eigenvectors.rows() != n || eigenvectors.cols() != static_cast<uint64_t>(kk)) {
        throw std::invalid_argument("eig_skew: eigenvectors matrix bad shape");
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
