// cpu::eig_topk (the top-k eigenpairs: structure rules, the dense route, the block solver
// call for every kind), eigvals_arnoldi (a forwarder to it), and the dense skew solvers.
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include <algorithm>
#include <complex>
#include <functional>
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

std::string tol_str(double tol) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3g", tol);
    return b;
}

// LAPACK's skew solve of eigvals_skew (below): mu ascending, -iA's eigenvalues.
std::vector<double> skew_hermitian_solve(const MatrixBase& a, std::vector<std::complex<double>>& h, bool vectors,
                                         const char* op);

}  // namespace


// The one order of top-k values (CpuKernelsCommon.hpp): |value| descending; values whose
// magnitudes agree to kTopkTie of the largest are ties (a +- pair of a symmetric matrix agrees
// only to rounding: -5.0000000000002 came before +5), ordered by the larger real part, then the
// larger imaginary part (+i first for i mu). The indices of `vals` in that order.
std::vector<size_t> cpu_detail::topk_order(const std::vector<std::complex<double>>& vals) {
    const size_t n = vals.size();
    std::vector<size_t> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t p, size_t q) { return std::abs(vals[p]) > std::abs(vals[q]); });
    const double tie = n ? kTopkTie * std::abs(vals[idx[0]]) : 0.0;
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

namespace {


// The outputs of a top-k solve: the values (float64 or complex128) and, when asked for, the
// n x k eigenvector matrix (float64 or complex128, row-major, new storage).
// The outputs the entry made, in their dtype (float32 / complex64 for single-precision work,
// float64 / complex128 otherwise: lapack_dtype's): value t and column t written from double
// precision, rounded once.
struct TopkOut {
    std::function<void(uint64_t, std::complex<double>)> set_value;
    std::function<void(uint64_t, const std::vector<std::complex<double>>&)> set_column;
    uint64_t n = 0;
    uint64_t k = 0;
    bool vectors() const { return static_cast<bool>(set_column); }
    void value(uint64_t t, std::complex<double> z) { set_value(t, z); }
    // Column t from g(i), component i of the vector (double or complex<double>).
    template <class G>
    void column(uint64_t t, const G& g) {
        std::vector<std::complex<double>> c(n);
        ParallelFor(0, n, [&](size_t i) { c[i] = std::complex<double>(g(i)); });
        set_column(t, c);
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
// (eigh / eig / eigvalsh / eigvals with k, eigvals_arnoldi): block Krylov-Schur for every kind
// (`kind`, symmetric, antisymmetric or general, decided exactly by the caller; block_krylov_schur,
// CpuBlockKrylov.cpp; every value checked with a fresh product of its vector). Past RAM a pass
// costs a read of the matrix and multiplies a block of vectors (EIGEN_PAST_RAM.md: the general
// kind took 61 one-vector passes by Spectra's Arnoldi before it moved onto the block solver).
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
    // The outputs the entry made: a dense float vector and matrix of a float dtype (cls::expect
    // throws for another class).
    visit_dtype(values.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_float) {
            auto* w = &cls::expect<DenseVector<T>>(values);
            out.set_value = [w](uint64_t t, std::complex<double> z) { w->set(t, rules::Rules<T>::from_complex(z)); };
        } else {
            throw std::logic_error("eig_topk: the values' vector is not of a float dtype");
        }
    });
    if (vectors) {
        if (vectors->rows() != out.n || vectors->cols() != out.k || vectors->is_subview() || vectors->is_transposed())
            throw std::runtime_error("eig_topk: eigenvectors must be a new n x k float matrix");
        visit_dtype(vectors->get_data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (rules::Rules<T>::is_float) {
                T* d = cls::expect<DenseMatrix<T>>(*vectors).data();
                const uint64_t kk = out.k;
                out.set_column = [d, kk](uint64_t t, const std::vector<std::complex<double>>& c) {
                    ParallelFor(0, c.size(), [&](size_t i) { d[i * kk + t] = rules::Rules<T>::from_complex(c[i]); });
                };
            } else {
                throw std::logic_error("eig_topk: the vectors' matrix is not of a float dtype");
            }
        });
    }
    const bool want = out.vectors();
    // The progress line: the block solver reports its convergence, not each pass's loop from 0 to 100%.
    const core::OwnProgress progress;
    const bool symmetric = kind == TopkKind::Symmetric;
    const bool skew = kind == TopkKind::Antisymmetric;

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

    // Below the sizes from which an iteration makes sense (k < n for symmetric input, k + 2 <= n
    // otherwise, as m's own range), a dense solver.
    const bool too_small = n < static_cast<int64_t>(k) + (symmetric ? 1 : 2);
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
    if (too_small || n <= 2 || dense_faster || block_krylov_subspace(a, k, m, kind) >= static_cast<uint64_t>(n)) {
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
    BlockVectors bv;
    std::vector<std::complex<double>> vals = block_krylov_schur(a, kind, k, m, tol, want ? &bv : nullptr, op);
    finish_topk(out, std::move(vals), factor, [&](size_t j, size_t i) {
        const uint64_t c = static_cast<uint64_t>(bv.col[j]);
        const double re = bv.X[c * bv.n + i];
        if (bv.sign[j] == 0) return std::complex<double>(re, 0.0);
        const double im = bv.X[(c + 1) * bv.n + i];
        return std::complex<double>(re, bv.sign[j] > 0 ? im : -im);
    });
}

void cpu::eigvals_arnoldi(const MatrixBase& a, VectorBase& out, int k, int m, double tol, bool skew) {
    // Symmetric input has a real output (real values), everything else complex.
    const bool symmetric = !is_complex_dtype(out.get_data_type());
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

// The eigenvalues i mu as values, for the shared order (topk_order: +i first within a tie).
std::vector<std::complex<double>> as_imaginary(const std::vector<double>& mu) {
    std::vector<std::complex<double>> v(mu.size());
    for (size_t i = 0; i < mu.size(); ++i) v[i] = {0.0, mu[i]};
    return v;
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
    const std::vector<size_t> order = topk_order(as_imaginary(mu));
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
    const std::vector<size_t> order = topk_order(as_imaginary(mu));
    for (int t = 0; t < kk; ++t) {
        const size_t src = order[t];
        out_w->set(t, std::complex<double>(0.0, mu[src]));
        for (uint64_t r = 0; r < n; ++r) out_v->set(r, t, h[src * n + r]);
    }
}

} // namespace pycauset
