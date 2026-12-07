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
    }
    // Whether the first product since the last reset (the solver's A v0) was exactly zero.
    bool first_product_zero() const { return first_zero_; }
    void reset_count() { products_ = 0; first_zero_ = false; }

private:
    CpuSolver& solver_;
    const MatrixBase& a_;
    uint64_t n_;
    mutable DenseVector<double> x_;
    mutable uint64_t products_ = 0;
    mutable bool first_zero_ = false;
};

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

// ---- Block Krylov-Schur for symmetric and antisymmetric real operators -------------------------
// (review/features/BLOCK_EIGENSOLVER.md). A basis V (n x c, orthonormal) and W = A V, both from
// real products: the projection H = V^T W, made exactly symmetric or antisymmetric, gives the Ritz
// values; a Ritz vector x = V y has the residual W y - theta V y, computed from W, not from a
// recurrence. A restart keeps the leading Ritz directions (V Y, W Y: no product); the next block
// is the residual of the kept part (rank <= w). Antisymmetric A: H's eigenvalues are i mu, from
// the Hermitian -iH, and a pair +-i mu keeps the real plane (Re y, Im y), so everything stays real.
// The products go through matrix_block_multiply (w vectors a pass for a lazy closure C - C^T or
// C + C^T, else one at a time). Eigen's products run on one thread: the same values on any
// thread count.
namespace {

using Mat = Eigen::MatrixXd;
using CRef = Eigen::Ref<const Mat>;

// The n-long products of the solver on the thread pool, in row blocks whose boundaries depend on
// n alone (at most 64), so the values do not depend on the thread count. A B (A n x c, B small):
// each block its own rows of the result.
Mat par_mul(const CRef& A, const CRef& B) {
    const Eigen::Index n = A.rows(), blocks = std::clamp<Eigen::Index>(n / 512, 1, 64);
    Mat out(n, B.cols());
    ParallelFor(0, static_cast<size_t>(blocks), [&](size_t t) {
        const Eigen::Index r0 = n * static_cast<Eigen::Index>(t) / blocks, r1 = n * (static_cast<Eigen::Index>(t) + 1) / blocks;
        out.middleRows(r0, r1 - r0).noalias() = A.middleRows(r0, r1 - r0) * B;
    });
    return out;
}

// A^T B (A n x c, B n x p): the blocks' partial products added in block order.
Mat par_tmul(const CRef& A, const CRef& B) {
    const Eigen::Index n = A.rows(), blocks = std::clamp<Eigen::Index>(n / 512, 1, 64);
    std::vector<Mat> part(static_cast<size_t>(blocks));
    ParallelFor(0, static_cast<size_t>(blocks), [&](size_t t) {
        const Eigen::Index r0 = n * static_cast<Eigen::Index>(t) / blocks, r1 = n * (static_cast<Eigen::Index>(t) + 1) / blocks;
        part[t].noalias() = A.middleRows(r0, r1 - r0).transpose() * B.middleRows(r0, r1 - r0);
    });
    Mat out = Mat::Zero(A.cols(), B.cols());
    for (const Mat& p : part) out += p;
    return out;
}

// A Ritz item: one value (symmetric; antisymmetric mu near 0) or a pair +-i mu (mu > 0), and its
// real basis columns in Y (cols x 1 or cols x 2: Re y, Im y).
struct RitzItem {
    double mu;      // theta (symmetric) or mu (antisymmetric: the value is i mu)
    bool pair;      // antisymmetric, mu > 0: the values +i mu and -i mu
    Eigen::Index col;  // first of its columns in the item matrix
    Eigen::Index ncols;
};

struct Ritz {
    std::vector<RitzItem> items;  // by |value| descending (ties: larger value first)
    Mat Yr;                       // real columns: y (symmetric), Re y and Im y (antisymmetric)
};

class BlockKrylov {
public:
    BlockKrylov(const MatrixBase& a, bool skew, uint64_t w, uint64_t mcap)
        : a_(a), n_(a.rows()), skew_(skew), w_(w), mcap_(mcap), V_(n_, mcap), W_(n_, mcap), H_(mcap, mcap) {}

    // A Q for Q's columns (at most w_ of them; padded with zero vectors to the block width).
    Mat apply(const Mat& Q, uint64_t width) {
        const Eigen::Index c = Q.cols();
        std::vector<double> x(n_ * width, 0.0), y(n_ * width);
        for (uint64_t i = 0; i < n_; ++i)
            for (Eigen::Index j = 0; j < c; ++j) x[i * width + j] = Q(static_cast<Eigen::Index>(i), j);
        matrix_block_multiply(a_, x.data(), width, y.data());
        ++passes_;
        Mat Y(static_cast<Eigen::Index>(n_), c);
        for (uint64_t i = 0; i < n_; ++i)
            for (Eigen::Index j = 0; j < c; ++j) {
                const double v = y[i * width + j];
                if (!std::isfinite(v))
                    throw std::runtime_error("eigvals_arnoldi: a matrix-vector product is not finite (inf or nan in the matrix)");
                Y(static_cast<Eigen::Index>(i), j) = v;
            }
        return Y;
    }

    // An orthonormal basis of span(Z) from the eigenvectors of Z^T Z, at most `limit` columns,
    // the leading ones. The Gram matrix resolves a singular value only to ~1e-8 of the largest
    // (its eigenvalues to eps of the largest): smaller directions are dropped, as are those
    // below `abs_floor`.
    static Mat gram_orth(const Mat& Z, Eigen::Index limit, double abs_floor) {
        if (Z.cols() == 0) return Z;
        Eigen::SelfAdjointEigenSolver<Mat> es(par_tmul(Z, Z));
        const Eigen::VectorXd ev = es.eigenvalues();  // ascending
        const double smax = std::sqrt(std::max(ev(ev.size() - 1), 0.0));
        const double floor = std::max(1e-7 * smax, abs_floor);
        std::vector<Eigen::Index> keep;
        for (Eigen::Index j = ev.size() - 1; j >= 0 && static_cast<Eigen::Index>(keep.size()) < limit; --j)
            if (ev(j) > 0.0 && std::sqrt(ev(j)) > floor) keep.push_back(j);
        Mat U(Z.cols(), static_cast<Eigen::Index>(keep.size()));
        for (size_t t = 0; t < keep.size(); ++t)
            U.col(static_cast<Eigen::Index>(t)) = es.eigenvectors().col(keep[t]) / std::sqrt(ev(keep[t]));
        return par_mul(Z, U);
    }

    // Z's part outside span(V[:, :cols_]), orthonormalized, at most `limit` columns; directions
    // with no weight (an invariant subspace) are dropped. Each of the two rounds projects out V
    // and orthonormalizes (the first round's rounding is of order 1e-8 of the dropped
    // directions' size, the second's at eps). The callers' Z already has V projected out once
    // (W - V H), so V is taken out three times in all.
    Mat orth(Mat Z, Eigen::Index limit) const {
        const Eigen::Index c = static_cast<Eigen::Index>(cols_);
        if (c) Z -= par_mul(V_.leftCols(c), par_tmul(V_.leftCols(c), Z));
        Mat Q = gram_orth(Z, limit, 1e-13 * scale_);
        if (Q.cols() == 0) return Q;
        if (c) Q -= par_mul(V_.leftCols(c), par_tmul(V_.leftCols(c), Q));
        return gram_orth(Q, Q.cols(), 0.0);
    }

    // Appends Q (orthonormal, orthogonal to V) and its products; H's new rows and columns.
    void append(const Mat& Q, const Mat& AQ) {
        const Eigen::Index c = static_cast<Eigen::Index>(cols_), q = Q.cols();
        V_.middleCols(c, q) = Q;
        W_.middleCols(c, q) = AQ;
        H_.block(0, c, c + q, q) = par_tmul(V_.leftCols(c + q), AQ);
        if (c) H_.block(c, 0, q, c) = par_tmul(Q, W_.leftCols(c));
        cols_ += static_cast<uint64_t>(q);
    }

    Ritz ritz() const {
        const Eigen::Index c = static_cast<Eigen::Index>(cols_);
        Ritz r;
        if (!skew_) {
            const Mat Hs = 0.5 * (H_.topLeftCorner(c, c) + H_.topLeftCorner(c, c).transpose());
            Eigen::SelfAdjointEigenSolver<Mat> es(Hs);
            if (es.info() != Eigen::Success) throw std::runtime_error("eigvals_arnoldi: the projected eigenproblem failed");
            std::vector<Eigen::Index> idx(static_cast<size_t>(c));
            for (Eigen::Index j = 0; j < c; ++j) idx[static_cast<size_t>(j)] = j;
            const Eigen::VectorXd th = es.eigenvalues();
            std::stable_sort(idx.begin(), idx.end(), [&](Eigen::Index x, Eigen::Index y) {
                if (std::abs(th(x)) != std::abs(th(y))) return std::abs(th(x)) > std::abs(th(y));
                return th(x) > th(y);
            });
            r.Yr.resize(c, c);
            for (Eigen::Index t = 0; t < c; ++t) {
                r.Yr.col(t) = es.eigenvectors().col(idx[static_cast<size_t>(t)]);
                r.items.push_back({th(idx[static_cast<size_t>(t)]), false, t, 1});
            }
            return r;
        }
        // -i H is Hermitian: its eigenvalue mu with eigenvector y gives H y = i mu y.
        const Mat Hk = 0.5 * (H_.topLeftCorner(c, c) - H_.topLeftCorner(c, c).transpose());
        const Eigen::MatrixXcd G = std::complex<double>(0.0, -1.0) * Hk.cast<std::complex<double>>();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(G);
        if (es.info() != Eigen::Success) throw std::runtime_error("eigvals_arnoldi: the projected eigenproblem failed");
        const Eigen::VectorXd mu = es.eigenvalues();
        const double top = c ? std::max(std::abs(mu(0)), std::abs(mu(c - 1))) : 0.0;
        const double tiny = 64.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(c) * top;
        std::vector<Eigen::Index> idx;
        for (Eigen::Index j = 0; j < c; ++j)
            if (mu(j) > tiny || std::abs(mu(j)) <= tiny) idx.push_back(j);  // one of each pair; every value near 0
        std::stable_sort(idx.begin(), idx.end(), [&](Eigen::Index x, Eigen::Index y) {
            if (std::abs(mu(x)) != std::abs(mu(y))) return std::abs(mu(x)) > std::abs(mu(y));
            return mu(x) > mu(y);
        });
        r.Yr.resize(c, 2 * static_cast<Eigen::Index>(idx.size()));
        Eigen::Index col = 0;
        for (Eigen::Index j : idx) {
            r.Yr.col(col) = es.eigenvectors().col(j).real();
            r.Yr.col(col + 1) = es.eigenvectors().col(j).imag();
            r.items.push_back({mu(j), mu(j) > tiny, col, 2});
            col += 2;
        }
        return r;
    }

    // ||A x - value x|| / ||x|| of each item from X = V Yr and AX = A X (the same columns).
    std::vector<double> residuals(const Ritz& r, size_t count, const Mat& X, const Mat& AX) const {
        std::vector<double> res(count);
        for (size_t t = 0; t < count; ++t) {
            const RitzItem& it = r.items[t];
            if (!skew_) {
                res[t] = (AX.col(it.col) - it.mu * X.col(it.col)).norm() / X.col(it.col).norm();
            } else {  // x = xr + i xi, A x = i mu x: A xr = -mu xi, A xi = mu xr
                const auto xr = X.col(it.col), xi = X.col(it.col + 1);
                const double num = (AX.col(it.col) + it.mu * xi).squaredNorm() + (AX.col(it.col + 1) - it.mu * xr).squaredNorm();
                res[t] = std::sqrt(num / (xr.squaredNorm() + xi.squaredNorm()));
            }
        }
        return res;
    }

    // The restart: the leading items' real columns (at least `need`, about half the basis),
    // orthonormalized, become the basis (V Y, W Y, H = Y^T H Y; no product).
    void restart(const Ritz& r, Eigen::Index need) {
        const Eigen::Index c = static_cast<Eigen::Index>(cols_);
        const Eigen::Index target = std::min<Eigen::Index>(c - static_cast<Eigen::Index>(w_), std::max(need, (c + need) / 2));
        Eigen::Index take = 0;
        for (const RitzItem& it : r.items) {
            if (take >= target) break;
            take = it.col + it.ncols;
        }
        Mat Y = r.Yr.leftCols(take);
        // An orthonormal basis of the items' span (the planes (Re y, Im y) are orthogonal to each
        // other; within one, Re y and Im y are orthogonal and of equal norm, near 0 one may vanish).
        Eigen::SelfAdjointEigenSolver<Mat> es(Y.transpose() * Y);
        const Eigen::VectorXd ev = es.eigenvalues();
        std::vector<Eigen::Index> keep;
        for (Eigen::Index j = ev.size() - 1; j >= 0; --j)
            if (ev(j) > 1e-12 * ev(ev.size() - 1)) keep.push_back(j);
        Mat Yo(c, static_cast<Eigen::Index>(keep.size()));
        for (size_t t = 0; t < keep.size(); ++t)
            Yo.col(static_cast<Eigen::Index>(t)) = Y * es.eigenvectors().col(keep[t]) / std::sqrt(ev(keep[t]));
        Eigen::HouseholderQR<Mat> qr(Yo);
        const Mat Yq = qr.householderQ() * Mat::Identity(c, Yo.cols());
        const Eigen::Index p = Yq.cols();
        const Mat Vp = par_mul(V_.leftCols(c), Yq);
        const Mat Wp = par_mul(W_.leftCols(c), Yq);
        const Mat Hp = Yq.transpose() * H_.topLeftCorner(c, c) * Yq;
        V_.leftCols(p) = Vp;
        W_.leftCols(p) = Wp;
        H_.topLeftCorner(p, p) = Hp;
        cols_ = static_cast<uint64_t>(p);
        last_ = 0;  // the next block: the residual of all of it
    }

    const MatrixBase& a_;
    uint64_t n_;
    bool skew_;
    uint64_t w_, mcap_;
    Mat V_, W_, H_;
    uint64_t cols_ = 0;
    uint64_t last_ = 0;  // the first column of the newest block (its residual is the next block)
    uint64_t passes_ = 0;
    double scale_ = 0.0;  // |largest Ritz value| so far (the norm of A, for a normal A)
};

}  // namespace

namespace {

// The top-k eigenvalues of a real symmetric (skew = false) or antisymmetric operator, by
// |value| descending, each checked by a fresh product (see CpuSolver::eigvals_arnoldi).
std::vector<std::complex<double>> block_krylov_schur(const MatrixBase& a, bool skew, int k, int m, double tol) {
    constexpr int kMaxRestarts = 1000;
    const uint64_t n = a.rows();
    const uint64_t w = matrix_block_width(a);
    const int64_t kk = k;
    const int64_t mdef = m > 0 ? m : (w == 1 ? std::max<int64_t>(2 * kk + 1, 30) : std::max<int64_t>(64, 2 * kk + 4 * static_cast<int64_t>(w)));
    const uint64_t mcap = std::min<uint64_t>(n, static_cast<uint64_t>(std::max<int64_t>(mdef, 2 * kk + 2 * static_cast<int64_t>(w))));
    BlockKrylov bk(a, skew, w, mcap);
    const double eps = std::numeric_limits<double>::epsilon();
    const double eps23 = std::pow(eps, 2.0 / 3.0);

    // The start: w fixed-seed vectors (Spectra's generator: the same on every platform).
    Mat S(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(std::min<uint64_t>(w, n)));
    for (Eigen::Index j = 0; j < S.cols(); ++j)
        S.col(j) = Spectra::SimpleRandom<double>(static_cast<unsigned long>(j)).random_vec(static_cast<Eigen::Index>(n));
    Mat Q = bk.orth(S, S.cols());
    Mat AQ = bk.apply(Q, w);
    if ((AQ.array() == 0.0).all()) {
        // Every start vector in A's null space: the zero matrix (every eigenvalue 0, exactly), or a
        // column j with a nonzero, whose e_j joins the first start vector (its product is that column).
        std::vector<double> row(n);
        uint64_t col = n;
        for (uint64_t i = 0; i < n && col == n; ++i) {
            if (!read_rows(a, i, i + 1, row.data()))
                for (uint64_t j = 0; j < n; ++j) row[j] = a.get_element_as_double(i, j);
            for (uint64_t j = 0; j < n; ++j)
                if (row[j] != 0.0) { col = j; break; }
        }
        if (col == n) return std::vector<std::complex<double>>(static_cast<size_t>(k));
        S(static_cast<Eigen::Index>(col), 0) += 1.0;
        Q = bk.orth(S, S.cols());
        AQ = bk.apply(Q, w);
        if ((AQ.array() == 0.0).all())
            throw std::runtime_error("eigvals_arnoldi: the starting block's product is zero for a nonzero matrix");
    }
    bk.append(Q, AQ);

    int restarts = 0;
    for (;;) {
        const Ritz r = bk.ritz();
        if (!r.items.empty()) bk.scale_ = std::max(bk.scale_, std::abs(r.items.front().mu));
        // The items that give the k values.
        size_t nitems = 0;
        int64_t values = 0;
        while (nitems < r.items.size() && values < kk) values += r.items[nitems++].pair ? 2 : 1;
        // Converged: every wanted value's residual within half the threshold (the fresh check
        // below then passes it despite rounding in the products).
        const double rho = 64.0 * eps * std::sqrt(static_cast<double>(n)) * bk.scale_;
        // The floor of the relative test is relative to the matrix's scale (the largest Ritz
        // value), not Spectra's absolute eps^(2/3): with that, every Ritz value of a matrix of
        // norm 1e-16 (rounding noise) or 1e-150 passed at once, wrong by up to 60%.
        auto threshold = [&](double mu) { return std::max(tol * std::max(std::abs(mu), eps23 * bk.scale_), rho); };
        bool done = false;
        Eigen::Index need = 0;
        if (values >= kk) {
            need = r.items[nitems - 1].col + r.items[nitems - 1].ncols;
            const Eigen::Index c = static_cast<Eigen::Index>(bk.cols_);
            const Mat X = par_mul(bk.V_.leftCols(c), r.Yr.leftCols(need));
            const Mat AX = par_mul(bk.W_.leftCols(c), r.Yr.leftCols(need));
            const std::vector<double> res = bk.residuals(r, nitems, X, AX);
            done = true;
            for (size_t t = 0; t < nitems; ++t) done = done && res[t] <= 0.5 * threshold(r.items[t].mu);
            if (done) {
                // The independent check: the Ritz vectors multiplied afresh (up to 16 a pass where
                // the block product takes one pass), each value's residual within the threshold.
                const uint64_t cw = w == 1 ? 1 : (need <= 4 ? 4 : need <= 8 ? 8 : 16);
                Mat AXf(X.rows(), need);
                for (Eigen::Index j0 = 0; j0 < need; j0 += static_cast<Eigen::Index>(cw)) {
                    const Eigen::Index q = std::min<Eigen::Index>(static_cast<Eigen::Index>(cw), need - j0);
                    AXf.middleCols(j0, q) = bk.apply(X.middleCols(j0, q), cw);
                }
                if (const double off = eigen_check_offset(); off != 0.0) AXf += off * X;
                const std::vector<double> chk = bk.residuals(r, nitems, X, AXf);
                for (size_t t = 0; t < nitems; ++t) {
                    if (!(chk[t] <= threshold(r.items[t].mu))) {
                        char msg[320];
                        std::snprintf(msg, sizeof msg,
                                      "eigvals_arnoldi: the eigenvalue %s%.17g failed its residual check "
                                      "(||a x - w x|| = %.3g > %.3g with a fresh product)",
                                      skew ? "i*" : "", r.items[t].mu, chk[t], threshold(r.items[t].mu));
                        throw std::runtime_error(msg);
                    }
                }
                std::vector<std::complex<double>> vals;
                for (size_t t = 0; t < nitems && static_cast<int64_t>(vals.size()) < kk; ++t) {
                    const RitzItem& it = r.items[t];
                    if (!skew) vals.emplace_back(it.mu, 0.0);
                    else {
                        vals.emplace_back(0.0, it.mu);
                        if (it.pair && static_cast<int64_t>(vals.size()) < kk) vals.emplace_back(0.0, -it.mu);
                    }
                }
                return vals;
            }
        }
        const Eigen::Index c = static_cast<Eigen::Index>(bk.cols_);
        if (bk.cols_ >= n) {
            // The basis spans everything: the Ritz values are the eigenvalues, and their residuals
            // the rounding of the products. Not within the threshold: the products are not this
            // operator's (or too large to resolve).
            throw std::runtime_error("eigvals_arnoldi did not converge to tol=" + std::to_string(tol) +
                                     " (the Krylov basis spans the whole space)");
        }
        Mat Z;
        if (bk.cols_ + w > mcap && values >= kk) {
            if (++restarts > kMaxRestarts) {
                throw std::runtime_error("eigvals_arnoldi did not converge to tol=" + std::to_string(tol) +
                                         " (block Krylov-Schur, k=" + std::to_string(k) + ", m=" + std::to_string(mcap) +
                                         "); increase m or tol");
            }
            bk.restart(r, need);
            const Eigen::Index p = static_cast<Eigen::Index>(bk.cols_);
            Z = bk.W_.leftCols(p) - par_mul(bk.V_.leftCols(p), bk.H_.topLeftCorner(p, p));
        } else {
            const Eigen::Index l = static_cast<Eigen::Index>(bk.last_);
            Z = bk.W_.middleCols(l, c - l) - par_mul(bk.V_.leftCols(c), bk.H_.block(0, l, c, c - l));
        }
        const Eigen::Index room = static_cast<Eigen::Index>(std::min<uint64_t>(w, n - bk.cols_));
        Q = bk.orth(std::move(Z), room);
        if (Q.cols() == 0) {
            // An invariant subspace: the next directions from the generator (any orthonormal
            // directions do for the Rayleigh-Ritz values; W stays A V).
            Mat R(static_cast<Eigen::Index>(n), room);
            for (Eigen::Index j = 0; j < room; ++j)
                R.col(j) = Spectra::SimpleRandom<double>(static_cast<unsigned long>(1000 + bk.passes_ * 16 + j))
                               .random_vec(static_cast<Eigen::Index>(n));
            Q = bk.orth(std::move(R), room);
            if (Q.cols() == 0) throw std::runtime_error("eigvals_arnoldi: no direction left to expand the basis");
        }
        if (bk.cols_ + static_cast<uint64_t>(Q.cols()) > mcap && values < kk)
            throw std::runtime_error("eigvals_arnoldi: m is too small for k (increase m)");
        bk.last_ = bk.cols_;
        AQ = bk.apply(Q, w);
        bk.append(Q, AQ);
    }
}

}  // namespace

// Top-k eigenvalues by magnitude: symmetric and antisymmetric (`skew`) input -> block
// Krylov-Schur (block_krylov_schur above; every value checked with a fresh product), otherwise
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

    // Krylov constraints (the sizes from which the iteration runs; below them a dense solver):
    // k < m <= n for symmetric input, k + 2 <= m <= n otherwise (Arnoldi's; the antisymmetric
    // solver keeps it). m = 0: the default (max(2k + 1, 30); the block solver's its own).
    const int64_t m_given = m > 0 ? m : std::max<int64_t>(2 * static_cast<int64_t>(k) + 1, 30);
    const int64_t min_ncv = symmetric ? k + 1 : k + 2;
    const int64_t ncv = std::min<int64_t>(n, std::max<int64_t>(m_given, std::max<int64_t>(min_ncv, 2 * k + 1)));
    if (ncv < min_ncv || n <= 2) {
        // Too small for a Krylov method: dense eigensolver on the materialized matrix.
        // The typed reader in one call (it read each element virtually).
        auto plain = convert(a, DataType::FLOAT64);
        const Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> dense(
            static_cast<const DenseMatrix<double>&>(*plain).data(), n, n);
        // As the iterative solvers (their products are checked): Eigen returned nan values.
        if (!dense.allFinite()) throw std::runtime_error("eigvals_arnoldi: the matrix has an inf or nan element");
        std::vector<std::complex<double>> vals;
        if (symmetric) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(dense, Eigen::EigenvaluesOnly);
            for (int64_t i = 0; i < n; ++i) vals.emplace_back(es.eigenvalues()(i), 0.0);
        } else if (skew) {
            // -iA is Hermitian: its real eigenvalues mu give A's i mu, exact +- pairs, real parts 0.
            const Eigen::MatrixXcd g = std::complex<double>(0.0, -1.0) * dense.cast<std::complex<double>>();
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(g, Eigen::EigenvaluesOnly);
            for (int64_t i = 0; i < n; ++i) vals.emplace_back(0.0, es.eigenvalues()(i));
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
        throw std::runtime_error("eigvals_arnoldi did not converge to tol=" + std::to_string(tol) +
                                 " (Arnoldi, k=" + std::to_string(k) + ", m=" + std::to_string(ncv) +
                                 "); increase m or tol");
    }
    const Eigen::VectorXcd ev = eigs.eigenvalues();
    for (Eigen::Index i = 0; i < ev.size(); ++i) vals.push_back(ev(i));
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
