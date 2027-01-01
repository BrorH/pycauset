// CPU kernels: block Krylov-Schur for real operators (symmetric, antisymmetric and general), the
// solver cpu::eig_topk (CpuIterative.cpp) calls for every top-k problem that iterates.
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/compute/cpu/CpuSolver.hpp"
#include "pycauset/compute/cpu/Blas.hpp"  // scipy-openblas64; never <cblas.h> / <lapacke.h>
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/WorkCount.hpp"
#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "../ooc/Panels.hpp"  // kPanelBytes
#include "pycauset/matrix/BitClosureMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/order/RelationMatrix.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "CpuKernelsCommon.hpp"


namespace pycauset {
using namespace cpu_detail;

// ---- Block Krylov-Schur for real operators ---------------------------------------------------
// (documentation/dev/design/BLOCK_EIGENSOLVER.md; the general kind: EIGEN_PAST_RAM.md §3a). A basis V
// (n x c, orthonormal) and W = A V, both from real products: the projection H = V^T W (made exactly
// symmetric or antisymmetric for those kinds, as it is for a general A) gives the Ritz values; a
// Ritz vector x = V y has the residual W y - theta V y, computed from W, not from a recurrence. A
// restart keeps the leading Ritz directions (V Y, W Y: no product); the next block is the residual
// of the kept part (rank <= w). A complex Ritz value (antisymmetric A: i mu, from the Hermitian -iH;
// general A: a conjugate pair a +- ib of H's real eigensolver) keeps the real plane (Re y, Im y) of
// its vector, so everything stays real.
// The products go through matrix_block_multiply (w vectors a pass for a lazy closure C - C^T or
// C + C^T, its bits summed on one digit a value, else one at a time). Eigen's products run on one thread: the same values on any
// thread count.
namespace {

using Mat = Eigen::MatrixXd;
using MapMat = Eigen::Map<Mat>;
using CRef = Eigen::Ref<const Mat>;

// The n-long products of the solver on the thread pool, in row blocks whose boundaries depend on
// n alone (at most 64), so the values do not depend on the thread count. A B (A n x c, B small):
// each block its own rows of the result.
Mat par_mul(const CRef& A, const CRef& B) {
    const Eigen::Index n = A.rows(), blocks = std::clamp<Eigen::Index>(n / 512, 1, 64);
    work::add(blas::cost::gemm(n, B.cols(), A.cols()));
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
    work::add(blas::cost::gemm(A.cols(), B.cols(), n));
    std::vector<Mat> part(static_cast<size_t>(blocks));
    ParallelFor(0, static_cast<size_t>(blocks), [&](size_t t) {
        const Eigen::Index r0 = n * static_cast<Eigen::Index>(t) / blocks, r1 = n * (static_cast<Eigen::Index>(t) + 1) / blocks;
        part[t].noalias() = A.middleRows(r0, r1 - r0).transpose() * B.middleRows(r0, r1 - r0);
    });
    Mat out = Mat::Zero(A.cols(), B.cols());
    for (const Mat& p : part) out += p;
    return out;
}

// M[:, :p] = M[:, :c] Y in place, in par_mul's row blocks (a row's new values come from its own
// old ones, so the values are par_mul's): no n x p copy of the basis at a restart.
void mul_in_place(MapMat& M, Eigen::Index c, const Mat& Y) {
    const Eigen::Index n = M.rows(), blocks = std::clamp<Eigen::Index>(n / 512, 1, 64), p = Y.cols();
    work::add(blas::cost::gemm(n, p, c));
    ParallelFor(0, static_cast<size_t>(blocks), [&](size_t t) {
        const Eigen::Index r0 = n * static_cast<Eigen::Index>(t) / blocks, r1 = n * (static_cast<Eigen::Index>(t) + 1) / blocks;
        const Mat part = M.block(r0, 0, r1 - r0, c) * Y;
        M.block(r0, 0, r1 - r0, p) = part;
    });
}

// Random vectors for the start block and for the directions after an invariant subspace:
// SplitMix64 (integer arithmetic: the same vectors on every platform), one stream per use.
// Spectra's SimpleRandom gave seeds 0 and 1 the same vector (a start block of 4 had 3
// directions), and from small nearby seeds vectors close to a few common directions (a
// symmetric matrix of order 10 and rank 2 had no new direction left for k = 9).
uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
Eigen::VectorXd random_vec(uint64_t stream, Eigen::Index n) {
    uint64_t s = mix64(stream + 0x632BE59BD9B4E019ull);
    Eigen::VectorXd v(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        s += 0x9E3779B97F4A7C15ull;
        v(i) = static_cast<double>(mix64(s) >> 11) * 0x1.0p-53 - 0.5;
    }
    return v;
}

// A sum of squares of values near 1e-200 underflows to 0, near 1e200 it overflows: the Gram
// matrices and residual norms of a matrix scaled that far were 0 or inf (at 1e-200 wrong values
// that passed their check, at 1e200 "no direction left to expand the basis"). Where a sum of
// squares leaves [2^-800, 2^800], the values are first scaled by a power of two: exact, so a
// matrix in the normal range gives the same values as without it.
bool squares_unsafe(double q) { return !(q >= 0x1p-800 && q <= 0x1p800); }  // also 0, inf and nan
double pow2_toward_one(double maxabs) { return std::ldexp(1.0, -std::ilogb(maxabs)); }

double safe_norm(const Eigen::VectorXd& v) {
    const double q = v.squaredNorm();
    if (!squares_unsafe(q)) return std::sqrt(q);
    const double mx = v.size() ? v.cwiseAbs().maxCoeff() : 0.0;
    if (mx == 0.0 || !std::isfinite(mx)) return std::sqrt(q);
    const double s = pow2_toward_one(mx);
    return (v * s).norm() / s;
}

std::string tol_str(double tol) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3g", tol);
    return b;
}

// A Ritz item: one value (symmetric; antisymmetric mu near 0; a real value of a general A) or a
// conjugate pair z, conj(z) (antisymmetric: +-i mu, mu > 0; general: a +- ib, b > 0), and its real
// basis columns in Y (cols x 1: y; cols x 2: Re y, Im y of the vector of z).
struct RitzItem {
    double mu;      // theta (symmetric), mu (antisymmetric: the value is i mu), |z| (general)
    bool pair;      // the values z and conj(z)
    std::complex<double> z;  // the value (the pair's member with the positive imaginary part)
    Eigen::Index col;  // first of its columns in the item matrix
    Eigen::Index ncols;
};

struct Ritz {
    std::vector<RitzItem> items;  // by |value| descending (ties: larger value first)
    Mat Yr;                       // real columns: y (symmetric), Re y and Im y (antisymmetric)
};

// Converged symmetric values of opposite signs whose magnitudes agree within their error bounds
// (min(res, res^2 / gap), the residual res of the fresh check, gap to the nearest other Ritz
// value: Kato-Temple) are a tie: each takes the magnitude of the best-bounded one, its own sign
// (a move within the bounds), so the caller's order puts the positive first. The first `count`
// items, in their |value| order.
void snap_ties(Ritz& r, size_t count, const std::vector<double>& res, double tie) {
    std::vector<double> bound(count);
    for (size_t t = 0; t < count; ++t) {
        double gap = INFINITY;
        for (size_t u = 0; u < r.items.size(); ++u)
            if (u != t) gap = std::min(gap, std::abs(r.items[t].mu - r.items[u].mu));
        bound[t] = gap > 0.0 ? std::min(res[t], res[t] * res[t] / gap) : res[t];
    }
    for (size_t g0 = 0; g0 < count;) {
        size_t g1 = g0 + 1, best = g0;
        while (g1 < count && std::abs(r.items[best].mu) - std::abs(r.items[g1].mu) <= std::max(tie, bound[best] + bound[g1])) {
            if (bound[g1] < bound[best]) best = g1;
            ++g1;
        }
        bool pos = false, neg = false;
        for (size_t t = g0; t < g1; ++t) (r.items[t].mu > 0.0 ? pos : neg) = true;
        const double mag = std::abs(r.items[best].mu);
        if (pos && neg)
            for (size_t t = g0; t < g1; ++t)
                if (std::abs(std::abs(r.items[t].mu) - mag) <= std::max(tie, bound[t] + bound[best]))
                    r.items[t].mu = std::copysign(mag, r.items[t].mu);
        g0 = g1;
    }
}

class BlockKrylov {
public:
    // `v` and `w_store`: the bases V and W, mcap x n (their columns the stored rows).
    BlockKrylov(const MatrixBase& a, cpu::TopkKind kind, uint64_t w, uint64_t mcap, const std::string& op,
                std::unique_ptr<MatrixBase> v, std::unique_ptr<MatrixBase> w_store)
        : a_(a), n_(a.rows()), kind_(kind), w_(w), mcap_(mcap), vstore_(std::move(v)), wstore_(std::move(w_store)),
          V_(cls::expect<DenseMatrix<double>>(*vstore_).data(PYCAUSET_RAW), static_cast<Eigen::Index>(n_), static_cast<Eigen::Index>(mcap)),
          W_(cls::expect<DenseMatrix<double>>(*wstore_).data(PYCAUSET_RAW), static_cast<Eigen::Index>(n_), static_cast<Eigen::Index>(mcap)), H_(mcap, mcap),
          op_(op) {}

    // A Q for Q's columns (at most w_ of them; padded with zero vectors to the block width). A
    // closure's bits are summed on one digit a value (BlockSums::OneDigit: as fast as double sums;
    // the values' rounding moves a residual by at most |A| sqrt(n) 2^-(digit bits + 1) max|x|, below
    // the check's floor rho for delocalized vectors up to n ~ 10^9: PR 15), the fresh check too.
    Mat apply(const CRef& Q, uint64_t width) {
        const Eigen::Index c = Q.cols();
        const core::PoolScratch<double> x(n_ * width, /*zeroed=*/true), y(n_ * width);
        for (uint64_t i = 0; i < n_; ++i)
            for (Eigen::Index j = 0; j < c; ++j) x[i * width + j] = Q(static_cast<Eigen::Index>(i), j);
        matrix_block_multiply(a_, x.data(), width, y.data(), BlockSums::OneDigit);
        ++passes_;
        Mat Y(static_cast<Eigen::Index>(n_), c);
        for (uint64_t i = 0; i < n_; ++i)
            for (Eigen::Index j = 0; j < c; ++j) {
                const double v = y[i * width + j];
                if (!std::isfinite(v))
                    throw std::runtime_error(op_ + ": a matrix-vector product is not finite (inf or nan in the matrix)");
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
        const Mat G = par_tmul(Z, Z);
        if (squares_unsafe(G.diagonal().maxCoeff())) {  // (see squares_unsafe)
            const double mx = Z.cwiseAbs().maxCoeff();
            if (mx > 0.0 && std::isfinite(mx)) {
                const double s = pow2_toward_one(mx);
                return gram_orth(Z * s, limit, abs_floor * s);
            }
        }
        return par_mul(Z, gram_directions(G, limit, abs_floor));
    }

    // The coefficients U (Z U orthonormal) of Z's leading directions from its Gram matrix G.
    static Mat gram_directions(const Mat& G, Eigen::Index limit, double abs_floor) {
        work::add(blas::cost::heevd(true, G.rows()));
        Eigen::SelfAdjointEigenSolver<Mat> es(G);
        const Eigen::VectorXd ev = es.eigenvalues();  // ascending
        const double smax = std::sqrt(std::max(ev(ev.size() - 1), 0.0));
        const double floor = std::max(1e-7 * smax, abs_floor);
        std::vector<Eigen::Index> keep;
        for (Eigen::Index j = ev.size() - 1; j >= 0 && static_cast<Eigen::Index>(keep.size()) < limit; --j)
            if (ev(j) > 0.0 && std::sqrt(ev(j)) > floor) keep.push_back(j);
        Mat U(G.cols(), static_cast<Eigen::Index>(keep.size()));
        for (size_t t = 0; t < keep.size(); ++t)
            U.col(static_cast<Eigen::Index>(t)) = es.eigenvectors().col(keep[t]) / std::sqrt(ev(keep[t]));
        return U;
    }

    // One pass over the rows of V[:, :c]: Z -= V S (S given), then V^T Z (want_t) and Z^T Z (G
    // given) from the same rows. The rows go in par_mul's blocks, each in chunks of kChunk rows
    // that stay in cache between the two uses (n c doubles a pass: the basis is read once where
    // a product and a transposed product read it twice); the partial sums are added in chunk and
    // block order, so the values depend on n alone.
    Mat fused_pass(Eigen::Index c, Mat& Z, const Mat* S, bool want_t, Mat* G) const {
        constexpr Eigen::Index kChunk = 128;
        const Eigen::Index n = Z.rows(), q = Z.cols(), blocks = std::clamp<Eigen::Index>(n / 512, 1, 64);
        work::add((S ? blas::cost::gemm(n, q, c) : 0.0) + (want_t ? blas::cost::gemm(c, q, n) : 0.0) +
                  (G ? blas::cost::gemm(q, q, n) : 0.0));
        std::vector<Mat> pt(static_cast<size_t>(blocks)), pg(static_cast<size_t>(blocks));
        ParallelFor(0, static_cast<size_t>(blocks), [&](size_t t) {
            const Eigen::Index r0 = n * static_cast<Eigen::Index>(t) / blocks, r1 = n * (static_cast<Eigen::Index>(t) + 1) / blocks;
            if (want_t) pt[t] = Mat::Zero(c, q);
            if (G) pg[t] = Mat::Zero(q, q);
            for (Eigen::Index a = r0; a < r1; a += kChunk) {
                const Eigen::Index h = std::min(kChunk, r1 - a);
                auto Zc = Z.middleRows(a, h);
                const auto Vc = V_.block(a, 0, h, c);
                if (S) Zc.noalias() -= Vc * *S;
                if (want_t) pt[t].noalias() += Vc.transpose() * Zc;
                if (G) pg[t].noalias() += Zc.transpose() * Zc;
            }
        });
        Mat T = want_t ? Mat::Zero(c, q) : Mat();
        if (G) *G = Mat::Zero(q, q);
        for (size_t t = 0; t < pt.size(); ++t) {
            if (want_t) T += pt[t];
            if (G) *G += pg[t];
        }
        return T;
    }

    // The residual block W[:, l:] - V H[:, l:] (the newest block's residual, or after a restart
    // all of it) and, from the same pass, S = V^T of it (orth's first projection).
    Mat residual_block(Eigen::Index l, Mat& S) const {
        const Eigen::Index c = static_cast<Eigen::Index>(cols_);
        Mat Z = W_.middleCols(l, c - l);
        const Mat Hl = H_.block(0, l, c, c - l);
        S = fused_pass(c, Z, &Hl, true, nullptr);
        return Z;
    }

    // Z's part outside span(V[:, :cols_]), orthonormalized, at most `limit` columns; directions
    // with no weight (an invariant subspace) are dropped. V is projected out twice (S = V^T Z,
    // given when the caller's pass made it, then T = V^T (Z - V S)), Z's directions chosen from
    // the Gram matrix of Z - V S (gram_orth: its rounding is of order 1e-8 of the dropped
    // directions' size, so the second projection, applied before the directions are taken, and
    // a last orthonormalization bring it to eps). The callers' Z from residual_block already has
    // V projected out once (W - V H), so V is taken out three times in all. Three passes over V.
    Mat orth(Mat Z, Eigen::Index limit, const Mat* S0 = nullptr) const {
        const Eigen::Index c = static_cast<Eigen::Index>(cols_);
        if (!c) {
            Mat Q = gram_orth(Z, limit, 1e-13 * scale_);
            return Q.cols() ? gram_orth(Q, Q.cols(), 0.0) : Q;
        }
        Mat S = S0 ? *S0 : fused_pass(c, Z, nullptr, true, nullptr);
        Mat G;
        Mat T = fused_pass(c, Z, &S, true, &G);
        double floor = 1e-13 * scale_;
        if (squares_unsafe(G.diagonal().maxCoeff())) {  // (see squares_unsafe)
            const double mx = Z.cwiseAbs().maxCoeff();
            if (mx > 0.0 && std::isfinite(mx)) {
                const double sc = pow2_toward_one(mx);
                Z *= sc;
                T *= sc;
                floor *= sc;
                G = par_tmul(Z, Z);
            }
        }
        const Mat U = gram_directions(G, limit, floor);
        if (U.cols() == 0) return Mat(Z.rows(), 0);
        fused_pass(c, Z, &T, false, nullptr);
        return gram_orth(par_mul(Z, U), U.cols(), 0.0);
    }

    // Appends Q (orthonormal, orthogonal to V) and its products; H's new rows and columns.
    void append(const Mat& Q, const Mat& AQ) {
        const Eigen::Index c = static_cast<Eigen::Index>(cols_), q = Q.cols();
        V_.middleCols(c, q) = Q;
        W_.middleCols(c, q) = AQ;
        H_.block(0, c, c + q, q) = par_tmul(V_.leftCols(c + q), AQ);
        // The new rows Q^T W: a pass over W for a general A; for a symmetric (antisymmetric) A they
        // are the new columns' transpose (negated), to rounding (the projected problem is made
        // exactly symmetric or antisymmetric from H anyway).
        if (c && kind_ == cpu::TopkKind::General) H_.block(c, 0, q, c) = par_tmul(Q, W_.leftCols(c));
        else if (c) H_.block(c, 0, q, c) = (kind_ == cpu::TopkKind::Symmetric ? 1.0 : -1.0) * H_.block(0, c, c, q).transpose();
        cols_ += static_cast<uint64_t>(q);
        if (kind_ == cpu::TopkKind::General)  // ||A q|| of a unit q: a lower bound of ||A|| (scale_)
            for (Eigen::Index j = 0; j < q; ++j) scale_ = std::max(scale_, safe_norm(AQ.col(j)));
    }

    // The projected Hermitian (or real symmetric) problem: M's eigenvalues ascending into ev and
    // its orthonormal eigenvectors into M's columns, by LAPACK's ?syevd / ?heevd on the BLAS
    // threads. Eigen's solver runs on one thread: 23 s at c = 2016 against about 1 s, a step of
    // every expansion at k = 1000.
    template <typename M>
    void hermitian_solve(M& m, Eigen::VectorXd& ev) const {
        const lapack_int c = static_cast<lapack_int>(m.rows());
        if (c == 0) return;
        if (!m.allFinite()) throw std::runtime_error(op_ + ": the projected eigenproblem failed");
        const lapack_int info = blas::heevd(LAPACK_COL_MAJOR, 'V', 'L', c, core::as_it_lies(core::Lies::KrylovProjection, m.data()), c,
                                            core::as_it_lies(core::Lies::KrylovProjection, ev.data()));
        if (info != 0) throw std::runtime_error(op_ + ": the projected eigenproblem failed");
    }

    Ritz ritz() const {
        const Eigen::Index c = static_cast<Eigen::Index>(cols_);
        Ritz r;
        if (kind_ == cpu::TopkKind::General) return ritz_general(c);
        if (kind_ == cpu::TopkKind::Symmetric) {
            Mat Y = 0.5 * (H_.topLeftCorner(c, c) + H_.topLeftCorner(c, c).transpose());
            Eigen::VectorXd th(c);
            hermitian_solve(Y, th);
            std::vector<Eigen::Index> idx(static_cast<size_t>(c));
            for (Eigen::Index j = 0; j < c; ++j) idx[static_cast<size_t>(j)] = j;
            std::stable_sort(idx.begin(), idx.end(), [&](Eigen::Index x, Eigen::Index y) {
                if (std::abs(th(x)) != std::abs(th(y))) return std::abs(th(x)) > std::abs(th(y));
                return th(x) > th(y);
            });
            r.Yr.resize(c, c);
            for (Eigen::Index t = 0; t < c; ++t) {
                r.Yr.col(t) = Y.col(idx[static_cast<size_t>(t)]);
                const double v = th(idx[static_cast<size_t>(t)]);
                r.items.push_back({v, false, {v, 0.0}, t, 1});
            }
            return r;
        }
        // -i H is Hermitian: its eigenvalue mu with eigenvector y gives H y = i mu y.
        const Mat Hk = 0.5 * (H_.topLeftCorner(c, c) - H_.topLeftCorner(c, c).transpose());
        Eigen::MatrixXcd G = std::complex<double>(0.0, -1.0) * Hk.cast<std::complex<double>>();
        Eigen::VectorXd mu(c);
        hermitian_solve(G, mu);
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
            r.Yr.col(col) = G.col(j).real();
            r.Yr.col(col + 1) = G.col(j).imag();
            r.items.push_back({mu(j), mu(j) > tiny, {0.0, mu(j)}, col, 2});
            col += 2;
        }
        return r;
    }

    // A general A: H's eigenvalues by the real Schur form (exactly real values, exact conjugate
    // pairs). A real value keeps its (real) vector; a pair a +- ib the plane (Re y, Im y) of the
    // vector of a + ib, a unit y. Order: |value| descending, ties by the larger real part.
    Ritz ritz_general(Eigen::Index c) const {
        Ritz r;
        work::add(blas::cost::geev(true, c));
        Eigen::EigenSolver<Mat> es(H_.topLeftCorner(c, c));
        if (es.info() != Eigen::Success) throw std::runtime_error(op_ + ": the projected eigenproblem failed");
        const Eigen::VectorXcd z = es.eigenvalues();
        std::vector<Eigen::Index> idx;
        for (Eigen::Index j = 0; j < c; ++j)
            if (z(j).imag() >= 0.0) idx.push_back(j);  // one member of each pair (its +ib), every real value
        std::stable_sort(idx.begin(), idx.end(), [&](Eigen::Index x, Eigen::Index y) {
            if (std::abs(z(x)) != std::abs(z(y))) return std::abs(z(x)) > std::abs(z(y));
            return z(x).real() > z(y).real();
        });
        Eigen::Index cols = 0;
        for (Eigen::Index j : idx) cols += z(j).imag() > 0.0 ? 2 : 1;
        r.Yr.resize(c, cols);
        Eigen::Index col = 0;
        for (Eigen::Index j : idx) {
            const Eigen::VectorXcd y = es.eigenvectors().col(j).normalized();
            const bool pair = z(j).imag() > 0.0;
            r.Yr.col(col) = y.real();
            if (pair) r.Yr.col(col + 1) = y.imag();
            else r.Yr.col(col).normalize();  // (a real value's vector is real: its imaginary part 0)
            r.items.push_back({std::abs(z(j)), pair, z(j), col, pair ? 2 : 1});
            col += pair ? 2 : 1;
        }
        return r;
    }

    // ||A x - value x|| / ||x|| of the items [t0, t1) into res, from X = V Yr and AX = A X (the
    // same columns, the first of them the items' column col0).
    static void residuals(const Ritz& r, size_t t0, size_t t1, const CRef& X, const CRef& AX, Eigen::Index col0,
                          std::vector<double>& res) {
        for (size_t t = t0; t < t1; ++t) {
            RitzItem it = r.items[t];
            it.col -= col0;
            // (Sums of squares outside [2^-800, 2^800] by safe_norm: see squares_unsafe.)
            if (it.ncols == 1) {
                const Eigen::VectorXd rv = AX.col(it.col) - it.z.real() * X.col(it.col);
                res[t] = safe_norm(rv) / safe_norm(X.col(it.col));
            } else {  // x = xr + i xi, A x = (a + ib) x: A xr = a xr - b xi, A xi = b xr + a xi
                const double a = it.z.real(), b = it.z.imag();
                const Eigen::VectorXd xr = X.col(it.col), xi = X.col(it.col + 1);
                const Eigen::VectorXd ra = AX.col(it.col) - a * xr + b * xi, rb = AX.col(it.col + 1) - b * xr - a * xi;
                const double num = ra.squaredNorm() + rb.squaredNorm(), den = xr.squaredNorm() + xi.squaredNorm();
                res[t] = !squares_unsafe(num) && !squares_unsafe(den)
                             ? std::sqrt(num / den)
                             : std::hypot(safe_norm(ra), safe_norm(rb)) / std::hypot(safe_norm(xr), safe_norm(xi));
            }
        }
    }

    // The residuals ||A x - value x|| / ||x|| of x = V y from the residual block R = (W - V H)
    // over the columns from l: A x - value x = R y[l:] + V (H y - value y), the second part the
    // projected solve's rounding. R = F T (Householder: no squares), so ||R y[l:]|| = ||T y[l:]||,
    // w x w work an item. R is scaled by a power of two first (exact; see squares_unsafe).
    std::vector<double> block_residuals(const Ritz& r, size_t count, const Mat& R, Eigen::Index l) const {
        std::vector<double> res(count, 0.0);
        const double mx = R.size() ? R.cwiseAbs().maxCoeff() : 0.0;
        if (mx == 0.0) return res;
        if (!std::isfinite(mx)) return std::vector<double>(count, INFINITY);
        const double s = pow2_toward_one(mx);
        work::add(blas::cost::geqrf(R.rows(), R.cols()));
        const Eigen::HouseholderQR<Mat> qr(R * s);
        const Eigen::Index q = R.cols(), rr = std::min<Eigen::Index>(R.rows(), q);
        const Mat T = qr.matrixQR().topRows(rr).triangularView<Eigen::Upper>();
        for (size_t t = 0; t < count; ++t) {
            const RitzItem& it = r.items[t];
            const auto yr = r.Yr.col(it.col);
            if (it.ncols == 1) {
                res[t] = (T * yr.segment(l, q)).norm() / s / yr.norm();
            } else {
                const auto yi = r.Yr.col(it.col + 1);
                res[t] = std::hypot((T * yr.segment(l, q)).norm(), (T * yi.segment(l, q)).norm()) / s /
                         std::hypot(yr.norm(), yi.norm());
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
        work::add(blas::cost::gemm(Y.cols(), Y.cols(), c));
        Mat E = Y.transpose() * Y;
        Eigen::VectorXd ev(E.rows());
        hermitian_solve(E, ev);
        std::vector<Eigen::Index> keep;
        for (Eigen::Index j = ev.size() - 1; j >= 0; --j)
            if (ev(j) > 1e-12 * ev(ev.size() - 1)) keep.push_back(j);
        Mat Yo(c, static_cast<Eigen::Index>(keep.size()));
        for (size_t t = 0; t < keep.size(); ++t)
            Yo.col(static_cast<Eigen::Index>(t)) = Y * E.col(keep[t]) / std::sqrt(ev(keep[t]));
        Eigen::HouseholderQR<Mat> qr(Yo);
        const Mat Yq = qr.householderQ() * Mat::Identity(c, Yo.cols());
        const Eigen::Index p = Yq.cols();
        const Mat Hp = Yq.transpose() * H_.topLeftCorner(c, c) * Yq;
        mul_in_place(V_, c, Yq);
        mul_in_place(W_, c, Yq);
        H_.topLeftCorner(p, p) = Hp;
        cols_ = static_cast<uint64_t>(p);
        last_ = 0;  // the next block: the residual of all of it
    }

    const MatrixBase& a_;
    uint64_t n_;
    cpu::TopkKind kind_;
    uint64_t w_, mcap_;
    // V and W (n x mcap each, column-major): the plan's declared temporaries (krylov_cost), made
    // in that order, each kept in memory or put in a file as it decided (V is read every pass, W
    // written a block an expansion and read whole only at a restart).
    std::unique_ptr<MatrixBase> vstore_, wstore_;
    MapMat V_, W_;
    Mat H_;
    uint64_t cols_ = 0;
    uint64_t last_ = 0;  // the first column of the newest block (its residual is the next block)
    uint64_t passes_ = 0;
    double scale_ = 0.0;  // |largest Ritz value| so far, and for a general A the largest ||A v|| of a
                          // unit basis vector (both bound ||A|| from below; a non-normal A's |values|
                          // can be far below its norm, and the products' rounding is the norm's)
    std::string op_;      // the caller's name, for messages (eigvals_arnoldi, eigh, ...)
};

}  // namespace

namespace cpu_detail {

// The basis size block_krylov_schur keeps for (a, k, m): m when given, else a default from k and
// the operator's block width (16 blocks: 64 at w = 4, 256 at 16), at least 2 k + 2 w and at most n.
// A general A's default is at least 4 k + 20: the values of a random matrix fill a disc, so the
// wanted ones are barely separated from the rest, and a basis of about 2 k returned a wrong set
// of the largest at k = 20-50 (Spectra's Arnoldi, whose rule this was; slot 4's measurement).
uint64_t block_krylov_subspace(const MatrixBase& a, int k, int m, cpu::TopkKind kind) {
    const uint64_t w = matrix_block_width(a);
    const int64_t kk = k;
    int64_t mdef = m > 0 ? m : std::max<int64_t>(16 * static_cast<int64_t>(w), 2 * kk + 4 * static_cast<int64_t>(w));
    if (m <= 0 && kind == cpu::TopkKind::General) mdef = std::max<int64_t>(mdef, 4 * kk + 20);
    return std::min<uint64_t>(a.rows(), static_cast<uint64_t>(std::max<int64_t>(mdef, 2 * kk + 2 * static_cast<int64_t>(w))));
}

// The plan of the block solver (core/MemoryPlan.hpp; 472) and Spectra's Arnoldi: the bases
// (V and W, n mcap doubles each; Arnoldi's one) and the working memory: the projected problem (H
// and its eigensolves: about 4 mcap^2 doubles) and the n-row blocks held beside the basis (block_krylov_cost
// counts the block solver's; Arnoldi: n mcap, a restart's block). Below a panel (ooc/Panels.hpp: 64 MB) that working
// memory is granted whatever the room, as any routine's own scratch, and from there on it is the route's. The block
// solver's V and W are its declared temporaries (`temps`), each placed by the plan by what it
// costs past the memory beside A's reads: V read every pass and written once; W written a block
// an expansion, that block read back once, and read and written once a restart (n = 10^6, k =
// 1000: V kept and W a file took 16 GB where both took 32 GB). They were three routes (both in
// RAM, W a file, both files) with the bases outside the plan's comparison. Spectra's basis is
// claimed in memory. Past the minimum: MemoryError with the numbers before anything is
// allocated (it was std::bad_alloc, or an OOM kill, at n = 10^5, k = 20,000).
core::Cost krylov_cost(const MatrixBase& a, double basis, double held, double passes, const char* op) {
    const double small = held * sizeof(double) < static_cast<double>(ooc::kPanelBytes) ? std::exchange(held, 0.0) : 0.0;
    const double work = (basis + held) * sizeof(double);
    const uint64_t bytes = work >= 1.8e19 ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(work);
    core::Cost c;
    c.label = op;
    c.scratch<double>(static_cast<uint64_t>(small));
    c.routes[0] = core::Route{"block_krylov", bytes, bytes, 0, passes};
    // A, read once a block product: declared, so its residency is the plan's from the start (it
    // was settled by the first product's own plan, after the basis had taken its room).
    if (const auto mp = a.shared_mapper(); mp && !mp->is_pending()) c.add_operand(mp.get(), mp->get_data_size());
    c.makes_all = true;
    c.why = "the block Krylov basis's projected problem and Ritz vectors";
    c.hint = "Ask for fewer eigenvalues (k) or a smaller subspace (m)";
    return c;
}

// The block solver's blocks of n rows, at their most the fresh check's: the Ritz vectors of the wanted values (k, and one
// more for a pair cut by k), their products a pass at a time or all of them (the basis's residuals, where the check
// fails), the residual block, and the blocks of an expansion. A product's two n x w blocks are buffers of the grant, held whatever the room (BlockKrylov::apply;
// the check's pass is up to 16 columns wide, 8 for a few values).
KrylovCost block_krylov_cost(const MatrixBase& a, cpu::TopkKind kind, int k, int m, const char* op) {
    const uint64_t n = a.rows(), w = matrix_block_width(a), mcap = block_krylov_subspace(a, k, m, kind);
    // At least the first basis's mcap / w products (each restart more; how many is not known before).
    const double passes = static_cast<double>(mcap / std::max<uint64_t>(w, 1)), mc = static_cast<double>(mcap);
    const uint64_t ritz = std::min<uint64_t>(mcap, static_cast<uint64_t>(k) + 1);
    const uint64_t cols = ritz + std::max<uint64_t>(ritz, 16) + 4 * w + 8;
    KrylovCost c{krylov_cost(a, 0.0, 4.0 * mc * mc + static_cast<double>(n) * static_cast<double>(cols), passes, op), {}};
    c.scratch<double>(2 * n * (k > 4 ? std::max<uint64_t>(w, 16) : std::max<uint64_t>(w, 8)));
    c.v = c.temp("krylov V", core::Shape::of<double>(mcap, n), core::How::Placed);
    c.w = c.temp("krylov W", core::Shape::of<double>(mcap, n), core::How::Placed);
    c.routes[0].sweeps = [ops = c.n_operands, passes](int i, uint64_t) {
        if (i < ops) return core::Sweeps{passes, 0};
        if (i >= ops + 2) return core::Sweeps{0, 1};  // (the caller's result)
        return i == ops ? core::Sweeps{passes, 1} : core::Sweeps{1, 1};  // (V; W)
    };
    return c;
}

// The vectors' matrix handed over whole, not copied.
static void keep_vectors(BlockVectors& out, Mat X) {
    const auto kept = std::make_shared<const Mat>(std::move(X));
    out.n = static_cast<uint64_t>(kept->rows());
    out.X = std::shared_ptr<const double[]>(kept, kept->data());
}

// The top-k eigenvalues of a real operator of the given kind, by |value| descending, each checked
// by a fresh product (see cpu::eig_topk); k + 1 when a conjugate pair is cut by k.
std::vector<std::complex<double>> block_krylov_schur(const MatrixBase& a, cpu::TopkKind kind, int k, int m, double tol,
                                                     core::Plan& plan, const KrylovCost& stores, BlockVectors* vectors,
                                                     const char* op_name) {
    const std::string op(op_name);
    constexpr int kMaxRestarts = 1000;
    const uint64_t n = a.rows();
    const uint64_t w = matrix_block_width(a);
    const int64_t kk = k;
    const uint64_t mcap = block_krylov_subspace(a, k, m, kind);
    const bool skew = kind == cpu::TopkKind::Antisymmetric, general = kind == cpu::TopkKind::General;
    // The planner's rule for a closure over a causal matrix of points (RelationMatrix.hpp,
    // build_for_passes): with no faster route than rows made from the points (no dominance
    // chart: 3D and 4D, or 2D far from its chart's range), each pass costs 1.6-3.2 passes over
    // stored bits (n = 40,000, 2D-4D) and building them about one, so from four passes the
    // bits pay (the first basis alone takes mcap / w passes); they are built now when they take
    // at most the plan's share for derived storage (half the room, Plan::derived_fits). With a
    // chart the points are faster than bits (2D: ~8x).
    if (const auto* cl = cls::lazy_closure(a))
        order::build_for_passes(cl->bits(), mcap / std::max<uint64_t>(w, 1));
    BlockKrylov bk(a, kind, w, mcap, op, plan.make(stores.v), plan.make(stores.w));
    const double eps = std::numeric_limits<double>::epsilon();
    const bool single = a.get_data_type() == DataType::FLOAT32;  // multiplied in float32
    const double eps23 = std::pow(eps, 2.0 / 3.0);

    // The start: w fixed-seed vectors (random_vec: the same on every platform).
    Mat S(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(std::min<uint64_t>(w, n)));
    for (Eigen::Index j = 0; j < S.cols(); ++j) S.col(j) = random_vec(static_cast<uint64_t>(j), static_cast<Eigen::Index>(n));
    Mat Q = bk.orth(S, S.cols());
    Mat AQ = bk.apply(Q, w);
    if ((AQ.array() == 0.0).all()) {
        // Every start vector in A's null space: the zero matrix (every eigenvalue 0, exactly), or a
        // column j with a nonzero, whose e_j joins the first start vector (its product is that column).
        const uint64_t col = cpu_detail::nonzero_column(a);
        if (col == n) {
            // The zero matrix: every vector is an eigenvector (of 0); the first k unit vectors.
            if (vectors) {
                keep_vectors(*vectors, Mat::Identity(static_cast<Eigen::Index>(n), k));
                for (int t = 0; t < k; ++t) {
                    vectors->col.push_back(t);
                    vectors->sign.push_back(0);
                }
            }
            return std::vector<std::complex<double>>(static_cast<size_t>(k));
        }
        S(static_cast<Eigen::Index>(col), 0) += 1.0;
        Q = bk.orth(S, S.cols());
        AQ = bk.apply(Q, w);
        if ((AQ.array() == 0.0).all())
            throw std::runtime_error(op + ": the starting block's product is zero for a nonzero matrix");
    }
    bk.append(Q, AQ);
    S = {}, Q = {}, AQ = {};  // (in the basis now)

    // The next block from Z (its part outside the basis), or fresh directions after an
    // invariant subspace; its product appended.
    uint64_t expansions = 0;  // blocks appended after the start (the probe's depth below)
    auto grow = [&](Mat Z, const Mat* S, int64_t values) {
        const Eigen::Index room = static_cast<Eigen::Index>(std::min<uint64_t>(w, n - bk.cols_));
        Mat Qn = bk.orth(std::move(Z), room, S);
        // An invariant subspace: the next directions from the generator (any orthonormal
        // directions do for the Rayleigh-Ritz values; W stays A V), from a stream of their own.
        for (uint64_t attempt = 0; Qn.cols() == 0 && attempt < 4; ++attempt) {
            Mat R(static_cast<Eigen::Index>(n), room);
            for (Eigen::Index j = 0; j < room; ++j)
                R.col(j) = random_vec((uint64_t{1} << 32) + (bk.passes_ * 4 + attempt) * 64 + static_cast<uint64_t>(j),
                                      static_cast<Eigen::Index>(n));
            Qn = bk.orth(std::move(R), room);
        }
        if (Qn.cols() == 0) throw std::runtime_error(op + ": no direction left to expand the basis");
        if (bk.cols_ + static_cast<uint64_t>(Qn.cols()) > mcap && values < kk)
            throw std::runtime_error(op + ": m is too small for k (increase m)");
        bk.last_ = bk.cols_;
        ++expansions;
        const Mat AQn = bk.apply(Qn, w);
        bk.append(Qn, AQn);
    };

    // The Ritz values cost about c^3 (the projected problem of a basis of c), an expansion at
    // least the smaller of a stored matrix's pass (n^2) and its own passes over the basis (n c w;
    // a closure's pass can cost less than n^2). Where c^3 exceeds that, they are taken after
    // every c^3 / that expansions only, and always before a restart: n = 1000, k = 300 took
    // 118 s, one product a pass and a projected problem of up to 602 solved after each; n = 10^5,
    // k = 1000 spent 406 s of 603 in projected problems of up to 1772 (a closure, each solve
    // after every expansion). Below that (c up to n^(2/3) and (n w)^(1/2): every out-of-core
    // case) after every expansion, so no pass is spent past convergence.
    uint64_t since_ritz = 0;
    // A block of w start vectors sees at most w copies of an eigenvalue in its Krylov space (one
    // direction of each eigenspace a start vector). A converged value with w (or, after p probes,
    // w (p + 1)) copies among the wanted ones may have more: a probe appends w fresh random
    // directions, which bring up to w more, and the solve goes on (catalog 641: 5 copies of 10
    // came back as 4 and the next value). A fresh direction's part along a missing copy grows as
    // the start block's did, so the cut is complete only once the probe has had the Krylov depth
    // at which the start block first converged: until then the solve goes on (a copy that has not
    // grown yet is below the cut; with a repeated 9 filling it, 5 copies of -10 gave 4 and 9).
    uint64_t probes = 0, first_depth = 0, hold_until = 0;
    bool probe = false, probed = false;  // (probed: a probe so far, see the restart below)
    int restarts = 0;
    // The progress line in block products (core::report_work): those done, and those the
    // residuals' trend over the newer half of them says are left (the slowest wanted value's
    // log residual ratio falling at that rate to 0). A product's time is steady, so the time
    // left follows the products left; the residual fraction alone (its share of the way to 1
    // in log) sped up and slowed with the convergence and said 3 h 44 min left of 22 min.
    std::vector<std::pair<double, double>> trend;  // (products, log worst ratio)
    core::expect_progress();
    for (;;) {
        // Ctrl-C between steps: the projected problems and the basis updates are no parallel loop
        // (an in-RAM matrix with a large k ran 45 s past Ctrl-C).
        core::check_interrupt();
        {
            const double c = static_cast<double>(bk.cols_), nd = static_cast<double>(n);
            const double c3 = c * c * c, step = std::min(nd * nd, nd * c * static_cast<double>(w));
            const uint64_t stride = c3 > step ? static_cast<uint64_t>(c3 / step) : 1;
            if (bk.cols_ + w <= mcap && bk.cols_ < n && ++since_ritz < stride) {
                Mat S;
                Mat Z = bk.residual_block(static_cast<Eigen::Index>(bk.last_), S);
                grow(std::move(Z), &S, kk);
                continue;
            }
            since_ritz = 0;
        }
        Ritz r = bk.ritz();
        // The residual block W - V H: the basis's columns before the newest block have their
        // residuals in the basis already (each block's residual made the next block), so it is
        // the newest block's columns alone (n x w, the next block's source below).
        const Eigen::Index l0 = static_cast<Eigen::Index>(bk.last_);
        Mat RS;
        Mat R = bk.residual_block(l0, RS);
        if (!r.items.empty()) bk.scale_ = std::max(bk.scale_, std::abs(r.items.front().mu));
        // The items that give the k values.
        size_t nitems = 0;
        int64_t values = 0;
        while (nitems < r.items.size() && values < kk) values += r.items[nitems++].pair ? 2 : 1;
        // Converged: every wanted value's residual within half the threshold (the fresh check
        // below then passes it despite rounding in the products).
        // float32 storage is multiplied in float32 (its block product and its matvec): its products
        // round at about eps32 sqrt(n) of the largest value (2e-6 of |w| at n = 900, measured
        // between the solver's block products and the check's fresh ones), so the floor takes 4x
        // that. With float64's alone, eigh(float32, k=7) at n = 900 failed 15 of 20 seeds.
        const double rho = std::max(64.0 * eps, single ? 4.0 * static_cast<double>(std::numeric_limits<float>::epsilon()) : 0.0) *
                           std::sqrt(static_cast<double>(n)) * bk.scale_;
        // The floor of the relative test is relative to the matrix's scale (the largest Ritz
        // value), not Spectra's absolute eps^(2/3): with that, every Ritz value of a matrix of
        // norm 1e-16 (rounding noise) or 1e-150 passed at once, wrong by up to 60%.
        auto threshold = [&](double mu) { return std::max(tol * std::max(std::abs(mu), eps23 * bk.scale_), rho); };
        const double tie = kTopkTie * bk.scale_;  // topk_order's (CpuKernelsCommon.hpp)
        // Values that may tie with the last one at the cut (+-l of a symmetric matrix) are wanted
        // too, so the caller's order (ties positive first) picks which are kept: every value whose
        // magnitude is within the last one's threshold, which converges with the rest; the
        // converged ones are then tied by their error bounds (snap_ties). A tie test of kTopkTie
        // alone missed the partner at tol = 1e-6 (Ritz values good to about 2.5e-11): k = 1 of
        // +-10 returned -10. Not near 0 (a null space ties in bulk).
        if (nitems > 0 && nitems < r.items.size()) {
            const double last = std::abs(r.items[nitems - 1].mu);
            const double tiny = 64.0 * eps * static_cast<double>(n) * bk.scale_;
            const double window = kind == cpu::TopkKind::Symmetric ? std::max(tie, threshold(last)) : tie;
            if (last > tiny)
                while (nitems < r.items.size() && last - std::abs(r.items[nitems].mu) <= window)
                    values += r.items[nitems++].pair ? 2 : 1;
        }
        bool done = false;
        Eigen::Index need = 0;
        Mat X;
        if (values >= kk) {
            need = r.items[nitems - 1].col + r.items[nitems - 1].ncols;
            // Each step's residuals from the residual block (n w need work an item, no n-row
            // vector): the n-row Ritz vectors X = V Y (n c need work: made every step, most of the
            // time at k = 300, n = 10^6) only once these pass, for the check below.
            const std::vector<double> est = bk.block_residuals(r, nitems, R, l0);
            done = true;
            double worst = 0.0;  // the slowest wanted value's residual over its target (<= 1: converged)
            for (size_t t = 0; t < nitems; ++t) {
                const double target = 0.5 * threshold(r.items[t].mu);
                done = done && est[t] <= target;
                worst = std::max(worst, est[t] / target);
            }
            if (done && first_depth == 0) first_depth = std::max<uint64_t>(expansions, 1);
            if (expansions < hold_until && bk.cols_ < n) done = false;  // a probe not yet grown (above)
            if (worst > 0.0 && std::isfinite(worst) && expansions > 0) {
                const double done_units = static_cast<double>(expansions), lw = std::log(std::max(worst, 1.0));
                trend.emplace_back(done_units, lw);
                size_t j = 0;
                while (j + 1 < trend.size() && trend[j + 1].first <= 0.5 * done_units) ++j;
                const auto [d0, lw0] = trend[j];
                if (d0 < done_units && lw < lw0) core::report_work(done_units, done_units + lw * (done_units - d0) / (lw0 - lw));
            }
            std::vector<double> chk;
            if (done) {
                // The independent check: the Ritz vectors multiplied afresh (up to 16 a pass where
                // the block product takes one pass), each value's residual within the threshold.
                const uint64_t cw = need <= 4 ? 4 : need <= 8 ? 8 : 16;
                // The products a pass of whole items at a time (a pair's two columns in one), so
                // the n x need products are never held (8 GB at k = 1000, n = 10^6).
                X = par_mul(bk.V_.leftCols(static_cast<Eigen::Index>(bk.cols_)), r.Yr.leftCols(need));
                chk.assign(nitems, 0.0);
                for (size_t t0 = 0; t0 < nitems;) {
                    const Eigen::Index j0 = r.items[t0].col;
                    size_t t1 = t0 + 1;
                    while (t1 < nitems && r.items[t1].col + r.items[t1].ncols - j0 <= static_cast<Eigen::Index>(cw)) ++t1;
                    const Eigen::Index q = r.items[t1 - 1].col + r.items[t1 - 1].ncols - j0;
                    Mat AXf = bk.apply(X.middleCols(j0, q), cw);
                    if (const double off = eigen_check_offset(); off != 0.0) AXf += off * X.middleCols(j0, q);
                    BlockKrylov::residuals(r, t0, t1, X.middleCols(j0, q), AXf, j0, chk);
                    t0 = t1;
                }
                // A value past its threshold here: the basis's own residuals (A X = W Y) tell a
                // residual block that missed part of a residual (the solve goes on) from products
                // that disagree with the basis's (the error below).
                for (size_t t = 0; t < nitems && done; ++t) {
                    if (chk[t] <= threshold(r.items[t].mu)) continue;
                    std::vector<double> res(nitems);
                    BlockKrylov::residuals(r, 0, nitems, X, par_mul(bk.W_.leftCols(static_cast<Eigen::Index>(bk.cols_)), r.Yr.leftCols(need)), 0, res);
                    for (size_t u = 0; u < nitems; ++u) done = done && res[u] <= 0.5 * threshold(r.items[u].mu);
                    break;
                }
            }
            if (done) {
                for (size_t t = 0; t < nitems; ++t) {
                    if (!(chk[t] <= threshold(r.items[t].mu))) {
                        char val[96], msg[560];
                        const std::complex<double> z = r.items[t].z;
                        if (general && z.imag() != 0.0) std::snprintf(val, sizeof val, "(%.17g%+.17gj)", z.real(), z.imag());
                        else std::snprintf(val, sizeof val, "%s%.17g", skew ? "i*" : "", r.items[t].mu);
                        std::snprintf(msg, sizeof msg,
                                      "%s: the eigenvalue %s failed its residual check "
                                      "(||a x - w x|| = %.3g > %.3g with a fresh product)%s",
                                      op.c_str(), val, chk[t], threshold(r.items[t].mu),
                                      single
                                          ? "; float32 input is multiplied in single precision (its residuals stop "
                                            "near 1e-7 of the largest value): a larger tol, or the input as float64"
                                          : "");
                        throw std::runtime_error(msg);
                    }
                }
                // The most copies of one converged value (within its threshold; not near 0, where a
                // null space ties in bulk).
                const double tiny0 = 64.0 * eps * static_cast<double>(n) * bk.scale_;
                uint64_t copies = 0;
                for (size_t t = 0; t < nitems; ++t) {
                    if (std::abs(r.items[t].z) <= tiny0) continue;
                    uint64_t same = 0;
                    for (size_t u = 0; u < nitems; ++u)
                        same += std::abs(r.items[u].z - r.items[t].z) <= threshold(r.items[t].mu);
                    copies = std::max(copies, same);
                }
                probe = copies >= w * (probes + 1) && bk.cols_ + w <= n;
                if (probe) {
                    ++probes;
                    hold_until = expansions + first_depth;
                } else {
                    if (kind == cpu::TopkKind::Symmetric) snap_ties(r, nitems, chk, tie);
                    std::vector<std::complex<double>> vals;
                    auto vec = [&](Eigen::Index c, int sign) {
                        if (vectors) {
                            vectors->col.push_back(c);
                            vectors->sign.push_back(sign);
                        }
                    };
                    for (size_t t = 0; t < nitems; ++t) {  // every wanted item: k values or a few more (ties, pairs)
                        const RitzItem& it = r.items[t];
                        if (kind == cpu::TopkKind::Symmetric) {
                            vals.emplace_back(it.mu, 0.0);  // (snap_ties may have moved mu)
                            vec(it.col, 0);
                        } else {
                            vals.push_back(it.z);
                            vec(it.col, it.ncols == 2 ? 1 : 0);
                            // Both members of a pair, also past k (k + 1 values): the caller orders
                            // the values times its factor and keeps k, so which member of a pair cut
                            // by k is kept follows the final order (for iD = i B, +mu: it kept -mu).
                            if (it.pair) {
                                vals.push_back(std::conj(it.z));
                                vec(it.col, -1);
                            }
                        }
                    }
                    if (vectors) {  // X = V Yr: unit Ritz vectors (Re y, Im y of a unit y for a pair)
                        keep_vectors(*vectors, std::move(X));
                    }
                    return vals;
                }
            }
        }
        // Near the ends of float64 (values about 1e-300) the products lose their digits: m and tol
        // are not the remedy there ("increase m or tol" would mislead).
        const std::string advice = bk.scale_ > 0.0 && (bk.scale_ < 1e-250 || bk.scale_ > 1e250)
                                       ? "; the matrix's values are near the limits of float64 (largest |eigenvalue| about " +
                                             tol_str(bk.scale_) + "): scale it first"
                                       : "; increase m or tol";
        if (bk.cols_ >= n) {
            // The basis spans everything: the Ritz values are the eigenvalues, and their residuals
            // the rounding of the products. Not within the threshold: the products are not this
            // operator's (or too large to resolve).
            throw std::runtime_error(op + " did not converge to tol=" + tol_str(tol) +
                                     " (the Krylov basis spans the whole space)" + advice);
        }
        Mat Z, S;
        bool restarted = false;
        core::Plan all;  // (after a probe: the residual of the whole basis)
        if (bk.cols_ + w > mcap && values >= kk) {
            if (++restarts > kMaxRestarts) {
                throw std::runtime_error(op + " did not converge to tol=" + tol_str(tol) +
                                         " (block Krylov-Schur, k=" + std::to_string(k) + ", m=" + std::to_string(mcap) +
                                         ")" + advice);
            }
            // The kept part's residual (W - V H) Yq over all its columns is R Yq[new, :] (the
            // columns before the newest block have theirs in the basis), so it spans no more than
            // R: the next block from R (no n x p array), its V^T made afresh against the new basis.
            // Not after a probe, whose fresh directions took the place of a block's residual: then
            // the residual of all of it (catalog 641's copies).
            bk.restart(r, need);
            if (probed) {
                all = scratch_plan<double>(n * bk.cols_);
                Z = bk.residual_block(0, S);
            } else {
                Z = std::move(R);
                restarted = true;
            }
        } else {
            Z = std::move(R);
            S = std::move(RS);
        }
        const bool probe_used = probe;
        probed = probed || probe;
        if (probe) {  // fresh directions, from a stream of their own (after the restart: its basis)
            probe = false;
            Z.resize(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(w));
            for (Eigen::Index j = 0; j < Z.cols(); ++j)
                Z.col(j) = random_vec((uint64_t{1} << 40) + probes * 64 + static_cast<uint64_t>(j), static_cast<Eigen::Index>(n));
        }
        grow(std::move(Z), probe_used || restarted ? nullptr : &S, values);
    }
}

}  // namespace cpu_detail

}  // namespace pycauset
