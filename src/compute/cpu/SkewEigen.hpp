#pragma once
// The eigenpairs of a real antisymmetric matrix in real arithmetic (design/SKEW_SPECTRA.md §2):
// a skew Householder tridiagonalisation A = Q T Q^T (T zero on the diagonal, T(k, k+1) = e_k =
// -T(k+1, k)); then T's eigenvalues +-i sigma are the singular values of the upper bidiagonal B
// with diagonal e_0, e_2, e_4, ... and superdiagonal e_1, e_3, ... (LAPACK ?bdsdc: high relative
// accuracy); then the vectors back through Q. Internal to src/compute/cpu. Everything
// here is static: the header is compiled into several units.
//
// Why it holds: D = diag(i^k) turns -iT into the real symmetric tridiagonal S = D^* (-iT) D with
// zero diagonal and off-diagonal e (the Golub-Kahan form of B). B x = sigma y and B^T y = sigma x
// give S z = sigma z for z = (x_0, y_0, x_1, y_1, ...) / sqrt(2), so A (Q D z) = i sigma (Q D z):
// Re(D z) holds (-1)^j x_j at the even positions, Im(D z) holds (-1)^j y_j at the odd ones. The
// pair's real plane (Re y, Im y) is two real vectors: no complex arithmetic anywhere, a quarter
// of the complex Hermitian route's work.
//
// The reduction is blocked as LAPACK's ?sytrd (threaded ?gemv and ?gemm), the bidiagonal SVD is
// ?bdsdc, the back-transform ?ormtr.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "pycauset/compute/cpu/Blas.hpp"

namespace pycauset::skew_eigen {

// One eigenvalue pair +-i sigma (sigma > 0) and its real plane: A re = -sigma im, A im = sigma re
// (re + i im the vector of +i sigma, |re|^2 + |im|^2 = 1). A null vector (sigma 0) is a single
// real column `re` with im = 0.
struct Result {
    Eigen::VectorXd sigma;  // descending
    Eigen::MatrixXd re, im; // columns in the order of sigma
    Eigen::VectorXi pair;   // 1: a pair (two values), 0: one zero value (re alone, im zero)
};

// The eigenpairs of the real antisymmetric A (only its strictly lower triangle is read; the
// matrix is overwritten). `vectors` false: sigma alone. Values at or below `zero` (an absolute
// threshold, e.g. rounding of the largest) are treated as 0: each such singular value gives its
// null vectors as separate unpaired columns.
static Result solve(Eigen::Ref<Eigen::MatrixXd> A, bool vectors, double zero) {  // contiguous: ld n
    using Mat = Eigen::MatrixXd;
    using Vec = Eigen::VectorXd;
    const Eigen::Index n = A.rows();
    Result r;
    if (n == 0) return r;
    // Tridiagonalisation, blocked as LAPACK's ?sytrd / ?latrd: column k's part below the diagonal
    // to beta e_1 by H_k = I - tau v v^T, and the trailing block B <- H B H = B + v p^T - p v^T
    // with p = tau B v (v^T B v = 0 for a skew B: no correction term). Within a panel of kNb
    // columns the updates are kept as V and W (B_now = B + V W^T - W V^T): a column is brought
    // up to date when it is reached, p = tau (B v + V (W^T v) - W (V^T v)) is one ?gemv with the
    // stored trailing block, and after the panel the trailing block takes the 2 kNb-rank update
    // as two ?gemm. (The unblocked rank-2 updates ran on one thread: level-2 work at memory speed.)
    // The lower triangle is made skew first (the upper is not read), and B is kept whole.
    for (Eigen::Index j = 0; j < n; ++j) {
        A(j, j) = 0.0;
        for (Eigen::Index i = j + 1; i < n; ++i) A(j, i) = -A(i, j);
    }
    // Scaled by a power of two to max |A| in [1, 2) (exact; undone on the values): the
    // reflectors' norms are sums of squares, which under- or overflow far from 1 (LAPACK's
    // drivers scale the same way).
    const double anrm = A.cwiseAbs().maxCoeff();
    const double scale = (anrm > 0.0 && std::isfinite(anrm)) ? std::ldexp(1.0, -std::clamp(std::ilogb(anrm), -1000, 1000)) : 1.0;
    if (scale != 1.0) A *= scale;
    Vec e = Vec::Zero(std::max<Eigen::Index>(n - 1, 0)), tau = Vec::Zero(std::max<Eigen::Index>(n - 1, 0));
    constexpr Eigen::Index kNb = 32;
    const blas_int ld = static_cast<blas_int>(n);
    Mat V = Mat::Zero(n, kNb), W = Mat::Zero(n, kNb);
    Vec t1(kNb), t2(kNb);
    for (Eigen::Index k0 = 0; k0 + 1 < n; k0 += kNb) {
        const Eigen::Index kb = std::min<Eigen::Index>(kNb, n - 1 - k0);
        V.setZero();
        W.setZero();
        for (Eigen::Index j = 0; j < kb; ++j) {
            const Eigen::Index k = k0 + j, rem = n - k - 1;
            if (j > 0) {  // column k (below the diagonal) brought up to date: += V W(k, :)^T - W V(k, :)^T
                auto col = A.col(k).tail(rem);
                col.noalias() += V.block(k + 1, 0, rem, j) * W.row(k).head(j).transpose();
                col.noalias() -= W.block(k + 1, 0, rem, j) * V.row(k).head(j).transpose();
            }
            double t = 0.0, beta = 0.0;
            A.col(k).tail(rem).makeHouseholderInPlace(t, beta);
            e(k) = -beta;  // T(k, k+1) = -T(k+1, k) = -beta
            tau(k) = t;
            V(k + 1, j) = 1.0;
            V.col(j).segment(k + 2, rem - 1) = A.col(k).tail(rem - 1);
            if (t == 0.0) continue;  // H_k = I: p = 0
            auto v = V.col(j).tail(rem);
            auto p = W.col(j).tail(rem);
            // p = tau (B v), the stored trailing block (threaded ?gemv), then the panel's updates.
            blas::gemv(CblasColMajor, CblasNoTrans, static_cast<blas_int>(rem), static_cast<blas_int>(rem), t,
                       A.data() + (k + 1) * n + (k + 1), ld, v.data(), 1, 0.0, p.data(), 1);
            if (j > 0) {
                t1.head(j).noalias() = W.block(k + 1, 0, rem, j).transpose() * v;
                t2.head(j).noalias() = V.block(k + 1, 0, rem, j).transpose() * v;
                p.noalias() += t * (V.block(k + 1, 0, rem, j) * t1.head(j));
                p.noalias() -= t * (W.block(k + 1, 0, rem, j) * t2.head(j));
            }
        }
        // The trailing block past the panel: += V W^T - W V^T.
        const Eigen::Index s0 = k0 + kb, rest = n - s0;
        if (rest > 0) {
            double* c = A.data() + s0 * n + s0;
            const blas_int r = static_cast<blas_int>(rest), q = static_cast<blas_int>(kb);
            blas::gemm(CblasColMajor, CblasNoTrans, CblasTrans, r, r, q, 1.0, V.data() + s0, ld, W.data() + s0, ld, 1.0, c, ld);
            blas::gemm(CblasColMajor, CblasNoTrans, CblasTrans, r, r, q, -1.0, W.data() + s0, ld, V.data() + s0, ld, 1.0, c, ld);
        }
    }
    // The bidiagonal B (m x m): diagonal e_0, e_2, ...; superdiagonal e_1, e_3, ...; an odd n pads
    // a zero last row (its extra zero singular value's left vector sits on the padding).
    const Eigen::Index m = (n + 1) / 2;
    Vec d = Vec::Zero(m), f = Vec::Zero(std::max<Eigen::Index>(m - 1, 1));
    for (Eigen::Index j = 0; j < m; ++j) {
        if (2 * j <= n - 2) d(j) = e(2 * j);
        if (j + 1 < m && 2 * j + 1 <= n - 2) f(j) = e(2 * j + 1);
    }
    // Row-major U and VT (LAPACK_ROW_MAJOR): U(i, s) is y_i of the s-th value, VT(s, j) its x_j.
    // ?bdsdc (divide and conquer; high relative accuracy for the values, as ?bdsqr, whose QR
    // sweeps with vectors were the slow part past n = 1000).
    std::vector<double> U(vectors ? static_cast<size_t>(m * m) : 1), VT(vectors ? static_cast<size_t>(m * m) : 1);
    const lapack_int info = LAPACKE_dbdsdc(LAPACK_ROW_MAJOR, 'U', vectors ? 'I' : 'N', m, d.data(), f.data(), U.data(),
                                           m, VT.data(), m, nullptr, nullptr);  // LAPACKE checks ldu >= m also for 'N'
    if (info != 0) throw std::runtime_error("skew eigensolver: the bidiagonal SVD did not converge");
    if (scale != 1.0) d /= scale;
    // Columns: every sigma > zero a pair; a sigma <= zero gives its x and its y (off the padding)
    // as separate null vectors.
    std::vector<Eigen::Index> src;
    std::vector<int> part;  // 2 pair, 0 x alone, 1 y alone
    for (Eigen::Index s = 0; s < m; ++s) {
        if (d(s) > zero) {
            src.push_back(s), part.push_back(2);
            continue;
        }
        src.push_back(s), part.push_back(0);
        double yn = 1.0;  // y off the padded row (without vectors: the count below decides)
        if (vectors) {
            yn = 0.0;
            for (Eigen::Index j = 0; j < m; ++j)
                if (2 * j + 1 < n) yn += U[j * m + s] * U[j * m + s];
        }
        if (yn > 0.5) src.push_back(s), part.push_back(1);
    }
    // n values in all: an odd n's padded zero adds one null direction too many (the zeros come
    // last: sigma descends).
    while (static_cast<Eigen::Index>(src.size()) > 0) {
        Eigen::Index values = 0;
        for (int pt : part) values += pt == 2 ? 2 : 1;
        if (values <= n) break;
        src.pop_back(), part.pop_back();
    }
    const Eigen::Index cols = static_cast<Eigen::Index>(src.size());
    r.sigma.resize(cols);
    r.pair.resize(cols);
    for (Eigen::Index c = 0; c < cols; ++c) {
        r.sigma(c) = part[c] == 2 ? d(src[c]) : 0.0;
        r.pair(c) = part[c] == 2 ? 1 : 0;
    }
    if (!vectors) return r;
    Mat Zr = Mat::Zero(n, cols), Zi = Mat::Zero(n, cols);
    const double h = std::sqrt(0.5);
    for (Eigen::Index c = 0; c < cols; ++c) {
        const Eigen::Index s = src[c];
        const double w = part[c] == 2 ? h : 1.0;
        for (Eigen::Index j = 0; j < m; ++j) {
            const double sg = (j % 2) ? -1.0 : 1.0;
            if (part[c] != 1 && 2 * j < n) Zr(2 * j, c) = sg * w * VT[s * m + j];
            if (part[c] == 2 && 2 * j + 1 < n) Zi(2 * j + 1, c) = sg * w * U[j * m + s];
            if (part[c] == 1 && 2 * j + 1 < n) Zr(2 * j + 1, c) = sg * U[j * m + s];  // y alone: -i times it, real
        }
    }
    // Back through Q = H_0 H_1 ... H_(n-2): ?sytrd's lower reflectors (v_k(k+1) = 1, the rest in
    // A(k+2:, k)), so ?ormtr applies Q blocked (level 3, threaded).
    if (n > 1 && cols > 0) {
        for (Mat* Z : {&Zr, &Zi}) {
            const lapack_int info2 = LAPACKE_dormtr(LAPACK_COL_MAJOR, 'L', 'L', 'N', n, cols, A.data(), n, tau.data(),
                                                    Z->data(), n);
            if (info2 != 0) throw std::runtime_error("skew eigensolver: illegal argument to ?ormtr");
        }
    }
    r.re = std::move(Zr);
    r.im = std::move(Zi);
    return r;
}

}  // namespace pycauset::skew_eigen
