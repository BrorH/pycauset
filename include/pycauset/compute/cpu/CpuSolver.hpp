#pragma once

#include "pycauset/matrix/MatrixBase.hpp"
#include <complex>
#include <memory>
#include <string>
#include <vector>

namespace pycauset {
class VectorBase; // Forward declaration
template <typename T>
class TriangularMatrix;

// The CPU kernels, which do all the work: the entry functions (math/) call them directly. Each
// kernel's contract (operand classes and views it reads, result it writes) is at its definition.
namespace cpu {

// Core Operations
void matmul(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
// ?potrf('L'): L^T into out, an n x n upper TriangularMatrix of the LAPACK dtype with its diagonal.
void cholesky(const MatrixBase& in, MatrixBase& out);

void matrix_vector_multiply(const MatrixBase& m, const VectorBase& v, VectorBase& result);
// y = M x with one ?gemv. Contract: M a DenseMatrix<T> (T float32 / float64 / complex64 /
// complex128) with any transpose, conjugation and factor but no window; x a DenseVector<T>
// (a factor allowed, not a conjugated complex one); y a DenseVector<T> of M's rows. The view
// is folded into gemv's arguments (no copy). False when the classes are not these.
bool dense_gemv(const MatrixBase& m, const VectorBase& x, VectorBase& y);
// Y = M X for w vectors at once (X, Y n x w row-major float64) from one pass over a lazy
// closure k (C +- C^T)'s bits, max_parts digits a value (exact::kMaxParts: each column bit for
// bit the closure's matrix_vector_multiply; exact::kOneDigit: the eigensolver's products).
// Contract at the definition (CpuSolverMatvec.cpp); false outside it.
bool closure_block_multiply(const MatrixBase& m, const double* x, uint64_t w, double* y, int max_parts);
// Whether closure_block_multiply takes `m` (its contract but for x and w).
bool closure_product_ok(const MatrixBase& m);
// closure_product_ok, and large enough that the eigensolver multiplies blocks of 4 (one pass
// over the bits for several vectors pays from kRowPassCols columns).
bool closure_block_ok(const MatrixBase& m);

double dot(const VectorBase& a, const VectorBase& b);

std::unique_ptr<TriangularMatrix<double>> compute_k_matrix(
    const TriangularMatrix<bool>& C,
    double a,
    const std::string& output_path);

void qr(const MatrixBase& in, MatrixBase& Q, MatrixBase& R);
// LU with partial pivoting (?getrf's), as SciPy's lu_factor: F (n x m, new dense) holds the
// m x n factor column by column in its row-major buffer; piv (int32, min(m, n)) the 0-based
// row interchanges.
void lu_factor(const MatrixBase& in, MatrixBase& F, VectorBase& piv);
// SciPy's lu (P, L, U) from lu_factor's F and piv.
void lu_unpack(const MatrixBase& F, const VectorBase& piv, MatrixBase& P, MatrixBase& L, MatrixBase& U);
// X = op(A)^-1 B from lu_factor's F (square) and piv: trans 0 A, 1 A^T, 2 A^H. F and B plain
// dense of one LAPACK dtype; `singular_raises`: an exact zero pivot raises LinAlgError.
void lu_solve(const MatrixBase& F, const std::vector<int64_t>& piv, const MatrixBase& B, MatrixBase& X, int trans,
              bool singular_raises);
// X = A^-1 B for A = L L^H (`lower`: C's lower triangle is L) or U^H U (C's upper triangle is U).
void cho_solve(const MatrixBase& C, bool lower, const MatrixBase& B, MatrixBase& X);
void svd(const MatrixBase& in, MatrixBase& U, VectorBase& S, MatrixBase& VT);
// A X = B for a triangular A (dense, plain, `upper` or lower, non-unit diagonal): one ?trsm.
void solve_triangular(const MatrixBase& A, const MatrixBase& B, MatrixBase& X, bool upper);
void lstsq(const MatrixBase& A, const MatrixBase& B, MatrixBase& X);
// The upper triangle of a dense plain square matrix replaced by its inverse (?trtri).
void triangular_inverse(MatrixBase& A);

// Eigen Solvers
// Hermitian/Symmetric (Real eigenvalues)
void eigh(const MatrixBase& in, VectorBase& eigenvalues, MatrixBase& eigenvectors);  // reads the lower triangle
void eigvalsh(const MatrixBase& in, VectorBase& eigenvalues);  // reads the lower triangle

// General (Complex eigenvalues)
void eig(const MatrixBase& in, VectorBase& eigenvalues, MatrixBase& eigenvector_right);
void eigvals(const MatrixBase& in, VectorBase& eigenvalues);

// skew: `a` is exactly antisymmetric (out complex128); out float64: exactly symmetric.
void eigvals_arnoldi(const MatrixBase& a, VectorBase& out, int k, int m, double tol, bool skew = false);
// Which solver a top-k problem takes (decided exactly by the caller): the block solver for
// symmetric and antisymmetric input, Arnoldi for the rest.
enum class TopkKind { General, Symmetric, Antisymmetric };
// The k eigenvalues of largest magnitude (times `factor`) and, with `vectors` (a new n x k
// float64 or complex128 matrix), their unit eigenvectors (CpuIterative.cpp).
void eig_topk(const MatrixBase& a, VectorBase& values, MatrixBase* vectors, int k, int m, double tol,
              TopkKind kind, std::complex<double> factor, const char* op);
void eigvals_skew(const MatrixBase& a, VectorBase& out, int k);
void eig_skew(const MatrixBase& a, VectorBase& eigenvalues, MatrixBase& eigenvectors, int k);

}  // namespace cpu

} // namespace pycauset
