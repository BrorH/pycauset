#pragma once

#include "pycauset/core/Int128.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/math/Gather.hpp"  // StepAxis
#include "pycauset/matrix/MatrixBase.hpp"
#include <complex>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace pycauset {
struct StoredMagnitudes;  // (math/Reductions.hpp)
struct ElementwiseRows;  // (math/LinearAlgebra.hpp)
class VectorBase; // Forward declaration
template <typename T>
class TriangularMatrix;

// The CPU kernels, which do all the work: the entry functions (math/) call them directly. Each
// kernel's contract (operand classes and views it reads, result it writes) is at its definition.
namespace cpu {

// Core Operations
// `tiled`: the plan's ooc.tiled_gemm working memory in bytes (0: the RAM route); dense float and
// complex operands then run as tiles (same values). `add`: result += a @ b (three dense operands of
// one BLAS dtype, no factors: one term of a sum of products, dense_product_sum).
void matmul(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, uint64_t tiled = 0, bool add = false);
// An integer product (operands of any class and view, values integers with |a| <= A, |b| <= B)
// into a plain DenseMatrix of an integer dtype, as exact float GEMM panels read through the shared
// reader. Contract at the definition (CpuProductPanels.cpp); false outside it.
bool int_product_panels(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, int128 A, int128 B);
// A product of any classes, dtypes and views into a plain DenseMatrix of a BLAS dtype, as GEMM
// panels of A's rows read in that dtype through the shared reader (CpuProductPanels.cpp).
void product_panels(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
// ?potrf('L'): L^T into out, an n x n upper TriangularMatrix of the LAPACK dtype with its diagonal.
void cholesky(const MatrixBase& in, MatrixBase& out);

void matrix_vector_multiply(const MatrixBase& m, const VectorBase& v, VectorBase& result);
// y = M x, one ?gemv a panel of stored rows (the panel product, src/compute/ooc/PanelProduct.cpp).
// Contract: M a DenseMatrix<T> (T float32 / float64 / complex64 / complex128) with any
// transpose, conjugation, factor and window; x a DenseVector<T> (a factor allowed, not a
// conjugated complex one); y a DenseVector<T> of M's rows. The view is folded into gemv's
// arguments (no copy). False when the classes are not these. `seen` (M not a window): the stored
// values' magnitudes measured on the same read (view_range_unknown, Reductions.hpp).
bool dense_gemv(const MatrixBase& m, const VectorBase& x, VectorBase& y, StoredMagnitudes* seen = nullptr);
// y = M x by the packed kernel for packed storage of y's dtype (or a pending element-wise result's
// rows made for it), the stored values' magnitudes measured on the same read where `seen` is given
// (the packed analogue of `seen` above). Contract at the definition
// (CpuMatvecPacked.cpp); false outside it.
bool packed_gemv(const MatrixBase& m, const VectorBase& x, VectorBase& y, StoredMagnitudes* seen = nullptr);
// y = op(R) x for the stored rows R (rows x cols) of a pending dense element-wise result (op the
// transpose when `tr`), made a panel at a time from one read of its operands: the eager result's
// product bit for bit, nothing n x n written. Contract at the definition (PanelProduct.cpp);
// false outside it.
bool rows_gemv(const ElementwiseRows& s, uint64_t rows, uint64_t cols, bool tr, const VectorBase& x, VectorBase& y);
// y = op(src[rows, cols]) x (op the transpose when `tr`) for a stepped selection of dense T
// storage, read where it is used: the gathered copy's panels made from the selected stored rows,
// nothing written; a window of packed storage by the packed kernel over the stored rows it reaches. Contract at the definition (PanelProduct.cpp); false outside it.
bool selection_gemv(const MatrixBase& src, StepAxis rows, StepAxis cols, bool tr, const VectorBase& x, VectorBase& y);
// The eigensolver's block product Y = M X (X, Y n x w row-major float64) from one read of M's
// stored row panels: dense float64 or integer storage, a float64 triangle or symmetric /
// antisymmetric class. Contract at the definition (PanelProduct.cpp); false outside it.
bool block_product(const MatrixBase& m, const double* x, uint64_t w, double* y);
// Whether block_product takes `m`.
bool block_product_ok(const MatrixBase& m);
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

// The dense LAPACK routines (each works in RAM: its operand copied whole, plus its workspace).
enum class LapackWork { LuFactor, Eigvalsh, Eigh, Eigvals, Eig, Cholesky, Qr, Lu, Svdvals, Svd, Solve, Lstsq, Expm, Sqrtm, Logm,
                        EighGeneral };
// The cost of routine `w` on an m x n operand (with nrhs right-hand sides for Solve / Lstsq;
// Solve also plans lu_solve / cho_solve with a factor: the factor in RAM and the solution) in
// LAPACK dtype `dt`, for the entry's plan (core/MemoryPlan.hpp): the RAM it holds, claimed for
// the call. The entry functions (math/) make the plan before they write anything for the call (a
// conversion of the operand, an output, a right-hand side), so a refusal past RAM costs nothing
// and names the numbers; the kernels do not check again. The eigen routines' refusal points to
// the top-k solvers, which work out of core.
core::Cost lapack_cost(LapackWork w, uint64_t m, uint64_t n, uint64_t nrhs, DataType dt);

void qr(const MatrixBase& in, MatrixBase& Q, MatrixBase& R);
// LU with partial pivoting (?getrf's), as SciPy's lu_factor: F (n x m, new dense) holds the
// m x n factor column by column in its row-major buffer; piv (int32, min(m, n)) the 0-based
// row interchanges.
void lu_factor(const MatrixBase& in, MatrixBase& F, VectorBase& piv);
// SciPy's lu with p_indices (p int64 m row indices, A = L[p] U) from lu_factor's F and piv.
void lu_unpack(const MatrixBase& F, const VectorBase& piv, VectorBase& p, MatrixBase& L, MatrixBase& U);
// X = op(A)^-1 B from lu_factor's F (square) and piv: trans 0 A, 1 A^T, 2 A^H. F and B plain
// dense of one LAPACK dtype; `singular_raises`: an exact zero pivot raises LinAlgError.
void lu_solve(const MatrixBase& F, const std::vector<int64_t>& piv, const MatrixBase& B, MatrixBase& X, int trans,
              bool singular_raises);
// A X = B (A square; plain dense A and B of one LAPACK dtype): lu_factor then lu_solve, for a
// kernel's own matrix (expm); the entry solve reuses the cached factor instead.
void solve(const MatrixBase& A, const MatrixBase& B, MatrixBase& X);
// X = A^-1 B for A = L L^H (`lower`: C's lower triangle is L) or U^H U (C's upper triangle is U).
void cho_solve(const MatrixBase& C, bool lower, const MatrixBase& B, MatrixBase& X);
void svd(const MatrixBase& in, MatrixBase& U, VectorBase& S, MatrixBase& VT);
// A X = B for a triangular A (dense, plain, `upper` or lower, non-unit diagonal): one ?trsm.
void solve_triangular(const MatrixBase& A, const MatrixBase& B, MatrixBase& X, bool upper);
// A X = B by substitution over a packed TriangularMatrix's stored rows, read once (contract at
// the definition, CpuMatvecPacked.cpp); false outside it.
bool solve_triangular_packed(const MatrixBase& A, const MatrixBase& B, MatrixBase& X);
void lstsq(const MatrixBase& A, const MatrixBase& B, MatrixBase& X);
// The upper triangle of a dense plain square matrix replaced by its inverse (?trtri).
void triangular_inverse(MatrixBase& A);
// In place, a dense square matrix of the symmetric family to its inverse in the same class, by the
// Bunch-Kaufman factorization: `kind` 0 symmetric (?sytrf / ?sytri, complex symmetric too),
// 1 Hermitian (?hetrf / ?hetri), 2 skew-Hermitian (iA is Hermitian: A^-1 = i (iA)^-1).
// A zero pivot raises LinAlgError("Singular matrix"). False (A unchanged): an inf or nan element.
bool symmetric_inverse(MatrixBase& A, int kind);

// Matrix functions (CpuMatrixFunctions.cpp; the entries are math/MatrixFunctions.cpp).
// e^A by Pade approximation with scaling and squaring (Al-Mohy & Higham 2009, as scipy.linalg's
// expm). Contract: `a` a plain square DenseMatrix<T> (T float32 / float64 / complex64 /
// complex128), `out` a DenseMatrix<T> of its size. `upper`: a's class is an upper triangle
// (products and the solve triangular, the diagonal and superdiagonal formed directly at each
// squaring); the result is then upper triangular too.
void expm(const MatrixBase& a, MatrixBase& out, bool upper);
// The principal square root (log = false) or logarithm (log = true) through a Schur form A =
// Z T Z^H (?gees; `upper`: a is upper triangular and is its own Schur form), as scipy.linalg's
// sqrtm / logm. Contract: `a` a plain square DenseMatrix<T> of a LAPACK dtype, finite (else
// std::invalid_argument). The value is dense, of a's dtype when real input has a real result (no
// eigenvalue on the negative real axis; logm's imaginary rounding is dropped then), else of its
// complex dtype; upper triangular when `upper`. logm of a singular matrix raises linalg_error.
struct SchurFunction {
    std::unique_ptr<MatrixBase> value;
    bool singular = false;         // an eigenvalue is exactly 0 (sqrtm: the root may not exist)
    bool ill_conditioned = false;  // a Sylvester solve was perturbed (sqrtm)
};
SchurFunction schur_function(const MatrixBase& a, bool log, bool upper);

// Eigen Solvers
// Hermitian/Symmetric (Real eigenvalues)
void eigh(const MatrixBase& in, VectorBase& eigenvalues, MatrixBase& eigenvectors);  // reads the lower triangle
void eigvalsh(const MatrixBase& in, VectorBase& eigenvalues);  // reads the lower triangle
// SciPy's eigh(a, b, type=itype): a, b plain dense n x n of one LAPACK dtype (lower triangles
// read); `eigenvectors` null for the values only.
void eigh_general(const MatrixBase& a, const MatrixBase& b, int itype, VectorBase& eigenvalues, MatrixBase* eigenvectors);

// General (Complex eigenvalues)
void eig(const MatrixBase& in, VectorBase& eigenvalues, MatrixBase& eigenvector_right);
void eigvals(const MatrixBase& in, VectorBase& eigenvalues);

// skew: `a` is exactly antisymmetric (out complex128); out float64: exactly symmetric.
void eigvals_arnoldi(const MatrixBase& a, VectorBase& out, int k, int m, double tol, bool skew = false);
// Which solver a top-k problem takes (decided exactly by the caller): the block solver for
// symmetric and antisymmetric input, Arnoldi for the rest.
// The k largest singular values of a real matrix, descending, and with `vectors` U (m x k) and
// VT (k x n), all float64 (svd / svdvals with k): block Krylov-Schur on the Jordan-Wielandt
// operator (CpuSvdTopk.cpp), or the dense SVD's leading k where that is measured faster.
std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> svd_topk(
    const MatrixBase& a, int k, int m, double tol, bool vectors, const char* op);
enum class TopkKind { General, Symmetric, Antisymmetric };
// The k eigenvalues of largest magnitude (times `factor`) and, with `vectors` (a new n x k
// float64 or complex128 matrix), their unit eigenvectors (CpuIterative.cpp).
void eig_topk(const MatrixBase& a, VectorBase& values, MatrixBase* vectors, int k, int m, double tol,
              TopkKind kind, std::complex<double> factor, const char* op);
void eigvals_skew(const MatrixBase& a, VectorBase& out, int k);
void eig_skew(const MatrixBase& a, VectorBase& eigenvalues, MatrixBase& eigenvectors, int k);

}  // namespace cpu

} // namespace pycauset
