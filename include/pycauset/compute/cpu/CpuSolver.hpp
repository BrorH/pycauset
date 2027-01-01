#pragma once

#include "pycauset/core/Int128.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/math/Gather.hpp"  // StepAxis
#include "pycauset/matrix/MatrixBase.hpp"
#include <complex>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <span>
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
// reader. Contract at the definition (CpuProductPanels.cpp); false outside it. `work`: the working
// memory of the entry's plan, of int_panel_bytes wanted (its panels: Plan::working).
bool int_product_panels(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, int128 A, int128 B,
                        uint64_t work);
// An exact integer product past one dgemm, in digits of A and B summed in 128 bits (CpuMatmul.cpp): p digits
// of w bits, and its storages, declared in the entry's cost for operands of magnitudes at most A, B (p 0, none
// declared: no digit width is exact). Then the product under that cost's plan: dense operands and result of one
// integer dtype, plain values. False (nothing written) where a partial sum passes 128 bits.
struct IntDigits {
    int w = 0, p = 0;
    core::StoreId a, b, product, sums;
    // The traffic past the memory of the nth of these: the digits are written once and read once for every digit of
    // the other operand; the product and the sums are rewritten for every pair.
    core::Sweeps sweeps(int nth) const {
        const double x = p;
        return nth < 2 ? core::Sweeps{x, 1} : core::Sweeps{x * x, x * x};
    }
};
IntDigits declare_int_digits(core::Cost& cost, uint64_t m, uint64_t k, uint64_t n, int128 A, int128 B);
bool int_product_digits(const MatrixBase& a, const MatrixBase& b, MatrixBase& result, const IntDigits& digits, core::Plan& plan);
// A product of any classes, dtypes and views into a plain DenseMatrix of a BLAS dtype, as GEMM
// panels of A's rows read in that dtype through the shared reader (CpuProductPanels.cpp), under
// a plan that wants panel_bytes(a, b, the result's dtype).
void product_panels(const MatrixBase& a, const MatrixBase& b, MatrixBase& result);
// The panel products' working memory for the entry's plan, in bytes: their panel buffers, wanted a
// 64 MB panel each (the integer product's shorter with less room, at least 16 MB
// held). int_panel_bytes: none outside int_product_panels' exact panels.
std::optional<uint64_t> int_panel_bytes(const MatrixBase& a, const MatrixBase& b, int128 A, int128 B);
uint64_t panel_bytes(const MatrixBase& a, const MatrixBase& b, DataType t);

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

double dot(const VectorBase& a, const VectorBase& b);

std::unique_ptr<MatrixBase> compute_k_matrix(const TriangularMatrix<bool>& C, double a);

// The dense LAPACK routines (each works in RAM: its operand copied whole, plus its workspace).
// (lu_factor, lu and cholesky are planned by their slabs: compute/ooc/SlabLu.hpp.)
// The cost of a LAPACK routine that works in memory, for its entry's plan (core/MemoryPlan.hpp): one route holding
// `held` bytes, claimed for the call, and what each of `written` takes, the operands the entry writes out in LAPACK
// dtype `dt` first (those not lapack_reads_in_place). `writing`: the bytes still held while its results are written
// (below 0: all). Each routine below states its own bytes and declares its storages; `label` is printed only. The
// entry functions (math/) make the plan before they write anything for the call, so a refusal past the memory costs
// nothing and names the numbers; the kernels do not check again.
core::Cost lapack_cost(const char* label, DataType dt, double held, std::initializer_list<const MatrixBase*> written = {},
                       double writing = -1);
// ?heevd and ?geev of an n x n operand, with or without the vectors. (Past the memory their refusals point to the
// top-k solvers, which work out of core.)
struct EigenStores {
    core::StoreId values, vectors;
};
using EigenCost = core::CostOf<EigenStores>;
EigenCost eigh_cost(uint64_t n, DataType dt, bool vectors, std::initializer_list<const MatrixBase*> written = {});
EigenCost eig_cost(uint64_t n, DataType dt, bool vectors, std::initializer_list<const MatrixBase*> written = {});
// Q m x k and R k x n (k = m: mode "complete"); a square R a triangle.
struct QrStores {
    core::StoreId q, r;
};
using QrCost = core::CostOf<QrStores>;
QrCost qr_cost(uint64_t m, uint64_t n, uint64_t k, DataType dt, std::initializer_list<const MatrixBase*> written = {});
// U m x uc, s and V^H vr x n (the reduced factors, or the square ones); uc = vr = 0: s alone.
struct SvdStores {
    core::StoreId u, s, vt;
};
using SvdCost = core::CostOf<SvdStores>;
SvdCost svd_cost(uint64_t m, uint64_t n, uint64_t uc, uint64_t vr, DataType dt, std::initializer_list<const MatrixBase*> written = {});
// X, n x nrhs, from an n x n matrix or its factor in memory.
struct SolutionStores {
    core::StoreId x;
};
using SolutionCost = core::CostOf<SolutionStores>;
SolutionCost solve_cost(uint64_t n, uint64_t nrhs, DataType dt, std::initializer_list<const MatrixBase*> written = {});
SolutionCost lstsq_cost(uint64_t m, uint64_t n, uint64_t nrhs, DataType dt, std::initializer_list<const MatrixBase*> written = {});
// Whether the LAPACK kernels read m as it is (plain dense storage of `dt`); else it is written out.
bool lapack_reads_in_place(const MatrixBase& m, DataType dt);

void qr(const MatrixBase& in, MatrixBase& Q, MatrixBase& R);
// X = op(A)^-1 B from lu_factor's F (square) and piv: trans 0 A, 1 A^T, 2 A^H. F and B plain
// dense of one LAPACK dtype; `singular_raises`: an exact zero pivot raises LinAlgError.
void lu_solve(const MatrixBase& F, std::span<const int64_t> piv, const MatrixBase& B, MatrixBase& X, int trans,
              bool singular_raises);
// A X = B (A square; plain dense A and B of one LAPACK dtype): lu_factor then lu_solve, for a
// kernel's own matrix (expm), the factor and its interchanges (int32) into F and piv; the entry solve reuses the
// cached factor instead.
void solve(const MatrixBase& A, const MatrixBase& B, MatrixBase& X, MatrixBase& F, VectorBase& piv);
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
// squaring); the result is then a packed upper triangle too. Its plan, of an expm_cost, makes the result
// and the square matrices it works on: U, V, the solution X and, for a full matrix, the factor of V - U.
struct ExpmStores {
    core::StoreId out, u, v, x, f, piv;
};
using ExpmCost = core::CostOf<ExpmStores>;
ExpmCost expm_cost(uint64_t n, DataType dt, bool upper);
std::unique_ptr<MatrixBase> expm(const MatrixBase& a, bool upper, core::Plan& plan, const ExpmCost& stores);
// The principal square root (log = false) or logarithm (log = true) through a Schur form A =
// Z T Z^H (?gees; `upper`: a is upper triangular and is its own Schur form), as scipy.linalg's
// sqrtm / logm. Contract: `a` a plain square DenseMatrix<T> of a LAPACK dtype, finite (else
// std::invalid_argument). The value is new, of a's dtype when real input has a real result (no
// eigenvalue on the negative real axis; logm's imaginary rounding is dropped then), else of its
// complex dtype; a packed triangle when `upper`. logm of a singular matrix raises linalg_error.
struct SchurFunction {
    std::unique_ptr<MatrixBase> value;
    bool singular = false;         // an eigenvalue is exactly 0 (sqrtm: the root may not exist)
    bool ill_conditioned = false;  // a Sylvester solve was perturbed (sqrtm)
};
// Its plan is of a schur_cost: which dtype the value has is known from the eigenvalues, so both are declared (a
// complex `a`: `complex` alone).
struct SchurStores {
    core::StoreId real, complex;
};
using SchurCost = core::CostOf<SchurStores>;
SchurCost schur_cost(uint64_t n, DataType dt, bool log, bool upper);
SchurFunction schur_function(const MatrixBase& a, bool log, bool upper, core::Plan& plan, const SchurCost& stores);

// Eigen Solvers
// Hermitian/Symmetric (Real eigenvalues)
void eigh(const MatrixBase& in, VectorBase& eigenvalues, MatrixBase& eigenvectors);  // reads the lower triangle
void eigvalsh(const MatrixBase& in, VectorBase& eigenvalues);  // reads the lower triangle

// General (Complex eigenvalues)
void eig(const MatrixBase& in, VectorBase& eigenvalues, MatrixBase& eigenvector_right);
void eigvals(const MatrixBase& in, VectorBase& eigenvalues);

// Which solver a top-k problem takes (decided exactly by the caller): the block solver for
// symmetric and antisymmetric input, Arnoldi for the rest.
enum class TopkKind { General, Symmetric, Antisymmetric };
// The k eigenvalues of largest magnitude (times `factor`) in dtype `values` and, for a dtype `vectors` (UNKNOWN:
// none), their unit eigenvectors, n x k (CpuIterative.cpp).
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_topk(
    const MatrixBase& a, DataType values, DataType vectors, int k, int m, double tol, TopkKind kind,
    std::complex<double> factor, const char* op);

}  // namespace cpu

} // namespace pycauset
