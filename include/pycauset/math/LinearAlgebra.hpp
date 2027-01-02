#pragma once
#include <complex>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "pycauset/core/LazyRecipe.hpp"
#include "pycauset/core/MemoryPlan.hpp"  // Plan::Handed
#include "pycauset/core/Ram.hpp"
#include "pycauset/math/Gather.hpp"  // StepAxis
#include "pycauset/core/Types.hpp"

namespace pycauset::io {
struct MadeRows;
struct HeldBytes;
}

namespace pycauset {

class MatrixBase;
class VectorBase;
struct TriangularLayout;

// A lazy product's recipe: the result of a @ b is the eager class with pending
// storage; a and b are clones of the operands (shared storage, copy-on-write: later writes to
// the operands do not change the product).
struct ProductRecipe : LazyRecipe {
    std::shared_ptr<const MatrixBase> a, b;
    // Built: keeps nothing (its operands are as large as the result; kept, they would stay alive).
    void realized(MemoryMapper&) const override {}
};

// m = factor * (left @ right) for a pending product m read through a factor and / or a
// transpose ((A @ B)^T = B^T @ A^T; the operands' transposes are O(1) views). Windows and
// conjugated complex views decline (their elements are computed). Consumers recurse through
// left and right, so nested products and views of them are handled at any depth.
struct ProductView {
    std::shared_ptr<const MatrixBase> left, right;
    std::complex<double> factor{1.0, 0.0};
};
std::optional<ProductView> pending_product_view(const MatrixBase& m);

// A lazy element-wise result's recipe (LAZY.md L3.4, L5): a + b, a - b, a * b, abs(a) or
// a.astype(dtype) (b null for the last two), as the eager result's class with pending storage; a
// and b clones of the operands, as a product's, in the orientation of the result's storage.
struct ElementwiseRecipe : LazyRecipe {
    enum class Op { Add, Sub, Mul, Abs, Cast };
    std::shared_ptr<const MatrixBase> a, b;
    Op op = Op::Add;
    // Built: keeps nothing (its operands are as large as the result; kept, they would stay alive).
    void realized(MemoryMapper&) const override {}
};

// m = factor * (left +- right) for a pending sum m read through a factor and / or a transpose
// ((A + B)^T = A^T + B^T). Windows and conjugated complex views decline, as for products.
struct SumView {
    std::shared_ptr<const MatrixBase> left, right;
    bool subtract = false;
    std::complex<double> factor{1.0, 0.0};
};
std::optional<SumView> pending_sum_view(const MatrixBase& m);

// Parts of a pending product (A @ B, its factor and transpose included) from its operands alone,
// the product left pending (catalog 492: each part computed the whole product). Null when this
// does not apply (then the whole product is computed, as any read does).
// - pending_product_window: rows `rows`, columns [c0, c0 + width), bit for bit the values the
//   whole product holds. Integers from those rows of A and columns of B (exact sums in any order).
//   Floats (consecutive rows) from the blocks of the eager product's grid the window touches
//   (ooc::gemm_grid), each the same BLAS call the whole product makes (a float sum's order is the
//   call's), so a product of more than one block only.
// - pending_product_element: m[i, j] as such a 1 x 1 window, for the first reads of a pending
//   product (64 for integers, a quarter of the blocks for floats); then the product is computed.
// - pending_product_diagonal: diagonal(m, offset) of a float product, row i of A times column i of
//   B (O(n k)), as sum(A[rows] * B.T[cols], axis=1) by bands; tier A (LAZY.md §3), as trace.
std::unique_ptr<MatrixBase> pending_product_window(const MatrixBase& m, Positions rows, uint64_t c0,
                                                   uint64_t width);
std::unique_ptr<MatrixBase> pending_product_element(const MatrixBase& m, uint64_t i, uint64_t j);
std::unique_ptr<VectorBase> pending_product_diagonal(const MatrixBase& m, int64_t offset);

// The stored rows of a pending element-wise result made from its operands' stored rows (LAZY.md
// L5; the panel producer of MEMORY_PLAN.md §3.3), where they share its storage: each operand
// whole plain storage of the result's dtype and layout (no factor, conjugation, transpose or
// window; dense of one shape, or packed rows of one layout: the symmetric family with the
// symmetric family, a triangle with a triangle storing the same diagonal), itself stored or such a
// pending result, of the result's dtype or one of its kind the result's holds exactly (int8 + int8
// as int16), or any real / complex dtype a cast reads (a.astype(float64) of int8, float16, float32
// storage: read converted, row by row in their own layout). Then the result's stored element k is
// op(a's element k, b's element k), the
// operands' stored upper triangle being their logical one. A routine that reads the storage a
// panel at a time (the packed kernel, the reduce family, the dense panel product) takes each
// panel's bytes from make_rows: every operand read once, nothing n x n written. Null otherwise
// (the storage is computed on its first read, as for every pending result). The view of m (its
// factor, transpose, conjugation) is the routine's own, as for stored rows.
struct ElementwiseRows {
    std::shared_ptr<const MatrixBase> a, b;  // (b null: abs or a cast)
    ElementwiseRecipe::Op op = ElementwiseRecipe::Op::Add;
    DataType dtype = DataType::UNKNOWN;
    uint64_t bytes = 0;  // the storage's size
    std::shared_ptr<const TriangularLayout> layout;  // (packed rows: their offsets; null for dense)
};
std::optional<ElementwiseRows> elementwise_rows(const MatrixBase& m);
// The stored rows of m's view, its factor and conjugation applied as the value reader applies them
// (not its transpose: the reader's own), as a cast of m's storage to its own dtype: for a routine
// reading storage by panels where the view's values are not the storage times a BLAS alpha (a
// float32 / complex64 view under a factor: each value rounded, catalog 577). m whole and stored,
// of a BLAS dtype, dense or packed rows; null otherwise.
std::optional<ElementwiseRows> view_rows(const MatrixBase& m);
// Bytes [from, to) of the storage (whole elements) into out, the operands' same bytes read (where
// io::held_at says: a made walk's pieces of them in hand, else their mapping). Values as the eager
// result's, bit for bit (one operation of the result's dtype an element).
void make_rows(const ElementwiseRows& s, uint64_t from, uint64_t to, void* out, const std::vector<io::HeldBytes>& held);
// s's rows for a walk of the stored-rows source (core/StoredRows.hpp): its pieces made by make_rows,
// its operands' files walked beside them (asked for ahead, let go). s must outlive the walk.
io::MadeRows made_rows(const ElementwiseRows& s);

// A[rows, cols] of a dense float / complex matrix (no factor, not a conjugated complex view; any
// transpose and window) for slices with a step other than 1 on some axis: the gather_dense
// copy's class and values over pending storage (LAZY.md L3, "deferred storage"), the copy made on
// the first read of its elements. A matrix-vector product reads the selection where it is used instead (A15,
// cpu::selection_gemv). Null: not this case (the caller gathers now).
std::unique_ptr<MatrixBase> lazy_selection(const MatrixBase& a, StepAxis rows, StepAxis cols);
// A pending stepped selection (lazy_selection): source[rows, cols], source a clone of
// the selected matrix. SelectionView: m = source[rows, cols] for a pending selection m read whole
// with no factor (its transpose: the source's transpose, the axes swapped); conjugated complex
// views decline, as for products.
struct SelectionRecipe : LazyRecipe {
    std::shared_ptr<const MatrixBase> source;
    StepAxis rows, cols;
    // Built: keeps nothing (its operands are as large as the result; kept, they would stay alive).
    void realized(MemoryMapper&) const override {}
};
struct SelectionView {
    std::shared_ptr<const MatrixBase> source;
    StepAxis rows, cols;
};
std::optional<SelectionView> pending_selection_view(const MatrixBase& m);

// v * s as an O(1) view of v (no copy), for a lazy consumer applying a product's factor to its
// vector operand; null when that view would not have v's dtype (a complex factor on a real
// vector, a conjugated complex vector, an integer vector with a non-integer factor).
std::unique_ptr<VectorBase> scaled_vector_view(const VectorBase& v, std::complex<double> s);

// --- Matrix Operations ---

std::unique_ptr<MatrixBase> add(const MatrixBase& a, const MatrixBase& b);
std::unique_ptr<MatrixBase> subtract(const MatrixBase& a, const MatrixBase& b);
std::unique_ptr<MatrixBase> elementwise_multiply(const MatrixBase& a, const MatrixBase& b);
std::unique_ptr<MatrixBase> elementwise_divide(const MatrixBase& a, const MatrixBase& b);
std::unique_ptr<MatrixBase> dispatch_matmul(const MatrixBase& a, const MatrixBase& b);
// sum_t A_t @ B_t (two terms or more, one shape) in one dense result: each term's ?gemm adds into
// it where it is stored (beta 1 after the first), no product of its own. Only when the products'
// dtype is a BLAS one and every operand is a stored dense matrix of it with no factor (a window
// too, read as stored); otherwise nullptr, and the caller adds the terms' products (a grid's
// product, block::matmul).
std::unique_ptr<MatrixBase> dense_product_sum(std::span<const std::pair<const MatrixBase*, const MatrixBase*>> terms);
// matrix_power a^e (e >= 2) of a non-negative integer or bool square matrix whose value bound
// n^(e-1) max^e passes int64 (uint64 for unsigned dtypes): exact, with every intermediate power
// capped at 64 bits, OverflowError where an entry of the result does not fit. nullptr when the
// bound fits or the matrix is not such a matrix (squaring through matmul is exact then).
std::unique_ptr<MatrixBase> nonnegative_int_power(const MatrixBase& a, uint64_t e);

// Matrix inverse (NumPy inv): solve(A, I) in the LAPACK dtype; structure rules for identity,
// diagonal and triangular input. Raises std::runtime_error when singular.
std::unique_ptr<MatrixBase> inverse(const MatrixBase& a);
std::unique_ptr<MatrixBase> cholesky(const MatrixBase& a);
// SciPy's lu(a, p_indices=True): (p, L, U) with A = L[p] @ U, p the m row indices (int64).
std::tuple<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>, std::unique_ptr<MatrixBase>> lu(const MatrixBase& a);
// NumPy's qr: reduced (Q m x k, R k x n) or complete (Q m x m, R m x n).
std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<MatrixBase>> qr(const MatrixBase& a, bool complete = false);
// NumPy's svd: any dtype/structure/view; U (m, m|k), S (k,) real, VT (n|k, n). Without
// compute_uv only S is computed (U is m x 0 and VT 0 x n).
std::tuple<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> svd(
    const MatrixBase& a, bool full_matrices = false, bool compute_uv = true);
std::unique_ptr<MatrixBase> solve(const MatrixBase& a, const MatrixBase& b);
// SciPy's lu_factor: (LU, piv), LU m x n (L strictly below the diagonal, unit diagonal implied;
// U on and above it), piv int32 0-based row interchanges; cached (solve reuses it).
// `part`: the part of a composed plan this one is (lu's factor).
std::pair<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>> lu_factor(const MatrixBase& a, core::Plan::Handed part = {});
// lu_factor's U (on and above the diagonal) and piv, for det and slogdet: past one slab without
// putting L's rows in LAPACK's order (a pass over L read and written back), so its L is not
// lu_factor's and it is not kept as lu_factor's derived value; below, lu_factor's (cached) factor.
// `part`: the part of a composed plan this one is (an inverse's factor).
std::pair<std::unique_ptr<MatrixBase>, std::unique_ptr<VectorBase>> lu_factor_u(const MatrixBase& a, core::Plan::Handed part = {});
// SciPy's lu_solve((lu, piv), b, trans): op(A) X = B, trans 0 A, 1 A^T, 2 A^H.
std::unique_ptr<MatrixBase> lu_solve(const MatrixBase& lu, const VectorBase& piv, const MatrixBase& b, int trans = 0);
// SciPy's cho_solve((c, lower), b): A X = B for A = L L^H (lower: c's lower triangle) or U^H U
// (c's upper triangle); only that triangle is read.
std::unique_ptr<MatrixBase> cho_solve(const MatrixBase& c, bool lower, const MatrixBase& b);
// NumPy's lstsq solution: x minimizing ||a x - b||, minimum norm when rank-deficient (?gelsd,
// rcond = eps * max(m, n)). Any dtype/structure/view; x is n x b.cols().
std::unique_ptr<MatrixBase> lstsq(const MatrixBase& a, const MatrixBase& b);
// NumPy's pinv with rtol=None (cutoff max(m, n) * eps * max(s)): through svd, any dtype/structure/view.
std::unique_ptr<MatrixBase> pinv(const MatrixBase& a);

std::unique_ptr<VectorBase> eigvals_arnoldi(const MatrixBase& a, int k, int m, double tol);
// The k eigenpairs of largest magnitude (eigh / eigvalsh / eig / eigvals with k, eigvals_skew /
// eig_skew; Decompositions.cpp). `name`: the entry its messages name (null: eigh ... eigvals).
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_topk(
    const MatrixBase& a, int k, int m, double tol, bool vectors, bool hermitian, const char* name = nullptr);
std::unique_ptr<VectorBase> eigvals_skew(const MatrixBase& a, int k);
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig_skew(const MatrixBase& a, int k);
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eig(const MatrixBase& in);
std::unique_ptr<VectorBase> eigvals(const MatrixBase& in);
std::pair<std::unique_ptr<VectorBase>, std::unique_ptr<MatrixBase>> eigh(const MatrixBase& in);
std::unique_ptr<VectorBase> eigvalsh(const MatrixBase& in);


// --- Vector Operations ---

// a . b (orientation ignored, no conjugation, as np.dot) as a 1 x 1 matrix of matmul's result
// dtype: the 1-D case of matmul (integers exact, overflow raises; bool counts).
std::unique_ptr<MatrixBase> dot(const VectorBase& a, const VectorBase& b);
double norm(const VectorBase& v);
double norm(const MatrixBase& m);
// NumPy's ord-norms: matrix ord in {"fro", "nuc", "1", "-1", "2", "-2", "inf", "-inf"}; vector p
// any real or +-inf. matrix_rank: tol < 0 is NumPy's default tolerance.
double matrix_norm(const MatrixBase& a, const std::string& ord);
double vector_norm(const VectorBase& v, double p);
int64_t matrix_rank(const MatrixBase& a, double tol = -1.0);
std::unique_ptr<VectorBase> cross_product(const VectorBase& a, const VectorBase& b);

// --- Matrix-Vector Operations ---

// NumPy's kron of two matrices (Kron.cpp: dtype, value bounds); outer(a, b) is kron of a as a
// column and b as a row.
std::unique_ptr<MatrixBase> kron(const MatrixBase& a, const MatrixBase& b);
std::unique_ptr<MatrixBase> outer_product(const VectorBase& a, const VectorBase& b);
std::unique_ptr<VectorBase> matrix_vector_multiply(const MatrixBase& m, const VectorBase& v);
std::unique_ptr<VectorBase> vector_matrix_multiply(const VectorBase& v, const MatrixBase& m);
// How matrix_block_multiply sums a lazy closure's bit products (order/Families.hpp): Exact, each
// column bit for bit matrix_vector_multiply(M, X[:, c]); OneDigit, each value rounded to one
// digit of its column first (about 13 significant digits at n = 10^5): the eigensolver's Krylov
// products, as fast as plain double sums. Both are route-independent. Other matrices ignore it.
enum class BlockSums { Exact, OneDigit };
// Y = M X for w float64 vectors (X, Y n x w row-major): column c is matrix_vector_multiply(M,
// X[:, c]) as float64 (bit for bit with BlockSums::Exact); a lazy closure C +- C^T in one pass over
// its bits.
void matrix_block_multiply(const MatrixBase& m, core::Ram<const double> x, uint64_t w, core::Ram<double> y, BlockSums sums);
// A lazy closure times a thin matrix (at most 64 columns), either side, through
// matrix_block_multiply's exact sums (MatVec.cpp); null where that rule does not apply.
std::unique_ptr<MatrixBase> closure_block_product(const MatrixBase& a, const MatrixBase& b);
// The block width the eigensolver uses for `m`: where matrix_block_multiply takes one pass for
// several vectors 4, or 16 for a stored class of 8 GB stored or more; else 1.
uint64_t matrix_block_width(const MatrixBase& m);
// The width matrix_block_width gives where a block pass applies (A/B measurements): 0 the
// default (4), 1 (single products), else 4, 8 or 16. Process-wide; returns the previous setting.
uint64_t set_block_width(uint64_t w);
// Tests only: the symmetric eigensolver's fresh check multiplies by A + offset I instead of A, so
// a test can see the check fail (it never fails for a correct product). 0 is the default.
// Process-wide; returns the previous setting.
double set_eigen_check_offset(double offset);
double eigen_check_offset();
// The route of general (not symmetric or antisymmetric) top-k input (tests, A/B measurements):
// 0 the default (the block solver where the plan reads the operand past the memory, else
// Arnoldi: CpuIterative.cpp), 1 Arnoldi, 2 the block solver. Process-wide; returns the previous setting.
int set_eigen_general_route(int route);
int eigen_general_route();

}

// --- Special Solvers ---

// K = C (aI + C)^-1 for a causal matrix C (TriangularMatrix of dtype bool, no diagonal). A
// transposed C gives K(C)^T (the inverse commutes with C). a == 0: linalg_error (singular).
std::unique_ptr<pycauset::MatrixBase> compute_k_matrix(const pycauset::MatrixBase& C, double a);
