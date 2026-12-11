from __future__ import annotations

import functools
import numbers
import operator
from typing import Any

from .coercion import safe_rows_cols as _safe_rows_cols


def _as_pycauset_array(obj: Any, *, deps: OpsDeps) -> Any:
    return deps.native._asarray(obj)


def _row_as_matrix(x: Any, *, deps: OpsDeps) -> Any:
    """A transposed vector as the (1, n) matrix it is (VERIFY 187: solve and lstsq read it as a
    column, and `solve(A, v.T)` returned a vector where NumPy and `A @ v.T` raise)."""
    if isinstance(x, deps.native.VectorBase) and x.is_transposed():
        return _as_pycauset_array(deps.np_module.asarray(x), deps=deps)
    return x


class OpsDeps:
    def __init__(
        self,
        *,
        native: Any,
        np_module: Any | None,
        Matrix: Any,
        warnings_module: Any,
        io_observer: Any | None,
    ) -> None:
        self.native = native
        self.np_module = np_module
        self.Matrix = Matrix
        self.warnings = warnings_module
        self.io_observer = io_observer


def _traced(op: str, n_operands: int = 1):
    """Write an IO trace around the call: the first `n_operands` positional
    arguments are the operands; the engine's kernel log says what ran."""
    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args: Any, deps: OpsDeps, **kwargs: Any) -> Any:
            observer = deps.io_observer
            if observer is None:
                return fn(*args, deps=deps, **kwargs)
            with observer.trace(op, args[:n_operands]):
                return fn(*args, deps=deps, **kwargs)
        return inner
    return wrap


@_traced("matmul", 2)
def matmul(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    # BlockMatrix routing.
    # If either operand is a BlockMatrix, preserve 'once block, always block'
    # by returning a thunked BlockMatrix via block orchestration.
    from .blockmatrix import BlockMatrix, block_matmul

    if isinstance(a, BlockMatrix) or isinstance(b, BlockMatrix):
        if not isinstance(a, BlockMatrix):
            a = BlockMatrix([[a]])
        if not isinstance(b, BlockMatrix):
            b = BlockMatrix([[b]])
        return block_matmul(a, b)

    native_matrix_base = deps.native.MatrixBase
    native_vector_base = deps.native.VectorBase

    # NumPy-like behavior: allow vectors in matmul by deferring to the native
    # operator implementation (which encodes the 1D rules).
    if native_vector_base is not None and (
        isinstance(a, native_vector_base) or isinstance(b, native_vector_base)
    ):
        # An array-like with a vector is imported first (pc.dot(list, v) raised; VERIFY 179).
        return _import_operand(a, deps=deps) @ _import_operand(b, deps=deps)

    if native_matrix_base is not None:
        if isinstance(a, native_matrix_base) and isinstance(b, native_matrix_base):
            # The engine dispatches every structure and dtype itself. The conversions that
            # were here (symmetric -> dense float64, triangular/diagonal -> float64) changed
            # result dtypes and duplicated engine paths.
            return a @ b

    # Array-likes (NumPy arrays, nested lists): import, then the engine. No per-element or
    # NumPy fallback (R1: NumPy is an oracle, not a backend).
    if not isinstance(a, (native_matrix_base, native_vector_base)) or not isinstance(
        b, (native_matrix_base, native_vector_base)
    ):
        return matmul(_import_operand(a, deps=deps), _import_operand(b, deps=deps), deps=deps)
    raise TypeError(f"matmul: unsupported operands {type(a).__name__}, {type(b).__name__}")


def _import_operand(x: Any, *, deps: OpsDeps) -> Any:
    """The one array-like rule of the public functions: a PyCauset matrix or
    vector as is; a NumPy array or nested lists imported (1-D: a vector, 2-D: a matrix); a
    BlockMatrix refused (`_engine_matrix`'s rule: it is not densified behind the caller's back)."""
    native = (deps.native.MatrixBase, deps.native.VectorBase)
    if isinstance(x, native):
        return x
    if _is_block(x) or _is_causet(x):
        return _engine_matrix(x, deps=deps)  # raises the explicit TypeError
    arr = deps.np_module.asarray(x)
    if arr.ndim == 0:  # None, an object, a scalar where an array is expected: not an operand
        raise TypeError(f"unsupported operand of type {type(x).__name__}: expected a matrix, vector or array-like")
    if arr.ndim == 1:
        return deps.native._asarray(arr)
    return deps.Matrix(arr)


@_traced("compute_k")
def compute_k(matrix: Any, a: float, *, deps: OpsDeps) -> Any:
    # A real number (NumPy's too): float() took "2" and True as 2.0 and 1.0 (VERIFY 206).
    import numbers

    if isinstance(a, (bool, deps.np_module.bool_)) or not isinstance(a, numbers.Real):
        raise TypeError(f"compute_k: a must be a real number, not {type(a).__name__} ({a!r})")
    import math

    if not math.isfinite(float(a)):  # nan returned a matrix of nan without a word
        raise ValueError(f"compute_k: a must be finite, got {a!r}")
    return deps.native._compute_k_matrix(_engine_matrix(matrix, deps=deps), float(a))


def _is_block(x: Any) -> bool:
    from .blockmatrix import BlockMatrix

    return isinstance(x, BlockMatrix)


def _is_causet(x: Any) -> bool:
    from ..causet import CausalSet

    return isinstance(x, CausalSet)


def _is_scalar(x: Any, deps: OpsDeps) -> bool:
    return isinstance(x, (bool, int, float, complex, deps.np_module.generic))


def elementwise(op: Any, a: Any, b: Any, name: str, *, deps: OpsDeps) -> Any:
    """`op(a, b)` in the engine for the function forms (`add`, `divide`, `bitwise_and`, ...):
    array-like operands (NumPy arrays, nested lists) are imported first, scalars stay scalars.
    `pc.divide(ndarray, ndarray)` computed in NumPy and returned an ndarray."""
    # A 0-d array is its NumPy scalar, as for the operators (it was imported as a matrix:
    # "expects 2-D input, got 0-D"; VERIFY 219).
    np_ = deps.np_module
    a = a[()] if isinstance(a, np_.ndarray) and a.ndim == 0 else a
    b = b[()] if isinstance(b, np_.ndarray) and b.ndim == 0 else b
    if _is_scalar(a, deps) and _is_scalar(b, deps):
        raise TypeError(f"{name}: at least one operand must be a matrix, vector or array")
    if _is_block(a) or _is_block(b):
        return op(a, b)  # block operators ("once block, always block"; it densified)
    a = a if _is_scalar(a, deps) else _import_operand(a, deps=deps)
    b = b if _is_scalar(b, deps) else _import_operand(b, deps=deps)
    return op(a, b)


def bitwise_not(matrix: Any, *, deps: OpsDeps) -> Any:
    """~x (NumPy invert): logical not for bool, bitwise not for integers. Engine only."""
    if _is_scalar(matrix, deps):
        raise TypeError("bitwise_not: the operand must be a matrix, vector or array")
    return ~_import_operand(matrix, deps=deps)


@_traced("bitwise_and", 2)
def bitwise_and(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """a & b with NumPy's dtype rules (bool & bool is bool; integers promote). Engine only."""
    return elementwise(lambda x, y: x & y, a, b, "bitwise_and", deps=deps)


@_traced("bitwise_or", 2)
def bitwise_or(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """a | b with NumPy's dtype rules. Engine only."""
    return elementwise(lambda x, y: x | y, a, b, "bitwise_or", deps=deps)


@_traced("bitwise_xor", 2)
def bitwise_xor(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """a ^ b with NumPy's dtype rules. Engine only."""
    return elementwise(lambda x, y: x ^ y, a, b, "bitwise_xor", deps=deps)


@_traced("bitwise_nand", 2)
def bitwise_nand(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """Elementwise bitwise NAND (NOT AND)."""
    return bitwise_not(bitwise_and(a, b, deps=deps), deps=deps)


@_traced("bitwise_nor", 2)
def bitwise_nor(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """Elementwise bitwise NOR (NOT OR)."""
    return bitwise_not(bitwise_or(a, b, deps=deps), deps=deps)


@_traced("bitwise_xnor", 2)
def bitwise_xnor(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """Elementwise bitwise XNOR (NOT XOR)."""
    return bitwise_not(bitwise_xor(a, b, deps=deps), deps=deps)


@_traced("inv")
def inv(matrix: Any, *, deps: OpsDeps) -> Any:
    """The matrix inverse (NumPy's `linalg.inv`). The engine inverts every dtype, structure and
    view (LinearAlgebra.cpp `inverse`); a singular matrix raises LinAlgError."""
    return deps.native._inv(_linalg_matrix(matrix, deps=deps))


@_traced("lstsq", 2)
def lstsq(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """Least-squares solution x minimizing ||a @ x - b|| (minimum norm when rank-deficient).

    The engine runs NumPy's routine, LAPACK ?gelsd with NumPy's default cutoff, for every
    dtype, structure and view (it was pinv(a) @ b: the same answer, 1.5x slower; before that
    the normal equations).
    """
    _refuse_block(a, b)
    native = (deps.native.MatrixBase, deps.native.VectorBase)
    a = a if isinstance(a, native) else _as_pycauset_array(deps.np_module.asarray(a), deps=deps)
    b = b if isinstance(b, native) else _as_pycauset_array(deps.np_module.asarray(b), deps=deps)
    a, b = _row_as_matrix(a, deps=deps), _row_as_matrix(b, deps=deps)
    _refuse_one_dimensional(a, "lstsq", deps=deps)
    b_rows = b.size if isinstance(b, deps.native.VectorBase) else b.rows()
    if a.rows() != b_rows:  # NumPy's LinAlgError (a ValueError; VERIFY 188)
        raise deps.np_module.linalg.LinAlgError("lstsq: Incompatible dimensions: 'b' must have as many rows as 'a'")
    result = deps.native.lstsq(a, b)
    return result


@_traced("slogdet")
def slogdet(a: Any, *, deps: OpsDeps) -> tuple[Any, float]:
    """(sign, log|det|) from the engine's LU pivots, as NumPy: no overflow for large n, a
    complex unit sign for complex matrices, (0, -inf) when singular."""
    return _linalg_matrix(a, deps=deps)._slogdet()


@_traced("cond")
def cond(a: Any, *, deps: OpsDeps, p: Any = None) -> float:
    """Condition number, NumPy's definition: p None/2 is smax/smin, -2 is smin/smax
    (singular values from the engine's SVD); other p is ||A||_p * ||A^-1||_p. Singular: inf."""
    a = _linalg_matrix(a, deps=deps)
    if a.rows() == 0 or a.cols() == 0:
        raise deps.np_module.linalg.LinAlgError("cond is not defined on empty arrays")  # NumPy's

    def numpy_nan_rule(r: float) -> float:
        # NumPy: a nan result from an input without nan is inf (an infinite element makes the
        # singular values nan). Checked only when the result is nan.
        if r == r:
            return r
        has_nan = deps.native.sum(a != a) > 0
        return r if has_nan else float("inf")

    if p is None or p == 2 or p == -2:
        smax = deps.native._matrix_norm(a, "2")
        smin = deps.native._matrix_norm(a, "-2")
        if p == -2:
            return numpy_nan_rule(smin / smax if smax != 0 else float("inf"))
        return numpy_nan_rule(smax / smin if smin != 0 else float("inf"))
    if a.rows() != a.cols():  # NumPy's: these orders need the inverse (VERIFY 123: inf was returned)
        raise deps.np_module.linalg.LinAlgError("Last 2 dimensions of the array must be square")
    try:
        inv_a = inv(a, deps=deps)
    except deps.np_module.linalg.LinAlgError:  # singular: NumPy returns inf here too
        return float("inf")
    return numpy_nan_rule(float(norm(a, p, deps=deps) * norm(inv_a, p, deps=deps)))


def _engine_matrix(a: Any, *, deps: OpsDeps) -> Any:
    """A PyCauset matrix as is; anything else (NumPy array, nested lists) as a dense one.
    A BlockMatrix is not converted behind the caller's back (it may be far larger than RAM):
    the caller converts it explicitly."""
    if isinstance(a, deps.native.MatrixBase):
        return a
    _refuse_block(a)
    if _is_causet(a):  # NumPy made it a 0-d object array: "expects 2-D input, got 0-D"
        raise TypeError("a CausalSet is not a matrix: pass its causal matrix, c.C")
    return deps.Matrix(deps.np_module.asarray(a))


def _linalg_matrix(a: Any, *, deps: OpsDeps) -> Any:
    """`_engine_matrix` for linear algebra: a vector or a 1-D array-like raises NumPy's
    LinAlgError (it raised "matrix() expects 2-D input, got 1-D", VERIFY 188)."""
    if isinstance(a, deps.native.VectorBase) and getattr(a, "ndim", 1) == 2:
        return deps.native._row_matrix(a)  # v.T, shape (1, n): NumPy's 1 x n matrix (round 20)
    if isinstance(a, deps.native.VectorBase) or (
        not isinstance(a, deps.native.MatrixBase) and not _is_block(a) and not _is_causet(a)
        and deps.np_module.ndim(a) < 2
    ):
        ndim = 1 if isinstance(a, deps.native.VectorBase) else deps.np_module.ndim(a)
        raise deps.np_module.linalg.LinAlgError(
            f"{ndim}-dimensional array given. Array must be at least two-dimensional")
    return _engine_matrix(a, deps=deps)


def _refuse_block(*operands: Any) -> None:
    """A BlockMatrix operand raises TypeError: it is not converted behind the caller's back (it
    may be far larger than RAM). svd, svdvals, solve and lstsq densified one through
    np.asarray while the other functions refused it."""
    if any(_is_block(x) for x in operands):
        raise TypeError(
            "this operation does not take a BlockMatrix; convert it explicitly with "
            "pc.matrix(np.asarray(block_matrix)) if it fits in memory"
        )


# Eigen decompositions, Cholesky, QR and pinv run in the engine (math/LinearAlgebra.cpp,
# compute/cpu/CpuLinalg.cpp) for every dtype, structure and view, in NumPy's LAPACK dtype;
# no NumPy fallback. eigh/eigvalsh/cholesky read the lower triangle, as NumPy does.

def _top_k(a: Any, k: Any, m: Any, tol: Any, *, vectors: bool, hermitian: bool, name: str, deps: OpsDeps) -> Any:
    """The k eigenpairs of largest magnitude (eigh / eigvalsh / eig / eigvals with k): the
    iterative solvers of eigvals_arnoldi, through matrix-vector products only (native eig_topk,
    math/Decompositions.cpp)."""
    k_given = k
    k = _eigen_count(k)
    a = _linalg_matrix(a, deps=deps)
    if k < 1:
        raise ValueError(f"{name}: k must be positive, got {operator.index(k_given)}")
    if k > a.rows():  # before the subspace is sized from k
        raise ValueError(f"{name}: k ({operator.index(k_given)}) exceeds the matrix size ({a.rows()})")
    if m is None:
        m = 0  # the engine's default for the solver it takes
    else:
        m = _eigen_count(m, "m")
        if m < 1:
            raise ValueError(f"{name}: m must be positive, got {m}")
    if isinstance(tol, bool) or not isinstance(tol, numbers.Real):
        raise TypeError(f"{name}: tol must be a real number, not {type(tol).__name__}")
    w, v = deps.native._eig_topk(a, k, m, float(tol), vectors, hermitian)
    return (w, v) if vectors else w


def _no_top_k_options(name: str, m: Any, tol: Any) -> None:
    if m is not None or tol is not None:
        raise TypeError(f"{name}: m and tol apply to the top-k solver only (pass k)")


@_traced("eigh")
def eigh(a: Any, k: Any = None, m: Any = None, tol: Any = None, *, deps: OpsDeps) -> tuple[Any, Any]:
    """Eigenvalues (real, ascending) and eigenvectors of a symmetric / Hermitian matrix; with k
    the k of largest magnitude."""
    if k is not None:
        return _top_k(a, k, m, 1e-6 if tol is None else tol, vectors=True, hermitian=True, name="eigh", deps=deps)
    _no_top_k_options("eigh", m, tol)
    return tuple(deps.native.eigh(_linalg_matrix(a, deps=deps)))


@_traced("eigvalsh")
def eigvalsh(a: Any, k: Any = None, m: Any = None, tol: Any = None, *, deps: OpsDeps) -> Any:
    """Eigenvalues (real, ascending) of a symmetric / Hermitian matrix; with k the k of largest
    magnitude."""
    if k is not None:
        return _top_k(a, k, m, 1e-6 if tol is None else tol, vectors=False, hermitian=True, name="eigvalsh", deps=deps)
    _no_top_k_options("eigvalsh", m, tol)
    return deps.native.eigvalsh(_linalg_matrix(a, deps=deps))


@_traced("eig")
def eig(a: Any, k: Any = None, m: Any = None, tol: Any = None, *, deps: OpsDeps) -> tuple[Any, Any]:
    """Complex eigenvalues and right eigenvectors of a general square matrix; with k the k of
    largest magnitude."""
    if k is not None:
        return _top_k(a, k, m, 1e-6 if tol is None else tol, vectors=True, hermitian=False, name="eig", deps=deps)
    _no_top_k_options("eig", m, tol)
    return tuple(deps.native.eig(_linalg_matrix(a, deps=deps)))


@_traced("eigvals")
def eigvals(a: Any, k: Any = None, m: Any = None, tol: Any = None, *, deps: OpsDeps) -> Any:
    """Complex eigenvalues of a general square matrix; with k the k of largest magnitude."""
    if k is not None:
        return _top_k(a, k, m, 1e-6 if tol is None else tol, vectors=False, hermitian=False, name="eigvals", deps=deps)
    _no_top_k_options("eigvals", m, tol)
    return deps.native.eigvals(_linalg_matrix(a, deps=deps))


@_traced("eigvals_arnoldi")
def eigvals_arnoldi(a: Any, k: int, m: int | None, tol: float, *, deps: OpsDeps) -> Any:
    """Top-k eigenvalues by magnitude: block Krylov-Schur for symmetric and antisymmetric input,
    Arnoldi (Spectra) otherwise (native; CpuIterative.cpp). Symmetric input returns real
    (float64) eigenvalues, otherwise complex128. The matrix is only touched through
    matrix-vector products, so disk-backed matrices work without materializing. Raises
    RuntimeError if the iteration does not converge to `tol` (increase `m`). `m` is the Krylov
    subspace size; None: the engine's default for the solver it takes (0 to the binding).
    """
    # Integers only (NumPy's too): int() truncated k = 2.5 to 2 and parsed "2".
    k_given = k
    k = _eigen_count(k)
    a = _linalg_matrix(a, deps=deps)
    if k > a.rows():  # before the subspace is sized from k (2**70: 32 GB of Krylov vectors)
        # (the k given: the binding's int clamps 2**31 to 2**31 - 1)
        raise ValueError(f"eigvals_arnoldi: k ({operator.index(k_given)}) exceeds the matrix size ({a.rows()})")
    if m is None:
        m = 0  # the engine's default for the solver it takes
    else:
        m = _eigen_count(m, "m")
        if m < 1:
            raise ValueError(f"eigvals_arnoldi: m must be positive, got {m}")
    return deps.native.eigvals_arnoldi(a, k, m, float(tol))


def _eigen_count(k: Any, name: str = "k") -> int:
    """The number of eigenvalues asked for: an integer (bool, float and str are TypeErrors, as
    NumPy's sizes), not a raw binding error (VERIFY 149 / 150). The binding takes a C int; a
    larger count means "more than the matrix has", which the engine answers as for any such k
    (eig_skew keeps n, eigvals_arnoldi raises ValueError)."""
    if isinstance(k, bool) or not hasattr(k, "__index__"):
        raise TypeError(f"{name} must be an integer, not {type(k).__name__} ({k!r})")
    return max(min(operator.index(k), 2**31 - 1), -(2**31))


def _refuse_one_dimensional(a: Any, name: str, *, deps: OpsDeps) -> None:
    """NumPy's LinAlgError for a vector (or 1-D array-like) as the matrix of solve / lstsq; the
    binding raised a raw "incompatible function arguments" (VERIFY 149)."""
    if isinstance(a, deps.native.VectorBase):
        raise deps.np_module.linalg.LinAlgError(
            f"{name}: 1-dimensional array given. Array must be at least two-dimensional")


@_traced("eigvals_skew")
def eigvals_skew(a: Any, k: int, *, deps: OpsDeps) -> Any:
    """Top-k (by magnitude) eigenvalues of a real skew-symmetric matrix.

    A real skew-symmetric matrix (A == -A.T) has purely imaginary eigenvalues
    that come in +/-i*lambda pairs (plus a zero eigenvalue for odd dimension).
    Engine only (LAPACK on the skew-symmetric tridiagonal form); no NumPy fallback.
    """

    return deps.native.eigvals_skew(_linalg_matrix(a, deps=deps), _eigen_count(k))


@_traced("eig_skew")
def eig_skew(a: Any, k: int, *, deps: OpsDeps) -> tuple[Any, Any]:
    """Top-k eigenvalues + eigenvectors of a real skew-symmetric matrix.

    A real skew-symmetric matrix (A == -A.T) has purely imaginary eigenvalues in
    +/-i*lambda pairs. Returns ``(w, v)`` where ``w`` holds the top-|k| eigenvalues
    by magnitude and ``v`` is the n x min(k, n) matrix of the matching (complex)
    eigenvectors, sorted the same way. This is the diagonalization the Sorkin-Johnston
    W = positive part of i*Delta needs.
    """

    return tuple(deps.native.eig_skew(_linalg_matrix(a, deps=deps), _eigen_count(k)))


def solve_triangular(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """Solve A X = B for a triangular, diagonal or identity A (by class: TriangularMatrix and
    its transpose, DiagonalMatrix, IdentityMatrix); anything else raises ValueError.

    The engine's solve handles every structure, view and dtype. It used to accept
    any matrix whose `is_*_triangular` property was set, and not a TriangularMatrix.
    """
    if not isinstance(a, deps.native.MatrixBase) or deps.native._structure_of(a) not in (
        "triangular", "diagonal", "identity"
    ):
        raise ValueError("solve_triangular: a must be a TriangularMatrix, DiagonalMatrix or IdentityMatrix")
    return solve(a, b, deps=deps)


@_traced("pinv")
def pinv(a: Any, *, deps: OpsDeps) -> Any:
    """Moore-Penrose pseudoinverse, as NumPy's pinv(a, rtol=None): A = U S Vᴴ → A⁺ = V S⁺ Uᴴ,
    singular values at or below max(m, n) · eps · max(s) treated as zero (NumPy's default cutoff
    is rcond=1e-15 instead)."""
    return deps.native.pinv(_linalg_matrix(a, deps=deps))


@_traced("trace")
def trace(a: Any, *, deps: OpsDeps) -> Any:
    """Sum of the diagonal: exact int for integer matrices, float, or complex. A vector (or a
    1-D array) raises NumPy's ValueError; it raised matrix()'s "expects 2-D input ... use
    vector()", a hint about another function. A transposed vector is NumPy's 1 x n matrix."""
    if isinstance(a, deps.native.VectorBase) and getattr(a, "ndim", 1) == 2:
        return deps.native._row_matrix(a).trace()
    if isinstance(a, deps.native.VectorBase) or (
        not isinstance(a, deps.native.MatrixBase) and not _is_block(a) and not _is_causet(a)
        and deps.np_module.ndim(a) < 2
    ):
        raise ValueError("diag requires an array of at least two dimensions")
    return _engine_matrix(a, deps=deps).trace()


@_traced("determinant")
def determinant(a: Any, *, deps: OpsDeps) -> Any:
    """Determinant of a square matrix: complex for complex matrices, else float."""
    return _linalg_matrix(a, deps=deps)._determinant()


def _ord_name(ord: Any) -> str:
    # NumPy's string orders for matrices: 'fro' (also 'f') and 'nuc'. The engine's names of the
    # numeric orders ('inf', '2', ...) were accepted as strings, and 'f' was refused.
    if isinstance(ord, str):
        if ord in ("f", "fro"):
            return "fro"
        if ord == "nuc":
            return ord
        raise ValueError(f"norm: invalid norm order {ord!r} for matrices")
    if ord in (float("inf"), float("-inf")):
        return "inf" if ord > 0 else "-inf"
    if ord in (1, -1, 2, -2):
        return str(int(ord))
    raise ValueError(f"norm: invalid norm order {ord!r} for matrices")


@_traced("norm")
def norm(x: Any, ord: Any = None, *, deps: OpsDeps) -> float:
    """Matrix or vector norm with NumPy's orders, in the engine.

    Matrices: None/'fro', 'nuc', 1, -1, 2, -2, inf, -inf. Vectors: None (2-norm), any real p,
    inf, -inf, 0 (count of non-zeros).
    """
    if not isinstance(x, (deps.native.MatrixBase, deps.native.VectorBase)) and not _is_block(x) \
            and not _is_causet(x) and deps.np_module.ndim(x) == 1:
        x = _import_operand(x, deps=deps)  # a 1-D array-like is a vector (VERIFY 125)
    if isinstance(x, deps.native.VectorBase):
        if getattr(x, "ndim", 1) != 2:
            if isinstance(ord, str):  # NumPy's message ('fro' / 'nuc' are matrix norms)
                raise ValueError(f"Invalid norm order '{ord}' for vectors")
            return float(deps.native.norm(x) if ord is None else deps.native._vector_norm(x, float(ord)))
        # v.T, shape (1, n): NumPy's 1 x n matrix, whose 1-norm is its largest column (|x_j|), not
        # the vector's sum (norm(v.T, 1) gave 7 for [3, 4, 0], NumPy 4; 'fro' raised; round 20).
        x = deps.native._row_matrix(x)
    x = _engine_matrix(x, deps=deps)
    if ord is None or ord in ("fro", "f"):
        return float(deps.native.norm(x))
    return float(deps.native._matrix_norm(x, _ord_name(ord)))


@_traced("svdvals")
def svdvals(a: Any, *, deps: OpsDeps) -> Any:
    """Singular values of a matrix (the S vector of an SVD), descending; engine SVD."""
    return svd(a, compute_uv=False, deps=deps)


@_traced("matrix_rank")
def matrix_rank(a: Any, tol: Any = None, *, deps: OpsDeps) -> int:
    """Numerical rank: singular values above tol (NumPy's default tol when None), from the
    engine's SVD. The structural shortcuts that were here counted the non-zero diagonal of a
    triangular matrix (wrong: a strictly triangular matrix of ones has rank n - 1) and
    trusted user flags."""
    if not isinstance(a, (deps.native.MatrixBase, deps.native.VectorBase)) and not _is_block(a) \
            and not _is_causet(a) and deps.np_module.ndim(a) < 2:
        a = _import_operand(a, deps=deps) if deps.np_module.ndim(a) == 1 else deps.np_module.asarray(a)
    if isinstance(a, deps.native.VectorBase) or getattr(a, "ndim", 2) < 2:
        # NumPy: a 1-D (or 0-d) input has rank 1 unless every element is zero (VERIFY 125).
        return int(bool((a != 0).any()))
    a = _engine_matrix(a, deps=deps)
    if tol is not None and float(tol) < 0:
        # Every singular value but nan exceeds a negative tol (NumPy); the engine reads a negative
        # tol as "the default" (VERIFY 125: diag(1, 0) with tol=-1 was 1).
        return int(deps.native.sum(svdvals(a, deps=deps) > float(tol)))
    return int(deps.native.matrix_rank(a, -1.0 if tol is None else float(tol)))


@_traced("matrix_power")
def matrix_power(a: Any, n: int, *, deps: OpsDeps) -> Any:
    """Integer power of a square matrix (A^n) via binary exponentiation; n < 0 inverts first."""
    # A matrix: a vector (or a 1-D list) was squared through matmul into its dot product.
    if isinstance(a, deps.native.VectorBase) and getattr(a, "ndim", 1) == 2:
        a = deps.native._row_matrix(a)  # v.T, shape (1, n): NumPy's 1 x n matrix
    if isinstance(a, deps.native.VectorBase) or (
        not isinstance(a, deps.native.MatrixBase) and not _is_block(a) and not _is_causet(a)
        and deps.np_module.ndim(a) < 2
    ):
        ndim = 1 if isinstance(a, deps.native.VectorBase) else deps.np_module.ndim(a)
        raise deps.np_module.linalg.LinAlgError(  # NumPy's
            f"{ndim}-dimensional array given. Array must be at least two-dimensional"
        )
    shape = _safe_rows_cols(a)
    if shape is not None and shape[0] != shape[1]:
        raise deps.np_module.linalg.LinAlgError("Last 2 dimensions of the array must be square")  # NumPy's
    # The exponent is an integer: NumPy's rule, message and order (after the square check). 0.5
    # raised "unsupported operand type(s) for &" from the squaring loop.
    try:
        n = operator.index(n)
    except TypeError:
        raise TypeError("exponent must be an integer") from None

    if n == 0:
        return _identity_like(a, shape, deps)
    if n == 1:
        return a

    # No identity shortcut: a scaled identity (2*I)^n is 2^n*I, and identity x identity is
    # already O(1) in the engine.
    # No is_zero shortcut: results come from the values.
    if n < 0:
        return matrix_power(inv(a, deps=deps), -n, deps=deps)

    # Binary exponentiation via matmul (the fast kernels). No identity seed: multiplying by a
    # float64 identity would promote integer/causal powers to float (and costs one extra matmul).
    try:
        return _power_by_squaring(a, n, deps)
    except OverflowError:
        # An intermediate square passed 64 bits. For a non-negative integer or bool matrix the
        # engine's capped power is exact wherever the result fits and raises where it does not
        # (C^32 of a 70-element chain fits; C^16 did not). It runs only here: it is 2-3x slower
        # than squaring through the causal kernels. None: not such a matrix, the overflow stands.
        if not (isinstance(a, deps.native.MatrixBase) and n < 1 << 63):
            raise
        out = deps.native._nonnegative_int_power(a, n)
        if out is None:
            raise
        return out


def _power_by_squaring(a: Any, n: int, deps: OpsDeps) -> Any:
    result = None
    base = a
    while n > 0:
        if n & 1:
            result = base if result is None else matmul(result, base, deps=deps)
        n >>= 1
        if n:
            base = matmul(base, base, deps=deps)
    return result


def _identity_like(a: Any, shape: Any, deps: OpsDeps) -> Any:
    """a^0: the identity in a's dtype, as NumPy's matrix_power (an int16 matrix gives an int16
    identity; it gave float64 before)."""
    return deps.native.IdentityMatrix(shape[0], dtype=str(a.dtype))


def _engine_vector(x: Any, *, deps: OpsDeps) -> Any:
    """A PyCauset vector as is; an array-like flattened into one (NumPy's ravel). A PyCauset
    matrix raises: outer/cross/vecdot take vectors."""
    if isinstance(x, deps.native.VectorBase):
        return x
    if isinstance(x, deps.native.MatrixBase) or _is_block(x):  # a BlockMatrix was flattened
        raise TypeError("expected a vector, got a matrix")
    import pycauset  # the public constructor (every dtype); the package is loaded by now

    return pycauset.vector(deps.np_module.ravel(deps.np_module.asarray(x)))


@_traced("outer", 2)
def outer(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """Outer product out[i, j] = a[i] * b[j], as NumPy's outer (any lengths, multiply dtype)."""
    return deps.native.outer(_engine_vector(a, deps=deps), _engine_vector(b, deps=deps))


@_traced("cross", 2)
def cross(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """Cross product of two 3-element vectors, as NumPy's cross (multiply dtype; bool raises)."""
    r = deps.native.cross(_engine_vector(a, deps=deps), _engine_vector(b, deps=deps))
    # A transposed vector is a (1, 3) row: NumPy's result is (1, 3) (VERIFY 187).
    rows = any(isinstance(x, deps.native.VectorBase) and x.is_transposed() for x in (a, b))
    return r.T if rows else r


@_traced("vecdot", 2)
def vecdot(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """Conjugate dot product sum(conj(a) * b), as NumPy's vdot; for real input this is dot."""
    return _engine_vector(a, deps=deps).conj().dot(_engine_vector(b, deps=deps))


@_traced("cholesky")
def cholesky(a: Any, *, deps: OpsDeps) -> Any:
    """Lower Cholesky factor L, A = L Lᴴ (reads the lower triangle, as NumPy). Not positive
    definite: ValueError (NumPy's LinAlgError is a ValueError)."""
    return deps.native.cholesky(_linalg_matrix(a, deps=deps))


@_traced("qr")
def qr(a: Any, mode: str = 'reduced', *, deps: OpsDeps) -> Any:
    """QR decomposition with NumPy's modes 'reduced' (Q m×k, R k×n), 'complete' (Q m×m, R m×n)
    and 'r' (R only). NumPy's 'raw' (LAPACK's Householder form) is not offered."""
    if mode not in ("reduced", "complete", "r"):
        raise ValueError(f"qr: mode must be 'reduced', 'complete' or 'r' (got {mode!r})")
    q, r = deps.native.qr(_linalg_matrix(a, deps=deps), mode == "complete")
    if mode == "r":
        return r
    return (q, r)


@_traced("svd")
def svd(a: Any, full_matrices: bool = True, compute_uv: bool = True, *, deps: OpsDeps) -> Any:
    """SVD with NumPy's signature and shapes, computed by the engine (?gesdd) for every dtype,
    structure and view; no NumPy fallback."""
    a = _linalg_matrix(a, deps=deps)
    u, s, vt = deps.native.svd(a, bool(full_matrices), bool(compute_uv))
    if not compute_uv:  # singular values only (?gesdd job 'N')
        return s
    return u, s, vt


@_traced("lu")
def lu(a: Any, *, deps: OpsDeps) -> Any:
    """(P, L, U) with A = P L U, as SciPy's lu: P real (m×m), L unit lower (m×k), U (k×n)."""
    return tuple(deps.native.lu(_linalg_matrix(a, deps=deps)))


@_traced("solve", 2)
def solve(a: Any, b: Any, *, deps: OpsDeps) -> Any:
    """Solve AX = B (B a matrix or a vector) in the engine: any structure, view and dtype.

    The engine writes structured/viewed operands out and runs LAPACK ?gesv. There is
    no NumPy fallback: an engine error is the answer.
    """
    _refuse_block(a, b)
    native = (deps.native.MatrixBase, deps.native.VectorBase)
    a = a if isinstance(a, native) else _as_pycauset_array(deps.np_module.asarray(a), deps=deps)
    b = b if isinstance(b, native) else _as_pycauset_array(deps.np_module.asarray(b), deps=deps)
    a, b = _row_as_matrix(a, deps=deps), _row_as_matrix(b, deps=deps)
    _refuse_one_dimensional(a, "solve", deps=deps)
    x = deps.native.solve(a, b)
    return x
