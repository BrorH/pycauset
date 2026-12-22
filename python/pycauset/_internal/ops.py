from __future__ import annotations

import functools
import numbers
import operator
from typing import Any

import numpy as np

from . import context as _ctx
from .coercion import safe_rows_cols as _safe_rows_cols
from .matrix_api import Matrix as _Matrix


def _as_pycauset_array(obj: Any) -> Any:
    return _ctx.native._asarray(obj)


def _row_as_matrix(x: Any) -> Any:
    """A transposed vector as the (1, n) matrix it is (solve and lstsq must not read it as a
    column: `solve(A, v.T)` raises as NumPy and `A @ v.T` do)."""
    if isinstance(x, _ctx.native.VectorBase) and x.is_transposed():
        return _as_pycauset_array(np.asarray(x))
    return x


def _traced(op: str, n_operands: int = 1):
    """Write an IO trace around the call: the first `n_operands` positional
    arguments are the operands; the engine's kernel log says what ran."""
    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args: Any, **kwargs: Any) -> Any:
            observer = _ctx.io_observer
            if observer is None:
                return fn(*args, **kwargs)
            with observer.trace(op, args[:n_operands]):
                return fn(*args, **kwargs)
        return inner
    return wrap


@_traced("matmul", 2)
def matmul(a: Any, b: Any) -> Any:
    native_matrix_base = _ctx.native.MatrixBase
    native_vector_base = _ctx.native.VectorBase

    # NumPy-like behavior: allow vectors in matmul by deferring to the native
    # operator implementation (which encodes the 1D rules).
    if native_vector_base is not None and (
        isinstance(a, native_vector_base) or isinstance(b, native_vector_base)
    ):
        # An array-like with a vector is imported first (so pc.dot(list, v) works).
        return _import_operand(a) @ _import_operand(b)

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
        return matmul(_import_operand(a), _import_operand(b))
    raise TypeError(f"matmul: unsupported operands {type(a).__name__}, {type(b).__name__}")


def _import_operand(x: Any) -> Any:
    """The one array-like rule of the public functions: a PyCauset matrix or
    vector as is; a NumPy array or nested lists imported (1-D: a vector, 2-D: a matrix)."""
    native = (_ctx.native.MatrixBase, _ctx.native.VectorBase)
    if isinstance(x, native):
        return x
    if _is_causet(x):
        return _engine_matrix(x)  # raises the explicit TypeError
    arr = np.asarray(x)
    if arr.ndim == 0:  # None, an object, a scalar where an array is expected: not an operand
        raise TypeError(f"unsupported operand of type {type(x).__name__}: expected a matrix, vector or array-like")
    if arr.ndim == 1:
        return _ctx.native._asarray(arr)
    return _Matrix(arr)


@_traced("compute_k")
def compute_k(matrix: Any, a: float) -> Any:
    # A real number (NumPy's too): float() would take "2" and True as 2.0 and 1.0.
    import numbers

    if isinstance(a, (bool, np.bool_)) or not isinstance(a, numbers.Real):
        raise TypeError(f"compute_k: a must be a real number, not {type(a).__name__} ({a!r})")
    import math

    if not math.isfinite(float(a)):  # nan returned a matrix of nan without a word
        raise ValueError(f"compute_k: a must be finite, got {a!r}")
    return _ctx.native._compute_k_matrix(_engine_matrix(matrix), float(a))


def _is_causet(x: Any) -> bool:
    from ..causet import CausalSet

    return isinstance(x, CausalSet)


def _is_scalar(x: Any) -> bool:
    """The one scalar rule of the public functions: a Python or NumPy number, or a 0-d array
    (NumPy's scalar; `_scalar` unwraps it). Anything else is an operand for `_import_operand`."""
    return isinstance(x, (numbers.Number, np.generic)) or (isinstance(x, np.ndarray) and x.ndim == 0)


def _scalar(x: Any) -> Any:
    """A scalar of `_is_scalar` as the engine takes it (a 0-d array as its NumPy scalar)."""
    return x[()] if isinstance(x, np.ndarray) else x


def elementwise(op: Any, a: Any, b: Any, name: str) -> Any:
    """`op(a, b)` in the engine for the function forms (`add`, `divide`, `bitwise_and`, ...):
    array-like operands (NumPy arrays, nested lists) are imported first, scalars stay scalars.
    `pc.divide(ndarray, ndarray)` is computed in the engine, not in NumPy."""
    # (A 0-d array is its NumPy scalar, as for the operators.)
    if _is_scalar(a) and _is_scalar(b):
        raise TypeError(f"{name}: at least one operand must be a matrix, vector or array")
    a = _scalar(a) if _is_scalar(a) else _import_operand(a)
    b = _scalar(b) if _is_scalar(b) else _import_operand(b)
    return op(a, b)


def bitwise_not(matrix: Any) -> Any:
    """~x (NumPy invert): logical not for bool, bitwise not for integers. Engine only."""
    if _is_scalar(matrix):
        raise TypeError("bitwise_not: the operand must be a matrix, vector or array")
    return ~_import_operand(matrix)


@_traced("bitwise_and", 2)
def bitwise_and(a: Any, b: Any) -> Any:
    """a & b with NumPy's dtype rules (bool & bool is bool; integers promote). Engine only."""
    return elementwise(lambda x, y: x & y, a, b, "bitwise_and")


@_traced("bitwise_or", 2)
def bitwise_or(a: Any, b: Any) -> Any:
    """a | b with NumPy's dtype rules. Engine only."""
    return elementwise(lambda x, y: x | y, a, b, "bitwise_or")


@_traced("bitwise_xor", 2)
def bitwise_xor(a: Any, b: Any) -> Any:
    """a ^ b with NumPy's dtype rules. Engine only."""
    return elementwise(lambda x, y: x ^ y, a, b, "bitwise_xor")


@_traced("bitwise_nand", 2)
def bitwise_nand(a: Any, b: Any) -> Any:
    """Elementwise bitwise NAND (NOT AND)."""
    return bitwise_not(bitwise_and(a, b))


@_traced("bitwise_nor", 2)
def bitwise_nor(a: Any, b: Any) -> Any:
    """Elementwise bitwise NOR (NOT OR)."""
    return bitwise_not(bitwise_or(a, b))


@_traced("bitwise_xnor", 2)
def bitwise_xnor(a: Any, b: Any) -> Any:
    """Elementwise bitwise XNOR (NOT XOR)."""
    return bitwise_not(bitwise_xor(a, b))


@_traced("inv")
def inv(matrix: Any) -> Any:
    """The matrix inverse (NumPy's `linalg.inv`). The engine inverts every dtype, structure and
    view (LinearAlgebra.cpp `inverse`); a singular matrix raises LinAlgError."""
    return _ctx.native._inv(_linalg_matrix(matrix))


@_traced("lstsq", 2)
def lstsq(a: Any, b: Any) -> Any:
    """Least-squares solution x minimizing ||a @ x - b|| (minimum norm when rank-deficient).

    The engine runs NumPy's routine, LAPACK ?gelsd with NumPy's default cutoff, for every
    dtype, structure and view (it was pinv(a) @ b: the same answer, 1.5x slower; before that
    the normal equations).
    """
    native = (_ctx.native.MatrixBase, _ctx.native.VectorBase)
    a = a if isinstance(a, native) else _as_pycauset_array(np.asarray(a))
    b = b if isinstance(b, native) else _as_pycauset_array(np.asarray(b))
    a, b = _row_as_matrix(a), _row_as_matrix(b)
    _refuse_one_dimensional(a, "lstsq")
    b_rows = b.size if isinstance(b, _ctx.native.VectorBase) else b.rows()
    if a.rows() != b_rows:  # NumPy's LinAlgError (a ValueError)
        raise np.linalg.LinAlgError("lstsq: Incompatible dimensions: 'b' must have as many rows as 'a'")
    result = _ctx.native.lstsq(a, b)
    return result


@_traced("slogdet")
def slogdet(a: Any) -> tuple[Any, float]:
    """(sign, log|det|) from the engine's LU pivots, as NumPy: no overflow for large n, a
    complex unit sign for complex matrices, (0, -inf) when singular."""
    return _linalg_matrix(a)._slogdet()


@_traced("cond")
def cond(a: Any, *, p: Any = None) -> float:
    """Condition number, NumPy's definition: p None/2 is smax/smin, -2 is smin/smax
    (singular values from the engine's SVD); other p is ||A||_p * ||A^-1||_p. Singular: inf."""
    a = _linalg_matrix(a)
    if a.rows() == 0 or a.cols() == 0:
        raise np.linalg.LinAlgError("cond is not defined on empty arrays")  # NumPy's

    def numpy_nan_rule(r: float) -> float:
        # NumPy: a nan result from an input without nan is inf (an infinite element makes the
        # singular values nan). Checked only when the result is nan.
        if r == r:
            return r
        has_nan = _ctx.native.sum(a != a) > 0
        return r if has_nan else float("inf")

    if p is None or p == 2 or p == -2:
        smax = _ctx.native._matrix_norm(a, "2")
        smin = _ctx.native._matrix_norm(a, "-2")
        if p == -2:
            return numpy_nan_rule(smin / smax if smax != 0 else float("inf"))
        return numpy_nan_rule(smax / smin if smin != 0 else float("inf"))
    if a.rows() != a.cols():  # NumPy's: these orders need the inverse (not inf)
        raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")
    try:
        inv_a = inv(a)
    except np.linalg.LinAlgError:  # singular: NumPy returns inf here too
        return float("inf")
    return numpy_nan_rule(float(norm(a, p) * norm(inv_a, p)))


def _engine_matrix(a: Any) -> Any:
    """A PyCauset matrix (a block matrix too) as is; anything else (NumPy array, nested lists)
    as a dense one."""
    if isinstance(a, _ctx.native.MatrixBase):
        return a
    if _is_causet(a):  # NumPy made it a 0-d object array: "expects 2-D input, got 0-D"
        raise TypeError("a CausalSet is not a matrix: pass its causal matrix, c.C")
    return _Matrix(np.asarray(a))


def _linalg_matrix(a: Any, dtype: Any = None) -> Any:
    """`_engine_matrix` for linear algebra: a vector or a 1-D array-like raises NumPy's
    LinAlgError, not "matrix() expects 2-D input, got 1-D". `dtype`: the solver's working dtype
    (the `dtype=` of the solvers): the operand as `astype(dtype)` reads it (lazy: nothing is
    converted here), so the work is in that dtype; None, the operand's own (never promoted)."""
    if dtype is not None:
        from .dtypes import FLOAT_DTYPES, normalize_dtype

        name = normalize_dtype(dtype, np_module=np)
        if name not in FLOAT_DTYPES:
            raise TypeError(
                f"dtype={dtype!r}: a solver works in a floating dtype (float32, float64, complex64, complex128)"
            )
        m = _linalg_matrix(a)
        return m if m.dtype == name else m.astype(name)
    if isinstance(a, _ctx.native.VectorBase) and getattr(a, "ndim", 1) == 2:
        return _ctx.native._row_matrix(a)  # v.T, shape (1, n): NumPy's 1 x n matrix
    if isinstance(a, _ctx.native.VectorBase) or (
        not isinstance(a, _ctx.native.MatrixBase) and not _is_causet(a)
        and np.ndim(a) < 2
    ):
        ndim = 1 if isinstance(a, _ctx.native.VectorBase) else np.ndim(a)
        raise np.linalg.LinAlgError(
            f"{ndim}-dimensional array given. Array must be at least two-dimensional")
    return _engine_matrix(a)


# Eigen decompositions, Cholesky, QR and pinv run in the engine (math/LinearAlgebra.cpp,
# compute/cpu/CpuLinalg.cpp) for every dtype, structure and view, in NumPy's LAPACK dtype;
# no NumPy fallback. eigh/eigvalsh/cholesky read the lower triangle, as NumPy does.

def _top_k(a: Any, k: Any, m: Any, tol: Any, *, vectors: bool, hermitian: bool, name: str, dtype: Any = None) -> Any:
    """The k eigenpairs of largest magnitude (eigh / eigvalsh / eig / eigvals with k): the
    iterative solvers of eigvals_arnoldi, through matrix-vector products only (native eig_topk,
    math/Decompositions.cpp). tol None: default_tol of the working dtype."""
    k_given = k
    k = _eigen_count(k)
    a = _linalg_matrix(a, dtype)
    if tol is None:
        tol = default_tol(a, not vectors)
        _warn_single_precision(name, a)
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
    _warn_tol_below_floor(name, float(tol), a.rows())
    w, v = _ctx.native._eig_topk(a, k, m, float(tol), vectors, hermitian)
    return (w, v) if vectors else w


def default_tol(a: Any, values_only: bool) -> float:
    """The iterative eigensolvers' default residual tolerance, the one rule (documented in
    "Linear Algebra Operations", "Dtypes and precision"; measured: benchmarks/eig_tolerance.py):
    1e-6 in single precision (7 digits cannot reach 1e-8) and for values alone (eigvalsh: error
    about residual^2 / gap, at most 4e-12 of the largest measured; a general matrix's eigvals,
    error about the residual times the value's condition number: 5e-8 on a random n = 2,000);
    1e-8 for eigenvectors (error about residual / gap: up to 2.2e-5 at 1e-6, 2.4e-7 at 1e-8;
    1e-8 costs 1.05-1.3x for symmetric and Pauli-Jordan matrices, 1.3-1.7x through Arnoldi)."""
    from .dtypes import SINGLE_DTYPES

    return 1e-6 if values_only or str(a.dtype) in SINGLE_DTYPES else 1e-8


def _warn_single_precision(name: str, a: Any) -> None:
    """A single-precision operand of an iterative eigensolver is worked in single precision (no
    silent promotion): its values hold about 6 digits and its eigenvectors about 3, where
    dtype="float64" costs about 1.7x the time (n = 1,500: the memory report). Python shows it
    once per call site (the default warnings filter)."""
    from .dtypes import SINGLE_DTYPES

    if str(a.dtype) in SINGLE_DTYPES:
        from .warnings import PyCausetWarning, warn
        cplx = str(a.dtype).startswith("complex")
        warn(f"{name}: a {a.dtype} matrix is solved in single precision (about 6 digits in the eigenvalues, "
             f"3 in the eigenvectors); dtype=\"{'complex128' if cplx else 'float64'}\" works in double "
             f"precision (more time: about 1.7x at n = 1,500)", PyCausetWarning)


def _warn_tol_below_floor(name: str, tol: float, n: int) -> None:
    """The top-k solvers check each residual against max(tol |value|, 64 eps sqrt(n) |largest
    value|) (CpuBlockKrylov.cpp, CpuIterative.cpp): the second term is the rounding of the
    n-long products. A tol below it asks for more than the check can see: a warning about the
    request (it changes nothing; the values still pass the floor)."""
    floor = 64.0 * float(np.finfo(np.float64).eps) * float(n) ** 0.5
    if 0.0 < tol < floor:
        from .warnings import PyCausetWarning, warn
        warn(f"{name}: tol={tol:.3g} is below the solver's rounding floor for n={n} "
             f"({floor:.2g} of the largest |eigenvalue|, 64 eps sqrt(n)): the residuals are checked "
             f"against that floor, so the values are accurate to about it, not to tol", PyCausetWarning)


def _no_top_k_options(name: str, m: Any, tol: Any) -> None:
    if m is not None or tol is not None:
        raise TypeError(f"{name}: m and tol apply to the top-k solver only (pass k)")


@_traced("eigh")
def eigh(a: Any, k: Any = None, m: Any = None, tol: Any = None, dtype: Any = None) -> tuple[Any, Any]:
    """Eigenvalues (real, ascending) and eigenvectors of a symmetric / Hermitian matrix; with k
    the k of largest magnitude."""
    if k is not None:
        return _top_k(a, k, m, tol, vectors=True, hermitian=True, name="eigh", dtype=dtype)
    _no_top_k_options("eigh", m, tol)
    return tuple(_ctx.native.eigh(_linalg_matrix(a, dtype)))


@_traced("eigvalsh")
def eigvalsh(a: Any, k: Any = None, m: Any = None, tol: Any = None, dtype: Any = None) -> Any:
    """Eigenvalues (real, ascending) of a symmetric / Hermitian matrix; with k the k of largest
    magnitude."""
    if k is not None:
        return _top_k(a, k, m, tol, vectors=False, hermitian=True, name="eigvalsh", dtype=dtype)
    _no_top_k_options("eigvalsh", m, tol)
    return _ctx.native.eigvalsh(_linalg_matrix(a, dtype))


@_traced("eig")
def eig(a: Any, k: Any = None, m: Any = None, tol: Any = None, dtype: Any = None) -> tuple[Any, Any]:
    """Complex eigenvalues and right eigenvectors of a general square matrix; with k the k of
    largest magnitude."""
    if k is not None:
        return _top_k(a, k, m, tol, vectors=True, hermitian=False, name="eig", dtype=dtype)
    _no_top_k_options("eig", m, tol)
    return tuple(_ctx.native.eig(_linalg_matrix(a, dtype)))


@_traced("eigvals")
def eigvals(a: Any, k: Any = None, m: Any = None, tol: Any = None, dtype: Any = None) -> Any:
    """Complex eigenvalues of a general square matrix; with k the k of largest magnitude."""
    if k is not None:
        return _top_k(a, k, m, tol, vectors=False, hermitian=False, name="eigvals", dtype=dtype)
    _no_top_k_options("eigvals", m, tol)
    return _ctx.native.eigvals(_linalg_matrix(a, dtype))


@_traced("eigvals_arnoldi")
def eigvals_arnoldi(a: Any, k: int, m: int | None, tol: float | None, dtype: Any = None) -> Any:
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
    a = _linalg_matrix(a, dtype)
    if tol is None:
        tol = default_tol(a, True)
        _warn_single_precision("eigvals_arnoldi", a)
    if k > a.rows():  # before the subspace is sized from k (2**70: 32 GB of Krylov vectors)
        # (the k given: the binding's int clamps 2**31 to 2**31 - 1)
        raise ValueError(f"eigvals_arnoldi: k ({operator.index(k_given)}) exceeds the matrix size ({a.rows()})")
    if m is None:
        m = 0  # the engine's default for the solver it takes
    else:
        m = _eigen_count(m, "m")
        if m < 1:
            raise ValueError(f"eigvals_arnoldi: m must be positive, got {m}")
    _warn_tol_below_floor("eigvals_arnoldi", float(tol), a.rows())
    return _ctx.native.eigvals_arnoldi(a, k, m, float(tol))


def _eigen_count(k: Any, name: str = "k") -> int:
    """The number of eigenvalues asked for: an integer (bool, float and str are TypeErrors, as
    NumPy's sizes), not a raw binding error. The binding takes a C int; a
    larger count means "more than the matrix has", which the engine answers as for any such k
    (eig_skew keeps n, eigvals_arnoldi raises ValueError)."""
    from .coercion import as_count

    return max(min(as_count(k, name), 2**31 - 1), -(2**31))  # 10.0 is 10; 2.5 and True raise


def _refuse_one_dimensional(a: Any, name: str) -> None:
    """NumPy's LinAlgError for a vector (or 1-D array-like) as the matrix of solve / lstsq; not
    the binding's raw "incompatible function arguments"."""
    if isinstance(a, _ctx.native.VectorBase):
        raise np.linalg.LinAlgError(
            f"{name}: 1-dimensional array given. Array must be at least two-dimensional")


@_traced("eigvals_skew")
def eigvals_skew(a: Any, k: int) -> Any:
    """Top-k (by magnitude) eigenvalues of a real skew-symmetric matrix.

    A real skew-symmetric matrix (A == -A.T) has purely imaginary eigenvalues
    that come in +/-i*lambda pairs (plus a zero eigenvalue for odd dimension).
    Engine only (LAPACK on the skew-symmetric tridiagonal form); no NumPy fallback.
    """

    return _ctx.native.eigvals_skew(_linalg_matrix(a), _eigen_count(k))


@_traced("eig_skew")
def eig_skew(a: Any, k: int) -> tuple[Any, Any]:
    """Top-k eigenvalues + eigenvectors of a real skew-symmetric matrix.

    A real skew-symmetric matrix (A == -A.T) has purely imaginary eigenvalues in
    +/-i*lambda pairs. Returns ``(w, v)`` where ``w`` holds the top-|k| eigenvalues
    by magnitude and ``v`` is the n x min(k, n) matrix of the matching (complex)
    eigenvectors, sorted the same way. This is the diagonalization the Sorkin-Johnston
    W = positive part of i*Delta needs.
    """

    return tuple(_ctx.native.eig_skew(_linalg_matrix(a), _eigen_count(k)))


def solve_triangular(a: Any, b: Any) -> Any:
    """Solve A X = B for a triangular, diagonal or identity A (by class: TriangularMatrix and
    its transpose, DiagonalMatrix, IdentityMatrix); anything else raises ValueError.

    The engine's solve handles every structure, view and dtype. It used to accept
    any matrix whose `is_*_triangular` property was set, and not a TriangularMatrix.
    """
    if not isinstance(a, _ctx.native.MatrixBase) or _ctx.native._structure_of(a) not in (
        "triangular", "diagonal", "identity"
    ):
        raise ValueError("solve_triangular: a must be a TriangularMatrix, DiagonalMatrix or IdentityMatrix")
    return solve(a, b)


@_traced("pinv")
def pinv(a: Any) -> Any:
    """Moore-Penrose pseudoinverse, as NumPy's pinv(a, rtol=None): A = U S Vᴴ → A⁺ = V S⁺ Uᴴ,
    singular values at or below max(m, n) · eps · max(s) treated as zero (NumPy's default cutoff
    is rcond=1e-15 instead)."""
    return _ctx.native.pinv(_linalg_matrix(a))


@_traced("trace")
def trace(a: Any) -> Any:
    """Sum of the diagonal: exact int for integer matrices, float, or complex. A vector (or a
    1-D array) raises NumPy's ValueError, not matrix()'s "expects 2-D input ... use
    vector()", a hint about another function. A transposed vector is NumPy's 1 x n matrix."""
    if isinstance(a, _ctx.native.MatrixBase):  # the usual call, first
        return a.trace()
    if isinstance(a, _ctx.native.VectorBase) and getattr(a, "ndim", 1) == 2:
        return _ctx.native._row_matrix(a).trace()
    if isinstance(a, _ctx.native.VectorBase) or (
        not isinstance(a, _ctx.native.MatrixBase) and not _is_causet(a)
        and np.ndim(a) < 2
    ):
        raise ValueError("diag requires an array of at least two dimensions")
    return _engine_matrix(a).trace()


@_traced("determinant")
def determinant(a: Any) -> Any:
    """Determinant of a square matrix: complex for complex matrices, else float."""
    return _linalg_matrix(a)._determinant()


def _ord_name(ord: Any) -> str:
    # NumPy's string orders for matrices: 'fro' (also 'f') and 'nuc'. The engine's names of the
    # numeric orders ('inf', '2', ...) are accepted as strings, and 'f' too.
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
def norm(x: Any, ord: Any = None) -> float:
    """Matrix or vector norm with NumPy's orders, in the engine.

    Matrices: None/'fro', 'nuc', 1, -1, 2, -2, inf, -inf. Vectors: None (2-norm), any real p,
    inf, -inf, 0 (count of non-zeros).
    """
    if not isinstance(x, (_ctx.native.MatrixBase, _ctx.native.VectorBase)) \
            and not _is_causet(x) and np.ndim(x) == 1:
        x = _import_operand(x)  # a 1-D array-like is a vector
    if isinstance(x, _ctx.native.VectorBase):
        if getattr(x, "ndim", 1) != 2:
            if isinstance(ord, str):  # NumPy's message ('fro' / 'nuc' are matrix norms)
                raise ValueError(f"Invalid norm order '{ord}' for vectors")
            return float(_ctx.native.norm(x) if ord is None else _ctx.native._vector_norm(x, float(ord)))
        # v.T, shape (1, n): NumPy's 1 x n matrix, whose 1-norm is its largest column (|x_j|), not
        # the vector's sum (norm(v.T, 1) of [3, 4, 0] is 4, not 7).
        x = _ctx.native._row_matrix(x)
    x = _engine_matrix(x)
    if ord is None or ord in ("fro", "f"):
        return float(_ctx.native.norm(x))
    return float(_ctx.native._matrix_norm(x, _ord_name(ord)))


@_traced("svdvals")
def svdvals(a: Any) -> Any:
    """Singular values of a matrix (the S vector of an SVD), descending; engine SVD."""
    return svd(a, compute_uv=False)


@_traced("matrix_rank")
def matrix_rank(a: Any, tol: Any = None) -> int:
    """Numerical rank: singular values above tol (NumPy's default tol when None), from the
    engine's SVD. The structural shortcuts that were here counted the non-zero diagonal of a
    triangular matrix (wrong: a strictly triangular matrix of ones has rank n - 1) and
    trusted user flags."""
    if not isinstance(a, (_ctx.native.MatrixBase, _ctx.native.VectorBase)) \
            and not _is_causet(a) and np.ndim(a) < 2:
        a = _import_operand(a) if np.ndim(a) == 1 else np.asarray(a)
    if isinstance(a, _ctx.native.VectorBase) or getattr(a, "ndim", 2) < 2:
        # NumPy: a 1-D (or 0-d) input has rank 1 unless every element is zero.
        return int(bool((a != 0).any()))
    a = _engine_matrix(a)
    if tol is not None and float(tol) < 0:
        # Every singular value but nan exceeds a negative tol (NumPy); the engine reads a negative
        # tol as "the default" (diag(1, 0) with tol=-1 has rank 2).
        return int(_ctx.native.sum(svdvals(a) > float(tol)))
    return int(_ctx.native.matrix_rank(a, -1.0 if tol is None else float(tol)))


@_traced("matrix_power")
def matrix_power(a: Any, n: int) -> Any:
    """Integer power of a square matrix (A^n) via binary exponentiation; n < 0 inverts first."""
    # A matrix: a vector (or a 1-D list) was squared through matmul into its dot product.
    if isinstance(a, _ctx.native.VectorBase) and getattr(a, "ndim", 1) == 2:
        a = _ctx.native._row_matrix(a)  # v.T, shape (1, n): NumPy's 1 x n matrix
    if isinstance(a, _ctx.native.VectorBase) or (
        not isinstance(a, _ctx.native.MatrixBase) and not _is_causet(a)
        and np.ndim(a) < 2
    ):
        ndim = 1 if isinstance(a, _ctx.native.VectorBase) else np.ndim(a)
        raise np.linalg.LinAlgError(  # NumPy's
            f"{ndim}-dimensional array given. Array must be at least two-dimensional"
        )
    shape = _safe_rows_cols(a)
    if shape is not None and shape[0] != shape[1]:
        raise np.linalg.LinAlgError("Last 2 dimensions of the array must be square")  # NumPy's
    # The exponent is an integer: NumPy's rule, message and order (after the square check). 0.5
    # raised "unsupported operand type(s) for &" from the squaring loop.
    try:
        n = operator.index(n)
    except TypeError:
        raise TypeError("exponent must be an integer") from None

    if n == 0:
        return _identity_like(a, shape)
    if n == 1:
        return a

    # No identity shortcut: a scaled identity (2*I)^n is 2^n*I, and identity x identity is
    # already O(1) in the engine.
    # No is_zero shortcut: results come from the values.
    if n < 0:
        return matrix_power(inv(a), -n)

    # Binary exponentiation via matmul (the fast kernels). No identity seed: multiplying by a
    # float64 identity would promote integer/causal powers to float (and costs one extra matmul).
    try:
        return _power_by_squaring(a, n)
    except OverflowError:
        # An intermediate square passed 64 bits. For a non-negative integer or bool matrix the
        # engine's capped power is exact wherever the result fits and raises where it does not
        # (C^32 of a 70-element chain fits; C^16 did not). It runs only here: it is 2-3x slower
        # than squaring through the causal kernels. None: not such a matrix, the overflow stands.
        if not (isinstance(a, _ctx.native.MatrixBase) and n < 1 << 63):
            raise
        out = _ctx.native._nonnegative_int_power(a, n)
        if out is None:
            raise
        return out


def _power_by_squaring(a: Any, n: int) -> Any:
    result = None
    base = a
    while n > 0:
        if n & 1:
            result = base if result is None else matmul(result, base)
        n >>= 1
        if n:
            base = matmul(base, base)
    return result


def _identity_like(a: Any, shape: Any) -> Any:
    """a^0: the identity in a's dtype, as NumPy's matrix_power (an int16 matrix gives an int16
    identity, not float64)."""
    return _ctx.native.IdentityMatrix(shape[0], dtype=str(a.dtype))


def _engine_vector(x: Any) -> Any:
    """A PyCauset vector as is; an array-like flattened into one (NumPy's ravel). A PyCauset
    matrix raises: outer/cross/vecdot take vectors."""
    if isinstance(x, _ctx.native.VectorBase):
        return x
    if isinstance(x, _ctx.native.MatrixBase):
        raise TypeError("expected a vector, got a matrix")
    import pycauset  # the public constructor (every dtype); the package is loaded by now

    return pycauset.vector(np.ravel(np.asarray(x)))


@_traced("outer", 2)
def outer(a: Any, b: Any) -> Any:
    """Outer product out[i, j] = a[i] * b[j], as NumPy's outer (any lengths, multiply dtype)."""
    return _ctx.native.outer(_engine_vector(a), _engine_vector(b))


@_traced("cross", 2)
def cross(a: Any, b: Any) -> Any:
    """Cross product of two 3-element vectors, as NumPy's cross (multiply dtype; bool raises)."""
    r = _ctx.native.cross(_engine_vector(a), _engine_vector(b))
    # A transposed vector is a (1, 3) row: NumPy's result is (1, 3).
    rows = any(isinstance(x, _ctx.native.VectorBase) and x.is_transposed() for x in (a, b))
    return r.T if rows else r


@_traced("vecdot", 2)
def vecdot(a: Any, b: Any) -> Any:
    """Conjugate dot product sum(conj(a) * b), as NumPy's vdot; for real input this is dot."""
    # NumPy's vectors have no orientation: a transposed (row) vector is the same vector.
    a, b = (v.T if v.is_transposed() else v for v in (_engine_vector(x) for x in (a, b)))
    return a.conj().dot(b)


@_traced("cholesky")
def cholesky(a: Any) -> Any:
    """Lower Cholesky factor L, A = L Lᴴ (reads the lower triangle, as NumPy). Not positive
    definite: ValueError (NumPy's LinAlgError is a ValueError)."""
    return _ctx.native.cholesky(_linalg_matrix(a))


@_traced("qr")
def qr(a: Any, mode: str = 'reduced') -> Any:
    """QR decomposition with NumPy's modes 'reduced' (Q m×k, R k×n), 'complete' (Q m×m, R m×n)
    and 'r' (R only). NumPy's 'raw' (LAPACK's Householder form) is not offered."""
    if mode not in ("reduced", "complete", "r"):
        raise ValueError(f"qr: mode must be 'reduced', 'complete' or 'r' (got {mode!r})")
    q, r = _ctx.native.qr(_linalg_matrix(a), mode == "complete")
    if mode == "r":
        return r
    return (q, r)


@_traced("svd")
def svd(a: Any, full_matrices: bool = True, compute_uv: bool = True) -> Any:
    """SVD with NumPy's signature and shapes, computed by the engine (?gesdd) for every dtype,
    structure and view; no NumPy fallback."""
    a = _linalg_matrix(a)
    u, s, vt = _ctx.native.svd(a, bool(full_matrices), bool(compute_uv))
    if not compute_uv:  # singular values only (?gesdd job 'N')
        return s
    return u, s, vt


@_traced("lu")
def lu(a: Any) -> Any:
    """(p, L, U) with A = L[p] @ U, as SciPy's lu(p_indices=True): p int64 (m,), L unit lower (m×k), U (k×n)."""
    return tuple(_ctx.native.lu(_linalg_matrix(a)))


@_traced("lu_factor")
def lu_factor(a: Any) -> Any:
    """(LU, piv) as SciPy's lu_factor: a derived value of `a` (solve, det, lu reuse it). A zero
    on U's diagonal warns, as SciPy's (LinAlgWarning there; PyCausetWarning here)."""
    lu_, piv = _ctx.native.lu_factor(_linalg_matrix(a))
    zeros = lu_.diagonal() == 0
    if _ctx.native.sum(zeros):  # (the position read only then)
        zero = np.flatnonzero(np.asarray(zeros))
        from .warnings import PyCausetWarning, warn
        warn(f"Diagonal number {int(zero[0]) + 1} is exactly zero. Singular matrix.", PyCausetWarning)
    return lu_, piv


def _solve_operand(x: Any) -> Any:
    native = (_ctx.native.MatrixBase, _ctx.native.VectorBase)
    return _row_as_matrix(x if isinstance(x, native) else _as_pycauset_array(np.asarray(x)))


def _factor_pair(name: str, pair: Any, second: str) -> tuple[Any, Any]:
    """SciPy's first argument of lu_solve / cho_solve: a 2-tuple (the factor, piv or lower)."""
    try:
        factor, other = pair
    except (TypeError, ValueError):
        raise TypeError(f"{name}: the first argument is the pair (factor, {second}) "
                        f"that {name.replace('_solve', '_factor')} returns") from None
    return factor, other


@_traced("lu_solve")
def lu_solve(lu_and_piv: Any, b: Any, trans: Any = 0) -> Any:
    """SciPy's lu_solve: op(a) x = b from lu_factor's (LU, piv); trans 0 a, 1 a.T, 2 a.H."""
    lu_, piv = _factor_pair("lu_solve", lu_and_piv, "piv")
    if isinstance(trans, bool) or not isinstance(trans, numbers.Integral) or trans not in (0, 1, 2):
        raise ValueError(f"lu_solve: trans must be 0, 1 or 2, got {trans!r}")
    lu_, piv, b = _solve_operand(lu_), _solve_operand(piv), _solve_operand(b)
    _refuse_one_dimensional(lu_, "lu_solve")
    if not isinstance(piv, _ctx.native.VectorBase):
        raise ValueError("lu_solve: piv must be one-dimensional (lu_factor's pivot indices)")
    return _ctx.native.lu_solve(lu_, piv, b, int(trans))


@_traced("cho_factor")
def cho_factor(a: Any, lower: bool = False) -> Any:
    """(c, lower) as SciPy's cho_factor: c the lower Cholesky factor L of `a` (lower=True) or
    its conjugate transpose, the upper U with a = U.H @ U (a triangle; the other half is 0)."""
    factor = _ctx.native.cholesky(_linalg_matrix(a))
    return (factor, True) if lower else (factor.conj().T, False)


@_traced("cho_solve")
def cho_solve(c_and_lower: Any, b: Any) -> Any:
    """SciPy's cho_solve: a x = b from cho_factor's (c, lower); only c's lower (lower=True) or
    upper triangle is read."""
    c, lower = _factor_pair("cho_solve", c_and_lower, "lower")
    c, b = _solve_operand(c), _solve_operand(b)
    _refuse_one_dimensional(c, "cho_solve")
    return _ctx.native.cho_solve(c, bool(lower), b)


@_traced("solve", 2)
def solve(a: Any, b: Any) -> Any:
    """Solve AX = B (B a matrix or a vector) in the engine: any structure, view and dtype.

    The engine writes structured/viewed operands out and runs LAPACK ?gesv. There is
    no NumPy fallback: an engine error is the answer.
    """
    native = (_ctx.native.MatrixBase, _ctx.native.VectorBase)
    a = a if isinstance(a, native) else _as_pycauset_array(np.asarray(a))
    b = b if isinstance(b, native) else _as_pycauset_array(np.asarray(b))
    a, b = _row_as_matrix(a), _row_as_matrix(b)
    _refuse_one_dimensional(a, "solve")
    x = _ctx.native.solve(a, b)
    return x
