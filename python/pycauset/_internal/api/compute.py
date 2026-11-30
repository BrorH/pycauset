"""Operations: products, element-wise arithmetic, reductions, linear algebra, bitwise."""
from __future__ import annotations

from typing import Any

import numpy as _np

from .. import ops as _ops
from ..context import OPS_DEPS as _OPS_DEPS
from ..context import native as _native
from ..debug import debug as _debug
from ..debug import debug_time as _debug_time
from ..debug import enabled as _debug_enabled
from ..debug import matrix_desc as _matrix_desc
from .construct import vector

# NumPy's keyword signatures (np.sum(x), np.max(x) call the methods with them): a keyword with a
# non-default value that is not supported raises TypeError.
_NO_VALUE = object()


def _unsupported(name: str, **given: Any) -> None:
    for key, value in given.items():
        if value is not None and value is not _NO_VALUE and not (key == "keepdims" and value is False) and \
                not (key == "where" and value is True):
            raise TypeError(f"{name}: {key}={value!r} is not supported")


def _extreme(x: Any, which: int, name: str, axis: Any, out: Any, keepdims: Any, initial: Any, where: Any) -> Any:
    _unsupported(name, axis=axis, out=out, keepdims=keepdims, initial=initial, where=where)
    a = _ops._import_operand(x, deps=_OPS_DEPS)
    v = _native._extremes(a)[which]
    return bool(v) if str(a.dtype) == "bool" else v


def max(a: Any, axis: Any = None, out: Any = None, keepdims: Any = _NO_VALUE, initial: Any = _NO_VALUE,  # noqa: A001
        where: Any = True) -> Any:
    """NumPy's ``max``: the largest element of a matrix or vector, exact (an ``int`` for integer
    dtypes, uint64 included; ``bool`` for bool; nan if any element is nan; complex numbers in
    NumPy's lexicographic order). Every structure and view (a structured class's implicit zeros
    count, as in NumPy). Empty input raises ValueError. Only ``axis=None``."""
    return _extreme(a, 1, "max", axis, out, keepdims, initial, where)


def min(a: Any, axis: Any = None, out: Any = None, keepdims: Any = _NO_VALUE, initial: Any = _NO_VALUE,  # noqa: A001
        where: Any = True) -> Any:
    """NumPy's ``min``: the smallest element (as ``max``)."""
    return _extreme(a, 0, "min", axis, out, keepdims, initial, where)


def matmul(a: Any, b: Any) -> Any:
    """Matrix product ``a @ b`` (NumPy's ``matmul``); the engine picks the kernel by structure and dtype."""
    # The one debug line for a product (the `@` operator has no Python layer; review 3.8 C-21:
    # a wrapper on `@` and this function both logged it).
    if _debug_enabled():
        _debug(f"matmul {_matrix_desc(a)} @ {_matrix_desc(b)}")
        with _debug_time("matmul"):
            return _ops.matmul(a, b, deps=_OPS_DEPS)
    return _ops.matmul(a, b, deps=_OPS_DEPS)


def dot(a: Any, b: Any) -> Any:
    """Compute a dot product or matrix product, matching NumPy's `np.dot`.

    Semantics:
    - vector . vector: scalar inner product (no implicit conjugation).
    - matrix . matrix: matrix multiplication.
    - matrix . vector / vector . matrix: matrix-vector product.

    Matrix cases route through `matmul`.
    """
    native_vector_base = _native.VectorBase
    a_is_vector = native_vector_base is not None and isinstance(a, native_vector_base)
    b_is_vector = native_vector_base is not None and isinstance(b, native_vector_base)

    if a_is_vector and b_is_vector:
        fn = getattr(a, "dot", None)
        if fn is None:
            raise TypeError("pycauset.dot: expected a vector-like object with a .dot(other) method")
        return fn(b)

    return _ops.matmul(a, b, deps=_OPS_DEPS)  # vector @ matrix is 1-D, as np.dot



def add(a: Any, b: Any) -> Any:
    """Element-wise `a + b` with NumPy's broadcasting; array-like operands are imported."""
    return _ops.elementwise(lambda x, y: x + y, a, b, "add", deps=_OPS_DEPS)


def subtract(a: Any, b: Any) -> Any:
    """Element-wise `a - b` with NumPy's broadcasting; array-like operands are imported."""
    return _ops.elementwise(lambda x, y: x - y, a, b, "subtract", deps=_OPS_DEPS)


def multiply(a: Any, b: Any) -> Any:
    """Element-wise `a * b` with NumPy's broadcasting; array-like operands are imported."""
    return _ops.elementwise(lambda x, y: x * y, a, b, "multiply", deps=_OPS_DEPS)


def divide(a: Any, b: Any) -> Any:
    """Element-wise `a / b` with NumPy's broadcasting; array-like operands are imported."""
    return _ops.elementwise(lambda x, y: x / y, a, b, "divide", deps=_OPS_DEPS)


def norm(x: Any, ord: Any = None) -> float:
    """Return the norm of a vector or matrix.

    - ord=None: Frobenius norm (matrix) / L2 norm (vector).
    - ord='fro': Frobenius norm.
    - ord=2: spectral norm (matrix, largest singular value) / L2 norm (vector).
    - ord=1, ord=inf, ord='nuc': 1-norm, infinity-norm, nuclear norm.
    """

    if ord is not None:
        return _ops.norm(x, ord=ord, deps=_OPS_DEPS)
    return float(_native.norm(_ops._import_operand(x, deps=_OPS_DEPS)))


# NumPy's dtype of a sum along an axis: integers and bool accumulate in the 64-bit integer of
# their signedness, floats and complex in their own type.
_SUM_DTYPE = {"bool": "int64", "int8": "int64", "int16": "int64", "int32": "int64", "int64": "int64",
              "uint8": "uint64", "uint16": "uint64", "uint32": "uint64", "uint64": "uint64"}


def sum(x: Any, axis: int | None = None) -> Any:
    """Return the sum of all elements in a vector or matrix, like ``numpy.sum``.

    Integer and bool inputs give an exact Python ``int`` (no wrap; ``OverflowError`` beyond
    128 bits), real floats a ``float``, complex inputs a ``complex``. Float sums are
    deterministic (fixed summation order, independent of the thread count).

    ``axis=0`` sums each column, ``axis=1`` (or -1) each row, into a vector of NumPy's dtype
    (int64 / uint64 for integers and bool, the input's float or complex type otherwise): the
    matrix times a vector of ones, through the engine's products (a causal matrix's row sums,
    the number of elements in each element's future, are a popcount of its bits). An integer
    sum that leaves int64 raises OverflowError (NumPy wraps).
    """
    a = _ops._import_operand(x, deps=_OPS_DEPS)
    if axis is None:
        return _native.sum(a)
    if isinstance(axis, bool) or not isinstance(axis, (int, _np.integer)):
        raise TypeError(f"sum: axis must be an integer or None, not {type(axis).__name__}")
    ndim = 1 if isinstance(a, _native.VectorBase) else 2
    axis = int(axis)
    if not -ndim <= axis < ndim:
        raise _np.exceptions.AxisError(axis, ndim)
    if ndim == 1:
        return _native.sum(a)  # a vector's only axis: NumPy's sum is the scalar
    # Ones in the sum's dtype: the product's promotion gives NumPy's (bool or int32 with int64 is
    # int64, uint8 with uint64 uint64, float32 with float32 float32).
    dt = _SUM_DTYPE.get(str(a.dtype), str(a.dtype))
    rows, cols = a.shape
    if axis % 2 == 1:
        return a @ vector(_np.ones(cols), dtype=dt)
    return vector(_np.ones(rows), dtype=dt) @ a


def materialize(a: Any) -> Any:
    """`a` with its elements stored (materialize.md); an array-like is imported (review 3.8
    C-10: an ndarray or list raised pybind's TypeError dump)."""
    return _native.materialize(_ops._import_operand(a, deps=_OPS_DEPS))

def compute_k(matrix: Any, a: float):
    """
    Compute K = C(aI + C)^-1.
    
    Args:
        matrix: The causal matrix C (bit TriangularMatrix).
        a: The scalar a.
        
    Returns:
        A float64 TriangularMatrix representing K.
    """
    return _ops.compute_k(matrix, a, deps=_OPS_DEPS)


def bitwise_not(a: Any) -> Any:
    """Element-wise NOT (`~a`) of a bool or integer matrix or vector, as NumPy's `invert`."""
    return _ops.bitwise_not(a, deps=_OPS_DEPS)


def bitwise_and(a: Any, b: Any) -> Any:
    """Elementwise bitwise AND of two bit matrices or vectors."""
    return _ops.bitwise_and(a, b, deps=_OPS_DEPS)


def bitwise_or(a: Any, b: Any) -> Any:
    """Elementwise bitwise OR of two bit matrices or vectors."""
    return _ops.bitwise_or(a, b, deps=_OPS_DEPS)


def bitwise_xor(a: Any, b: Any) -> Any:
    """Elementwise bitwise XOR of two bit matrices or vectors."""
    return _ops.bitwise_xor(a, b, deps=_OPS_DEPS)


def bitwise_nand(a: Any, b: Any) -> Any:
    """Elementwise bitwise NAND (NOT AND)."""
    return _ops.bitwise_nand(a, b, deps=_OPS_DEPS)


def bitwise_nor(a: Any, b: Any) -> Any:
    """Elementwise bitwise NOR (NOT OR)."""
    return _ops.bitwise_nor(a, b, deps=_OPS_DEPS)


def bitwise_xnor(a: Any, b: Any) -> Any:
    """Elementwise bitwise XNOR (NOT XOR)."""
    return _ops.bitwise_xnor(a, b, deps=_OPS_DEPS)


def inv(a: Any) -> Any:
    """The inverse of a square matrix, as NumPy's `linalg.inv` (integers give float64).

    Raises numpy.linalg.LinAlgError (a ValueError) if the matrix is singular."""
    if _debug_enabled():
        _debug(f"inv {_matrix_desc(a)}")
    with _debug_time("inv"):
        return _ops.inv(a, deps=_OPS_DEPS)


def invert(a: Any) -> Any:
    """Element-wise NOT (`~a`), NumPy's `invert` (the same as `bitwise_not`). The matrix inverse
    is `inv` (review 3.8 C-7: `invert` was the inverse, a NumPy name with another meaning)."""
    return _ops.bitwise_not(a, deps=_OPS_DEPS)


def lstsq(a: Any, b: Any) -> Any:
    """x minimizing ||a @ x - b|| (minimum norm if rank-deficient): NumPy's lstsq(a, b)[0],
    computed with LAPACK ?gelsd. Returns only x (NumPy returns a tuple)."""
    return _ops.lstsq(a, b, deps=_OPS_DEPS)


def slogdet(a: Any) -> tuple[float, float]:
    """Return `(sign, logabsdet)` using the current determinant implementation."""
    return _ops.slogdet(a, deps=_OPS_DEPS)


def cond(a: Any, p: Any = None) -> float:
    """Condition number with NumPy's definition: smax/smin for p None/2, else ||A||_p ||A^-1||_p."""
    return _ops.cond(a, deps=_OPS_DEPS, p=p)


def eigh(a: Any) -> tuple[Any, Any]:
    """Eigenvalues (real, ascending) and eigenvectors of a symmetric/Hermitian matrix (lower triangle)."""
    return _ops.eigh(a, deps=_OPS_DEPS)


def eigvalsh(a: Any) -> Any:
    """Eigenvalues (real, ascending) of a symmetric/Hermitian matrix (lower triangle)."""
    return _ops.eigvalsh(a, deps=_OPS_DEPS)


def eigvals_arnoldi(a: Any, k: int, m: int, tol: float = 1e-6) -> Any:
    """Top-k eigenvalues via Arnoldi/Lanczos-style iteration (native when available)."""

    return _ops.eigvals_arnoldi(a, k, m, tol, deps=_OPS_DEPS)


def solve_triangular(a: Any, b: Any) -> Any:
    """Solve A X = B for a triangular, diagonal or identity A (by class)."""
    return _ops.solve_triangular(a, b, deps=_OPS_DEPS)


def pinv(a: Any) -> Any:
    """Moore-Penrose pseudoinverse (NumPy's default cutoff)."""
    return _ops.pinv(a, deps=_OPS_DEPS)


def eig(a: Any) -> tuple[Any, Any]:
    """Complex eigenvalues and right eigenvectors of a general square matrix."""
    return _ops.eig(a, deps=_OPS_DEPS)


def eigvals(a: Any) -> Any:
    """Complex eigenvalues of a general square matrix."""
    return _ops.eigvals(a, deps=_OPS_DEPS)


def eigvals_skew(a: Any, k: int) -> Any:
    """Top-k (by magnitude) eigenvalues of a real skew-symmetric matrix.

    A real skew-symmetric matrix (``A == -A.T``) has purely imaginary eigenvalues
    that come in ``+/-i*lambda`` pairs (plus a zero eigenvalue for odd dimension).
    Returns a complex vector of length ``min(k, n)`` sorted by descending
    magnitude.
    """

    return _ops.eigvals_skew(a, k, deps=_OPS_DEPS)


def eig_skew(a: Any, k: int) -> tuple[Any, Any]:
    """Top-k eigenvalues and eigenvectors of a real skew-symmetric matrix.

    Returns ``(w, v)``: ``w`` is a complex vector of the top-|k| eigenvalues by
    magnitude, and ``v`` is the ``n x min(k, n)`` complex matrix of the matching
    eigenvectors, in the same order. This is the diagonalization used to build the
    Sorkin-Johnston vacuum ``W`` from ``i*Delta``.
    """

    return _ops.eig_skew(a, k, deps=_OPS_DEPS)


def trace(a: Any) -> Any:
    """Return the sum of the diagonal elements."""
    return _ops.trace(a, deps=_OPS_DEPS)


def cholesky(a: Any) -> Any:
    """Lower Cholesky factor L with A = L Lᴴ; ValueError when not positive definite."""
    return _ops.cholesky(a, deps=_OPS_DEPS)


def qr(a: Any, mode: str = 'reduced') -> Any:
    """QR decomposition; mode 'reduced', 'complete' or 'r' (NumPy's shapes)."""
    return _ops.qr(a, mode=mode, deps=_OPS_DEPS)


def svd(a: Any, full_matrices: bool = True, compute_uv: bool = True) -> Any:
    """Return SVD decomposition."""
    return _ops.svd(a, full_matrices=full_matrices, compute_uv=compute_uv, deps=_OPS_DEPS)


def lu(a: Any) -> Any:
    """Return LU decomposition (P, L, U)."""
    return _ops.lu(a, deps=_OPS_DEPS)


def solve(a: Any, b: Any) -> Any:
    """Solve linear system AX = B."""
    if _debug_enabled():
        _debug(f"solve {_matrix_desc(a)} with RHS {_matrix_desc(b)}")
    with _debug_time("solve"):
        return _ops.solve(a, b, deps=_OPS_DEPS)


def determinant(a: Any) -> Any:
    """Return the determinant of a square matrix."""
    return _ops.determinant(a, deps=_OPS_DEPS)


def svdvals(a: Any) -> Any:
    """Singular values of a matrix, descending."""
    return _ops.svdvals(a, deps=_OPS_DEPS)


def matrix_rank(a: Any, tol: Any = None) -> int:
    """Numerical rank of a matrix."""
    return _ops.matrix_rank(a, tol=tol, deps=_OPS_DEPS)


def matrix_power(a: Any, n: int) -> Any:
    """Integer power of a square matrix (A^n)."""
    return _ops.matrix_power(a, n, deps=_OPS_DEPS)


def outer(a: Any, b: Any) -> Any:
    """Outer product of two vectors."""
    return _ops.outer(a, b, deps=_OPS_DEPS)


def cross(a: Any, b: Any) -> Any:
    """Cross product of two 3-element vectors."""
    return _ops.cross(a, b, deps=_OPS_DEPS)


def vecdot(a: Any, b: Any) -> Any:
    """Conjugate dot product: sum(conj(a) * b)."""
    return _ops.vecdot(a, b, deps=_OPS_DEPS)

