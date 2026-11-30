"""Constructors: matrix, vector, zeros / ones / empty, asarray, identity, the structured
constructors (symmetric, antisymmetric, hermitian), diag / diagonal, causal_matrix, causet."""
from __future__ import annotations

import operator as _operator
from typing import Any

import numpy as _np

from ...causet import CausalSet
from .. import coercion as _coercion
from .. import dtypes as _dtypes
from .. import factories as _factories
from .. import matrix_api as _matrix_api
from .. import ops as _ops
from ..context import native as _native

TriangularMatrix = _native.TriangularMatrix
IdentityMatrix = _native.IdentityMatrix


def _is_scalar_0d(value: Any) -> bool:
    # Scalar/0D inputs are explicitly unsupported for matrix/vector factories.
    # (Use zeros/ones/empty for allocation.)
    if isinstance(value, (bool, int, float, complex)):
        return True
    return isinstance(value, _np.generic) or (isinstance(value, _np.ndarray) and value.ndim == 0)


def _is_sequence_like(value: Any) -> bool:
    return _coercion.is_sequence_like(value)


def vector(
    source: Any,
    dtype: Any = None,
    *,
    max_in_ram_bytes: int | None = None,
    **kwargs: Any,
) -> Any:
    """Create a 1D vector from vector-like input.

    NumPy alignment: this is a data constructor. Use `zeros/ones/empty` for allocation.
    `max_in_ram_bytes`: a vector larger than this goes to a file (vector.md).
    """
    max_in_ram_bytes = kwargs.pop("max_in_ram_bytes", max_in_ram_bytes)
    if _is_scalar_0d(source):
        raise TypeError(
            "vector(...) constructs from data; shape allocation uses zeros/ones/empty. "
            "Scalars/0D are not supported."
        )

    _VectorBase = _native.VectorBase
    if _VectorBase is not None and isinstance(source, _VectorBase):
        if dtype is not None or kwargs:
            raise TypeError(
                "vector(...) does not accept dtype/kwargs when source is already a vector. "
                "Pass data instead."
            )
        return source

    _MatrixBase = _native.MatrixBase
    if _MatrixBase is not None and isinstance(source, _MatrixBase):
        raise TypeError("vector(...) expects 1D input; use matrix(...) for 2D")

    if isinstance(source, _np.ndarray) and source.ndim != 1:
        raise TypeError("vector(...) expects 1D input; use matrix(...) for 2D")

    if _is_sequence_like(source) and len(source) > 0 and _is_sequence_like(source[0]):
        raise TypeError("vector(...) expects 1D input; use matrix(...) for 2D")
    return _factories.vector_factory(
        source,
        dtype=dtype,
        np_module=_np,
        native=_native,
        kwargs=kwargs,
        max_in_ram_bytes=max_in_ram_bytes,
    )


def matrix(source: Any, dtype: Any = None, **kwargs: Any) -> Any:
    """Create a vector or matrix from data.

    - 1D input -> vector
    - 2D input -> matrix

    NumPy alignment: this is a data constructor. Use `zeros/ones/empty` for allocation.

    ``storage`` controls backing for 2D NumPy-array input:

    - ``storage="ram"`` (default): RAM-first, spills to disk only when the memory
      threshold is exceeded.
    - ``storage="disk"``: force a disk-backed (mmap) matrix regardless of size.

    For explicit persistence use `save()`/`load()`; for automatic spill control use
    `set_memory_threshold()`.
    """
    if _is_scalar_0d(source):
        raise TypeError(
            "matrix(...) constructs from data; shape allocation uses zeros/ones/empty. "
            "Scalars/0D are not supported."
        )

    # NumPy arrays first: the common case (2.9 us per call when checked last, F-096).
    if isinstance(source, _np.ndarray):
        if source.ndim == 2:
            if dtype is None:
                return _matrix_api.Matrix(source, **kwargs)
            return _matrix_api.Matrix(source, dtype=dtype, **kwargs)
        if source.ndim == 1:
            return vector(source, dtype=dtype, **kwargs)
        raise TypeError("matrix(...) expects 1D or 2D input")

    # Already a matrix or vector (engine objects and the internal block / view / thunk
    # matrices): returned as they are.
    from ..blockmatrix import BlockMatrix
    from ..submatrix_view import SubmatrixView
    from ..thunks import ThunkBlock

    if isinstance(source, (_native.MatrixBase, _native.VectorBase, BlockMatrix, SubmatrixView, ThunkBlock)):
        if dtype is not None or kwargs:
            what = "vector" if isinstance(source, _native.VectorBase) else "matrix"
            raise TypeError(
                f"matrix(...) does not accept dtype/kwargs when source is already a {what}. "
                "Pass data instead."
            )
        return source

    if _is_sequence_like(source):
        if len(source) == 0:
            return vector(source, dtype=dtype, **kwargs)  # np.asarray([]): an empty float64 1-D array
        first = source[0]
        if _is_sequence_like(first):
            # Reject higher-rank nested sequences deterministically.
            if len(first) > 0 and _is_sequence_like(first[0]):
                raise TypeError("matrix(...) expects 1D or 2D input")

            # Phase F integration: disambiguate block-grid construction.
            # - All elements are matrices -> BlockMatrix
            # - No elements are matrices -> dense data constructor
            # - Mixed matrices and scalars -> error
            native_matrix_base = _native.MatrixBase

            def _is_matrix_obj(x: Any) -> bool:
                if native_matrix_base is not None and isinstance(x, native_matrix_base):
                    return True
                if isinstance(x, BlockMatrix):
                    return True
                if isinstance(x, SubmatrixView):
                    return True
                if isinstance(x, ThunkBlock):
                    return True
                return False

            any_matrix = False
            all_matrix = True
            for row in source:
                if not _is_sequence_like(row):
                    all_matrix = False
                    continue
                for item in row:
                    is_m = _is_matrix_obj(item)
                    any_matrix = any_matrix or is_m
                    all_matrix = all_matrix and is_m

            if any_matrix and not all_matrix:
                raise TypeError(
                    "matrix(...) 2D input mixes matrices and scalars; this is ambiguous. "
                    "Provide either all matrices (block grid) or all numeric scalars (dense data)."
                )

            if all_matrix and any_matrix:  # (vacuously all for [[]], which is a 1 x 0 matrix)
                if dtype is not None or kwargs:
                    raise TypeError("matrix(block_grid) does not accept dtype/kwargs")
                return BlockMatrix(source)

            if dtype is None:
                return _matrix_api.Matrix(source, **kwargs)
            return _matrix_api.Matrix(source, dtype=dtype, **kwargs)
        return vector(source, dtype=dtype, **kwargs)

    raise TypeError("matrix(...) expects 1D or 2D input")


def _allocate_like(shape: Any, kind: str, dtype: Any, kwargs: dict[str, Any]) -> Any:
    """A vector (int or 1-tuple shape) or matrix ((rows, cols)) of `dtype`; kind is "zeros",
    "ones" or "empty". New storage is zero (calloc'd RAM, or a freshly sized file), so only
    "ones" fills. `storage` / `max_in_ram_bytes` place it, as for `matrix`; other keywords raise."""
    kw = dict(kwargs)
    storage = kw.pop("storage", None)
    limit = kw.pop("max_in_ram_bytes", None)
    if kw:
        raise TypeError(f"{kind}() got unexpected keyword arguments: {sorted(kw)}")
    if not isinstance(shape, bool) and hasattr(shape, "__index__"):  # an int, np.int64, ...
        shape = (shape,)
    if not _is_sequence_like(shape):
        raise TypeError("shape must be an int or a tuple")
    shape = tuple(_operator.index(d) for d in shape)  # NumPy's sizes (a float is a TypeError)
    if len(shape) not in (1, 2):
        raise ValueError("shape must be 1D or 2D")
    out = _matrix_api.allocate(shape, dtype, storage=storage, max_in_ram_bytes=limit)
    if kind == "ones":
        out.fill(1)
    return out


def zeros(shape: Any, *, dtype: Any = "float64", **kwargs: Any) -> Any:
    """A vector (int shape) or matrix ((rows, cols) shape) filled with zeros.

    dtype defaults to float64, as in NumPy; pass dtype= for any other element type.
    """
    return _allocate_like(shape, "zeros", dtype if dtype is not None else "float64", kwargs)


def ones(shape: Any, *, dtype: Any = "float64", **kwargs: Any) -> Any:
    """A vector (int shape) or matrix ((rows, cols) shape) filled with ones.

    dtype defaults to float64, as in NumPy; pass dtype= for any other element type.
    """
    return _allocate_like(shape, "ones", dtype if dtype is not None else "float64", kwargs)


def empty(shape: Any, *, dtype: Any = "float64", **kwargs: Any) -> Any:
    """A vector (int shape) or matrix ((rows, cols) shape) without initializing the elements.

    dtype defaults to float64, as in NumPy; pass dtype= for any other element type.
    """
    return _allocate_like(shape, "empty", dtype if dtype is not None else "float64", kwargs)


def causal_matrix(source: Any, populate: bool = True, **kwargs: Any) -> Any:
    """Causal matrix: a strictly upper-triangular TriangularMatrix of dtype 'bool'.

    `source` is a size n (random with p=0.5 when populate=True, else empty) or 2-D data whose
    strict upper triangle is used.
    """
    return _factories.causal_matrix_factory(
        source,
        populate=populate,
        np_module=_np,
        TriangularMatrix=TriangularMatrix,
        native=_native,
        square_source=_square_source,
        kwargs=kwargs,
    )


causal_matrix.random = TriangularMatrix.random


def causet(
    *,
    n: int | None = None,
    density: float | None = None,
    spacetime=None,  # noqa: F811 (the public keyword; shadows the submodule inside this function only)
    seed: int | str | None = None,
    matrix=None,
) -> CausalSet:
    """A causal set: sprinkled (`n` or `density`, `spacetime`, `seed`) or from a causal matrix."""
    return CausalSet(n=n, density=density, spacetime=spacetime, seed=seed, matrix=matrix)


def asarray(a: Any, dtype: Any = None) -> Any:
    """A pycauset vector (1-D) or matrix (2-D) of an array-like, as NumPy's `asarray`: a pycauset
    object is returned as it is (no copy) when no other dtype is asked for; NumPy arrays, lists and
    tuples are imported (one import path with `matrix` / `vector`)."""
    if isinstance(a, (_native.MatrixBase, _native.VectorBase)) and (
        dtype is None or _matrix_api.dtype_or_raise(dtype) == a.dtype
    ):
        return a
    arr = _np.asarray(a)
    if arr.ndim not in (1, 2):
        raise ValueError(f"asarray: expected 1-D or 2-D input, got {arr.ndim}-D")
    return _matrix_api.from_array(arr, _matrix_api.dtype_or_raise(dtype))



def identity(x: Any, dtype: Any = "float64") -> Any:
    """Create an identity-like matrix of `dtype` (float64, as NumPy's `identity`).

    Accepted inputs:
    - int N (Python or NumPy): returns an N×N identity matrix.
    - sequence [rows, cols]: returns a rows×cols rectangular identity (ones on the diagonal, zeros elsewhere).
    - Matrix/Vector: returns an identity-like matrix sized to the input (matrix: rows×cols, vector: N×N).
    """
    def size(d: Any) -> Any:
        return None if isinstance(d, bool) or not hasattr(d, "__index__") else _operator.index(d)

    if size(x) is not None:
        return IdentityMatrix(size(x), dtype=dtype)
    if isinstance(x, _native.MatrixBase):
        return IdentityMatrix(x.rows(), x.cols(), dtype=dtype)
    if isinstance(x, _native.VectorBase):
        return IdentityMatrix(x.size, dtype=dtype)
    if _is_sequence_like(x) and len(x) == 2 and all(size(d) is not None for d in x):
        return IdentityMatrix(size(x[0]), size(x[1]), dtype=dtype)
    raise TypeError("identity(x) expects an int, [rows, cols], or a matrix/vector")


def _input_array(data: Any) -> Any:
    """`data` as a NumPy array for the structured constructors. Python values follow the
    matrix rules (Python ints are int32, F-103; np.asarray made them int64, review 3.8 C-11)."""
    if isinstance(data, (list, tuple)):
        flat: list[Any] = []

        def walk(x: Any) -> None:
            if isinstance(x, (list, tuple)):
                for y in x:
                    walk(y)
            else:
                flat.append(x)

        walk(data)
        inferred = _dtypes.infer_sequence_dtype(flat, np_module=_np)
        return _np.asarray(data, dtype=_matrix_api._NUMPY_DTYPE.get(inferred, "complex64"))
    return _np.asarray(data)


def _square_source(data: Any, *, name: str) -> Any:
    """The input of a structured constructor as an engine matrix: a PyCauset matrix as it is
    (no NumPy export, review 3.8 C-4), array-likes imported once (Python ints are int32)."""
    if isinstance(data, _native.MatrixBase):
        m = data
    elif isinstance(data, _native.VectorBase):
        raise ValueError(f"{name}() expects a 2D array, got 1D")
    else:
        if _ops._is_block(data):
            raise TypeError(f"{name}() takes a matrix, not a BlockMatrix (it is not densified implicitly)")
        arr = _input_array(data)
        if arr.ndim != 2:
            raise ValueError(f"{name}() expects a 2D array, got {arr.ndim}D")
        m = matrix(arr)
    if m.rows() != m.cols():
        raise ValueError(f"{name}() requires a square matrix, got shape {m.shape}")
    return m


def _validated(m: Any, structure: str, rtol: float | None, atol: float | None, what: str) -> Any:
    """`m` packed as `structure` after the engine's check (exact for integer and bool, NumPy's
    `isclose(rtol, atol)` for float and complex)."""
    r, a = (1e-5 if rtol is None else rtol), (1e-8 if atol is None else atol)
    if not _native._has_structure(m, structure, r, a):
        inexact = str(m.dtype).startswith(("float", "complex"))
        raise ValueError(f"{what} ({'within tolerance' if inexact else 'exactly'})")
    return _native._pack_as(m, structure)


def symmetric(data: Any, *, rtol: float | None = None, atol: float | None = None) -> Any:
    """A `SymmetricMatrix` (A == A.T, packed upper triangle) of the input's dtype.

    The input is validated in the engine: exactly for integer/bool, with NumPy's
    `isclose(rtol, atol)` element by element for float and complex input (only the upper
    triangle is stored). A complex symmetric matrix is not Hermitian; use `hermitian` for
    A == A.conj().T.
    """
    return _validated(_square_source(data, name="symmetric"), "symmetric", rtol, atol,
                      "symmetric() input is not symmetric: A != A.T")


def antisymmetric(data: Any, *, rtol: float | None = None, atol: float | None = None) -> Any:
    """An `AntiSymmetricMatrix` (A == -A.T, strict upper triangle stored) of the input's dtype.

    Signed integer, float and complex dtypes (unsigned and bool cannot negate: ValueError).
    Validated like `symmetric`; the diagonal must be zero.
    """
    return _validated(_square_source(data, name="antisymmetric"), "antisymmetric", rtol, atol,
                      "antisymmetric() input is not anti-symmetric: A != -A.T or a non-zero diagonal")


def hermitian(data: Any, *, rtol: float | None = None, atol: float | None = None) -> Any:
    """A `HermitianMatrix` (A == A.conj().T, packed upper triangle) of the input's complex dtype.

    Real input is promoted to the complex dtype of its precision (float16 / float32 to
    complex_float32, others to complex_float64, as NumPy's `astype(complex)` would not narrow);
    a real symmetric matrix is Hermitian, and `symmetric` gives a real packed type. Validated
    like `symmetric` (always within tolerance); the diagonal must be real.
    """
    m = _square_source(data, name="hermitian")
    dt = str(m.dtype)
    if not dt.startswith("complex"):
        m = _native._cast(m, "complex_float32" if dt in ("float16", "float32") else "complex_float64")
    r, a = (1e-5 if rtol is None else rtol), (1e-8 if atol is None else atol)
    if not _native._has_structure(m, "hermitian", r, a):
        raise ValueError("hermitian() input is not Hermitian: A != A.conj().T (within tolerance)")
    return _native._pack_as(m, "hermitian")


def diag(v: Any, k: int = 0) -> Any:
    """NumPy's ``diag``: a 1-D input (vector or array-like) gives a ``DiagonalMatrix`` with
    ``v`` on the diagonal, in its dtype (written straight onto the diagonal, no n x n array);
    a 2-D input gives its ``k``-th diagonal as a vector (``diagonal(v, k)``)."""
    if isinstance(v, _native.VectorBase):
        _diag_offset(k)
        return _native._diagonal_from_vector(v)
    if isinstance(v, _native.MatrixBase) or _ops._is_block(v):
        return diagonal(v, k)
    arr = _input_array(v)
    if arr.ndim == 1:
        _diag_offset(k)
        return _native._diagonal_from_vector(_native._asarray(arr))
    if arr.ndim == 2:
        return diagonal(matrix(arr), k)
    raise ValueError("Input must be 1- or 2-d.")  # NumPy's message


def _diag_offset(k: Any) -> None:
    # np.diag(v, k) with k != 0 is an (n + |k|)^2 matrix with v off the main diagonal: no
    # PyCauset class holds that (a DiagonalMatrix is the main diagonal).
    if int(k) != 0:
        raise TypeError(f"diag: k={k!r} is not supported for a 1-D input (a DiagonalMatrix holds the main diagonal)")


def diagonal(a: Any, offset: int = 0, axis1: int = 0, axis2: int = 1) -> Any:
    """NumPy's ``diagonal``: the elements ``a[i, i + offset]`` as a new vector of ``a``'s dtype
    (``offset`` > 0 above the main diagonal, < 0 below; empty past the corner). Every
    structure and view; computed by the engine (NumPy's result is a read-only view, this is a
    copy)."""
    if axis1 % 2 == axis2 % 2:
        raise ValueError("axis1 and axis2 cannot be the same")  # NumPy's message
    if isinstance(a, _native.VectorBase):
        raise ValueError("diag requires an array of at least two dimensions")  # NumPy's message
    if _ops._is_block(a):
        raise TypeError("diagonal() takes a matrix, not a BlockMatrix (it is not densified implicitly)")
    if not isinstance(a, _native.MatrixBase):
        arr = _input_array(a)
        if arr.ndim < 2:
            raise ValueError("diag requires an array of at least two dimensions")
        if arr.ndim != 2:
            raise ValueError(f"diagonal() expects a 2D array, got {arr.ndim}D")
        a = matrix(arr)
    if axis1 % 2 == 1:  # axis1=1, axis2=0: the diagonal of the transpose
        offset = -offset
    return _native._diagonal(a, int(offset))

