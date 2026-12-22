"""Constructors: matrix, vector, zeros / ones / empty, asarray, identity, the structured
constructors (symmetric, antisymmetric, hermitian), diag / diagonal, causal_matrix, causet."""
from __future__ import annotations

import array as _array
import operator as _operator
from typing import Any

import numpy as _np

from ...causet import CausalSet
from .. import coercion as _coercion
from .. import dtypes as _dtypes
from .. import matrix_api as _matrix_api
from ..context import native as _native
from ..warnings import PyCausetDTypeWarning, PyCausetWarning
from ..warnings import warn as _warn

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


_SCALAR_INPUT = ("array(...) / matrix(...) construct from data; shape allocation uses zeros/ones/empty. "
                 "Scalars/0D are not supported.")
_PY_NUMBERS = frozenset((bool, int, float, complex))


def _typed_buffer(source: Any) -> Any:
    """A memoryview, bytearray or array.array as the typed ndarray it holds, its dtype kept (read as
    Python values, an int8 memoryview would become int32, array('f') float64, and a uint64 one
    would overflow)."""
    if isinstance(source, (memoryview, bytearray, _array.array)):
        return _np.asarray(source)
    return source


def _placement(storage: Any, max_in_ram_bytes: Any) -> dict[str, Any]:
    """The placement keywords given (storage, max_in_ram_bytes), for the factories."""
    out: dict[str, Any] = {}
    if storage is not None:
        out["storage"] = storage
    if max_in_ram_bytes is not None:
        out["max_in_ram_bytes"] = max_in_ram_bytes
    return out


def vector(
    source: Any,
    dtype: Any = None,
    *,
    storage: Any = None,
    max_in_ram_bytes: int | None = None,
) -> Any:
    """A vector from 1-D data (NumPy's 1-D `np.array`).

    Parameters
    ----------
    source : sequence or numpy.ndarray
        1-D data: a list, a tuple, a NumPy array, or a PyCauset vector (returned as it is).
    dtype : str, type or None
        The element type (`"float64"`, `"int32"`, `float`, `int`, a NumPy dtype). Without it a NumPy
        array keeps its dtype and Python ints are int32 (NumPy: int64).
    storage : str or None
        `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM
        unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
    max_in_ram_bytes : int or None
        An object larger than this goes to a file.

    Returns
    -------
    DenseVector
        Of the dtype.

    Raises
    ------
    TypeError
        2-D or scalar input, an unknown dtype, or `dtype` / placement with a vector as input.
    ValueError
        A `storage` other than "ram" / "disk".
    OverflowError
        A Python int beyond 64 bits (NumPy's message).

    Examples
    --------
    import pycauset as pc

    v = pc.vector([1, 2, 3])                     # int32
    w = pc.vector([1 + 2j, 3 - 4j], dtype="complex_float32")
    assert v.dtype == "int32" and w.shape == (2,)

    See Also
    --------
    matrix : a matrix from 2-D data, or a block matrix from a grid
    array : a vector or matrix, by the data's dimension
    zeros : a new matrix or vector of zeros
    ones : a new matrix or vector of ones
    [[guides/Vector Guide.md|Vector Guide]]
    """
    kwargs = _placement(storage, None)
    if source is None:  # the wording of matrix(None), not "'NoneType' object is not iterable"
        raise TypeError("vector() expects 1-D input, got None")
    source = _typed_buffer(source)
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
    target = _matrix_api.dtype_or_raise(dtype)
    _matrix_api.check_storage(storage)
    if not isinstance(source, _np.ndarray):
        values = list(source)
        target = target or _dtypes.infer_sequence_dtype(values, np_module=_np)
        # (complex_float16 through complex128: rounded once to half by from_array.)
        wire = "complex128" if target == "complex_float16" else _matrix_api._NUMPY_DTYPE.get(target, "complex64")
        source = _np.array(values, dtype=wire)
        if source.ndim != 1:
            raise TypeError("vector(...) expects 1D input; use matrix(...) for 2D")
    return _matrix_api.from_array(source, target, storage=storage, max_in_ram_bytes=max_in_ram_bytes)


def matrix(source: Any, dtype: Any = None, *, storage: Any = None, max_in_ram_bytes: int | None = None) -> Any:
    """A matrix from 2-D data, or a block matrix from a grid of matrices.

    2-D data gives a `DenseMatrix`; bool data is stored as bits. A 2-D grid whose elements are
    all matrices gives a `BlockMatrix` (block rows share a height, block columns a width); a
    grid mixing matrices and numbers raises. 1-D data raises `TypeError`: a matrix has two
    dimensions (`vector` makes a vector, `array` follows the data's dimension as `np.array`
    does, and `[ [1, 2, 3] ]` is a 1 x 3 matrix).

    Parameters
    ----------
    source : sequence, numpy.ndarray or matrix
        Nested lists / tuples, a 2-D NumPy array, a grid of matrices, or a PyCauset matrix
        (returned as it is).
    dtype : str, type or None
        The element type. Without it a NumPy array keeps its dtype and Python ints are int32
        (NumPy: int64; DType System §3.2).
    storage : str or None
        `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM
        unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
    max_in_ram_bytes : int or None
        An object larger than this goes to a file.

    Returns
    -------
    DenseMatrix or BlockMatrix
        By the input.

    Raises
    ------
    TypeError
        Scalar, 1-D or 3-D input, a vector, a grid mixing matrices and numbers, a grid of NumPy
        arrays (make each block a PyCauset matrix), an unknown dtype, or `dtype` / placement with
        a matrix or a block grid as input.
    ValueError
        Rows of different lengths, or a `storage` other than "ram" / "disk".
    OverflowError
        A Python int beyond 64 bits (NumPy's message).

    Examples
    --------
    import pycauset as pc

    m = pc.matrix(((1, 2), (3, 4)))                  # int32
    f = pc.matrix(((1, 2), (3, 4)), dtype="float32")
    A = pc.matrix(((1.0, 0.0), (0.0, 1.0)))
    BM = pc.matrix(((A, A), (A, A)))                 # a 4 x 4 BlockMatrix
    assert BM.shape == (4, 4)

    See Also
    --------
    vector : a vector from 1-D data
    array : a vector or matrix, by the data's dimension
    zeros : a new matrix or vector of zeros
    symmetric : a SymmetricMatrix (half the storage)
    causal_matrix : a bit-packed strictly upper triangular matrix
    to_numpy : a NumPy array with the same values
    [[guides/Matrix Guide.md|Matrix Guide]]
    """
    out = array(source, dtype, storage=storage, max_in_ram_bytes=max_in_ram_bytes)
    if isinstance(out, _native.VectorBase):
        raise TypeError(
            "matrix(...) takes 2-D data and got 1-D: use pycauset.vector for a vector, pycauset.array to "
            "follow the data's dimension, or [[...]] for a matrix of one row")
    return out


def _refuse_sparse(source: Any) -> None:
    """A SciPy sparse matrix, refused with the way to pass it (it iterates as 1 x n rows, and
    failed with "expects 1-D or 2-D input" or a 0-D object array)."""
    if type(source).__module__.startswith("scipy.sparse"):
        raise TypeError(
            f"a SciPy sparse matrix ({type(source).__name__}, {source.shape[0]} x {source.shape[1]}) is not "
            "read directly: PyCauset has no sparse class, so pass its dense values, S.toarray() "
            "(networkx: nx.to_numpy_array(G))")


def array(source: Any, dtype: Any = None, *, storage: Any = None, max_in_ram_bytes: int | None = None) -> Any:
    """A vector from 1-D data or a matrix from 2-D data (NumPy's `np.array`).

    The general constructor: 1-D data gives a `DenseVector` (as `vector`), 2-D data a
    `DenseMatrix` (as `matrix`); bool data is stored as bits. A 2-D grid whose elements are all
    matrices gives a `BlockMatrix`. PyCauset has no arrays of other dimensions.

    Parameters
    ----------
    source : sequence, numpy.ndarray or matrix
        Nested lists / tuples, a NumPy array, a grid of matrices, or a PyCauset matrix or vector
        (returned as it is).
    dtype : str, type or None
        The element type. Without it a NumPy array keeps its dtype and Python ints are int32
        (NumPy: int64; DType System §3.2).
    storage : str or None
        `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM
        unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
    max_in_ram_bytes : int or None
        An object larger than this goes to a file.

    Returns
    -------
    DenseMatrix, DenseVector or BlockMatrix
        By the input.

    Raises
    ------
    TypeError
        Scalar or 3-D input, a grid mixing matrices and numbers, a grid of NumPy arrays (make
        each block a PyCauset matrix), an unknown dtype, or `dtype` / placement with a matrix or a
        block grid as input.
    ValueError
        Rows of different lengths, or a `storage` other than "ram" / "disk".
    OverflowError
        A Python int beyond 64 bits (NumPy's message).

    Examples
    --------
    import pycauset as pc

    v = pc.array([1.0, 2.0, 3.0])                    # a vector
    m = pc.array([ [1, 2], [3, 4] ], dtype="float32")  # a matrix
    assert v.shape == (3,) and m.shape == (2, 2)

    See Also
    --------
    asarray : the same, under NumPy's asarray name
    matrix : a matrix from 2-D data, or a block matrix from a grid
    vector : a vector from 1-D data
    to_numpy : a NumPy array with the same values
    [[guides/Numpy Integration.md|Numpy Integration]]
    """
    kwargs = _placement(storage, max_in_ram_bytes)
    # NumPy arrays first: the common case (2.9 us per call when checked last).
    if not isinstance(source, _np.ndarray):
        if _is_scalar_0d(source):
            raise TypeError(_SCALAR_INPUT)
        _refuse_sparse(source)
        source = _typed_buffer(source)
    if isinstance(source, _np.ndarray):
        if source.ndim == 0:
            raise TypeError(_SCALAR_INPUT)
        if source.ndim == 2:
            if dtype is None:
                return _matrix_api.Matrix(source, **kwargs)
            return _matrix_api.Matrix(source, dtype=dtype, **kwargs)
        if source.ndim == 1:
            return vector(source, dtype=dtype, **kwargs)
        raise TypeError("array(...) expects 1-D or 2-D input")

    # Already a matrix or vector (a block matrix too): returned as it is.
    if isinstance(source, (_native.MatrixBase, _native.VectorBase)):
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
        # Rows given as 1-D arrays or vectors: NumPy's np.array(rows) (its dtype).
        # Other row sequences (range) as lists.
        if isinstance(first, (_np.ndarray, _native.VectorBase)) or (
                _is_sequence_like(first) and any(isinstance(r, (_np.ndarray, _native.VectorBase)) for r in source)):
            rows = [_np.asarray(r).reshape(-1) if isinstance(r, _native.VectorBase) else r for r in source]
            if any(isinstance(r, _np.ndarray) and r.ndim != 1 for r in rows):
                raise TypeError("array(...) expects 1-D or 2-D input")
            return array(_np.asarray(rows), dtype, **kwargs)
        if _is_sequence_like(first):
            # Reject higher-rank nested sequences deterministically.
            if len(first) > 0 and _is_sequence_like(first[0]):
                raise TypeError("array(...) expects 1-D or 2-D input")
            if not all(isinstance(r, (list, tuple)) for r in source):
                source = [list(r) if _is_sequence_like(r) else r for r in source]
            # Rows of plain Python numbers: one pass over their types, then NumPy's import in the
            # dtype the rules give (bool; any complex: complex128; ints: int32; else float64). A
            # check per element makes a 3000 x 3000 list 10-14x NumPy's np.array.
            kinds = {type(v) for r in source if type(r) in (list, tuple) for v in r}
            if kinds and kinds <= _PY_NUMBERS and all(type(r) in (list, tuple) for r in source) and \
                    len({len(r) for r in source}) == 1:
                name = _matrix_api.dtype_or_raise(dtype) if dtype is not None else (
                    "bool" if kinds == {bool} else "complex_float64" if complex in kinds
                    else _dtypes.python_int_dtype(min(map(min, source)), max(map(max, source)))
                    if kinds <= {int, bool} else "float64")
                if name in _matrix_api._NUMPY_DTYPE:
                    return _matrix_api.Matrix(_np.array(source, dtype=_matrix_api._NUMPY_DTYPE[name]), dtype=name,
                                              **kwargs)

            # Block-grid construction:
            # - All elements are matrices -> BlockMatrix
            # - Matrices and the scalar 0 -> BlockMatrix, each 0 a zero block of its block row's
            #   height and block column's width (no storage; products skip it)
            # - No elements are matrices -> dense data constructor
            # - Mixed matrices and other scalars -> error
            def _is_matrix_obj(x: Any) -> bool:
                return isinstance(x, _native.MatrixBase)

            any_matrix = False
            all_matrix = True
            for row in source:
                if not _is_sequence_like(row):
                    all_matrix = False
                    continue
                for item in row:
                    if isinstance(item, _np.ndarray) and item.ndim > 0:
                        # An array as an element: NumPy's "cannot reshape" or "inhomogeneous
                        # shape" (blocks of NumPy arrays), or "mixes matrices and scalars".
                        if item.ndim == 2:
                            raise TypeError(
                                "matrix(...): a grid of NumPy arrays is not a block grid; make each "
                                "block a PyCauset matrix (pc.matrix(a)) for a BlockMatrix, or "
                                "assemble one dense matrix with np.block")
                        raise TypeError("array(...) expects 1-D or 2-D input")
                    is_m = _is_matrix_obj(item)
                    any_matrix = any_matrix or is_m
                    all_matrix = all_matrix and is_m

            if any_matrix and not all_matrix and _zeros_and_matrices(source, _is_matrix_obj):
                if dtype is not None or kwargs:
                    raise TypeError("matrix(block_grid) does not accept dtype/kwargs")
                return _native.BlockMatrix(_with_zero_blocks(source, _is_matrix_obj))

            if any_matrix and not all_matrix:
                raise TypeError(
                    "matrix(...) 2D input mixes matrices and scalars; this is ambiguous. "
                    "Provide either all matrices (block grid) or all numeric scalars (dense data)."
                )

            if all_matrix and any_matrix:  # (vacuously all for [ [] ], which is a 1 x 0 matrix)
                if dtype is not None or kwargs:
                    raise TypeError("matrix(block_grid) does not accept dtype/kwargs")
                return _native.BlockMatrix([list(row) for row in source])

            if dtype is None:
                return _matrix_api.Matrix(source, **kwargs)
            return _matrix_api.Matrix(source, dtype=dtype, **kwargs)
        return vector(source, dtype=dtype, **kwargs)

    raise TypeError("array(...) expects 1-D or 2-D input")


def _zeros_and_matrices(source: Any, is_matrix: Any) -> bool:
    """Whether every element of a 2-D grid is a matrix or the number 0 (not False)."""
    def zero(x: Any) -> bool:
        return not isinstance(x, (bool, _np.bool_)) and isinstance(x, (int, float, _np.integer, _np.floating)) and x == 0
    return all(_is_sequence_like(row) and all(is_matrix(x) or zero(x) for x in row) for row in source)


def _with_zero_blocks(source: Any, is_matrix: Any) -> list[list[Any]]:
    """The grid with each 0 a zero block, sized by the matrices in its block row and column."""
    rows = [list(r) for r in source]
    if len({len(r) for r in rows}) != 1:
        raise ValueError("matrix(block_grid): every block row needs the same number of blocks")
    heights = [next((x.shape[0] for x in r if is_matrix(x)), None) for r in rows]
    widths = [next((r[j].shape[1] for r in rows if is_matrix(r[j])), None) for j in range(len(rows[0]))]
    if None in heights or None in widths:
        raise ValueError("matrix(block_grid): a 0 block takes its size from the matrices in its block row and "
                         "block column; give each block row and column at least one matrix")
    return [[x if is_matrix(x) else _native._zero_block(heights[i], widths[j]) for j, x in enumerate(r)]
            for i, r in enumerate(rows)]


def _allocate_like(shape: Any, kind: str, dtype: Any, kwargs: dict[str, Any]) -> Any:
    """A vector (int or 1-tuple shape) or matrix ((rows, cols)) of `dtype`; kind is "zeros",
    "ones" or "empty". New storage is zero (calloc'd RAM, or a freshly sized file), so only
    "ones" fills. `storage` / `max_in_ram_bytes` place it, as for `matrix`; other keywords raise."""
    kw = dict(kwargs)
    storage = kw.pop("storage", None)
    limit = kw.pop("max_in_ram_bytes", None)
    if kw:
        raise TypeError(f"{kind}() got unexpected keyword arguments: {sorted(kw)}")
    if not isinstance(shape, bool) and (hasattr(shape, "__index__") or isinstance(shape, (float, _np.floating))):
        shape = (shape,)  # an int, np.int64, a float holding one (1e3)
    if not _is_sequence_like(shape):
        raise TypeError("shape must be an int or a tuple")
    shape = tuple(_coercion.dimension(_coercion.as_count(d, "shape")) for d in shape)
    if len(shape) not in (1, 2):
        raise ValueError("shape must be 1D or 2D")
    out = _matrix_api.allocate(shape, dtype, storage=storage, max_in_ram_bytes=limit)
    if kind == "ones":
        out.fill(1)
    return out


def zeros(shape: Any, *, dtype: Any = "float64", storage: Any = None, max_in_ram_bytes: int | None = None) -> Any:
    """A new vector (`shape` an int) or dense matrix (`shape` a pair) filled with zeros.

    Parameters
    ----------
    shape : int or tuple
        `n` for a vector, `(rows, cols)` for a matrix (integers; a float with a whole value such
        as `2.0` is taken as one, other values raise).
    dtype : str or type
        The element type, float64 as in NumPy: every PyCauset dtype (`"bool"`, `"int8"` ...
        `"uint64"`, `"float16"` ... `"float64"`, `"complex_float16"` ... `"complex_float64"`), and
        Python `int`, `float`, `bool` or NumPy dtypes.
    storage : str or None
        `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM
        unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
    max_in_ram_bytes : int or None
        An object larger than this goes to a file.

    Returns
    -------
    DenseVector or DenseMatrix
        Of the dtype.

    Raises
    ------
    TypeError
        A shape that is not an int or a tuple of ints, or an unknown dtype.
    ValueError
        A shape of 3 or more dimensions, or an unknown `storage`.

    Examples
    --------
    import pycauset as pc

    print(pc.zeros((2, 3)))                   # float64 by default
    # [ [0. 0. 0.]
    #   [0. 0. 0.]]
    # a vector
    print(pc.zeros(4, dtype="int16"))  # [0 0 0 0]
    # bit-packed
    print(pc.zeros((2, 2), dtype="bool").dtype)  # bool

    See Also
    --------
    ones : a new matrix or vector of ones
    empty : a new matrix or vector, elements not set
    identity : an identity matrix (no stored elements)
    matrix : a matrix from 2-D data, or a block matrix from a grid
    vector : a vector from 1-D data
    """
    return _allocate_like(shape, "zeros", dtype if dtype is not None else "float64",
                          _placement(storage, max_in_ram_bytes))


def ones(shape: Any, *, dtype: Any = "float64", storage: Any = None, max_in_ram_bytes: int | None = None) -> Any:
    """A new vector (`shape` an int) or dense matrix (`shape` a pair) filled with ones.

    Parameters
    ----------
    shape : int or tuple
        `n` for a vector, `(rows, cols)` for a matrix (integers; a float with a whole value such
        as `2.0` is taken as one, other values raise).
    dtype : str or type
        The element type, float64 as in NumPy: every PyCauset dtype (`"bool"`, `"int8"` ...
        `"uint64"`, `"float16"` ... `"float64"`, `"complex_float16"` ... `"complex_float64"`), and
        Python `int`, `float`, `bool` or NumPy dtypes.
    storage : str or None
        `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM
        unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
    max_in_ram_bytes : int or None
        An object larger than this goes to a file.

    Returns
    -------
    DenseVector or DenseMatrix
        Of the dtype.

    Raises
    ------
    TypeError
        A shape that is not an int or a tuple of ints, or an unknown dtype.
    ValueError
        A shape of 3 or more dimensions, or an unknown `storage`.

    Examples
    --------
    import pycauset as pc

    print(pc.ones((2, 3), dtype="int8"))
    # [ [1 1 1]
    #   [1 1 1]]
    print(pc.ones(3))  # [1. 1. 1.]

    See Also
    --------
    zeros : a new matrix or vector of zeros
    empty : a new matrix or vector, elements not set
    identity : an identity matrix (no stored elements)
    matrix : a matrix from 2-D data, or a block matrix from a grid
    """
    return _allocate_like(shape, "ones", dtype if dtype is not None else "float64",
                          _placement(storage, max_in_ram_bytes))


def empty(shape: Any, *, dtype: Any = "float64", storage: Any = None, max_in_ram_bytes: int | None = None) -> Any:
    """A new vector (`shape` an int) or dense matrix (`shape` a pair), its elements not set.

    New storage is zeroed, so the elements are 0 (NumPy leaves them undefined).

    Parameters
    ----------
    shape : int or tuple
        `n` for a vector, `(rows, cols)` for a matrix (integers; a float with a whole value such
        as `2.0` is taken as one, other values raise).
    dtype : str or type
        The element type, float64 as in NumPy: every PyCauset dtype (`"bool"`, `"int8"` ...
        `"uint64"`, `"float16"` ... `"float64"`, `"complex_float16"` ... `"complex_float64"`), and
        Python `int`, `float`, `bool` or NumPy dtypes.
    storage : str or None
        `"disk"` puts the object in a file whatever its size; `"ram"` (the default) keeps it in RAM
        unless the memory budget has no room for it (`set_memory_limit`, `set_memory_reserve`).
    max_in_ram_bytes : int or None
        An object larger than this goes to a file.

    Returns
    -------
    DenseVector or DenseMatrix
        Of the dtype.

    Raises
    ------
    TypeError
        A shape that is not an int or a tuple of ints, or an unknown dtype.
    ValueError
        A shape of 3 or more dimensions, or an unknown `storage`.

    Examples
    --------
    import pycauset as pc

    M = pc.empty((2, 3), dtype="int16")   # elements not set: fill them before reading
    M.fill(7)
    print(M)
    # [ [7 7 7]
    #   [7 7 7]]
    # an int gives a vector
    print(pc.empty(4).shape)  # (4,)

    See Also
    --------
    zeros : a new matrix or vector of zeros
    ones : a new matrix or vector of ones
    matrix : a matrix from 2-D data, or a block matrix from a grid
    """
    return _allocate_like(shape, "empty", dtype if dtype is not None else "float64",
                          _placement(storage, max_in_ram_bytes))


def causal_matrix(source: Any, populate: bool = True, *, seed: int | None = None) -> Any:
    """A causal matrix: a strictly upper triangular `TriangularMatrix` of dtype bool (bit-packed).

    Parameters
    ----------
    source : int or 2-D data
        A size `n`, or square data (a PyCauset matrix, a NumPy array, nested lists) whose strict
        upper triangle is the relation (non-zero is related). Data is checked in the engine: a
        warning names values other than 0 / 1 and non-zero values on or below the diagonal
        (dropped).
    populate : bool
        With a size: True fills each relation with probability 0.5, False leaves the matrix
        empty. Ignored for data. The random fill is not transitively closed, so it is not a
        partial order (`pc.causet(matrix=...)` refuses it): for a random causal set use
        `spacetime.sprinkle(n)` or `pycauset.synthetic.transitive_percolation`.
    seed : int, str or None
        The random fill's seed (with a size and `populate=True`): an integer 0 .. 2**64 - 1, or a
        string, hashed to one as `causet` does.

    Returns
    -------
    TriangularMatrix
        Of dtype bool, strictly upper triangular.

    Raises
    ------
    TypeError
        `seed` with data or with `populate=False`, a seed not an integer or a string, or a size
        that is not an integer.
    ValueError
        An integer seed outside 0 .. 2**64 - 1, a negative size, or data that is not a square
        2-D array.

    Examples
    --------
    import pycauset as pc

    C = pc.causal_matrix(1000, seed=1)
    E = pc.causal_matrix(1000, populate=False)
    D = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
    assert D[0, 2] and not D[2, 0]

    See Also
    --------
    causet : a causal set, sprinkled or from a causal matrix
    matmul : C @ C counts the chains of length 2
    bitwise_and : element-wise AND
    sum : the sum of all elements, or along an axis
    compute_k : K = C (aI + C)^-1 without forming the inverse
    [[guides/Causal Sets.md|Causal Sets]]
    """
    if seed is not None and not populate:
        raise TypeError("causal_matrix: seed applies to a random fill (populate=True)")
    if seed is not None:  # causet's rule: pybind11's signature dump for -1, 2**64, 1.0, "a"; True as 1
        from ...causet import _check_seed, _resolve_seed

        seed = _resolve_seed(_check_seed(seed))
    kwargs = {} if seed is None else {"seed": seed}
    # A size: an integer (Python or NumPy) or a float holding one (1e3; 4.5 raises).
    if not isinstance(source, (bool, _np.bool_)) and isinstance(source, (int, float, _np.integer, _np.floating)):
        n = _coercion.dimension(_coercion.as_count(source, "causal_matrix(n): the size"))
        if populate:
            return TriangularMatrix.random(n, p=0.5, **kwargs)
        return TriangularMatrix(n, dtype="bool", **kwargs)

    # 2-D data (NumPy arrays, nested lists, PyCauset matrices): its strict upper triangle,
    # checked and packed in the engine (no NumPy export of PyCauset input).
    if kwargs:
        raise TypeError(f"causal_matrix(data): unexpected keyword arguments {sorted(kwargs)} (they apply to a size)")
    try:
        m = _square_source(source, name="causal_matrix")
    except ValueError:
        raise ValueError("causal_matrix: data must be a square 2-D array") from None
    nonbinary, lower = _native._causal_input_check(m)
    if nonbinary and m.dtype != "bool":
        _warn("Input data contains non-binary values. They will be converted to boolean (True/False).",
              PyCausetDTypeWarning)
    if lower:
        _warn("Input data contains non-zero values in the lower triangle or diagonal. "
              "A causal matrix is strictly upper triangular; these values will be ignored.", PyCausetWarning)
    bits = m if m.dtype == "bool" else (m != 0)
    return _native._pack_as(bits, "triangular", False)


causal_matrix.random = TriangularMatrix.random


def pauli_jordan(c: Any, d: int | None = None, density: float | None = None) -> Any:
    """The Pauli-Jordan matrix iΔ = i (K_R - K_A) of a causal set (Pauli-Jordan guide).

    The commutator of a free massless scalar field on the set; its eigendecomposition gives the
    Sorkin-Johnston vacuum. The retarded propagator K_R is (1/2) C in 2 dimensions and
    √ρ / (2π√6) L in 4 (S. Johnston, 2008 and 2009; C the causal matrix, L the link matrix, ρ the
    sprinkling density), K_A = K_R^T. The result is a lazy complex128 view over the bits of C (2D)
    or L (4D): building it costs nothing, its products with vectors run on the bits, and the
    eigensolvers take it as it is: `eigvalsh(iD)` / `eigh(iD)` for every eigenpair (in RAM), and
    `eigvalsh(iD, k=10)` / `eigh(iD, k=10)` for the 10 of largest magnitude, out of core (the
    bits are read through products only). (`eigvals_arnoldi`, `eigvals_skew` and `eig_skew` take
    it too and return `1j` times their values for the real `Δ`: a pair -λ first.)

    Parameters
    ----------
    c : CausalSet or causal matrix
        The causal set, or its causal matrix: a strictly upper triangular bool `TriangularMatrix`
        (time-ordered), as `c.C` and `pc.causal_matrix(data)` give.
    d : int, optional
        The spacetime dimension, 2 or 4. Default: the set's spacetime's (2 for a bare matrix).
    density : float, optional
        ρ for d = 4 (unused for d = 2), positive and finite. Default: a sprinkled set's `density`; required for a
        bare matrix and for a set built from a matrix (it has no density of its own).

    Returns
    -------
    AntiSymmetricMatrix
        iΔ, complex128: `0.5j * (C - C.T)` in 2D, `1j * a * (L - L.T)` with
        `a = sqrt(density) / (2 pi sqrt(6))` in 4D.

    Raises
    ------
    TypeError
        `c` is neither a CausalSet nor a causal matrix (a dense or float matrix, a transposed or
        diagonal triangle, a NumPy array), or `density` is not a real number.
    ValueError
        For another dimension (the massless propagator is known in 2 and 4), d = 4 without a
        density, or a density that is not positive and finite.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(200, seed=1)
    iD = pc.pauli_jordan(c)
    C = np.asarray(c.C).astype(int)    # NumPy has no bool subtraction
    assert np.allclose(np.asarray(iD), 0.5j * (C - C.T))
    w, V = pc.eigh(iD, k=4)            # the 4 eigenpairs of largest magnitude: l1, -l1, l2, -l2

    See Also
    --------
    causet : a causal set, sprinkled or from a causal matrix
    eigh : eigenpairs of a symmetric or Hermitian matrix
    eigvalsh : eigenvalues of a symmetric or Hermitian matrix
    eigvals_skew : the k largest eigenvalues of a skew-symmetric matrix
    compute_k : K = C (aI + C)^-1 without forming the inverse
    [[guides/Pauli-Jordan.md|Pauli-Jordan]]
    """
    if isinstance(c, CausalSet):
        return c.pauli_jordan(d=d, density=density)
    # A causal matrix only: any other matrix was taken as one without a word (its non-zeros read as
    # relations, a float matrix's values dropped).
    if not (isinstance(c, _native.TriangularMatrix) and c.dtype == "bool" and not c.is_transposed()
            and not c.has_diagonal):
        what = type(c).__name__ if not isinstance(c, _native.MatrixBase) else f"a {c.dtype} {type(c).__name__}"
        raise TypeError(f"pauli_jordan: a CausalSet or its causal matrix (a strictly upper bool TriangularMatrix, "
                        f"as c.C or pc.causal_matrix(data) give), not {what}")
    return _pauli_jordan_of(c, 2 if d is None else d, density, lambda: CausalSet(matrix=c, validate=False).links())


def _pauli_jordan_of(C: Any, d: int, density: float | None, links: Any) -> Any:
    if d == 2:
        if density is not None:  # the 2D form has no density
            raise ValueError("pauli_jordan: density applies to d = 4; the 2D iD = (i/2)(C - C^T) has none")
        return 0.5j * (C - C.T)
    if d == 4:
        if density is None:
            raise ValueError("pauli_jordan: d = 4 needs the sprinkling density (density=...)")
        if isinstance(density, bool) or not isinstance(density, (int, float, _np.integer, _np.floating)):
            raise TypeError(f"pauli_jordan: density must be a real number, not {type(density).__name__}")
        if not 0 < float(density) < float("inf"):  # a negative one gave an all-nan matrix
            raise ValueError(f"pauli_jordan: density must be positive and finite, got {density!r}")
        a = float(_np.sqrt(density) / (2 * _np.pi * _np.sqrt(6)))
        L = links()
        return 1j * a * (L - L.T)
    raise ValueError(f"pauli_jordan: the massless retarded propagator is known in 2 and 4 dimensions, not {d}; "
                     "build iΔ = i (K_R - K_R.T) from your own K_R")


def causet(
    order: Any = None,
    *,
    matrix=None,
    spacetime=None,  # noqa: F811 (the public keyword; shadows the submodule inside this function only)
    validate: bool = True,
    labels=None,
) -> CausalSet:
    """A causal set built from a causal matrix or a poset string.

    The same as `pycauset.CausalSet(...)`. `pc.causet(C)` builds the set from a causal matrix `C`
    (the same as `matrix=C`), and `pc.causet("a < b, b < c")` from relations written by hand (a
    poset string; the rules are in Notes). A sprinkled set is made by its spacetime:
    `pc.spacetime.MinkowskiDiamond(4).sprinkle(n, seed=1)`.

    Parameters
    ----------
    order : causal matrix or str
        A causal matrix (see `matrix`), or a poset string (Notes: a string with at least one
        relation symbol), which sets the order and the labels.
    matrix : causal matrix or None
        The order as a causal matrix: a square PyCauset matrix or 2-D array (NumPy, nested
        lists) of 0 and 1, 1 where element i precedes element j. It must be naturally
        labelled: relations above the diagonal only (`natural_labelling` relabels one that is
        not). PyCauset uses the strict relation (x < y): set diagonal entries (the reflexive
        x <= x) are dropped with a `PyCausetWarning`.
    spacetime : a region from pycauset.spacetime, or None
        Only recorded (`c.spacetime`, and the dimension `pauli_jordan` takes by default): the
        set has no coordinates. The 2-D causal diamond by default.
    validate : bool
        Check that the matrix is a strict partial order (reflexive-free, antisymmetric,
        transitive; O(n^3) bit operations). False trusts it: on a matrix that is not an order
        the results are not defined (`longest_chain` and `layers` assume transitivity and can
        return a chain `is_chain` rejects; `links` raises ValueError).
    labels : sequence of int or str, or None
        With a matrix: the elements' labels by index (n distinct integers or n distinct
        strings), kept as `c.labels`; for example the labels `natural_labelling` returns.
        `range(n)` by default.

    Returns
    -------
    CausalSet
        The causal set.

    Raises
    ------
    TypeError
        An integer for `order` (a sprinkle is `spacetime.sprinkle(n)`), `spacetime` of another
        type, `matrix` not 2-D data.
    ValueError
        No order, the order given twice, a `matrix` that is not square or has values other than
        0 / 1, relations below the diagonal, or one that is not a partial order (transitive:
        every relation of a relation's relation). A poset string with a claim that is not
        `A < B` (an empty claim, a missing name), with a cycle (`a < b, b < a` or `a < a`: the
        message names it), or given with `labels`.

    Notes
    -----
    A poset string writes a causal set by hand, one relation at a time, such as
    `"a < b, b < c, a < d"` (the guide "Causal Sets from a Poset" has examples). The rules:

    1. A claim is `A < B`, `A > B` or `A = B`: `A` and `B` name elements (any text without a
       comma or a relation symbol; a name means the same element everywhere in the string).
    2. A claim can be a chain, `A < B < C ...`: each pair of neighbours is a relation.
    3. Commas separate claims.
    4. Spaces are ignored.
    5. Elements are numbered in the order their names first appear.
    6. If every name is an integer, the integers are the indices, counted from 0: `"1 < 3"`
       has 4 elements, and 0 and 2 have no relations.
    7. `A = B` makes them one element, named by the one that appears first (or the lower
       number).
    8. The relation is strict: PyCauset uses `x < y` everywhere, and the causal matrix has a
       zero diagonal. `<=`, `>=`, `≤` and `≥` are read as `<` and `>`, with a
       `PyCausetWarning` saying so.
    9. The relations that follow are added (`a < b, b < c` gives `a < c` too). A cycle
       (`a < b, b < a`, or `a < a`) raises `ValueError`.

    The set is relabelled naturally (earlier elements first, the order of appearance kept where
    the relations allow it), and `c.labels[k]` is the name of the element at index `k`: a string,
    or, for integer names, the integer (`range(n)` when the integers are already a natural
    labelling). To name an element with no relations, write `x = x`. The string is read into an
    n x n array first, so it is meant for sets of up to some thousands of elements.

    Examples
    --------
    import pycauset as pc

    # From a causal matrix: 0 < 1 < 2 and 0 < 3 (the strict relation: a zero diagonal)
    d = pc.causet([ [0, 1, 1, 1],
                    [0, 0, 1, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0] ])
    assert pc.sum(d.C) == 4

    # From a poset string: the relations that follow (a < c) are added
    p = pc.causet("a < b, b < c, a < d")
    assert list(p.labels) == ["a", "b", "c", "d"] and pc.sum(p.C) == 4

    See Also
    --------
    causal_matrix : a bit-packed strictly upper triangular matrix
    pauli_jordan : the Pauli-Jordan matrix of a causal set
    plot : a causal set's Hasse diagram
    save : write a .pycauset file
    [[guides/Causal Sets.md|Causal Sets]]
    [[guides/Causal Sets from a Poset.md|Causal Sets from a Poset]]
    """
    return CausalSet(order, matrix=matrix, spacetime=spacetime, validate=validate, labels=labels)


def natural_labelling(matrix: Any) -> tuple[Any, Any]:
    """A causal matrix in natural labelling, and the labels that take it there.

    A causal set's elements are labelled so that `i < j` whenever element `i` precedes element
    `j` (natural labelling): its causal matrix has relations above the diagonal only. This
    relabels any order to that form, for `pc.causet`, which takes naturally labelled matrices.

    Parameters
    ----------
    matrix : square matrix or 2-D array of 0 / 1
        An order in any labelling: 1 where element i precedes element j, as `pc.causet` takes
        it (a PyCauset matrix, a NumPy array, nested lists). Set diagonal entries are dropped
        with a `PyCausetWarning` (the strict relation).

    Returns
    -------
    (TriangularMatrix, numpy.ndarray)
        `C`, the causal matrix relabelled (a strictly upper triangular bool matrix), and
        `labels`, int64: `labels[k]` is the index in `matrix` of the element at index `k` of `C`,
        so `C[a, b] == matrix[labels[a], labels[b]]`. Among the elements free to come next the
        one with the smallest index comes first: a matrix already in natural labelling comes
        back unchanged, with `labels = 0 .. n - 1`.

    Raises
    ------
    ValueError
        The relation has a cycle (the message names it): it is not an order, and no labelling
        is natural. Transitivity is not checked here; `pc.causet` checks it.

    Notes
    -----
    O(n^2 / 64 + r) for r relations: one pass over the matrix's bits to count each element's
    predecessors, then a topological sort (Kahn's algorithm) and one pass to write the result.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    # 2 < 0 < 1: element 2 comes first
    M = np.array([ [0, 1, 0],
                   [0, 0, 0],
                   [1, 1, 0] ])
    C, labels = pc.natural_labelling(M)
    assert labels.tolist() == [2, 0, 1]
    c = pc.causet(C, labels=labels)
    assert c.future(0).tolist() == [1, 2] and c.labels.tolist() == [2, 0, 1]

    See Also
    --------
    causet : a causal set from a naturally labelled matrix
    causal_matrix : a bit-packed strictly upper triangular matrix
    [[guides/Causal Sets.md|Causal Sets]]
    """
    from ...causet import _order_bits

    B = _order_bits(matrix, "natural_labelling")
    C, labels = _native._natural_labelling(B)
    labels.flags.writeable = False
    return C, labels



def asarray(a: Any, dtype: Any = None) -> Any:
    """A PyCauset vector (1-D input) or matrix (2-D input), as NumPy's `asarray`.

    A PyCauset object is returned as it is (no copy) unless another dtype is asked for; NumPy
    arrays, lists and tuples are imported as `np.asarray` reads them (any byte order and
    strides). Python ints therefore become int64, as in NumPy, where `matrix` / `vector` give
    int32 (`pc.asarray([1, 2])` is int64, `pc.vector([1, 2])` int32); so do lists passed to
    functions that import them this way (`matmul`, `materialize`, `norm`, ...).

    Parameters
    ----------
    a : array-like
        A PyCauset object, a NumPy array, or nested lists / tuples; 1-D or 2-D.
    dtype : str, type or None
        The result's dtype (default: the input's).

    Returns
    -------
    DenseVector or matrix
        By the input (a NumPy array of dtype bool gives a bit-packed matrix).

    Raises
    ------
    ValueError
        Input that is not 1-D or 2-D.
    TypeError
        A dtype PyCauset does not store.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    M = pc.asarray(np.arange(6).reshape(2, 3))
    assert type(M).__name__ == "DenseMatrix" and M.dtype == "int64"
    assert pc.asarray(M) is M

    See Also
    --------
    array : the general constructor, with placement keywords
    matrix : a matrix from 2-D data, or a block matrix from a grid
    to_numpy : a NumPy array with the same values
    [[guides/Numpy Integration.md|Numpy Integration]]
    """
    if isinstance(a, (_native.MatrixBase, _native.VectorBase)) and (
        dtype is None or _matrix_api.dtype_or_raise(dtype) == a.dtype
    ):
        return a
    target = _matrix_api.dtype_or_raise(dtype)
    _refuse_sparse(a)
    if isinstance(a, (list, tuple)) and target in _matrix_api._NUMPY_DTYPE:
        # Python values into the dtype as NumPy puts them: 300 into int8, nan into an integer or a
        # complex into a float raise, not wrapped or cast silently. An array's
        # values convert as its astype does.
        arr = _np.asarray(a, dtype=_matrix_api._NUMPY_DTYPE[target])
    else:
        arr = _np.asarray(a)
    if arr.ndim not in (1, 2):
        raise ValueError(f"asarray: expected 1-D or 2-D input, got {arr.ndim}-D")
    return _matrix_api.from_array(arr, target)



def identity(x: Any, dtype: Any = "float64") -> Any:
    """An identity matrix (`IdentityMatrix`: no stored elements), square or rectangular.

    Parameters
    ----------
    x : int, sequence, matrix or vector
        `n` for n x n; `[rows, cols]` for a rectangle (ones on the diagonal up to min(rows, cols));
        a matrix for its shape; a vector of length n for n x n.
    dtype : str or type
        The element type (float64, as NumPy's `identity`).

    Returns
    -------
    IdentityMatrix
        Of the dtype.

    Raises
    ------
    TypeError
        Another `x`.

    Examples
    --------
    import pycauset as pc

    I5 = pc.identity(5)                  # 5 x 5, nothing stored
    print(type(I5).__name__, I5[2, 2], I5[2, 3])  # IdentityMatrix 1.0 0.0
    print(pc.identity([2, 3]))           # rectangular
    # [ [1. 0. 0.]
    #   [0. 1. 0.]]
    # the shape of a matrix
    print(pc.identity(pc.zeros((2, 4))).shape)  # (2, 4)

    See Also
    --------
    I : the identity class under a short name
    diag : a diagonal matrix from a vector, or a matrix's diagonal
    zeros : a new matrix or vector of zeros
    solve_triangular : one triangular solve
    """
    def size(d: Any) -> Any:
        return None if isinstance(d, bool) or not hasattr(d, "__index__") else _coercion.dimension(_operator.index(d))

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
    matrix rules (Python ints are int32; np.asarray made them int64)."""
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
    (no NumPy export), array-likes imported once (Python ints are int32)."""
    if isinstance(data, _native.MatrixBase):
        m = data
    elif isinstance(data, _native.VectorBase):
        raise ValueError(f"{name}() expects a 2D array, got 1D")
    else:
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
    """A `SymmetricMatrix` (A = A.T; the upper triangle stored, half the memory) in the input's dtype.

    The input is checked in the engine: integers and bool exactly, float and complex element by
    element with NumPy's `isclose(rtol, atol, equal_nan=True)` (a nan mirrored by a nan is
    symmetric). A complex symmetric matrix is not Hermitian (see `hermitian`).

    Parameters
    ----------
    data : matrix or array-like
        A square 2-D array (a PyCauset matrix is read in place; Python ints are int32).
    rtol : float or None
        The relative tolerance of the float / complex check (1e-5 when None).
    atol : float or None
        The absolute tolerance (1e-8 when None).

    Returns
    -------
    SymmetricMatrix
        Of the input's dtype.

    Raises
    ------
    ValueError
        Non-square or non-symmetric input (0 x 0 is an empty matrix).
    TypeError
        A BlockMatrix (convert it explicitly).

    Examples
    --------
    import pycauset as pc

    S = pc.symmetric([ [2, 1], [1, 5] ])
    print(type(S).__name__, S.dtype)  # SymmetricMatrix int32
    S[0, 1] = 7                      # writes both (0, 1) and (1, 0)
    print(S)
    # [ [2 7]
    #   [7 5]]

    See Also
    --------
    antisymmetric : an AntiSymmetricMatrix
    hermitian : a HermitianMatrix
    matrix : a matrix from 2-D data, or a block matrix from a grid
    eigh : eigenpairs of a symmetric or Hermitian matrix
    [[guides/Matrix Guide.md|Matrix Guide]]
    """
    return _validated(_square_source(data, name="symmetric"), "symmetric", rtol, atol,
                      "symmetric() input is not symmetric: A != A.T")


def antisymmetric(data: Any, *, rtol: float | None = None, atol: float | None = None) -> Any:
    """An `AntiSymmetricMatrix` (A = -A.T; the strict upper triangle stored) in the input's dtype.

    Signed integer, float and complex dtypes (unsigned and bool cannot be negated). Checked as
    `symmetric` does; the diagonal must be zero. An integer element must have a negative in its
    dtype: the most negative value (-128 in int8) has none, so it is refused, as an element write
    refuses it (NumPy's wrapping `-a` finds `[ [0, -128], [-128, 0] ]` antisymmetric).

    Parameters
    ----------
    data : matrix or array-like
        A square 2-D array.
    rtol : float or None
        The relative tolerance of the float / complex check (1e-5 when None).
    atol : float or None
        The absolute tolerance (1e-8 when None).

    Returns
    -------
    AntiSymmetricMatrix
        Of the input's dtype.

    Raises
    ------
    ValueError
        Non-square or non-antisymmetric input, a non-zero diagonal, or an unsigned / bool dtype.
    OverflowError
        An integer input holding its dtype's most negative value off the diagonal.

    Examples
    --------
    import pycauset as pc

    A = pc.antisymmetric([ [0, 2], [-2, 0] ])
    print(type(A).__name__)  # AntiSymmetricMatrix
    A[0, 1] = 5                      # (1, 0) becomes -5
    print(A)
    # [ [ 0  5]
    #   [-5  0]]

    See Also
    --------
    symmetric : a SymmetricMatrix (half the storage)
    hermitian : a HermitianMatrix
    eigvals_skew : the k largest eigenvalues of a skew-symmetric matrix
    eig_skew : the k largest eigenpairs of a skew-symmetric matrix
    [[guides/Matrix Guide.md|Matrix Guide]]
    """
    return _validated(_square_source(data, name="antisymmetric"), "antisymmetric", rtol, atol,
                      "antisymmetric() input is not anti-symmetric: A != -A.T or a non-zero diagonal")


def hermitian(data: Any, *, rtol: float | None = None, atol: float | None = None) -> Any:
    """A `HermitianMatrix` (A = A.conj().T; the upper triangle stored) of a complex dtype.

    Complex input keeps its dtype; real input becomes the complex dtype of its precision
    (float16 / float32: complex_float32, others complex_float64). Checked in the engine within
    tolerance (the diagonal must be real). For a real packed type use `symmetric`.

    Parameters
    ----------
    data : matrix or array-like
        A square 2-D array.
    rtol : float or None
        The relative tolerance of the float / complex check (1e-5 when None).
    atol : float or None
        The absolute tolerance (1e-8 when None).

    Returns
    -------
    HermitianMatrix
        Of the complex dtype.

    Raises
    ------
    ValueError
        Non-square or non-Hermitian input (0 x 0 is an empty matrix).

    Examples
    --------
    import pycauset as pc

    H = pc.hermitian([ [2, 1j], [-1j, 3] ])
    print(type(H).__name__, H.dtype)  # HermitianMatrix complex_float64
    # real eigenvalues
    print(pc.eigvalsh(H))  # [1.38196601 3.61803399]

    See Also
    --------
    symmetric : a SymmetricMatrix (half the storage)
    antisymmetric : an AntiSymmetricMatrix
    eigh : eigenpairs of a symmetric or Hermitian matrix
    pauli_jordan : the Pauli-Jordan matrix of a causal set
    [[guides/Matrix Guide.md|Matrix Guide]]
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
    """NumPy's `diag`: a diagonal matrix from a 1-D input, or a 2-D input's diagonal.

    A 1-D input (a vector, list or NumPy array) gives a `DiagonalMatrix` with it on the diagonal, in
    its dtype (written straight onto the diagonal: no n x n array). A 2-D input gives its `k`-th
    diagonal as a vector (`diagonal(v, k)`).

    Parameters
    ----------
    v : vector, matrix or array-like
        1-D or 2-D.
    k : int
        The diagonal of a 2-D input (> 0 above the main one). For a 1-D input only 0 (NumPy places
        v on the k-th diagonal of a larger matrix; a DiagonalMatrix holds the main diagonal).

    Returns
    -------
    DiagonalMatrix or DenseVector
        By the input.

    Raises
    ------
    TypeError
        `k != 0` with a 1-D input.
    ValueError
        Input of more than 2 dimensions.

    Examples
    --------
    import pycauset as pc

    D = pc.diag([1.0, 2.0, 3.0])     # a DiagonalMatrix: 3 stored values
    print(type(D).__name__)  # DiagonalMatrix
    print(D)
    # [ [1. 0. 0.]
    #   [0. 2. 0.]
    #   [0. 0. 3.]]
    # the diagonal of a matrix
    print(pc.diag(pc.matrix([ [1, 2], [3, 4] ])))  # [1 4]

    See Also
    --------
    diagonal : the diagonal of a matrix as a vector
    identity : an identity matrix (no stored elements)
    trace : the sum of the diagonal
    matrix : a matrix from 2-D data, or a block matrix from a grid
    """
    if isinstance(v, _native.VectorBase):
        _diag_offset(k)
        return _native._diagonal_from_vector(v)
    if isinstance(v, _native.MatrixBase):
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
    """NumPy's `diagonal`: the elements `a[i, i + offset]` as a new vector of `a`'s dtype.

    Every structure, dtype and view, in O(length) (a window of a structured matrix is written out
    first). Differences from NumPy: the result is a copy (NumPy's is a read-only view). Also the
    method `A.diagonal(offset)`.

    Parameters
    ----------
    a : matrix or array-like
        2-D.
    offset : int
        > 0 above the main diagonal, < 0 below; past the corner the result is empty.
    axis1 : int
        With `axis2`, which axes: `(1, 0)` reads the transpose, as in NumPy.
    axis2 : int
        See `axis1`.

    Returns
    -------
    DenseVector
        Of `a`'s dtype.

    Raises
    ------
    ValueError
        A vector, `axis1 == axis2`, or input that is not 2-D.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, 2, 3], [4, 5, 6] ])
    assert list(pc.diagonal(A)) == [1, 5] and list(A.diagonal(1)) == [2, 6]

    See Also
    --------
    diag : a diagonal matrix from a vector, or a matrix's diagonal
    trace : the sum of the diagonal
    sum : the sum of all elements, or along an axis
    """
    # Integers, as NumPy's (int() read "1" as 1 and 1.7 as 1); NumPy's messages.
    offset, axis1, axis2 = _operator.index(offset), _operator.index(axis1), _operator.index(axis2)
    if not -(1 << 63) <= offset < 1 << 63:
        raise OverflowError("Python int too large to convert to C long")
    if axis1 % 2 == axis2 % 2:
        raise ValueError("axis1 and axis2 cannot be the same")  # NumPy's message
    if not isinstance(a, _native.MatrixBase):  # (a matrix skips these: ~0.7 us of a 2 us call)
        if isinstance(a, _native.VectorBase):
            if getattr(a, "ndim", 1) != 2:
                raise ValueError("diag requires an array of at least two dimensions")  # NumPy's message
            a = _native._row_matrix(a)  # v.T, shape (1, n): NumPy's 1 x n matrix
        arr = _input_array(a)
        if arr.ndim < 2:
            raise ValueError("diag requires an array of at least two dimensions")
        if arr.ndim != 2:
            raise ValueError(f"diagonal() expects a 2D array, got {arr.ndim}D")
        a = matrix(arr)
    if axis1 % 2 == 1:  # axis1=1, axis2=0: the diagonal of the transpose
        offset = -offset
    return _native._diagonal(a, offset)

