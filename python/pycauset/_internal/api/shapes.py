"""Shape and construction functions (NumPy's names): reshape / ravel / flatten, item and the
scalar conversions of a one-element object, triu / tril / tri / eye / full, arange / linspace,
flip / flipud / fliplr, and concatenate / hstack / vstack / block.

Copies go through the engine's row reader (`_ravel`, `_reshape`, `_band`, `_flip`: every
class, dtype and view, in RAM or on disk by size); joins are `BlockMatrix` grids (O(1): the
operands' storage is shared, copy on write; `.copy()` assembles one). NumPy only parses Python
inputs here (the dtype NumPy gives a Python value); it computes nothing."""
from __future__ import annotations

import math as _math
import operator as _operator
from typing import Any

import numpy as _np

from .. import coercion as _coercion
from .. import dtypes as _dtypes
from .. import matrix_api as _matrix_api
from ..context import native as _native
from .construct import _allocate_like, _placement, asarray, identity, ones, vector, zeros
from .ufuncs import floor as _floor

IdentityMatrix = _native.IdentityMatrix


# ---------------------------------------------------------------- helpers

def _is_pc(x: Any) -> bool:
    return isinstance(x, (_native.MatrixBase, _native.VectorBase))


def _ndim(x: Any) -> int:
    """NumPy's ndim of a PyCauset object: a vector 1, a matrix 2."""
    return 1 if isinstance(x, _native.VectorBase) else 2


def _operand(x: Any) -> Any:
    """A PyCauset object as it is; array-likes imported as `asarray` reads them."""
    return x if _is_pc(x) else asarray(x)


def _as_matrix(x: Any) -> Any:
    """A matrix as it is; a vector as the 1 x n matrix of its values (no copy)."""
    return _native._row_matrix(x) if isinstance(x, _native.VectorBase) else x


def _np_dtype_of(x: Any) -> Any:
    """The dtype NumPy gives a Python value or a NumPy scalar (np.asarray's; Python ints int64)."""
    return x.dtype if _is_pc(x) else _np.asarray(x).dtype


def _axis(axis: Any, ndim: int) -> int:
    axis = _operator.index(axis)
    if not -ndim <= axis < ndim:
        raise _np.exceptions.AxisError(axis, ndim)
    return axis % ndim


# ---------------------------------------------------------------- reshape, ravel, item

def _new_shape(shape: Any, size: int) -> tuple[int, ...]:
    """`shape` with its one -1 resolved, checked against `size` (NumPy's messages)."""
    if not _coercion.is_sequence_like(shape):
        shape = (shape,)
    dims = [_operator.index(d) for d in shape]
    if len(dims) not in (1, 2):
        raise ValueError(f"reshape: PyCauset has vectors and matrices only, not shape {tuple(dims)}")
    if dims.count(-1) > 1:
        raise ValueError("can only specify one unknown dimension")
    if any(d < -1 for d in dims):
        raise ValueError("negative dimensions not allowed")
    known = _math.prod(d for d in dims if d != -1)
    if -1 in dims:
        if known == 0 or size % known:
            shown = ",".join("newaxis" if d == -1 else str(d) for d in dims)
            raise ValueError(f"cannot reshape array of size {size} into shape ({shown}{',' if len(dims) == 1 else ''})")
        dims[dims.index(-1)] = size // known
    if _math.prod(dims) != size:
        raise ValueError(f"cannot reshape array of size {size} into shape {tuple(dims)}")
    return tuple(_coercion.dimension(d) for d in dims)


def _order(order: Any, name: str) -> None:
    if order not in ("C", None):
        raise ValueError(f"{name}: only order='C' is supported (row after row), not {order!r}")


def reshape(a: Any, shape: Any = None, order: str = "C", *, copy: Any = None) -> Any:
    """NumPy's `reshape`: `a`'s elements in C order (row after row) in a new shape, as a copy.

    `shape` is an int or a tuple of one or two ints; one of them may be -1 (inferred). One
    dimension gives a `DenseVector`, two a `DenseMatrix`, of `a`'s dtype, whatever `a`'s class and
    view (read through the row reader; placed in RAM or on disk by size). Also the method
    `A.reshape(shape)` and `A.reshape(rows, cols)`. Differences from NumPy: the result is always
    a copy (NumPy's is a view when it can be); only `order="C"`; at most two dimensions.

    Parameters
    ----------
    a : matrix, vector or array-like
        The values.
    shape : int or tuple of ints
        The new shape, with as many elements as `a`.
    order : str
        "C" only.
    copy : bool or None
        Accepted for NumPy's signature; the result is a copy in every case (False raises).

    Returns
    -------
    DenseVector or DenseMatrix
        Of `a`'s dtype.

    Raises
    ------
    ValueError
        A shape that does not hold `a`'s elements, two -1, more than two dimensions, another
        `order`, or `copy=False`.

    Examples
    --------
    import pycauset as pc

    M = pc.matrix([ [1, 2, 3], [4, 5, 6] ])
    print(pc.reshape(M, (3, 2)))
    # [ [1 2]
    #   [3 4]
    #   [5 6] ]
    print(M.reshape(-1))  # [1 2 3 4 5 6]

    See Also
    --------
    ravel : the elements as a vector
    concatenate : join matrices into a block matrix
    """
    _order(order, "reshape")
    if copy is False:
        raise ValueError("reshape: copy=False is not possible (a PyCauset reshape is a copy)")
    if shape is None:
        raise TypeError("reshape() missing required argument 'shape'")
    a = _operand(a)
    m = _as_matrix(a)
    dims = _new_shape(shape, m.rows() * m.cols())
    if len(dims) == 1:
        return _native._ravel(m)
    return _native._reshape(m, dims[0], dims[1])


def ravel(a: Any, order: str = "C") -> Any:
    """NumPy's `ravel`: the elements in C order (row after row) as a vector.

    A matrix (any class and view) gives a new `DenseVector` of its dtype; a vector is returned as
    it is (a transposed one as its 1-D view, no copy). Also the method `A.ravel()`;
    `A.flatten()` always copies.

    Parameters
    ----------
    a : matrix, vector or array-like
        The values.
    order : str
        "C" only.

    Returns
    -------
    DenseVector or vector
        Of `a`'s dtype.

    Raises
    ------
    ValueError
        Another `order`.

    Examples
    --------
    import pycauset as pc

    print(pc.ravel(pc.matrix([ [1, 2], [3, 4] ])))  # [1 2 3 4]

    See Also
    --------
    reshape : the elements in another shape
    """
    _order(order, "ravel")
    a = _operand(a)
    if isinstance(a, _native.VectorBase):
        return a
    return _native._ravel(a)


def _method_reshape(self: Any, *shape: Any, order: str = "C", copy: Any = None) -> Any:
    """`pycauset.reshape(self, shape)`; the shape as one tuple or as separate ints (NumPy's method)."""
    return reshape(self, shape[0] if len(shape) == 1 else shape, order, copy=copy)


def _method_ravel(self: Any, order: str = "C") -> Any:
    """`pycauset.ravel(self)` (NumPy's ndarray.ravel)."""
    return ravel(self, order)


def _method_flatten(self: Any, order: str = "C") -> Any:
    """The elements in C order as a new vector, always a copy (NumPy's ndarray.flatten)."""
    _order(order, "flatten")
    return _native._ravel(_as_matrix(self))


def _method_item(self: Any, *args: Any) -> Any:
    """One element as a Python scalar (NumPy's ndarray.item): no argument for a one-element
    object, a flat (C order) index, or one index per dimension."""
    rows, cols = (1, self.size) if isinstance(self, _native.VectorBase) else (self.rows(), self.cols())
    size = rows * cols
    if len(args) == 1 and isinstance(args[0], tuple):
        args = args[0]
    if not args:
        if size != 1:
            raise ValueError("can only convert an array of size 1 to a Python scalar")
        i, j = 0, 0
    elif len(args) == 1:
        k = _operator.index(args[0])
        if not -size <= k < size:
            raise IndexError(f"index {k} is out of bounds for size {size}")
        i, j = divmod(k % size, cols)
    elif len(args) == _ndim(self) == 2:
        i, j = (_operator.index(x) for x in args)
        for axis, (x, n) in enumerate(((i, rows), (j, cols))):
            if not -n <= x < n:
                raise IndexError(f"index {x} is out of bounds for axis {axis} with size {n}")
        i, j = i % rows, j % cols
    else:
        raise ValueError("incorrect number of indices for array")
    return self[j] if isinstance(self, _native.VectorBase) else self[i, j]


def _scalar(self: Any) -> Any:
    rows, cols = (1, self.size) if isinstance(self, _native.VectorBase) else (self.rows(), self.cols())
    if rows * cols != 1:
        raise TypeError("only length-1 arrays can be converted to Python scalars")
    return _method_item(self)


def _method_float(self: Any) -> float:
    """float(x) of a one-element matrix or vector (TypeError otherwise, and for a complex value)."""
    return float(_scalar(self))


def _method_int(self: Any) -> int:
    """int(x) of a one-element matrix or vector (TypeError otherwise, and for a complex value)."""
    return int(_scalar(self))


def _method_complex(self: Any) -> complex:
    """complex(x) of a one-element matrix or vector (TypeError otherwise)."""
    return complex(_scalar(self))


# ---------------------------------------------------------------- triangles, eye, full

def _square(m: Any) -> bool:
    return m.rows() == m.cols()


def triu(m: Any, k: int = 0) -> Any:
    """NumPy's `triu`: the elements on and above the `k`-th diagonal, zero below.

    A square matrix with `k = 0` (or `k = 1`) gives a `TriangularMatrix` (with its diagonal, or
    strictly upper): half the storage. Other `k` and rectangular matrices give a `DenseMatrix`.
    Every class, dtype and view.

    Parameters
    ----------
    m : matrix or array-like
        2-D.
    k : int
        The diagonal: 0 the main one, > 0 above it, < 0 below it.

    Returns
    -------
    TriangularMatrix or DenseMatrix
        Of `m`'s dtype.

    Raises
    ------
    ValueError
        A 1-D input (NumPy broadcasts it to a square; PyCauset asks for a matrix).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, 2, 3], [4, 5, 6], [7, 8, 9] ])
    U = pc.triu(A)
    print(type(U).__name__)  # TriangularMatrix
    print(pc.triu(A, -1))
    # [ [1 2 3]
    #   [4 5 6]
    #   [0 8 9] ]

    See Also
    --------
    tril : the lower triangle
    tri : a triangle of ones
    """
    a = _two_d(m, "triu")
    k = _operator.index(k)
    if _square(a) and k in (0, 1):
        return _native._pack_as(a, "triangular", k == 0)
    return _native._band(a, k, a.cols())


def tril(m: Any, k: int = 0) -> Any:
    """NumPy's `tril`: the elements on and below the `k`-th diagonal, zero above.

    A square matrix with `k = 0` (or `k = -1`) gives a `TriangularMatrix` held transposed (lower,
    with its diagonal or strictly). Other `k` and rectangular matrices give a `DenseMatrix`.
    Every class, dtype and view.

    Parameters
    ----------
    m : matrix or array-like
        2-D.
    k : int
        The diagonal: 0 the main one, > 0 above it, < 0 below it.

    Returns
    -------
    TriangularMatrix or DenseMatrix
        Of `m`'s dtype.

    Raises
    ------
    ValueError
        A 1-D input.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, 2], [3, 4] ])
    print(pc.tril(A))
    # [ [1 0]
    #   [3 4] ]

    See Also
    --------
    triu : the upper triangle
    tri : a triangle of ones
    """
    a = _two_d(m, "tril")
    k = _operator.index(k)
    if _square(a) and k in (0, -1):
        return _native._pack_as(a.T, "triangular", k == 0).T
    return _native._band(a, -a.rows(), k)


def _two_d(m: Any, name: str) -> Any:
    a = _operand(m)
    if _ndim(a) != 2:
        raise ValueError(f"{name}: a 2-D input is needed (NumPy broadcasts a 1-D one; PyCauset does not)")
    return _as_matrix(a)


def _shape_pair(N: Any, M: Any) -> tuple[int, int]:
    n = _coercion.dimension(_coercion.as_count(N, "N"))
    m = n if M is None else _coercion.dimension(_coercion.as_count(M, "M"))
    if n < 0 or m < 0:
        raise ValueError("negative dimensions are not allowed")
    return n, m


def tri(N: int, M: int | None = None, k: int = 0, dtype: Any = "float64") -> Any:
    """NumPy's `tri`: ones on and below the `k`-th diagonal, zeros elsewhere.

    Square with `k = 0` or `k = -1`: a lower `TriangularMatrix` (a transposed upper one) of ones;
    otherwise a `DenseMatrix`.

    Parameters
    ----------
    N : int
        Rows.
    M : int or None
        Columns (default N).
    k : int
        The diagonal: 0 the main one, > 0 above it, < 0 below it.
    dtype : str or type
        The element type (float64, as NumPy's).

    Returns
    -------
    TriangularMatrix or DenseMatrix
        Of the dtype.

    Raises
    ------
    TypeError
        A size that is not an integer, or an unknown dtype.

    Examples
    --------
    import pycauset as pc

    print(pc.tri(3, dtype="int8"))
    # [ [1 0 0]
    #   [1 1 0]
    #   [1 1 1] ]

    See Also
    --------
    tril : the lower triangle of a matrix
    eye : ones on one diagonal
    """
    n, m = _shape_pair(N, M)
    k = _operator.index(k)
    dtype = "float64" if dtype is None else dtype
    return tril(ones((n, m), dtype=dtype), k)


def eye(N: int, M: int | None = None, k: int = 0, dtype: Any = "float64") -> Any:
    """NumPy's `eye`: ones on the `k`-th diagonal, zeros elsewhere.

    `k = 0` gives an `IdentityMatrix` (nothing stored; square or rectangular); another `k` a
    `DenseMatrix`.

    Parameters
    ----------
    N : int
        Rows.
    M : int or None
        Columns (default N).
    k : int
        The diagonal: 0 the main one, > 0 above it, < 0 below it.
    dtype : str or type
        The element type (float64, as NumPy's).

    Returns
    -------
    IdentityMatrix or DenseMatrix
        Of the dtype.

    Raises
    ------
    TypeError
        A size that is not an integer, or an unknown dtype.

    Examples
    --------
    import pycauset as pc

    print(type(pc.eye(3)).__name__)  # IdentityMatrix
    print(pc.eye(2, 3, k=1, dtype="int8"))
    # [ [0 1 0]
    #   [0 0 1] ]

    See Also
    --------
    identity : the identity matrix
    tri : a triangle of ones
    """
    n, m = _shape_pair(N, M)
    k = _operator.index(k)
    dtype = "float64" if dtype is None else dtype
    if k == 0:
        return IdentityMatrix(n, m, dtype=dtype)
    return _native._band(ones((n, m), dtype=dtype), k, k)


def full(shape: Any, fill_value: Any, dtype: Any = None, *, storage: Any = None,
         max_in_ram_bytes: int | None = None) -> Any:
    """NumPy's `full`: a new vector (`shape` an int) or dense matrix (`shape` a pair), every element
    `fill_value`.

    Parameters
    ----------
    shape : int or tuple
        `n` for a vector, `(rows, cols)` for a matrix.
    fill_value : scalar
        The value (a Python or NumPy scalar).
    dtype : str, type or None
        The element type; by default NumPy's for the value (a Python int is int64, a float
        float64, a complex complex128, a bool bool).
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
        A `fill_value` that is not a scalar, a bad shape, or an unknown dtype.

    Examples
    --------
    import pycauset as pc

    print(pc.full((2, 2), 7))
    # [ [7 7]
    #   [7 7] ]
    print(pc.full(3, 0.5, dtype="float32"))  # [0.5 0.5 0.5]

    See Also
    --------
    zeros : a new matrix or vector of zeros
    ones : a new matrix or vector of ones
    """
    if _is_pc(fill_value) or _coercion.is_sequence_like(fill_value) or _np.ndim(fill_value) != 0:
        raise TypeError("full: fill_value must be a scalar (PyCauset does not broadcast an array into the shape)")
    if dtype is None:
        dtype = _np_dtype_of(fill_value)
    out = _allocate_like(shape, "full", dtype, _placement(storage, max_in_ram_bytes))
    out.fill(fill_value)
    return out


# ---------------------------------------------------------------- arange, linspace

def arange(start: Any, stop: Any = None, step: Any = None, *, dtype: Any = None) -> Any:
    """NumPy's `arange`: evenly spaced values in [start, stop), as a `DenseVector`.

    NumPy's dtype (the promotion of the arguments' dtypes: Python ints int64, floats float64) and
    NumPy's values: the length is ceil((stop - start) / step), element i is `first + i * delta`
    computed in the dtype, where `first = start` and `delta` is the difference of the first two
    values in the dtype (integers wrap, as NumPy's).

    Parameters
    ----------
    start : number
        The first value; with no `stop`, the end (and the start is 0).
    stop : number or None
        The end (not included).
    step : number or None
        The spacing (default 1).
    dtype : str, type or None
        The element type.

    Returns
    -------
    DenseVector
        Of the dtype.

    Raises
    ------
    ZeroDivisionError
        `step` is 0.
    TypeError
        A bool result of more than two elements (NumPy's message).

    Examples
    --------
    import pycauset as pc

    print(pc.arange(5))           # [0 1 2 3 4]
    print(pc.arange(1, 2, 0.25))  # [1.   1.25 1.5  1.75]

    See Also
    --------
    linspace : a number of evenly spaced values
    """
    if stop is None:
        start, stop = 0, start
    given = [x for x in (start, stop, step) if x is not None]
    if step is None:
        step = 1
    if dtype is None:
        dtype = _np.result_type(*(_np_dtype_of(x) for x in given))
    target = _matrix_api.dtype_or_raise(dtype)
    span = (stop - start) / step  # ZeroDivisionError for step 0, as NumPy
    if isinstance(span, complex):
        n = min(_math.ceil(span.real), _math.ceil(span.imag))
    else:
        n = _math.ceil(span)
    n = max(int(n), 0)
    if target == "bool":
        if n > 2:
            raise TypeError("arange() is only supported for booleans when the result has at most length 2.")
        return vector([start, start + step][:n], dtype="bool")
    if n == 0:
        return vector([], dtype=target)
    return _native._linear_vector(vector([start, start + step], dtype=target), n, True)


def linspace(start: Any, stop: Any, num: int = 50, endpoint: bool = True, retstep: bool = False,
             dtype: Any = None, axis: int = 0) -> Any:
    """NumPy's `linspace`: `num` evenly spaced values from `start` to `stop`, as a `DenseVector`.

    Computed as NumPy does: in the float (or complex) dtype of `start` and `stop` (float64 for
    Python numbers), element i is `start + i * step` with `step = (stop - start) / div` (div is
    `num - 1` with the endpoint, `num` without), the last element `stop` itself with the endpoint,
    then floored and cast for an integer `dtype`.

    Parameters
    ----------
    start : number
        The first value.
    stop : number
        The last value (or the end, with `endpoint=False`).
    num : int
        How many values (>= 0).
    endpoint : bool
        Whether `stop` is the last value.
    retstep : bool
        Also return the step.
    dtype : str, type or None
        The element type of the result.
    axis : int
        0 only (the result is a vector).

    Returns
    -------
    DenseVector, or (DenseVector, float) with `retstep`
        The values (and the step).

    Raises
    ------
    ValueError
        A negative `num`, or another `axis`.

    Examples
    --------
    import pycauset as pc

    print(pc.linspace(0, 1, 5))  # [0.   0.25 0.5  0.75 1.  ]

    See Also
    --------
    arange : values with a given spacing
    """
    num = _operator.index(num)
    if num < 0:
        raise ValueError(f"Number of samples, {num}, must be non-negative.")
    if _operator.index(axis) not in (0, -1):
        raise _np.exceptions.AxisError(axis, 1)
    dt = _np.result_type(_np_dtype_of(start), _np_dtype_of(stop), 1.0)  # NumPy's: float at least
    work = _matrix_api.dtype_or_raise(dt)
    div = num - 1 if endpoint else num
    ends = vector([start, stop], dtype=work)
    first, last = ends[0], ends[1]
    if div > 0:
        delta = vector([last - first], dtype=work)[0]  # stop - start, rounded to the dtype
        step = vector([delta / div], dtype=work)[0]  # (one rounding: the double result is exact enough)
        y = _native._linear_vector(vector([first, step], dtype=work), num, False)
        if endpoint and num > 1:
            y[num - 1] = last
    else:
        step = float("nan")
        y = vector([first] * num, dtype=work)
    target = work if dtype is None else _matrix_api.dtype_or_raise(dtype)
    if target != work:
        if target in _dtypes.INTEGER_DTYPES and target != "bool":
            y = _floor(y)  # NumPy floors before an integer cast
        y = y.astype(target)
    return (y, step) if retstep else y


# ---------------------------------------------------------------- flips

def flip(m: Any, axis: Any = None) -> Any:
    """NumPy's `flip`: the elements in reverse order along `axis` (both axes with None), as a copy.

    Every class, dtype and view (a gather through the row reader); a matrix gives a
    `DenseMatrix`, a vector a `DenseVector`. NumPy returns a view; PyCauset a copy.

    Parameters
    ----------
    m : matrix, vector or array-like
        The values.
    axis : int, tuple of ints or None
        The axes to reverse.

    Returns
    -------
    DenseMatrix or DenseVector
        Of `m`'s dtype.

    Raises
    ------
    numpy.exceptions.AxisError
        An axis beyond `m`'s dimensions.

    Examples
    --------
    import pycauset as pc

    print(pc.flip(pc.vector([1, 2, 3])))  # [3 2 1]

    See Also
    --------
    flipud : reverse the rows
    fliplr : reverse the columns
    """
    a = _operand(m)
    nd = _ndim(a)
    axes = range(nd) if axis is None else (axis if isinstance(axis, tuple) else (axis,))
    picked = {_axis(x, nd) for x in axes}
    if isinstance(a, _native.VectorBase):
        if nd == 1 or 1 in picked:
            return _native._flip(a)
        return a.copy()
    return _native._flip(a, 0 in picked, 1 in picked)


def flipud(m: Any) -> Any:
    """NumPy's `flipud`: the rows in reverse order (a vector reversed), as a copy.

    Parameters
    ----------
    m : matrix, vector or array-like
        The values.

    Returns
    -------
    DenseMatrix or DenseVector
        Of `m`'s dtype.

    Examples
    --------
    import pycauset as pc

    print(pc.flipud(pc.matrix([ [1, 2], [3, 4] ])))
    # [ [3 4]
    #   [1 2] ]

    See Also
    --------
    fliplr : reverse the columns
    flip : reverse along any axes
    """
    return flip(m, 0)


def fliplr(m: Any) -> Any:
    """NumPy's `fliplr`: the columns in reverse order, as a copy.

    Parameters
    ----------
    m : matrix or array-like
        2-D.

    Returns
    -------
    DenseMatrix
        Of `m`'s dtype.

    Raises
    ------
    ValueError
        A 1-D input (NumPy's message).

    Examples
    --------
    import pycauset as pc

    print(pc.fliplr(pc.matrix([ [1, 2], [3, 4] ])))
    # [ [2 1]
    #   [4 3] ]

    See Also
    --------
    flipud : reverse the rows
    flip : reverse along any axes
    """
    a = _operand(m)
    if _ndim(a) < 2:
        raise ValueError("Input must be >= 2-d.")
    return flip(a, 1)


# ---------------------------------------------------------------- joins

def zero_blocks(rows: list[list[Any]], is_zero: Any) -> list[list[Any]]:
    """A grid's zero blocks (each place where `is_zero(x)`) made matrices: the zero matrix of the
    height its block row and the width its block column give, held as an identity scaled by 0 (no
    storage; every operation reads it as that class). Its dtype is a neighbour's in its row, else
    in its column. A bool one is stored bits (m * n / 8 bytes): an identity's factor would make it
    int8 (bool * 0), and a bool identity holds no factor. A block row or column of zero blocks only
    has no size: ValueError."""
    if not any(is_zero(x) for row in rows for x in row):
        return rows
    def known(xs: list[Any]) -> Any:
        return next((x for x in xs if not is_zero(x)), None)
    width = max(len(r) for r in rows)
    cols = [[row[j] for row in rows if j < len(row)] for j in range(width)]
    out = []
    for i, row in enumerate(rows):
        h = known(row)
        new = []
        for j, x in enumerate(row):
            if is_zero(x):
                w = known(cols[j])
                if h is None or w is None:
                    raise ValueError(f"block ({i}, {j}): a zero block takes its size from the other blocks of its "
                                     f"{'row' if h is None else 'column'}, and they are all zero blocks")
                shape, dt = (h.shape[0], w.shape[1]), h.dtype
                x = zeros(shape, dtype=dt) if dt == "bool" else identity(shape, dtype=dt) * 0
            new.append(x)
        out.append(new)
    return out


def _grid(rows: list[list[Any]], dtype: Any) -> Any:
    """A BlockMatrix of the given leaves (a grid of one leaf is still a grid: O(1), no copy)."""
    dt = None if dtype is None else _matrix_api.dtype_or_raise(dtype)
    return _native.BlockMatrix(rows, dt)


def _join_vectors(vs: list[Any], dtype: Any) -> Any:
    """1-D concatenation: a new vector (a vector is not a grid), read through the grid's reader."""
    return _native._ravel(_grid([[_native._row_matrix(v) for v in vs]], dtype))


def _check_joinable(arrays: list[Any], axis: int) -> None:
    nd = _ndim(arrays[0])
    for i, x in enumerate(arrays[1:], 1):
        if _ndim(x) != nd:
            raise ValueError("all the input arrays must have same number of dimensions, but the array at index 0 "
                             f"has {nd} dimension(s) and the array at index {i} has {_ndim(x)} dimension(s)")
    if nd == 2:
        other = 1 - axis
        n0 = arrays[0].shape[other]
        for i, x in enumerate(arrays[1:], 1):
            if x.shape[other] != n0:
                raise ValueError("all the input array dimensions except for the concatenation axis must match "
                                 f"exactly, but along dimension {other}, the array at index 0 has size {n0} and the "
                                 f"array at index {i} has size {x.shape[other]}")


def concatenate(arrays: Any, axis: Any = 0, out: Any = None, *, dtype: Any = None, casting: str = "same_kind") -> Any:
    """NumPy's `concatenate`: join matrices along an axis, as a `BlockMatrix` grid (no copy).

    Matrices give a grid of them (one block column for axis 0, one block row for axis 1): O(1),
    each operand's storage shared (copy on write), its class and dtype kept; the grid's dtype is
    the promotion of theirs, as NumPy's. `.copy()` assembles it into one matrix. Vectors (1-D)
    give a new `DenseVector` (a vector is not a grid); `axis=None` joins the raveled operands.
    NumPy's shape checks and messages.

    Parameters
    ----------
    arrays : sequence of matrices, vectors or array-likes
        At least one, all of one dimension.
    axis : int or None
        The axis to join along.
    out : None
        Not supported (a value raises).
    dtype : str, type or None
        The result's dtype (one the operands promote into).
    casting : str
        "same_kind" only.

    Returns
    -------
    BlockMatrix or DenseVector
        By the operands' dimension.

    Raises
    ------
    ValueError
        No operands, mixed dimensions, or sizes that differ off the axis.
    numpy.exceptions.AxisError
        An axis beyond the operands' dimensions.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0] ])
    B = pc.matrix([ [3.0, 4.0] ])
    G = pc.concatenate([A, B])
    print(type(G).__name__, G.shape)  # BlockMatrix (2, 2)
    print(pc.concatenate([pc.vector([1, 2]), pc.vector([3])]))  # [1 2 3]

    See Also
    --------
    hstack : join along the columns
    vstack : join along the rows
    block : a grid of matrices from nested lists
    """
    if out is not None:
        raise TypeError("concatenate: out= is not supported")
    if casting != "same_kind":
        raise TypeError(f"concatenate: casting={casting!r} is not supported")
    arrays = [_operand(x) for x in arrays]
    if not arrays:
        raise ValueError("need at least one array to concatenate")
    if axis is None:
        return _join_vectors([ravel(x) for x in arrays], dtype)
    axis = _axis(axis, _ndim(arrays[0]))
    _check_joinable(arrays, axis)
    if _ndim(arrays[0]) == 1:
        return _join_vectors(arrays, dtype)
    leaves = [_as_matrix(x) for x in arrays]
    return _grid([[x] for x in leaves] if axis == 0 else [leaves], dtype)


def hstack(tup: Any, *, dtype: Any = None, casting: str = "same_kind") -> Any:
    """NumPy's `hstack`: join along the columns (vectors end to end), as `concatenate`.

    Parameters
    ----------
    tup : sequence of matrices, vectors or array-likes
        At least one.
    dtype : str, type or None
        The result's dtype.
    casting : str
        "same_kind" only.

    Returns
    -------
    BlockMatrix or DenseVector
        A grid of the matrices; a new vector for vectors.

    Raises
    ------
    ValueError
        As `concatenate`.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1], [2] ])
    print(pc.hstack([A, A]).shape)  # (2, 2)

    See Also
    --------
    concatenate : join along an axis
    vstack : join along the rows
    """
    arrays = [_operand(x) for x in tup]
    if arrays and _ndim(arrays[0]) == 1:
        return concatenate(arrays, 0, dtype=dtype, casting=casting)
    return concatenate(arrays, 1, dtype=dtype, casting=casting)


def vstack(tup: Any, *, dtype: Any = None, casting: str = "same_kind") -> Any:
    """NumPy's `vstack`: join along the rows (a vector is one row), as a `BlockMatrix` grid.

    Parameters
    ----------
    tup : sequence of matrices, vectors or array-likes
        At least one.
    dtype : str, type or None
        The result's dtype.
    casting : str
        "same_kind" only.

    Returns
    -------
    BlockMatrix
        A grid of one block column.

    Raises
    ------
    ValueError
        As `concatenate`.

    Examples
    --------
    import pycauset as pc

    print(pc.vstack([pc.vector([1, 2]), pc.vector([3, 4])]).shape)  # (2, 2)

    See Also
    --------
    concatenate : join along an axis
    hstack : join along the columns
    """
    arrays = [_as_matrix(_operand(x)) for x in tup]
    return concatenate(arrays, 0, dtype=dtype, casting=casting)


def _depth(x: Any, where: str) -> int:
    if isinstance(x, list):
        if not x:
            raise ValueError(f"List at {where} cannot be empty")
        depths = [_depth(y, f"{where}[{i}]") for i, y in enumerate(x)]
        if any(d != depths[0] for d in depths):
            i = next(i for i, d in enumerate(depths) if d != depths[0])
            raise ValueError(f"List depths are mismatched. First element was at depth {depths[0] + 1}, but there is "
                             f"an element at depth {depths[i] + 1} ({where}[{i}])")
        return depths[0] + 1
    return 0


def _leaf(x: Any) -> Any:
    """A block of `block`: a scalar is a 1 x 1 matrix, an array-like is imported."""
    if not _is_pc(x) and _np.ndim(x) == 0:
        return asarray([[x]])
    return _operand(x)


def block(arrays: Any) -> Any:
    """NumPy's `block`: a matrix from nested lists of blocks, as a `BlockMatrix` grid (no copy).

    A list of lists is a grid: each inner list one block row, joined along the columns; the rows
    joined along the rows. Block rows whose column boundaries all agree make one flat grid; others
    a grid of the rows, each its own grid. A single list joins along the last axis (vectors end to
    end into a new vector). A vector inside a list of lists is one row; a scalar a 1 x 1 block;
    `None` a zero block of the height its block row and the width its block column give, which holds
    no storage (an identity scaled by 0; a bool one is stored bits): `block([ [D1, None], [None, D2] ])`
    joins two matrices. A zero block is a structural zero: products with it are 0 there, `inf` and
    `nan` included (Differences from NumPy).

    Parameters
    ----------
    arrays : nested list of matrices, vectors, scalars, array-likes or None
        One or two levels; None (two levels only) is a zero block.

    Returns
    -------
    BlockMatrix or DenseVector
        A grid; a new vector for one list of vectors.

    Raises
    ------
    ValueError
        Empty lists, mismatched depths, more than two levels, or sizes that do not fit.

    Examples
    --------
    import pycauset as pc

    A = pc.identity(2)
    Z = pc.zeros((2, 2))
    G = pc.block([ [A, Z], [Z, A] ])
    print(type(G).__name__, G.shape)  # BlockMatrix (4, 4)

    See Also
    --------
    concatenate : join along an axis
    matrix : a block matrix from a grid of matrices
    """
    if not isinstance(arrays, list):
        return _leaf(arrays)
    depth = _depth(arrays, "arrays")
    if depth == 1:
        leaves = [_leaf(x) for x in arrays]
        if all(_ndim(x) == 1 for x in leaves):
            return concatenate(leaves, 0)
        return hstack([_as_matrix(x) for x in leaves])
    if depth != 2:
        raise ValueError(f"block: PyCauset has matrices only, not {depth} levels of lists")
    rows = [[None if x is None else _as_matrix(_leaf(x)) for x in row] for row in arrays]
    rows = zero_blocks(rows, lambda x: x is None)
    for row in rows:
        _check_joinable(row, 1)
    widths = [[x.cols() for x in row] for row in rows]
    if all(w == widths[0] for w in widths):
        heights = [row[0].rows() for row in rows]
        for r, row in enumerate(rows):
            if any(x.rows() != heights[r] for x in row):
                _check_joinable(row, 1)
        return _grid(rows, None)
    # (Each row in the dtype of all the blocks together: a value is converted once.)
    dtype = _native._common_dtype([x.dtype for row in rows for x in row])
    return vstack([_grid([row], dtype) for row in rows])
