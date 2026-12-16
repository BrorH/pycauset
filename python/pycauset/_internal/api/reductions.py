"""Reductions: max, min, sum, norm, trace, and the ndarray methods built on them (x.sum(axis),
x.mean(axis), x.any(axis), x.all(axis), x.max(), x.min()), which take NumPy's keyword signatures."""
from __future__ import annotations

import builtins
from typing import Any

import numpy as _np

from .. import ops as _ops
from ..context import native as _native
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
    a = _ops._import_operand(x)
    v = _native._extremes(a)[which]
    return bool(v) if str(a.dtype) == "bool" else v


def max(a: Any, axis: Any = None, out: Any = None, keepdims: Any = _NO_VALUE, initial: Any = _NO_VALUE,  # noqa: A001
        where: Any = True) -> Any:
    """NumPy's `max`: the largest element of a matrix or vector. Also the method `A.max()`.

    Exact for every dtype: an `int` for integers (int64 / uint64 beyond 2**53 included), a `bool`
    for bool, a `float` for real floats, a `complex` in NumPy's lexicographic order. As NumPy, nan if
    any element is nan, a structured class's implicit zeros count, and empty input raises. Every
    structure and view is read in place (a causal matrix from its bit count). The answer is kept
    with the object until it changes, saved with it, and is what `A.value_bounds` reports.

    Parameters
    ----------
    a : matrix, vector or array-like
        The operand.
    axis : None
        Only None (the whole array).
    out : None
        Not supported.
    keepdims : bool
        Only False.
    initial : <no value>
        Not supported.
    where : bool
        Only True.

    Returns
    -------
    int, bool, float or complex
        The largest element.

    Raises
    ------
    ValueError
        Empty input.
    TypeError
        A keyword other than its default.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, -7], [3, 2] ])
    assert pc.max(A) == 3 and A.min() == -7
    assert A.value_bounds == (-7, 3)

    See Also
    --------
    min : the smallest element
    sum : the sum of all elements, or along an axis
    norm : vector and matrix norms
    [[guides/Value Bounds.md|Value Bounds]]
    """
    return _extreme(a, 1, "max", axis, out, keepdims, initial, where)


def min(a: Any, axis: Any = None, out: Any = None, keepdims: Any = _NO_VALUE, initial: Any = _NO_VALUE,  # noqa: A001
        where: Any = True) -> Any:
    """NumPy's `min`: the smallest element of a matrix or vector. Also the method `A.min()`.

    Exact for every dtype: an `int` for integers (int64 / uint64 beyond 2**53 included), a `bool`
    for bool, a `float` for real floats, a `complex` in NumPy's lexicographic order. As NumPy, nan if
    any element is nan, a structured class's implicit zeros count, and empty input raises. Every
    structure and view is read in place (a causal matrix from its bit count). The answer is kept
    with the object until it changes, saved with it, and is what `A.value_bounds` reports.

    Parameters
    ----------
    a : matrix, vector or array-like
        The operand.
    axis : None
        Only None (the whole array).
    out : None
        Not supported.
    keepdims : bool
        Only False.
    initial : <no value>
        Not supported.
    where : bool
        Only True.

    Returns
    -------
    int, bool, float or complex
        The smallest element.

    Raises
    ------
    ValueError
        Empty input.
    TypeError
        A keyword other than its default.

    Examples
    --------
    import pycauset as pc

    C = pc.causal_matrix(4)
    assert pc.min(C) == False   # the zeros below the diagonal

    See Also
    --------
    max : the largest element
    sum : the sum of all elements, or along an axis
    norm : vector and matrix norms
    [[guides/Value Bounds.md|Value Bounds]]
    """
    return _extreme(a, 0, "min", axis, out, keepdims, initial, where)


def norm(x: Any, ord: Any = None) -> float:
    """The norm of a vector or matrix with NumPy's `ord` values, computed in the engine.

    Sums are in double precision. The singular-value norms (`2`, `-2`, `'nuc'`) come from the
    singular values in the input's precision, as `svdvals`: float32 / complex64 input in single
    precision (relative errors ~1e-7 to 1e-6; NumPy computes them in double and rounds).

    Parameters
    ----------
    x : vector, matrix or array-like
        The operand (a 1-D array-like becomes a vector, a 2-D one a dense matrix).
    ord : None, int, float or str
        Matrices: `None` / `'fro'` / `'f'` (Frobenius), `'nuc'` (sum of singular values), `2` / `-2`
        (largest / smallest singular value), `1` / `-1` (max / min column sum of `|x|`),
        `inf` / `-inf` (max / min row sum). Vectors: `None` (2-norm), a real `p`
        (`(sum |x|^p)^(1/p)`), `inf` / `-inf` (max / min `|x|`), `0` (the number of non-zeros).

    Returns
    -------
    float
        The norm.

    Raises
    ------
    ValueError
        An `ord` NumPy does not define for the input; as NumPy, the minimum of nothing (`-2`; `-1`
        with no columns, `-inf` with no rows) of an empty matrix, and `-inf` of an empty vector
        (its `inf` norm is 0).
    numpy.linalg.LinAlgError
        `2`, `-2` or `'nuc'` of a matrix with an infinite or nan element ("SVD did not
        converge"), as `svdvals` (NumPy returns nan for an infinite one).

    Examples
    --------
    import pycauset as pc

    v = pc.vector([3.0, 4.0])
    print(pc.norm(v), pc.norm(v, 1), pc.norm(v, float("inf")))  # 5.0 7.0 4.0
    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    # Frobenius
    print(pc.norm(A))  # 5.477225575051661
    # the largest singular value
    print(pc.norm(A, 2))  # 5.464985704219042

    See Also
    --------
    cond : the condition number
    svdvals : the singular values only
    vecdot : the conjugate dot product of two vectors
    sum : the sum of all elements, or along an axis
    """

    return _ops.norm(x, ord=ord)  # traced (last_io_trace), every ord


def _axis_of(a: Any, axis: Any, name: str) -> int:
    """`axis` of the reduction `name` on `a`, checked and made non-negative: an integer (TypeError
    otherwise) within a's dimensions (AxisError otherwise). A transposed vector has two, (1, n)."""
    if isinstance(axis, bool) or not isinstance(axis, (int, _np.integer)):
        raise TypeError(f"{name}: axis must be an integer or None, not {type(axis).__name__}")
    ndim = 1 if isinstance(a, _native.VectorBase) and not a.is_transposed() else 2
    axis = int(axis)
    if not -ndim <= axis < ndim:
        raise _np.exceptions.AxisError(axis, ndim)
    return axis % ndim


# NumPy's dtype of a sum along an axis: integers and bool accumulate in the 64-bit integer of
# their signedness, floats and complex in their own type.
_SUM_DTYPE = {"bool": "int64", "int8": "int64", "int16": "int64", "int32": "int64", "int64": "int64",
              "uint8": "uint64", "uint16": "uint64", "uint32": "uint64", "uint64": "uint64"}


def sum(x: Any, axis: int | None = None) -> Any:
    """The sum of all elements, or of each row or column (NumPy's `sum`). Also the method `x.sum(axis)`.

    Every structure and view is read in place (a causal matrix's sum is its bit count; `C - C.T` is
    summed from C's bits). Float sums are deterministic: the same for any thread count.

    Parameters
    ----------
    x : vector, matrix or array-like
        The operand.
    axis : int or None
        `None` sums everything; `0` each column, `1` (or `-1`) each row. For a vector, `0` is the
        whole sum.

    Returns
    -------
    int, float, complex or DenseVector
        With `axis=None`: an exact `int` for integer and bool input (`OverflowError` only beyond 128
        bits), `float` for real, `complex` for complex (summed in double precision and not rounded
        to a float16 / float32 input's dtype: float16 `[60000, 60000]` sums to 120000.0 where
        NumPy's float16 sum is inf; `mean` likewise). With an axis: a vector of NumPy's dtype
        (int64 for signed integers and bool, or uint64 when a non-negative sum passes int64, exact;
        uint64 for unsigned, the input's float or complex type otherwise); an integer sum beyond 64
        bits raises `OverflowError` (NumPy wraps).

    Raises
    ------
    TypeError
        A non-integer axis.
    numpy.exceptions.AxisError
        An axis out of range.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, 2], [3, 4] ])
    # every element
    print(pc.sum(A))  # 10
    # each column
    print(pc.sum(A, axis=0))  # [4 6]
    # each row (the method)
    print(A.sum(axis=1))  # [3 7]
    C = pc.causet(1000, seed=1).C
    # the number of relations of a causal set
    print(pc.sum(C))  # 248886

    See Also
    --------
    max : the largest element
    min : the smallest element
    trace : the sum of the diagonal
    norm : vector and matrix norms
    """
    a = _ops._import_operand(x)
    if axis is None:
        return _native.sum(a)
    axis = _axis_of(a, axis, "sum")
    if isinstance(a, _native.VectorBase):
        dt = _SUM_DTYPE.get(str(a.dtype), str(a.dtype))
        if not a.is_transposed():
            return _native.sum(a)  # a vector's only axis: NumPy's sum is the scalar
        # v.T is (1, n), as NumPy's row (its axes are a matrix's, not a vector's).
        if axis == 0:
            return _native._cast(a.T, dt)  # each column's one element
        total = _native.sum(a)
        # An exact integer sum past the dtype: the matrices' message (it was "int too big to
        # convert" from building the vector).
        if isinstance(total, int) and dt.startswith(("int", "uint")):
            info = _np.iinfo(dt)
            if not info.min <= total <= info.max:
                raise OverflowError(f"sum: a row sum does not fit {dt} (PyCauset does not wrap; NumPy would)")
        return vector([total], dtype=dt)
    if isinstance(a, _native.MatrixBase) and not a._pending:
        # The reduce family: exact integer sums, float sums in an order fixed by the shape (any
        # thread count, the same bits). None: a pending product ((ones @ A) @ B, two
        # matrix-vector products), the column sums of causal bits (their bit kernels), or bits in a
        # file read with explicit reads (the bit row pass reads those).
        out = _native._sum_axis(a, axis % 2)
        if out is not None:
            return out
    # Ones in the sum's dtype: the product's promotion gives NumPy's (bool or int32 with int64 is
    # int64, uint8 with uint64 uint64, float32 with float32 float32).
    dt = _SUM_DTYPE.get(str(a.dtype), str(a.dtype))
    rows, cols = a.shape
    try:
        if axis % 2 == 1:
            out = a @ vector(_np.ones(cols), dtype=dt)
        else:
            out = vector(_np.ones(rows), dtype=dt) @ a
        # The product's value bounds give uint64 when the bound passes int64 and no value is
        # negative; sums of a signed matrix that all fit int64 are int64 as NumPy's
        # (a sum of [[2**62, 1]] * 2 rows is int64). A sum past int64 stays exact in uint64.
        if dt == "int64" and str(out.dtype) == "uint64":
            if not len(out) or int(out.max()) <= _np.iinfo(_np.int64).max:
                out = out.astype("int64")
        return out
    except OverflowError:
        if dt not in ("int64", "uint64"):
            raise
    # The product's range rule refused: its bound needs a sign and passes int64, though the sums
    # themselves may not ([[2**62] * 3, [1, 2, -3]] summed along rows is [3 * 2**62, 0], uint64).
    # Each sum exactly (an exact int each), then the documented choice: int64 when
    # they fit it, uint64 when non-negative, else the error.
    # Blocks of lines exported as exact Python ints (a line at a time took 4.6 us a row).
    t = a if axis % 2 == 1 else a.T
    n_lines, width = (rows, cols) if axis % 2 == 1 else (cols, rows)
    step = builtins.max(1, (1 << 20) // builtins.max(1, width))
    sums = [int(builtins.sum(line)) for i0 in range(0, n_lines, step)
            for line in t[i0:builtins.min(n_lines, i0 + step), :].tolist()]
    if dt == "int64" and all(-(2**63) <= v < 2**63 for v in sums):
        return vector(_np.array(sums, dtype=_np.int64))
    if all(0 <= v < 2**64 for v in sums):
        return vector(_np.array(sums, dtype=_np.uint64))
    # The message names sum, not the matmul it is computed with.
    fits = "uint64" if dt == "uint64" else "int64 / uint64"
    raise OverflowError(f"sum: a {'row' if axis % 2 == 1 else 'column'} sum does not fit {fits} "
                        "(PyCauset does not wrap; NumPy would)")


def trace(a: Any) -> Any:
    """The sum of the diagonal of a matrix (NumPy's `trace`).

    Computed in the engine for every dtype, structure and view; for a lazy product `A @ B` (dense
    float operands and the causal `C @ C`; Lazy Evaluation), from A and B (O(n^2), not the
    product). Any other `A @ B` is computed when written (`C @ C.T`, a structured operand), so
    `trace(A @ B)` costs the product there.

    Parameters
    ----------
    a : matrix or array-like
        The matrix (the diagonal runs to min(rows, cols)).

    Returns
    -------
    int, float or complex
        An exact `int` for integer and bool matrices, `float` or `complex` otherwise.

    Examples
    --------
    import pycauset as pc

    print(pc.trace(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])))  # 5.0
    # read from the structure, no elements stored
    print(pc.trace(pc.identity(1000)))  # 1000.0

    See Also
    --------
    diagonal : the diagonal of a matrix as a vector
    sum : the sum of all elements, or along an axis
    det : the determinant
    """
    return _ops.trace(a)


def _method_sum(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None, keepdims: Any = _NO_VALUE,
                initial: Any = _NO_VALUE, where: Any = _NO_VALUE) -> Any:
    """The sum of all elements, or along an axis: `pycauset.sum(self, axis)` (NumPy's ndarray.sum)."""
    _unsupported("sum", dtype=dtype, out=out, keepdims=keepdims, initial=initial, where=where)
    return sum(self, axis=axis)


def _method_mean(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None, keepdims: Any = _NO_VALUE,
                 where: Any = _NO_VALUE) -> Any:
    """The mean of all elements, or along an axis (NumPy's ndarray.mean): the sum over the count."""
    _unsupported("mean", dtype=dtype, out=out, keepdims=keepdims, where=where)
    if axis is None:
        n = self.size if isinstance(self, _native.VectorBase) else self.rows() * self.cols()
        if n == 0:
            return float("nan")  # NumPy's mean of nothing (not a ZeroDivisionError)
        return sum(self) / n
    axis = _axis_of(self, axis, "mean")
    half = {"float16": "float32", "complex_float16": "complex_float32"}.get(str(self.dtype))
    if half and isinstance(self, _native.MatrixBase) and self.shape[axis] > 0:
        # NumPy adds a float16 mean in float32 (60000 + 60000 is inf in float16; their mean, 60000,
        # is not); complex_float16 likewise in complex64 (a row of 66 x 1000 is
        # inf + nan j in complex_float16). The sums of the cast (additions only: a product with ones made 0 * inf
        # parts nan, and BLAS's last bits followed the thread count), the means rounded once.
        s = sum(_native._cast(self, half), axis=axis)
        return _native._cast(s / self.shape[axis], str(self.dtype))
    try:
        s = sum(self, axis=axis)
    except OverflowError:
        # Integer column sums past 64 bits have no integer dtype; the mean is a float anyway
        # (NumPy's is float64 too).
        s = sum(_native._cast(self, "float64"), axis=axis)
    n = self.shape[axis]
    if n == 0 and not isinstance(s, (_native.MatrixBase, _native.VectorBase)):
        return float("nan")  # NumPy's mean of nothing (an empty vector's raised ZeroDivisionError)
    return s / n


def _method_any(self: Any, axis: int | None = None, out: Any = None, keepdims: Any = _NO_VALUE,
                where: Any = _NO_VALUE) -> Any:
    """Whether any element is non-zero, or each column / row's (NumPy's ndarray.any)."""
    _unsupported("any", out=out, keepdims=keepdims, where=where)
    if axis is None:
        return sum(self != 0) > 0
    return sum(self != 0, axis=_axis_of(self, axis, "any")) > 0


def _method_all(self: Any, axis: int | None = None, out: Any = None, keepdims: Any = _NO_VALUE,
                where: Any = _NO_VALUE) -> Any:
    """Whether every element is non-zero, or each column / row's (NumPy's ndarray.all)."""
    _unsupported("all", out=out, keepdims=keepdims, where=where)
    if axis is None:
        n = self.size if isinstance(self, _native.VectorBase) else self.rows() * self.cols()
        return sum(self != 0) == n
    axis = _axis_of(self, axis, "all")
    nz = sum(self != 0, axis=axis)
    return nz == self.shape[axis]


def _method_max(self: Any, axis: Any = None, out: Any = None, keepdims: Any = _NO_VALUE, initial: Any = _NO_VALUE,
                where: Any = True) -> Any:
    """The largest element, or along an axis: `pycauset.max(self, axis)` (NumPy's ndarray.max)."""
    return _extreme(self, 1, "max", axis, out, keepdims, initial, where)


def _method_min(self: Any, axis: Any = None, out: Any = None, keepdims: Any = _NO_VALUE, initial: Any = _NO_VALUE,
                where: Any = True) -> Any:
    """The smallest element, or along an axis: `pycauset.min(self, axis)` (NumPy's ndarray.min)."""
    return _extreme(self, 0, "min", axis, out, keepdims, initial, where)
