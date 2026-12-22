"""Reductions: sum, prod, max, min, ptp, mean, std, var, argmax, argmin, count_nonzero, the nan*
forms, norm, trace, and the ndarray methods built on them (x.sum(axis), x.mean(axis), x.std(),
x.argmax(), ...), which take NumPy's keyword signatures. Every one is an engine call on the reduce
family, whole or along an axis (keepdims: a 1 x n / n x 1 matrix)."""
from __future__ import annotations

import builtins
import math
from typing import Any

import numpy as _np

from .. import ops as _ops
from ..context import native as _native
from ..dtypes import normalize_dtype as _normalize_dtype
from ..warnings import warn as _warn
from . import inplace as _inplace
from .construct import vector

# NumPy's keyword signatures (np.sum(x), np.max(x) call the methods with them): a keyword with a
# non-default value that is not supported raises TypeError.
_NO_VALUE = object()


def _unsupported(name: str, **given: Any) -> None:
    for key, value in given.items():
        if value is not None and value is not _NO_VALUE and not (key == "keepdims" and value is False) and \
                not (key == "where" and value is True):
            raise TypeError(f"{name}: {key}={value!r} is not supported")


def _keep(name: str, keepdims: Any) -> bool:
    if keepdims is _NO_VALUE or keepdims is None:
        return False
    if not isinstance(keepdims, (bool, _np.bool_)):
        raise TypeError(f"{name}: keepdims must be a bool, not {type(keepdims).__name__}")
    return bool(keepdims)


def _along(x: Any, axis: Any, keepdims: Any, name: str, whole: Any, op: str | None, post: Any = None) -> Any:
    """NumPy's reduction `name` of x: whole(a) with axis None, else the engine's `op` of each line
    (post(result, matrix, axis) applied; op None: post(None, ...) is the result), a 1 x n / n x 1
    matrix with keepdims. A vector's only axis is the whole reduction (keepdims: a vector of one);
    a transposed vector is its 1 x n row."""
    a = _ops._import_operand(x)
    keep = _keep(name, keepdims)
    if axis is None:
        if keep:
            raise TypeError(f"{name}: keepdims=True is supported with an axis only")
        return whole(a)
    axis = _axis_of(a, axis, name)
    m = a
    if isinstance(a, _native.VectorBase):
        if not a.is_transposed():
            if not keep:
                return whole(a)
            m, axis, keep = _native._row_matrix(a), 1, False  # (NumPy's shape (1,))
        else:
            m = _native._row_matrix(a)
    r = _native._reduce_axis(m, op, axis) if op else None
    if post is not None:
        r = post(r, m, axis)
    if keep:
        row = _native._row_matrix(r)
        return row if axis == 0 else row.T
    return r


def _as_dtype(v: Any, dt: str) -> Any:
    """v in dtype dt (exact values: the compute type's results of max, min, ptp)."""
    if str(v.dtype) == dt:
        return v
    return v != 0 if dt == "bool" else _native._cast(v, dt)


def _keeps_dtype(r: Any, m: Any, axis: int) -> Any:
    return _as_dtype(r, str(m.dtype))


def _extreme(x: Any, which: int, name: str, axis: Any, out: Any, keepdims: Any, initial: Any, where: Any) -> Any:
    _unsupported(name, out=out, initial=initial, where=where)

    def whole(a: Any) -> Any:
        v = _native._extremes(a)[which]
        return bool(v) if str(a.dtype) == "bool" else v

    return _along(x, axis, keepdims, name, whole, name, _keeps_dtype)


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
    axis : int or None
        `None`: the whole array; `0` each column, `1` (or `-1`) each row (a vector in the dtype).
    out : None
        Not supported.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.
    initial : <no value>
        Not supported.
    where : bool
        Only True.

    Returns
    -------
    int, bool, float, complex or DenseVector
        The largest element (along an axis: a vector of the operand's dtype).

    Raises
    ------
    ValueError
        Empty input (along an axis: an empty line).
    TypeError
        A keyword other than its default.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, -7], [3, 2] ])
    assert pc.max(A) == 3 and A.min() == -7
    print(pc.max(A, axis=0))  # [3 2]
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
    axis : int or None
        `None`: the whole array; `0` each column, `1` (or `-1`) each row (a vector in the dtype).
    out : None
        Not supported.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.
    initial : <no value>
        Not supported.
    where : bool
        Only True.

    Returns
    -------
    int, bool, float, complex or DenseVector
        The smallest element (along an axis: a vector of the operand's dtype).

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


def norm(x: Any, ord: Any = None, axis: Any = None, keepdims: Any = False) -> Any:
    """The norm of a vector or matrix, or of each row or column, with NumPy's `ord` values, computed in the engine.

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
    axis : None, int or pair of int
        `None`: the whole vector or matrix. An integer: the vector norm of each column (`0`) or
        row (`1`, `-1`), one engine pass (a structured class's zeros counted, not read). A pair:
        the matrix norm, `(1, 0)` that of the transpose.
    keepdims : bool
        With an integer axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    float or vector
        The norm; with an integer axis a vector of NumPy's dtype (float64 for integers and bool,
        a real float of the input's precision otherwise), summed in double.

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
    print(pc.norm(A, 2))  # 5.464985704219043
    # the 1-norm of each column
    print(pc.norm(A, 1, axis=0))  # [4. 6.]

    See Also
    --------
    cond : the condition number
    svdvals : the singular values only
    vecdot : the conjugate dot product of two vectors
    sum : the sum of all elements, or along an axis
    """

    if axis is None:
        if _keep("norm", keepdims):
            raise TypeError("norm: keepdims=True is supported with an axis only")
        return _ops.norm(x, ord=ord)  # traced (last_io_trace), every ord
    if isinstance(axis, (tuple, list)):
        if len(axis) == 1:
            axis = axis[0]
        elif len(axis) == 2:
            a = _ops._import_operand(x)
            ndim = 1 if isinstance(a, _native.VectorBase) and not a.is_transposed() else 2
            if ndim == 1:
                raise ValueError("Improper number of dimensions to norm.")  # NumPy's
            r, c = (_axis_of(a, ax, "norm") for ax in axis)
            if r == c:
                raise ValueError("Duplicate axes given.")  # NumPy's
            if _keep("norm", keepdims):
                raise TypeError("norm: keepdims=True is supported with an integer axis only")
            return _ops.norm(a if r == 0 else a.T, ord=ord)
        else:
            raise ValueError("Improper number of dimensions to norm.")  # NumPy's
    if isinstance(ord, str):
        raise ValueError(f"Invalid norm order '{ord}' for vectors")  # NumPy's
    p = 2.0 if ord is None else float(ord)

    def lines(_: Any, m: Any, ax: int) -> Any:
        return _as_dtype(_native._norm_axis(m, p, ax), _NORM_DTYPE.get(str(m.dtype), "float64"))

    return _along(x, axis, keepdims, "norm", lambda a: _ops.norm(a, ord=ord), None, lines)


# NumPy's dtype of a vector norm: a real float of a float or complex input's precision, float64
# for integers and bool.
_NORM_DTYPE = {"float16": "float16", "float32": "float32", "complex_float16": "float16", "complex_float32": "float32",
               "complex64": "float32"}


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


def sum(x: Any, axis: int | None = None, keepdims: bool = False) -> Any:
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
    keepdims : bool
        With an axis: the sums as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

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
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(1000, seed=1).C
    # the number of relations of a causal set
    print(pc.sum(C))  # 248886

    See Also
    --------
    max : the largest element
    min : the smallest element
    trace : the sum of the diagonal
    norm : vector and matrix norms
    """
    return _along(x, axis, keepdims, "sum", _native.sum, "sum", _sum_post)


def _sum_post(out: Any, a: Any, axis: int) -> Any:
    """The engine's sums, or (None) the product route's: ones @ A (a pending product's as
    (ones @ A) @ B, two matrix-vector products; the column sums of bits and the views over them
    through the bit kernels; the sums of bits in a file read with explicit reads, Windows)."""
    if out is not None:
        return out
    # Ones in the sum's dtype: the product's promotion gives NumPy's (bool or int32 with int64 is
    # int64, uint8 with uint64 uint64, float32 with float32 float32).
    dt = _native._accumulate_dtype(str(a.dtype))  # (NumPy's: int64 / uint64 for integers and bool)
    rows, cols = a.shape
    if axis == 1:
        out = a @ vector(_np.ones(cols), dtype=dt)
    else:
        out = vector(_np.ones(rows), dtype=dt) @ a
    # The product's value bounds give uint64 when the bound passes int64 and no value is
    # negative; sums of a signed matrix that all fit int64 are int64 as NumPy's.
    if dt == "int64" and str(out.dtype) == "uint64":
        if not len(out) or int(out.max()) <= _np.iinfo(_np.int64).max:
            out = out.astype("int64")
    return out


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


_NAN = float("nan")


def _nan_warn(message: str) -> None:
    _warn(message, RuntimeWarning)


def prod(a: Any, axis: int | None = None, keepdims: bool = False) -> Any:
    """The product of all elements, or of each row or column (NumPy's `prod`). Also the method
    `x.prod(axis)`.

    Every structure and view is read in place: a triangle's structural zeros make its product 0, a
    repeated value (bits, a constant) is a power. Integers are exact and never wrap: past int64
    (signed and bool input) or uint64 (unsigned input) it raises `OverflowError` where NumPy wraps.
    Floats are multiplied in double precision, complex numbers in complex128 (NumPy's
    `(ac - bd) + (ad + bc)i`), in an order fixed by the shape.

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: every element; `0` each column, `1` (or `-1`) each row.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    int, float, complex or DenseVector
        With `axis=None` an exact `int` (integer and bool input), `float` or `complex`; along an
        axis a vector of NumPy's dtype (int64 / uint64 for integers and bool, else the input's).

    Raises
    ------
    OverflowError
        An integer product past int64 (uint64 for unsigned input).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, 2], [3, 4] ])
    print(pc.prod(A))          # 24
    print(pc.prod(A, axis=0))  # [3 8]

    See Also
    --------
    sum : the sum of all elements, or along an axis
    """
    return _along(a, axis, keepdims, "prod", _native._prod, "prod")


def count_nonzero(a: Any, axis: int | None = None, *, keepdims: bool = False) -> Any:
    """The number of non-zero elements, or of each row or column (NumPy's `count_nonzero`).

    A causal matrix is counted by its set bits (popcounts), a structured class's implicit zeros in
    O(1) a row; nan counts as non-zero.

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: every element; `0` each column, `1` (or `-1`) each row.
    keepdims : bool
        With an axis: the counts as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    int or DenseVector
        The count (along an axis an int64 vector).

    Examples
    --------
    import pycauset as pc

    C = pc.causal_matrix(4)
    print(pc.count_nonzero(C))  # 0
    print(pc.count_nonzero(pc.matrix([ [0, 1], [2, 0] ]), axis=0))  # [1 1]

    See Also
    --------
    sum : the sum of all elements, or along an axis
    """
    return _along(a, axis, keepdims, "count_nonzero", lambda m: _native._count(m, False), "count_nonzero")


def ptp(a: Any, axis: int | None = None, keepdims: bool = False) -> Any:
    """The range, `max - min`, of all elements or of each row or column (NumPy's `ptp`). Also the
    method `x.ptp(axis)`.

    From the extremes (`pc.max` / `pc.min`, kept with the object). Integers are exact: the whole
    range is a Python `int` (NumPy wraps it in the dtype: int8 `[-100, 100]` gives -56 there,
    200 here); along an axis a range past the dtype raises `OverflowError`. bool raises TypeError,
    as NumPy (no boolean subtraction).

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: every element; `0` each column, `1` (or `-1`) each row.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    int, float, complex or DenseVector
        The range (along an axis: a vector of the operand's dtype).

    Raises
    ------
    TypeError
        bool input.
    ValueError
        Empty input.
    OverflowError
        Along an axis, an integer range past the dtype.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, 5], [3, 2] ])
    print(pc.ptp(A))          # 4
    print(pc.ptp(A, axis=1))  # [4 1]

    See Also
    --------
    max : the largest element
    min : the smallest element
    """
    x = _ops._import_operand(a)
    if str(x.dtype) == "bool":
        raise TypeError("ptp: numpy boolean subtract, the `-` operator, is not supported (bool input)")

    def whole(m: Any) -> Any:
        lo, hi = _native._extremes(m)
        return hi - lo

    return _along(x, axis, keepdims, "ptp", whole, "ptp", _keeps_dtype)


def _argextreme(a: Any, axis: Any, keepdims: Any, name: str, high: bool) -> Any:
    return _along(a, axis, keepdims, name, lambda m: _native._arg_extreme(m, high), name)


def argmax(a: Any, axis: int | None = None, *, keepdims: bool = False) -> Any:
    """The position of the largest element: in the flattened (row-major) order, or along each row
    or column (NumPy's `argmax`). Also the method `x.argmax(axis)`.

    The first occurrence wins; a nan is larger than everything (the first nan); complex numbers in
    NumPy's lexicographic order. Every structure and view is read in place (a causal matrix by its
    first set bit, a transpose in its own row-major order).

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: the flat index; `0` the row of each column's maximum, `1` (or `-1`) the column of
        each row's.
    keepdims : bool
        With an axis: the positions as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    int or DenseVector
        The position (along an axis an int64 vector).

    Raises
    ------
    ValueError
        Empty input (along an axis: an empty line).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, 7], [7, 2] ])
    print(pc.argmax(A))          # 1
    print(pc.argmax(A, axis=0))  # [1 0]

    See Also
    --------
    argmin : the position of the smallest element
    max : the largest element
    """
    return _argextreme(a, axis, keepdims, "argmax", True)


def argmin(a: Any, axis: int | None = None, *, keepdims: bool = False) -> Any:
    """The position of the smallest element: in the flattened (row-major) order, or along each row
    or column (NumPy's `argmin`). Also the method `x.argmin(axis)`.

    The first occurrence wins; a nan is smaller than everything (the first nan); complex numbers in
    NumPy's lexicographic order.

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: the flat index; `0` the row of each column's minimum, `1` (or `-1`) the column of
        each row's.
    keepdims : bool
        With an axis: the positions as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    int or DenseVector
        The position (along an axis an int64 vector).

    Raises
    ------
    ValueError
        Empty input (along an axis: an empty line).

    Examples
    --------
    import pycauset as pc

    C = pc.causal_matrix(3)
    print(pc.argmin(C))  # 0

    See Also
    --------
    argmax : the position of the largest element
    min : the smallest element
    """
    return _argextreme(a, axis, keepdims, "argmin", False)


# NumPy's dtype of var / std along an axis: a float input's own precision (complex: its real
# part's), float64 otherwise.
_VAR_DTYPE = {"float16": "float16", "float32": "float32", "complex_float16": "float16", "complex_float32": "float32"}


def _variance(a: Any, axis: Any, ddof: Any, keepdims: Any, name: str, root: bool) -> Any:
    if isinstance(ddof, (bool, _np.bool_)) or not isinstance(ddof, (int, float, _np.integer, _np.floating)):
        raise TypeError(f"{name}: ddof must be a number, not {type(ddof).__name__}")

    def divisor(n: int) -> Any:  # n - ddof, with NumPy's warning
        d = builtins.max(n - ddof, 0)
        if d <= 0:
            _nan_warn("Degrees of freedom <= 0 for slice")
        return d

    def whole(m: Any) -> Any:
        n = m.size if isinstance(m, _native.VectorBase) else m.rows() * m.cols()
        s, d = _native._sq_deviations(m), divisor(n)
        v = s / d if d > 0 else (_NAN if s == 0 or s != s else math.inf)
        return math.sqrt(v) if root else v

    def post(s: Any, m: Any, ax: int) -> Any:
        d = divisor(m.shape[ax])
        v = s / float(d) if d > 0 else s * math.inf  # (0 * inf: nan, as NumPy's 0 / 0)
        if root:
            from .ufuncs import sqrt

            v = sqrt(v)
        return _as_dtype(v, _VAR_DTYPE.get(str(m.dtype), "float64"))

    return _along(a, axis, keepdims, name, whole, "sqdev", post)


def var(a: Any, axis: int | None = None, ddof: float = 0, keepdims: bool = False) -> Any:
    """The variance of all elements, or of each row or column (NumPy's `var`). Also the method
    `x.var(axis, ddof=...)`.

    `sum(|x - mean|**2) / (n - ddof)` in double precision, in one pass over the values (each
    span's mean and squared deviations, joined as Chan et al.; NumPy's value to rounding; a
    complex input gives a real result). With `n - ddof <= 0` it warns, as NumPy
    ("Degrees of freedom <= 0 for slice"), and gives inf (nan for no spread).

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: every element; `0` each column, `1` (or `-1`) each row.
    ddof : int or float
        Delta degrees of freedom: the divisor is `n - ddof`.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    float or DenseVector
        The variance (along an axis a vector: float16 / float32 for that precision of float or
        complex input, float64 otherwise).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    print(pc.var(A))          # 1.25
    print(pc.var(A, axis=0, ddof=1))  # [2. 2.]

    See Also
    --------
    std : the standard deviation
    """
    return _variance(a, axis, ddof, keepdims, "var", False)


def std(a: Any, axis: int | None = None, ddof: float = 0, keepdims: bool = False) -> Any:
    """The standard deviation of all elements, or of each row or column (NumPy's `std`): the
    square root of `var`. Also the method `x.std(axis, ddof=...)`, so `np.std(M)` runs here.

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: every element; `0` each column, `1` (or `-1`) each row.
    ddof : int or float
        Delta degrees of freedom: the variance's divisor is `n - ddof`.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    float or DenseVector
        The standard deviation (along an axis a vector, as `var`).

    Examples
    --------
    import pycauset as pc

    print(pc.std(pc.vector([1.0, 3.0])))  # 1.0

    See Also
    --------
    var : the variance
    """
    return _variance(a, axis, ddof, keepdims, "std", True)


def nansum(a: Any, axis: int | None = None, keepdims: bool = False) -> Any:
    """The sum with every nan counted as zero (NumPy's `nansum`): of all elements, or of each row
    or column. All nan (or empty) sums to 0. Integers have no nan: `sum`.

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: every element; `0` each column, `1` (or `-1`) each row.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    int, float, complex or DenseVector
        As `sum`.

    Examples
    --------
    import pycauset as pc

    print(pc.nansum(pc.vector([1.0, float("nan"), 2.0])))  # 3.0

    See Also
    --------
    sum : the sum, nan included
    nanmean : the mean of the values that are not nan
    """
    return _along(a, axis, keepdims, "nansum", _native._nansum, "nansum")


def _nan_extreme(a: Any, axis: Any, keepdims: Any, name: str, which: int) -> Any:
    def whole(m: Any) -> Any:
        v = _native._nanextremes(m)[which]
        if str(m.dtype) == "bool":
            return bool(v)
        if v != v:
            _nan_warn("All-NaN slice encountered")
        return v

    def post(r: Any, m: Any, ax: int) -> Any:
        if _native._count(r, True) < len(r):
            _nan_warn("All-NaN slice encountered")
        return _as_dtype(r, str(m.dtype))

    return _along(a, axis, keepdims, name, whole, name, post)


def nanmax(a: Any, axis: int | None = None, keepdims: bool = False) -> Any:
    """The largest element with nan passed over (NumPy's `nanmax`): of all elements, or of each row
    or column. Where every element is nan: nan, with NumPy's RuntimeWarning ("All-NaN slice
    encountered").

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: every element; `0` each column, `1` (or `-1`) each row.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    int, bool, float, complex or DenseVector
        As `max`.

    Raises
    ------
    ValueError
        Empty input.

    Examples
    --------
    import pycauset as pc

    print(pc.nanmax(pc.vector([1.0, float("nan"), 2.0])))  # 2.0

    See Also
    --------
    max : the largest element, nan if any is
    nanmin : the smallest element with nan passed over
    """
    return _nan_extreme(a, axis, keepdims, "nanmax", 1)


def nanmin(a: Any, axis: int | None = None, keepdims: bool = False) -> Any:
    """The smallest element with nan passed over (NumPy's `nanmin`): of all elements, or of each
    row or column. Where every element is nan: nan, with NumPy's RuntimeWarning ("All-NaN slice
    encountered").

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: every element; `0` each column, `1` (or `-1`) each row.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    int, bool, float, complex or DenseVector
        As `min`.

    Raises
    ------
    ValueError
        Empty input.

    Examples
    --------
    import pycauset as pc

    print(pc.nanmin(pc.vector([1.0, float("nan"), 2.0])))  # 1.0

    See Also
    --------
    min : the smallest element, nan if any is
    nanmax : the largest element with nan passed over
    """
    return _nan_extreme(a, axis, keepdims, "nanmin", 0)


def _is_int(dt: str) -> bool:
    return dt == "bool" or dt.startswith(("int", "uint"))


def mean(a: Any, axis: int | None = None, keepdims: bool = False) -> Any:
    """The mean of all elements, or of each row or column (NumPy's `mean`): the sum over the count.
    Also the method `x.mean(axis)`.

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: every element; `0` each column, `1` (or `-1`) each row.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    float, complex or DenseVector
        The mean (NumPy's dtype along an axis: float64 for integers and bool, else the input's).

    Examples
    --------
    import pycauset as pc

    print(pc.mean(pc.matrix([ [1, 2], [3, 4] ]), axis=0))  # [2. 3.]

    See Also
    --------
    sum : the sum of all elements, or along an axis
    nanmean : the mean of the values that are not nan
    """

    def whole(m: Any) -> Any:
        n = m.size if isinstance(m, _native.VectorBase) else m.rows() * m.cols()
        if n == 0:
            _nan_warn("Mean of empty slice")
            return _NAN  # NumPy's mean of nothing (not a ZeroDivisionError)
        return _native.sum(m) / n

    def post(_: Any, m: Any, ax: int) -> Any:
        n = m.shape[ax]
        if n == 0:
            _nan_warn("Mean of empty slice")
        half = {"float16": "float32", "complex_float16": "complex_float32"}.get(str(m.dtype))
        if half and n > 0:
            # NumPy adds a float16 mean in float32 (60000 + 60000 is inf in float16; their mean,
            # 60000, is not); complex_float16 likewise in complex64. The means rounded once.
            s = _native._reduce_axis(_native._cast(m, half), "sum", ax)
            return _native._cast(s / n, str(m.dtype))
        try:
            s = _sum_post(_native._reduce_axis(m, "sum", ax), m, ax)
        except OverflowError:
            # Integer sums past 64 bits have no integer dtype; the mean is a float anyway
            # (NumPy's is float64 too).
            s = _native._reduce_axis(_native._cast(m, "float64"), "sum", ax)
        return s / n if n else s * _NAN

    return _along(a, axis, keepdims, "mean", whole, None, post)


def nanmean(a: Any, axis: int | None = None, keepdims: bool = False) -> Any:
    """The mean of the elements that are not nan (NumPy's `nanmean`): of all elements, or of each
    row or column. Where every element is nan: nan, with NumPy's RuntimeWarning ("Mean of empty
    slice"). Integers have no nan: `mean`.

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: every element; `0` each column, `1` (or `-1`) each row.
    keepdims : bool
        With an axis: the result as a 1 x n (axis 0) or n x 1 (axis 1) matrix.

    Returns
    -------
    float, complex or DenseVector
        As `mean`.

    Examples
    --------
    import pycauset as pc

    print(pc.nanmean(pc.vector([1.0, float("nan"), 2.0])))  # 1.5

    See Also
    --------
    mean : the mean, nan included
    nansum : the sum with nan as 0
    """
    x = _ops._import_operand(a)
    if _is_int(str(x.dtype)):
        return mean(x, axis=axis, keepdims=keepdims)

    def whole(m: Any) -> Any:
        c = _native._count(m, True)
        if c == 0:
            _nan_warn("Mean of empty slice")
            return complex(_NAN, _NAN) if str(m.dtype).startswith("complex") else _NAN
        return _native._nansum(m) / c

    def post(s: Any, m: Any, ax: int) -> Any:
        c = _native._reduce_axis(m, "count_notnan", ax)
        if _native._contains(c, True):
            _nan_warn("Mean of empty slice")
        return _as_dtype(s / c, str(m.dtype))

    return _along(x, axis, keepdims, "nanmean", whole, "nansum", post)


# The running sums and products (the scan family: documentation/dev/design/SCAN_FAMILY.md).
def _np_name(dt: str) -> str:
    """A PyCauset dtype's NumPy name (complex32, which NumPy lacks, as complex64)."""
    return {"complex_float16": "complex64", "complex_float32": "complex64", "complex_float64": "complex128"}.get(dt, dt)


def _scan_dtype(name: str, src: str, dtype: Any) -> str | None:
    """`dtype=` of the scan `name` checked: a dtype the operand casts to safely (NumPy's
    can_cast(..., "safe")), not bool; None for NumPy's own."""
    if dtype is None:
        return None
    dt = _normalize_dtype(dtype, np_module=_np)
    if dt is None or dt == "bool":
        raise TypeError(f"{name}: dtype={dtype!r} is not supported")
    half = dt == "complex_float16"
    safe = dt == src or (src in ("bool", "int8", "uint8", "float16", "complex_float16") if half else
                         _np.can_cast(_np_name(src), _np_name(dt), "safe"))
    if not safe:
        raise TypeError(f"{name}: dtype={dtype!r} is not a safe cast of {src} (only a dtype it casts to safely)")
    return dt


def _scan(name: str, a: Any, axis: Any, dtype: Any, out: Any) -> Any:
    x = _ops._import_operand(a)
    dt = _scan_dtype(name, str(x.dtype), dtype)
    if axis is not None:
        axis = _axis_of(x, axis, name)
    if isinstance(x, _native.VectorBase):
        if x.is_transposed() and axis == 0:  # (a 1 x n row: each column of one element)
            return _inplace.maybe_into(out, lambda: _native._scan(_native._row_matrix(x), name, 0, dt), name)
        return _inplace.maybe_into(out, lambda: _native._scan(x, name, 0, dt), name)
    return _inplace.maybe_into(out, lambda: _native._scan(x, name, -1 if axis is None else axis, dt), name)


_SCAN_DOC = """{summary} (NumPy's `{name}`).{method}

    {what} Every structure and view is read in place, in stored order (a causal matrix's
    bits, a triangle's structural zeros, a transpose as stored). Integers are exact and never wrap:
    past the result dtype (int64 for signed and bool input, uint64 for unsigned) it raises
    `OverflowError` where NumPy wraps. Floats run in NumPy's order, every prefix rounded to the
    result dtype (a float16 scan is rounded at each element, as NumPy's). Along the rows of an upper
    triangle or a diagonal the result is upper triangular (along the columns of a lower one, lower).

    Parameters
    ----------
    a : vector, matrix or array-like
        The operand.
    axis : int or None
        `None`: the elements in C order (a vector of `rows * cols` values); `0` down each column,
        `1` (or `-1`) along each row.
    dtype : dtype, optional
        The result dtype: one the operand casts to safely (NumPy's `can_cast(..., "safe")`); the
        default is NumPy's.
    out : matrix or vector, optional
        Written with the result (its class, dtype and shape exactly).

    Returns
    -------
    DenseMatrix, TriangularMatrix or DenseVector
        The running values, the operand's shape (a vector for `axis=None`).

    Raises
    ------
    OverflowError
        An integer running value past the result dtype.
    TypeError
        A `dtype` the operand does not cast to safely, or bool.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, 2], [3, 4] ])
    print(pc.{name}(A, axis=1))  # {ex1}
    print(pc.{name}(A))          # {ex2}

    See Also
    --------
    {see}
    """


def cumsum(a: Any, axis: int | None = None, dtype: Any = None, out: Any = None) -> Any:
    return _scan("cumsum", a, axis, dtype, out)


def cumprod(a: Any, axis: int | None = None, dtype: Any = None, out: Any = None) -> Any:
    return _scan("cumprod", a, axis, dtype, out)


def nancumsum(a: Any, axis: int | None = None, dtype: Any = None, out: Any = None) -> Any:
    return _scan("nancumsum", a, axis, dtype, out)


def nancumprod(a: Any, axis: int | None = None, dtype: Any = None, out: Any = None) -> Any:
    return _scan("nancumprod", a, axis, dtype, out)


cumsum.__doc__ = _SCAN_DOC.format(
    summary="The running sum along an axis, or of every element in C order", name="cumsum",
    method=" Also the method `x.cumsum(axis)`.", what="Element k of a line is the sum of its elements 0 .. k.",
    ex1="[ [1 3] [3 7] ]", ex2="[ 1  3  6 10]", see="sum : the sum of all elements, or along an axis\n    "
    "nancumsum : the same with nan as 0")
cumprod.__doc__ = _SCAN_DOC.format(
    summary="The running product along an axis, or of every element in C order", name="cumprod",
    method=" Also the method `x.cumprod(axis)`.", what="Element k of a line is the product of its elements 0 .. k.",
    ex1="[ [ 1  2] [ 3 12] ]", ex2="[ 1  2  6 24]", see="prod : the product of all elements, or along an axis\n    "
    "nancumprod : the same with nan as 1")
nancumsum.__doc__ = _SCAN_DOC.format(
    summary="The running sum with nan taken as 0", name="nancumsum", method="",
    what="Element k of a line is the sum of its elements 0 .. k that are not nan (0 while all are).",
    ex1="[ [1 3] [3 7] ]", ex2="[ 1  3  6 10]", see="cumsum : the running sum, nan included\n    "
    "nansum : the sum with nan as 0")
nancumprod.__doc__ = _SCAN_DOC.format(
    summary="The running product with nan taken as 1", name="nancumprod", method="",
    what="Element k of a line is the product of its elements 0 .. k that are not nan (1 while all are).",
    ex1="[ [ 1  2] [ 3 12] ]", ex2="[ 1  2  6 24]", see="cumprod : the running product, nan included")


def _method_cumsum(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None) -> Any:
    """The running sum along an axis: `pycauset.cumsum(self, axis, dtype, out)` (NumPy's ndarray.cumsum)."""
    return cumsum(self, axis=axis, dtype=dtype, out=out)


def _method_cumprod(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None) -> Any:
    """The running product along an axis: `pycauset.cumprod(self, axis, dtype, out)` (NumPy's ndarray.cumprod)."""
    return cumprod(self, axis=axis, dtype=dtype, out=out)


def _method_sum(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None, keepdims: Any = _NO_VALUE,
                initial: Any = _NO_VALUE, where: Any = _NO_VALUE) -> Any:
    """The sum of all elements, or along an axis: `pycauset.sum(self, axis)` (NumPy's ndarray.sum)."""
    _unsupported("sum", dtype=dtype, out=out, initial=initial, where=where)
    return sum(self, axis=axis, keepdims=keepdims)


def _method_prod(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None, keepdims: Any = _NO_VALUE,
                 initial: Any = _NO_VALUE, where: Any = _NO_VALUE) -> Any:
    """The product of all elements, or along an axis: `pycauset.prod(self, axis)` (NumPy's ndarray.prod)."""
    _unsupported("prod", dtype=dtype, out=out, initial=initial, where=where)
    return prod(self, axis=axis, keepdims=keepdims)


def _method_mean(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None, keepdims: Any = _NO_VALUE,
                 where: Any = _NO_VALUE) -> Any:
    """The mean of all elements, or along an axis: `pycauset.mean(self, axis)` (NumPy's ndarray.mean)."""
    _unsupported("mean", dtype=dtype, out=out, where=where)
    return mean(self, axis=axis, keepdims=keepdims)


def _ddof(name: str, ddof: Any, correction: Any) -> Any:
    if correction is not _NO_VALUE:
        if ddof != 0:
            raise ValueError(f"{name}: ddof and correction can't be provided simultaneously.")
        return correction
    return ddof


def _method_var(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None, ddof: Any = 0,
                keepdims: Any = _NO_VALUE, *, where: Any = _NO_VALUE, mean: Any = _NO_VALUE,
                correction: Any = _NO_VALUE) -> Any:
    """The variance, or along an axis: `pycauset.var(self, axis, ddof)` (NumPy's ndarray.var)."""
    _unsupported("var", dtype=dtype, out=out, where=where, mean=mean)
    return var(self, axis=axis, ddof=_ddof("var", ddof, correction), keepdims=keepdims)


def _method_std(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None, ddof: Any = 0,
                keepdims: Any = _NO_VALUE, *, where: Any = _NO_VALUE, mean: Any = _NO_VALUE,
                correction: Any = _NO_VALUE) -> Any:
    """The standard deviation, or along an axis: `pycauset.std(self, axis, ddof)` (NumPy's ndarray.std)."""
    _unsupported("std", dtype=dtype, out=out, where=where, mean=mean)
    return std(self, axis=axis, ddof=_ddof("std", ddof, correction), keepdims=keepdims)


def _method_argmax(self: Any, axis: int | None = None, out: Any = None, *, keepdims: Any = _NO_VALUE) -> Any:
    """The position of the largest element: `pycauset.argmax(self, axis)` (NumPy's ndarray.argmax)."""
    _unsupported("argmax", out=out)
    return argmax(self, axis=axis, keepdims=keepdims)


def _method_argmin(self: Any, axis: int | None = None, out: Any = None, *, keepdims: Any = _NO_VALUE) -> Any:
    """The position of the smallest element: `pycauset.argmin(self, axis)` (NumPy's ndarray.argmin)."""
    _unsupported("argmin", out=out)
    return argmin(self, axis=axis, keepdims=keepdims)


def _method_ptp(self: Any, axis: int | None = None, out: Any = None, keepdims: Any = _NO_VALUE) -> Any:
    """The range max - min: `pycauset.ptp(self, axis)` (NumPy's ptp)."""
    _unsupported("ptp", out=out)
    return ptp(self, axis=axis, keepdims=keepdims)


def _method_any(self: Any, axis: int | None = None, out: Any = None, keepdims: Any = _NO_VALUE,
                where: Any = _NO_VALUE) -> Any:
    """Whether any element is non-zero, or each column / row's (NumPy's ndarray.any)."""
    _unsupported("any", out=out, where=where)
    return _along(self, axis, keepdims, "any", lambda m: _native._contains(m, False), "any")


def _method_all(self: Any, axis: int | None = None, out: Any = None, keepdims: Any = _NO_VALUE,
                where: Any = _NO_VALUE) -> Any:
    """Whether every element is non-zero, or each column / row's (NumPy's ndarray.all)."""
    _unsupported("all", out=out, where=where)
    return _along(self, axis, keepdims, "all", lambda m: not _native._contains(m, True), "all")


def _method_max(self: Any, axis: Any = None, out: Any = None, keepdims: Any = _NO_VALUE, initial: Any = _NO_VALUE,
                where: Any = True) -> Any:
    """The largest element, or along an axis: `pycauset.max(self, axis)` (NumPy's ndarray.max)."""
    return _extreme(self, 1, "max", axis, out, keepdims, initial, where)


def _method_min(self: Any, axis: Any = None, out: Any = None, keepdims: Any = _NO_VALUE, initial: Any = _NO_VALUE,
                where: Any = True) -> Any:
    """The smallest element, or along an axis: `pycauset.min(self, axis)` (NumPy's ndarray.min)."""
    return _extreme(self, 0, "min", axis, out, keepdims, initial, where)
