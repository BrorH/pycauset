"""Operations: products, element-wise arithmetic, reductions, linear algebra, bitwise."""
from __future__ import annotations

import builtins
import numbers as _numbers
from typing import Any

import numpy as _np

from .. import ops as _ops
from ..context import OPS_DEPS as _OPS_DEPS
from ..context import native as _native
from ..debug import debug as _debug
from ..debug import debug_time as _debug_time
from ..debug import enabled as _debug_enabled
from ..debug import matrix_desc as _matrix_desc
from ..dtypes import FLOAT_DTYPES as _FLOAT_DTYPES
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


def matmul(a: Any, b: Any) -> Any:
    """The matrix product `a @ b` (NumPy's `matmul`), the engine choosing the kernel by structure and dtype.

    Shapes as NumPy: `(m, k) @ (k, n)` is `(m, n)`, a matrix times a vector `(m, k) @ (k,)` is
    `(m,)`, `(k,) @ (k, n)` is `(n,)` (a transposed `(1, k)` vector gives the `(1, n)` row), two
    vectors their dot product. A transposed vector is PyCauset's own (not NumPy's): `v @ w.T`
    is the outer product and `v.T @ w` the scalar inner product, and a 1-D NumPy array beside
    one is a vector too (`ndarray(k,) @ v.T` is the `(k, n)` outer product, NumPy's `(1,) @ (1, n)`
    rule does not apply). A `BlockMatrix` operand gives a block matrix of lazy blocks.

    Parameters
    ----------
    a : matrix, vector or BlockMatrix
        The left operand.
    b : matrix, vector or BlockMatrix
        The right operand (`a`'s columns = `b`'s rows).

    Returns
    -------
    matrix, vector or scalar
        By the operands' ranks.

    Raises
    ------
    ValueError
        The inner dimensions differ.
    OverflowError
        An integer entry does not fit the 64-bit dtype: int64 for signed and bool operands (from
        2^63), uint64 for unsigned ones.

    Notes
    -----
    The values are NumPy's; the result keeps a structure when the product has it:

    | Operands | Result |
    |---|---|
    | identity `@` X, X `@` identity | X scaled (X's structure) |
    | upper triangular `@` upper triangular | `TriangularMatrix` (a diagonal only if both have one) |
    | causal `@` causal (strict bool triangles) | `TriangularMatrix` of path counts, int8 / int16 / int32 by n |
    | diagonal `@` diagonal | `DiagonalMatrix` |
    | diagonal `@` triangular, triangular `@` diagonal | `TriangularMatrix` of the triangle's orientation |
    | anything else (a lower triangle `T.T` included) | dense |

    Structured products skip structural zeros, so they differ from NumPy only where a skipped
    `0 * inf` or `0 * nan` would give nan. Integer products are exact: the dtype widens when an
    entry could leave NumPy's (judged from the operands' value ranges); past 64 bits an entry that
    does not fit raises `OverflowError` (DType System §5.1).

    A float or complex dense product of at least 16 x 16 and 65,536 elements, and the causal path
    count, is lazy: it is computed when first read, and `(A @ B) @ x`, `sum`, `trace` of it are
    computed from `A` and `B` (Lazy Evaluation guide).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    print(pc.matmul(A, A))           # the same as A @ A
    # [ [ 7. 10.]
    #   [15. 22.]]
    C = pc.causal_matrix([ [0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0] ])
    P = C @ C                        # P[i, j]: the number of chains i < k < j
    print(P)
    # [ [0 0 1 2]
    #   [0 0 0 1]
    #   [0 0 0 0]
    #   [0 0 0 0]]
    # the smallest integer dtype that holds the counts
    print(P.dtype)  # int8

    See Also
    --------
    dot : NumPy's dot
    vecdot : the conjugate dot product of two vectors
    outer : the outer product of two vectors
    matrix_power : an integer power by repeated squaring
    multiply : the element-wise product
    materialize : compute a lazy result and store it
    [[guides/Lazy Evaluation.md|Lazy Evaluation]]
    """
    # The one debug line for a product (the `@` operator has no Python layer:
    # a wrapper on `@` and this function both logged it).
    if _debug_enabled():
        _debug(f"matmul {_matrix_desc(a)} @ {_matrix_desc(b)}")
        with _debug_time("matmul"):
            return _ops.matmul(a, b, deps=_OPS_DEPS)
    return _ops.matmul(a, b, deps=_OPS_DEPS)


def dot(a: Any, b: Any) -> Any:
    """NumPy's `dot`: the inner product of two vectors, otherwise the matrix product.

    Parameters
    ----------
    a : vector, matrix or scalar
        The first operand.
    b : vector, matrix or scalar
        The second operand.

    Returns
    -------
    scalar, vector or matrix
        Two vectors: a scalar (no conjugation): an exact `int` for integers (NumPy wraps),
        computed in the type the value bounds give (int64, or uint64 when no product can be
        negative; [[guides/Value Bounds|Value Bounds]]): a result outside it raises
        `OverflowError`, so `[3037000500, -1]` with itself (9223372037000250001, past int64)
        raises though it fits uint64; `float` or `complex` otherwise. A transposed vector is
        the `(1, n)` row of `@`: `dot(v, w.T)` is `v @ w.T`, the outer product. A scalar
        operand: `a * b`, as NumPy. Otherwise `matmul`'s result.

    Raises
    ------
    ValueError
        Sizes that do not match.

    Examples
    --------
    import pycauset as pc

    v = pc.vector([1.0, 2.0, 3.0])
    # the inner product
    print(pc.dot(v, v))  # 14.0
    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    # matrix times vector
    print(pc.dot(A, pc.vector([1.0, 1.0])))  # [3. 7.]

    See Also
    --------
    matmul : the matrix product
    vecdot : the conjugate dot product of two vectors
    outer : the outer product of two vectors
    cross : the cross product of two 3-vectors
    """
    native_vector_base = _native.VectorBase
    a_is_vector = native_vector_base is not None and isinstance(a, native_vector_base)
    b_is_vector = native_vector_base is not None and isinstance(b, native_vector_base)

    # A scalar operand scales the other, as NumPy's dot of a 0-d array.
    if isinstance(a, _numbers.Number) or isinstance(b, _numbers.Number):
        return a * b
    # A transposed vector is the (1, n) row of `@`: `dot(v, w.T)` is `v @ w.T`, the outer product.
    if (a_is_vector and a.is_transposed()) or (b_is_vector and b.is_transposed()):
        return _ops.matmul(a, b, deps=_OPS_DEPS)
    if a_is_vector and b_is_vector:
        fn = getattr(a, "dot", None)
        if fn is None:
            raise TypeError("pycauset.dot: expected a vector-like object with a .dot(other) method")
        return fn(b)

    return _ops.matmul(a, b, deps=_OPS_DEPS)  # vector @ matrix is 1-D, as np.dot



def add(a: Any, b: Any) -> Any:
    """The element-wise sum `a + b` with NumPy's broadcasting (the `+` operator's function form).

    Matrices, vectors, NumPy arrays and nested lists are accepted (array-likes are imported); one
    operand may be a scalar. Shapes broadcast as NumPy's (equal or 1 per axis; a 1-D array or
    vector is a row). The result keeps a structure when the operation does (two triangles: a
    triangle).
    Integer results are exact: the dtype widens when the operands' values could leave NumPy's
    result dtype (no wrapping; past 64 bits `OverflowError`; DType System §5.1). Bool operands
    count in int8 for `+` / `-` (NumPy keeps bool); `bool * bool` stays bool.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand.
    b : matrix, vector, array-like or scalar
        The right operand.

    Returns
    -------
    matrix or vector
        Of the broadcast shape.

    Raises
    ------
    TypeError
        Two scalars, or an operand of no supported kind.
    ValueError
        Shapes that do not broadcast.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0, 3.0], [4.0, 5.0, 6.0] ])
    print(pc.add(A, 10))                        # a scalar
    # [ [11. 12. 13.]
    #   [14. 15. 16.]]
    print(pc.add(A, np.array([1.0, 0.0, -1.0])))  # a row, broadcast over the rows
    # [ [2. 2. 2.]
    #   [5. 5. 5.]]
    print(pc.add(A, A) == A + A)                # the function form of `+`
    # [ [1 1 1]
    #   [1 1 1]]

    See Also
    --------
    subtract : element-wise difference
    multiply : element-wise product
    divide : element-wise quotient
    matmul : the matrix product, not element-wise
    [[guides/Differences from NumPy.md|Differences from NumPy]]
    """
    return _ops.elementwise(lambda x, y: x + y, a, b, "add", deps=_OPS_DEPS)


def subtract(a: Any, b: Any) -> Any:
    """The element-wise difference `a - b` with NumPy's broadcasting (the `-` operator's function form).

    Matrices, vectors, NumPy arrays and nested lists are accepted (array-likes are imported); one
    operand may be a scalar. Shapes broadcast as NumPy's (equal or 1 per axis; a 1-D array or
    vector is a row). The result keeps a structure when the operation does (two triangles: a
    triangle).
    Integer results are exact: the dtype widens when the operands' values could leave NumPy's
    result dtype (no wrapping; past 64 bits `OverflowError`; DType System §5.1). Bool operands
    count in int8 for `+` / `-` (NumPy keeps bool); `bool * bool` stays bool.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand.
    b : matrix, vector, array-like or scalar
        The right operand.

    Returns
    -------
    matrix or vector
        Of the broadcast shape.

    Raises
    ------
    TypeError
        Two scalars, or an operand of no supported kind.
    ValueError
        Shapes that do not broadcast.

    Examples
    --------
    import pycauset as pc

    C = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
    D = pc.subtract(C, C.T)          # C - C.T: +1 above the diagonal, -1 below
    print(D)
    # [ [ 0  1  1]
    #   [-1  0  1]
    #   [-1 -1  0]]
    # bool - bool is int8 here (NumPy refuses bool subtraction)
    print(D.dtype)  # int8

    See Also
    --------
    add : element-wise sum
    multiply : element-wise product
    divide : element-wise quotient
    [[guides/Differences from NumPy.md|Differences from NumPy]]
    """
    return _ops.elementwise(lambda x, y: x - y, a, b, "subtract", deps=_OPS_DEPS)


def multiply(a: Any, b: Any) -> Any:
    """The element-wise product `a * b` with NumPy's broadcasting (the `*` operator's function form).

    Matrices, vectors, NumPy arrays and nested lists are accepted (array-likes are imported); one
    operand may be a scalar. Shapes broadcast as NumPy's (equal or 1 per axis; a 1-D array or
    vector is a row). The result keeps a structure when the operation does (two triangles: a
    triangle).
    Integer results are exact: the dtype widens when the operands' values could leave NumPy's
    result dtype (no wrapping; past 64 bits `OverflowError`; DType System §5.1). Bool operands
    count in int8 for `+` / `-` (NumPy keeps bool); `bool * bool` stays bool.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand.
    b : matrix, vector, array-like or scalar
        The right operand.

    Returns
    -------
    matrix or vector
        Of the broadcast shape.

    Raises
    ------
    TypeError
        Two scalars, or an operand of no supported kind.
    ValueError
        Shapes that do not broadcast.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, 2], [3, 4] ])
    print(pc.multiply(A, A))         # element by element, not the matrix product
    # [ [ 1  4]
    #   [ 9 16]]
    print(A @ A)                     # the matrix product, for comparison
    # [ [ 7 10]
    #   [15 22]]
    S = pc.symmetric([ [1.0, 2.0], [2.0, 3.0] ])
    # the structure is kept
    print(type(pc.multiply(S, S)).__name__)  # SymmetricMatrix

    See Also
    --------
    add : element-wise sum
    subtract : element-wise difference
    divide : element-wise quotient
    matmul : the matrix product, not element-wise
    [[guides/Differences from NumPy.md|Differences from NumPy]]
    """
    return _ops.elementwise(lambda x, y: x * y, a, b, "multiply", deps=_OPS_DEPS)


def divide(a: Any, b: Any) -> Any:
    """The element-wise quotient `a / b` with NumPy's broadcasting (the `/` operator's function form).

    Matrices, vectors, NumPy arrays and nested lists are accepted (array-likes are imported); one
    operand may be a scalar. Shapes broadcast as NumPy's (equal or 1 per axis; a 1-D array or
    vector is a row). The result keeps a structure when the operation does (two triangles: a
    triangle).
    Two integer or bool operands give the float that holds both: float32 for bool and 8 / 16-bit
    integers, float64 for 32 / 64-bit (NumPy: float64 always). A NumPy integer scalar divisor
    counts by its dtype (`int8 A / np.int8(3)` is float32); a Python `int` as 64-bit (float64).

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand.
    b : matrix, vector, array-like or scalar
        The right operand.

    Returns
    -------
    matrix or vector
        Of the broadcast shape.

    Raises
    ------
    TypeError
        Two scalars, or an operand of no supported kind.
    ValueError
        Shapes that do not broadcast.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1, 2], [3, 4] ])
    print(pc.divide(A, 2))           # integers divide to float64, as in NumPy
    # [ [0.5 1. ]
    #   [1.5 2. ]]
    print(pc.divide(A, 2).dtype)  # float64

    See Also
    --------
    add : element-wise sum
    subtract : element-wise difference
    multiply : element-wise product
    [[guides/Differences from NumPy.md|Differences from NumPy]]
    """
    return _ops.elementwise(lambda x, y: x / y, a, b, "divide", deps=_OPS_DEPS)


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

    return _ops.norm(x, ord=ord, deps=_OPS_DEPS)  # traced (last_io_trace), every ord


# NumPy's dtype of a sum along an axis: integers and bool accumulate in the 64-bit integer of
# their signedness, floats and complex in their own type.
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
    a = _ops._import_operand(x, deps=_OPS_DEPS)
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
    # Ones in the sum's dtype: the product's promotion gives NumPy's (bool or int32 with int64 is
    # int64, uint8 with uint64 uint64, float32 with float32 float32).
    if str(a.dtype) in _FLOAT_DTYPES and isinstance(a, _native.MatrixBase) and not a._pending:
        # Additions only, in an order fixed by the shape: a product with ones turned inf + 0i
        # into nan + nan i (NumPy's a.sum(axis) adds), and BLAS's real products had last bits
        # that depended on the thread count. A product not computed yet keeps the ones-vector
        # form: (ones @ A) @ B, two matrix-vector products; a closure over bits its bit kernels.
        out = _native._sum_axis_float(a, axis % 2)
        if out is not None:
            return out
    if axis % 2 == 0 and isinstance(a, _native.MatrixBase) and not a._pending:
        out = _native._sum_axis0_int(a)  # plain dense 8- to 32-bit integers (None otherwise)
        if out is not None:
            return out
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


def materialize(a: Any) -> Any:
    """`a` with its elements stored: a lazy result is computed, a view written out; values never change.

    A plain stored matrix is returned as it is. Operations read views and lazy results directly, so
    this is only worth calling to trade memory for repeated-access speed (for example before
    millions of single-element reads). An array-like is imported as `asarray` does (Python ints
    as int64). A triangle's transpose (`T.T`,
    `C.T`) is stored as a triangle and stays flagged transposed (`is_lazy` is True; its values are
    stored): the class stores only upper triangles.

    Parameters
    ----------
    a : matrix, vector or array-like
        The object.

    Returns
    -------
    matrix or vector
        Of the same class and dtype, stored.

    Examples
    --------
    import pycauset as pc

    C = pc.causal_matrix(100, seed=1)
    D = C - C.T                      # lazy: read from C's bits when needed
    print(D.is_lazy)  # True
    E = pc.materialize(D)            # the same values, now stored
    print(E.is_lazy, (E == D).all())  # False True

    See Also
    --------
    matmul : the matrix product
    save : write a .pycauset file
    [[guides/Lazy Evaluation.md|Lazy Evaluation]]
    """
    return _native.materialize(_ops._import_operand(a, deps=_OPS_DEPS))

def compute_k(matrix: Any, a: float):
    """K = C (aI + C)^-1 for a causal matrix C and a scalar a, without forming the inverse.

    A column-wise back substitution over C's bits; K is strictly upper triangular like C.

    Parameters
    ----------
    matrix : TriangularMatrix
        The causal matrix C (dtype bool, strictly upper triangular; `C.T` gives the transposed K).
    a : float
        The scalar a (non-zero).

    Returns
    -------
    TriangularMatrix
        K, float64.

    Raises
    ------
    TypeError
        `matrix` is not a bool `TriangularMatrix` (`2 * C` is int8), or `a` is not a real
        number.
    ValueError
        A bool triangle with a diagonal (a principal window such as `C[1:5, 1:5]` is a causal
        matrix and is accepted), or `a` is inf or nan.
    numpy.linalg.LinAlgError
        `a == 0` (aI + C is singular).

    Examples
    --------
    import numpy as np
    import pycauset as pc

    C = pc.causal_matrix(6, seed=3)
    K = pc.compute_k(C, 2.0)
    c = np.asarray(C).astype(float)
    np.testing.assert_allclose(np.asarray(K), c @ np.linalg.inv(2.0 * np.eye(6) + c), atol=1e-12)

    See Also
    --------
    pauli_jordan : the Pauli-Jordan matrix of a causal set
    inv : the matrix inverse
    solve_triangular : one triangular solve
    causal_matrix : a bit-packed strictly upper triangular matrix
    [[guides/Pauli-Jordan.md|Pauli-Jordan]]
    """
    return _ops.compute_k(matrix, a, deps=_OPS_DEPS)


def bitwise_not(a: Any) -> Any:
    """Element-wise NOT (NumPy's `invert`, the `~` operator): logical for bool, two's complement for integers.

    Float and complex operands raise `TypeError`. Every structure and view. The complement of a
    symmetric matrix is symmetric; every other result is dense (the zeros of
    a triangle become True or -1).

    Parameters
    ----------
    a : matrix or vector
        Of dtype bool or an integer dtype.

    Returns
    -------
    matrix or vector
        Of `a`'s dtype.

    Raises
    ------
    TypeError
        A float or complex operand.

    Examples
    --------
    import pycauset as pc

    C = pc.causal_matrix([ [0, 1, 1], [0, 0, 1], [0, 0, 0] ])
    print(pc.bitwise_not(C))         # ~C: every pair that is not a relation (the diagonal included)
    # [ [1 0 0]
    #   [1 1 0]
    #   [1 1 1]]
    # integers: ~x == -x - 1
    print(pc.bitwise_not(pc.matrix([ [0, 5] ])))  # [ [-1 -6]]

    See Also
    --------
    invert : element-wise NOT, NumPy's name
    bitwise_and : element-wise AND
    bitwise_or : element-wise OR
    bitwise_xor : element-wise XOR
    """
    return _ops.bitwise_not(a, deps=_OPS_DEPS)


def bitwise_and(a: Any, b: Any) -> Any:
    """Element-wise AND: `a & b`.

    For dtype bool and the integer dtypes; float and complex operands raise `TypeError`, as NumPy.
    Every structure and view; shapes broadcast as NumPy's (a vector is a row). A scalar operand
    follows NumPy 2: a Python bool or int takes the other operand's dtype and must fit it
    (`OverflowError` otherwise; a Python int with a bool operand gives int64); a NumPy scalar
    brings its dtype. dtypes promote as NumPy's (`int8` with `uint8` is `int16`). The result
    keeps the structure the zeros imply: a triangle or diagonal operand gives a
    triangle or diagonal (two causal matrices: packed bits), two symmetric operands a symmetric one.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand (at least one is not a scalar).
    b : matrix, vector, array-like or scalar
        The right operand.

    Returns
    -------
    matrix or vector
        Of the promoted dtype.

    Raises
    ------
    TypeError
        A float or complex operand.

    Examples
    --------
    import pycauset as pc

    a = pc.matrix([ [True, True], [False, False] ])
    b = pc.matrix([ [True, False], [True, False] ])
    print(pc.bitwise_and(a, b))      # a & b
    # [ [1 0]
    #   [0 0]]
    # integers: bit by bit
    print(pc.bitwise_and(pc.matrix([ [12, 10] ]), 6))  # [ [4 2]]

    See Also
    --------
    bitwise_or : element-wise OR
    bitwise_xor : element-wise XOR
    bitwise_nand : element-wise NAND
    bitwise_not : element-wise NOT
    """
    return _ops.bitwise_and(a, b, deps=_OPS_DEPS)


def bitwise_or(a: Any, b: Any) -> Any:
    """Element-wise OR: `a | b`.

    For dtype bool and the integer dtypes; float and complex operands raise `TypeError`, as NumPy.
    Every structure and view; shapes broadcast as NumPy's (a vector is a row). A scalar operand
    follows NumPy 2: a Python bool or int takes the other operand's dtype and must fit it
    (`OverflowError` otherwise; a Python int with a bool operand gives int64); a NumPy scalar
    brings its dtype. dtypes promote as NumPy's (`int8` with `uint8` is `int16`). Two triangles
    (or a triangle and a diagonal) give a triangle, two diagonals a diagonal, two
    symmetric operands (or `A | A.T`) a symmetric result.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand (at least one is not a scalar).
    b : matrix, vector, array-like or scalar
        The right operand.

    Returns
    -------
    matrix or vector
        Of the promoted dtype.

    Raises
    ------
    TypeError
        A float or complex operand.

    Examples
    --------
    import pycauset as pc

    a = pc.matrix([ [True, True], [False, False] ])
    b = pc.matrix([ [True, False], [True, False] ])
    print(pc.bitwise_or(a, b))       # a | b
    # [ [1 1]
    #   [1 0]]
    print(pc.bitwise_or(pc.matrix([ [12, 10] ]), 6))  # [ [14 14]]

    See Also
    --------
    bitwise_and : element-wise AND
    bitwise_xor : element-wise XOR
    bitwise_nor : element-wise NOR
    bitwise_not : element-wise NOT
    """
    return _ops.bitwise_or(a, b, deps=_OPS_DEPS)


def bitwise_xor(a: Any, b: Any) -> Any:
    """Element-wise XOR: `a ^ b`.

    For dtype bool and the integer dtypes; float and complex operands raise `TypeError`, as NumPy.
    Every structure and view; shapes broadcast as NumPy's (a vector is a row). A scalar operand
    follows NumPy 2: a Python bool or int takes the other operand's dtype and must fit it
    (`OverflowError` otherwise; a Python int with a bool operand gives int64); a NumPy scalar
    brings its dtype. dtypes promote as NumPy's (`int8` with `uint8` is `int16`). Structured as `bitwise_or`.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand (at least one is not a scalar).
    b : matrix, vector, array-like or scalar
        The right operand.

    Returns
    -------
    matrix or vector
        Of the promoted dtype.

    Raises
    ------
    TypeError
        A float or complex operand.

    Examples
    --------
    import pycauset as pc

    a = pc.matrix([ [True, True], [False, False] ])
    b = pc.matrix([ [True, False], [True, False] ])
    print(pc.bitwise_xor(a, b))      # a ^ b
    # [ [0 1]
    #   [1 0]]
    print(pc.bitwise_xor(pc.matrix([ [12, 10] ]), 6))  # [ [10 12]]

    See Also
    --------
    bitwise_and : element-wise AND
    bitwise_or : element-wise OR
    bitwise_xnor : element-wise XNOR
    bitwise_not : element-wise NOT
    """
    return _ops.bitwise_xor(a, b, deps=_OPS_DEPS)


def bitwise_nand(a: Any, b: Any) -> Any:
    """Element-wise NAND: `~(a & b)` (no NumPy equivalent).

    For dtype bool and the integer dtypes; float and complex operands raise `TypeError`, as NumPy.
    Every structure and view; shapes broadcast as NumPy's (a vector is a row). A scalar operand
    follows NumPy 2: a Python bool or int takes the other operand's dtype and must fit it
    (`OverflowError` otherwise; a Python int with a bool operand gives int64); a NumPy scalar
    brings its dtype. dtypes promote as NumPy's (`int8` with `uint8` is `int16`). The result is dense.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand (at least one is not a scalar).
    b : matrix, vector, array-like or scalar
        The right operand.

    Returns
    -------
    matrix or vector
        Of the promoted dtype.

    Raises
    ------
    TypeError
        A float or complex operand.

    Examples
    --------
    import pycauset as pc

    a = pc.matrix([ [True, True], [False, False] ])
    b = pc.matrix([ [True, False], [True, False] ])
    print(pc.bitwise_nand(a, b))     # ~(a & b), one pass
    # [ [0 1]
    #   [1 1]]
    # integers: two's complement
    print(pc.bitwise_nand(pc.matrix([ [12, 10] ]), 6))  # [ [-5 -3]]

    See Also
    --------
    bitwise_and : element-wise AND
    bitwise_nor : element-wise NOR
    bitwise_xnor : element-wise XNOR
    bitwise_not : element-wise NOT
    """
    return _ops.bitwise_nand(a, b, deps=_OPS_DEPS)


def bitwise_nor(a: Any, b: Any) -> Any:
    """Element-wise NOR: `~(a | b)` (no NumPy equivalent).

    For dtype bool and the integer dtypes; float and complex operands raise `TypeError`, as NumPy.
    Every structure and view; shapes broadcast as NumPy's (a vector is a row). A scalar operand
    follows NumPy 2: a Python bool or int takes the other operand's dtype and must fit it
    (`OverflowError` otherwise; a Python int with a bool operand gives int64); a NumPy scalar
    brings its dtype. dtypes promote as NumPy's (`int8` with `uint8` is `int16`). The result is dense.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand (at least one is not a scalar).
    b : matrix, vector, array-like or scalar
        The right operand.

    Returns
    -------
    matrix or vector
        Of the promoted dtype.

    Raises
    ------
    TypeError
        A float or complex operand.

    Examples
    --------
    import pycauset as pc

    a = pc.matrix([ [True, True], [False, False] ])
    b = pc.matrix([ [True, False], [True, False] ])
    print(pc.bitwise_nor(a, b))      # ~(a | b), one pass
    # [ [0 0]
    #   [0 1]]
    print(pc.bitwise_nor(pc.matrix([ [12, 10] ]), 6))  # [ [-15 -15]]

    See Also
    --------
    bitwise_or : element-wise OR
    bitwise_nand : element-wise NAND
    bitwise_xnor : element-wise XNOR
    bitwise_not : element-wise NOT
    """
    return _ops.bitwise_nor(a, b, deps=_OPS_DEPS)


def bitwise_xnor(a: Any, b: Any) -> Any:
    """Element-wise XNOR: `~(a ^ b)` (no NumPy equivalent).

    For dtype bool and the integer dtypes; float and complex operands raise `TypeError`, as NumPy.
    Every structure and view; shapes broadcast as NumPy's (a vector is a row). A scalar operand
    follows NumPy 2: a Python bool or int takes the other operand's dtype and must fit it
    (`OverflowError` otherwise; a Python int with a bool operand gives int64); a NumPy scalar
    brings its dtype. dtypes promote as NumPy's (`int8` with `uint8` is `int16`). The result is dense.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand (at least one is not a scalar).
    b : matrix, vector, array-like or scalar
        The right operand.

    Returns
    -------
    matrix or vector
        Of the promoted dtype.

    Raises
    ------
    TypeError
        A float or complex operand.

    Examples
    --------
    import pycauset as pc

    a = pc.matrix([ [True, True], [False, False] ])
    b = pc.matrix([ [True, False], [True, False] ])
    print(pc.bitwise_xnor(a, b))     # ~(a ^ b): True where a and b agree
    # [ [1 0]
    #   [0 1]]
    print(pc.bitwise_xnor(pc.matrix([ [12, 10] ]), 6))  # [ [-11 -13]]

    See Also
    --------
    bitwise_xor : element-wise XOR
    bitwise_nand : element-wise NAND
    bitwise_nor : element-wise NOR
    bitwise_not : element-wise NOT
    """
    return _ops.bitwise_xnor(a, b, deps=_OPS_DEPS)


def inv(a: Any) -> Any:
    """The inverse of a square matrix (NumPy's `linalg.inv`). `invert` is element-wise NOT.

    NumPy's algorithm: LU with partial pivoting (the factorization of LAPACK `?getrf`, then
    triangular solves on A X = I).
    Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.
    Structure is kept where it is exact: an upper triangular matrix inverts to a `TriangularMatrix`,
    a diagonal one to a `DiagonalMatrix`, an identity to `1/scale`; a scaled view inverts with the
    reciprocal scale. The inverse is kept with the matrix (a derived value, while it is in RAM
    and at most 64 MB) until the matrix changes.

    Parameters
    ----------
    a : matrix or array-like
        Square.

    Returns
    -------
    matrix
        The inverse, in the LAPACK dtype.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square, or singular (a zero pivot; every strictly triangular matrix, such as a causal
        matrix).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [4.0, 7.0], [2.0, 6.0] ])
    print(pc.inv(A))
    # [ [ 0.6 -0.7]
    #   [-0.2  0.4]]
    # the identity, to rounding
    print(pc.norm(pc.inv(A) @ A - pc.identity(2)) < 1e-12)  # True
    D = pc.inv(pc.diag([2.0, 4.0]))  # the inverse of a diagonal matrix stays diagonal
    print(type(D).__name__)  # DiagonalMatrix
    print(D)
    # [ [0.5  0.  ]
    #   [0.   0.25]]

    See Also
    --------
    solve : a linear system (cheaper than inv(a) @ b)
    pinv : the Moore-Penrose pseudoinverse
    det : the determinant
    matrix_power : an integer power by repeated squaring
    invert : element-wise NOT, not the inverse
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    if _debug_enabled():
        _debug(f"inv {_matrix_desc(a)}")
    with _debug_time("inv"):
        return _ops.inv(a, deps=_OPS_DEPS)


def invert(a: Any) -> Any:
    """Element-wise NOT (NumPy's `invert`, the `~` operator): logical for bool, two's complement for integers.

    Float and complex operands raise `TypeError`. Every structure and view. The same function as
    `bitwise_not`. The matrix inverse is `inv` (NumPy's `linalg.inv`).

    Parameters
    ----------
    a : matrix or vector
        Of dtype bool or an integer dtype.

    Returns
    -------
    matrix or vector
        Of `a`'s dtype.

    Raises
    ------
    TypeError
        A float or complex operand.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    C = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    np.testing.assert_array_equal(np.asarray(pc.invert(C)), np.invert(np.asarray(C)))

    See Also
    --------
    bitwise_not : element-wise NOT
    bitwise_and : element-wise AND
    inv : the matrix inverse (not element-wise)
    """
    return _ops.bitwise_not(a, deps=_OPS_DEPS)


def lstsq(a: Any, b: Any) -> Any:
    """The least-squares solution x minimizing `||a @ x - b||` (NumPy's `lstsq(a, b)[0]`).

    NumPy's algorithm: `?gelsd` with NumPy's default cutoff (singular values at or below
    `eps * max(m, n) * max(s)` count as zero), so a rank-deficient `a` gives the minimum-norm
    solution. Integers compute in float64, single precision stays single. Any shape, structure and
    view. Difference from NumPy: only x is returned (NumPy returns it with the residuals, the rank
    and the singular values).

    Parameters
    ----------
    a : matrix or array-like
        m x n.
    b : vector, matrix or array-like
        m rows.

    Returns
    -------
    vector or matrix
        x (n rows), of `b`'s kind.

    Examples
    --------
    import pycauset as pc

    # fit y = c0 + c1 t through (0, 1), (1, 2), (2, 2)
    A = pc.matrix([ [1.0, 0.0], [1.0, 1.0], [1.0, 2.0] ])
    y = pc.vector([1.0, 2.0, 2.0])
    # the intercept and the slope
    print(pc.lstsq(A, y))  # [1.16666667 0.5       ]

    See Also
    --------
    solve : the solution of a @ x = b
    pinv : the Moore-Penrose pseudoinverse
    qr : the QR decomposition
    svd : the singular value decomposition
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.lstsq(a, b, deps=_OPS_DEPS)


def slogdet(a: Any) -> tuple[float, float]:
    """The sign and log of the absolute determinant (NumPy's `linalg.slogdet`), from the LU pivots.

    It does not overflow where `determinant` would. Every dtype, structure and view, in NumPy's
    LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.

    Parameters
    ----------
    a : matrix or array-like
        Square.

    Returns
    -------
    tuple
        `(sign, logabsdet)`: `sign` is -1.0, 0.0 or 1.0 for real matrices, a complex number of
        modulus 1 for complex ones; `logabsdet` is `log(abs(det(a)))`, `-inf` when singular.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square.

    Examples
    --------
    import pycauset as pc

    sign, logdet = pc.slogdet(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]))
    # det = -2: sign -1, log 2
    print(sign, logdet)  # -1.0 0.6931471805599455
    big = pc.diag([10.0] * 400)      # det = 10^400 overflows a float
    print(pc.det(big), pc.slogdet(big))  # inf (1.0, 921.0340371976151)

    See Also
    --------
    det : the determinant
    lu : the LU decomposition with pivoting
    """
    return _ops.slogdet(a, deps=_OPS_DEPS)


def cond(a: Any, p: Any = None) -> float:
    """The condition number (NumPy's `linalg.cond`).

    Parameters
    ----------
    a : matrix or array-like
        The matrix (square unless p is None or 2 / -2).
    p : None, int, float or str
        `None` or `2`: the largest over the smallest singular value; `-2` the inverse ratio; `1`,
        `-1`, `inf`, `-inf`, `'fro'`, `'nuc'`: `norm(a, p) * norm(inv(a), p)`.

    Returns
    -------
    float
        `inf` for a singular matrix, as NumPy.

    Raises
    ------
    numpy.linalg.LinAlgError
        An inf or nan element with p None / 2 / -2 ("SVD did not converge", as every SVD-based
        function: NumPy's result there depends on the platform); `p` other than None / 2 / -2
        on a non-square matrix.
    ValueError
        A `p` NumPy does not define (`3`).

    Examples
    --------
    import pycauset as pc

    print(pc.cond(pc.matrix([ [2.0, 0.0], [0.0, 1.0] ])))  # 2.0
    # nearly singular: large
    print(pc.cond(pc.matrix([ [1.0, 1.0], [1.0, 1.0001] ])))  # 40002.00007491187

    See Also
    --------
    norm : vector and matrix norms
    svdvals : the singular values only
    matrix_rank : the numerical rank
    inv : the matrix inverse
    """
    return _ops.cond(a, deps=_OPS_DEPS, p=p)


def eigh(a: Any, *, k: int | None = None, m: int | None = None, tol: float | None = None) -> tuple[Any, Any]:
    """The eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigh`).

    Only the lower triangle is read (NumPy's default `UPLO='L'`). Every dtype, structure and
    view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is. LAPACK `?syevd` /
    `?heevd`. The result is kept with the matrix (a derived value) until it changes.

    **Top-k (`k`).** `pc.eigh(a, k=10)` returns only the 10 eigenpairs of largest magnitude, by
    a block Krylov solver that reads `a` through matrix-vector products only: `a` is never
    copied, so it can be larger than RAM (a file-backed matrix, or the lazy Pauli-Jordan
    operator `pc.pauli_jordan(c)` over the causal bits). Its memory, besides the matrix's own storage, is the
    Krylov basis (2m vectors of length n: m = max(64, 2k + 16) for the causal closures from
    32,768 elements, max(30, 2k + 2) otherwise), the n x k result, and for a file-backed matrix the read buffers of the
    passes (up to a quarter of the free memory): n = 10^6, k = 10: about 1 GB plus the
    buffers. Order: descending magnitude, ties (magnitudes equal to rounding) positive first.
    Accepted: a real matrix that is exactly symmetric, the Pauli-Jordan matrix iD = i times a
    real antisymmetric one (complex eigenvectors), and complex matrices whose values are all
    real or all imaginary with that structure (read once into a real copy). The
    values are float64, the vectors float64 (real input) or complex128 (iD). An eigenvector's
    error is about its residual divided by the gap to the nearest other eigenvalue; within a
    repeated eigenvalue any orthonormal basis of its eigenspace is returned. Without `k` the
    whole matrix must fit in RAM with LAPACK's workspace: n = 40,000 complex (iD) is 26 GB, and
    the solve peaks at about 2.2 times that for the values and 3 times with vectors; a call that
    cannot fit in the free RAM is refused up front (MemoryError, pointing to `k`). Where k is
    large for n the dense solve is faster and is taken, up to n = 8192: with vectors from about
    max(20, n / 90) for a stored matrix and n^2 / 12,500 for a causal closure, values only
    (`eigvalsh`) from max(8, n / 115) and n / 35. Its values agree with the other function's to
    rounding (bit for bit otherwise).

    **Repeated eigenvalues: the top-k solver can return fewer copies than there are, with no
    error.** A Krylov solver sees as many copies of an eigenvalue as it multiplies vectors in a
    pass (one for every matrix but the causal closures from 32,768 elements, which take 4): an
    eigenvalue repeated exactly among the k largest can come back once, and the next distinct
    value follows in its place (for iD of `synthetic.product_order([12, 12, 12])`, k = 6:
    266.72, -266.72, 96.04, -96.04, 62.08, -62.08, where NumPy has 266.72, -266.72, 96.04,
    96.04, -96.04, -96.04). Every returned pair is a true
    eigenpair; what is missing cannot be detected from them. Symmetric structures do this
    (lattices, grids, product orders, highly regular posets); a sprinkle in practice does not.
    For such matrices use the full decomposition (no `k`). Eigenvalues closer than `tol`
    resolves behave the same way (as for `eigvals_arnoldi`, whose page has the measurements).
    The residual bound holds relative to `|w|`; for an eigenvalue near 0 the residual is at
    rounding level of the largest one instead.

    Parameters
    ----------
    a : matrix or array-like
        Square.
    k : int or None
        None (the default): every eigenvalue, by the dense solver above. An integer: only the
        `k` of largest magnitude, by the top-k solver (see "Top-k" above).
    m : int or None
        With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger
        `m` can converge in fewer passes and needs more memory.
    tol : float or None
        With `k`: the residual tolerance, in (0, 1) (None: 1e-6): every returned pair has
        ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below
        rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).

    Returns
    -------
    tuple
        `(w, v)`: `w` the real eigenvalues, ascending (float32 or float64); `v` a matrix whose
        columns are the orthonormal eigenvectors, in the LAPACK dtype. With `k`: `w` the k
        values by descending magnitude, `v` n x k.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square.
    ValueError
        With `k`: k not in 1..n, m < 1, tol not in (0, 1), or a matrix that is not exactly
        symmetric (the top-k solver reads both triangles).
    TypeError
        `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose
        values are neither all real nor all imaginary.
    RuntimeError
        With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to
        `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

    Examples
    --------
    import pycauset as pc

    S = pc.symmetric([ [2.0, 1.0], [1.0, 2.0] ])
    w, v = pc.eigh(S)
    # ascending, as NumPy
    print(w)  # [1. 3.]
    print(v)                         # the eigenvectors are the columns
    # [ [-0.70710678  0.70710678]
    #   [ 0.70710678  0.70710678]]
    iD = pc.pauli_jordan(pc.causet(2000, seed=1))
    w, v = pc.eigh(iD, k=4)          # the 4 eigenvalues of largest magnitude, and their vectors
    print(w.shape, v.shape)  # (4,) (2000, 4)

    See Also
    --------
    eigvalsh : eigenvalues of a symmetric or Hermitian matrix
    eig : eigenpairs of a general matrix
    eig_skew : the k largest eigenpairs of a skew-symmetric matrix
    svd : the singular value decomposition
    pauli_jordan : the Pauli-Jordan matrix of a causal set
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.eigh(a, k, m, tol, deps=_OPS_DEPS)


def eigvalsh(a: Any, *, k: int | None = None, m: int | None = None, tol: float | None = None) -> Any:
    """The eigenvalues of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigvalsh`).

    Only the lower triangle is read (NumPy's default `UPLO='L'`). Every dtype, structure and
    view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is. LAPACK `?syevd` /
    `?heevd`. The result is kept with the matrix (a derived value) until it changes. With `k`,
    the k of largest magnitude only, out of core: as `eigh` with `k` (see there), without the
    vectors.

    Parameters
    ----------
    a : matrix or array-like
        Square.
    k : int or None
        None (the default): every eigenvalue, by the dense solver above. An integer: only the
        `k` of largest magnitude, by the top-k solver (see `eigh`).
    m : int or None
        With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger
        `m` can converge in fewer passes and needs more memory.
    tol : float or None
        With `k`: the residual tolerance, in (0, 1) (None: 1e-6): every returned pair has
        ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below
        rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).

    Returns
    -------
    DenseVector
        Real, ascending (float32 or float64). With `k`: float64, by descending magnitude.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square. (An inf or nan element does not raise without `k`, as in NumPy: the values
        are LAPACK's, nan for an inf, and a nan may give finite values.)
    ValueError
        With `k`: k not in 1..n, m < 1, tol not in (0, 1), or a matrix that is not exactly
        symmetric (the top-k solver reads both triangles).
    TypeError
        `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose
        values are neither all real nor all imaginary.
    RuntimeError
        With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to
        `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

    Examples
    --------
    import pycauset as pc

    S = pc.symmetric([ [2.0, 1.0], [1.0, 2.0] ])
    # the whole spectrum, ascending
    print(pc.eigvalsh(S))  # [1. 3.]
    # only the one of largest magnitude
    print(pc.eigvalsh(S, k=1))  # [3.]

    See Also
    --------
    eigh : eigenpairs of a symmetric or Hermitian matrix
    eigvals : eigenvalues of a general matrix
    eigvals_skew : the k largest eigenvalues of a skew-symmetric matrix
    svdvals : the singular values only
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.eigvalsh(a, k, m, tol, deps=_OPS_DEPS)


def eigvals_arnoldi(a: Any, k: int, m: int | None = None, tol: float = 1e-6) -> Any:
    """The `k` eigenvalues of largest magnitude by a restarted Krylov method.

    `a` is read only through matrix-vector products, so it is never copied (a pending product
    `A @ B` is computed first, once): any structure and real dtype, in RAM or in a file, and
    lazy closures such as `C - C.T` read C's bits.
    Symmetric and antisymmetric input (both detected exactly: the class, else every element)
    take a block Krylov-Schur solver; everything else implicitly restarted Arnoldi (Spectra,
    MPL-2.0). Deterministic: the starting vectors come from a fixed seed (the same on every
    platform), and for the lazy causal closures and the packed classes (symmetric, antisymmetric,
    triangular) the values do not depend on the thread count; a dense matrix's products go
    through BLAS, whose sums can change in the last digit with the thread count. Where the Krylov
    basis would span the whole space (n below the subspace size m, or k about n / 2 or more for
    symmetric and antisymmetric input) a dense solver gives the values, exactly, from less
    memory. A triangular (the causal matrix, `C.T`), diagonal or identity matrix's eigenvalues are its
    diagonal entries, read exactly without iterating; the zero matrix's are zeros.

    The cost is the number of passes over `a`: out of core, each one reads `a`'s file once. The
    lazy closures `k * (C - C.T)` and `k * (C + C.T)` of a causal matrix of 32,768 elements or
    more are multiplied by 4 vectors in one pass over C's bits (each product bit for bit the
    single one; out of core such a pass costs about one single product): the 10 largest
    eigenvalues of a 4D Pauli-Jordan matrix take 15-17 passes and a final check of about three
    passes' time (the Arnoldi solver this replaced took 31; n = 10^6, a 62.5 GB file: 5.7 minutes
    against 10.4 on a 10-core machine with an NVMe drive). Other matrices take one product per
    pass: about 30 for k = 10.

    Accuracy: a value is returned when its residual passes `tol` (see `tol`), which makes it an
    exact eigenvalue of a matrix within that residual of `a` (2-norm). For a normal `a`
    (symmetric, skew-symmetric such as `C - C.T`) that bounds its error. For a non-normal `a` it
    does not, and no residual test can: such a matrix's eigenvalues can move far under
    perturbations at rounding level. A causal matrix stored dense (nilpotent: every eigenvalue
    0) gives values of modulus 0.08-7 at n = 60-2,000, each an exact eigenvalue of a matrix
    within about 1e-15 ||a|| of it. For such matrices use `eigvals` (dense, balanced first:
    exact zeros there) or keep the triangular class. For symmetric and antisymmetric `a` every
    returned value is checked once more with a fresh product of its Ritz vector; a value that
    fails raises RuntimeError.

    Non-symmetric `a` (Arnoldi): every returned value is an eigenvalue to `tol`, but the set is
    the largest the method converged to, not certainly the k largest. Where many eigenvalues
    share nearly one modulus (the edge of a random matrix's spectrum: 53.59, 53.15, 53.08) it
    can return a slightly smaller one in place of a larger (n = 1025, k <= 10: about 1 value in
    7; SciPy's ARPACK `eigs` 1 in 3). No residual test detects a value that was never found; a
    larger m makes it rarer, and `eigvals` finds every eigenvalue where n allows.

    Repeated eigenvalues: a Krylov method sees as many copies of an eigenvalue as it multiplies
    vectors in a pass (one start vector spans one direction of each eigenspace), so with one
    product per pass an eigenvalue of multiplicity 2 or more is returned once, and the next
    distinct value follows (a symmetric matrix with eigenvalues 5, 5, 5, 2: `k = 2` gives 5, 2;
    NumPy 5, 5). The 4-vector passes see up to 4 copies. More copies can come back, depending on
    k and the matrix (the subspace grows with k, and rounding separates the copies). Eigenvalues
    closer together than `tol` resolves behave the same way: ten within 1e-9 of 1 among 390
    values in [-0.5, 0.5] gave nine 1s and then -0.5 for k = 10. Each returned value is an
    eigenvalue to `tol`; for multiplicities and tight clusters use `eigvalsh` or `eigvals_skew`.

    Parameters
    ----------
    a : matrix
        Square, real.
    k : int
        How many eigenvalues (1 <= k <= n).
    m : int, optional
        The Krylov subspace size (vectors of length n kept; the block solver keeps two arrays of
        m, the vectors and their products: 1 GB at n = 10^6 and m = 64). Default: max(2k + 1, 30)
        for one product per pass (from product counts on 4D Pauli-Jordan matrices:
        benchmarks/arnoldi_subspace.py), max(64, 2k + 16) for 4-vector passes,
        max(2k + 1, 60) for Arnoldi (non-symmetric
        input: a crowded spectrum converges in fewer restarts). A given m, and the default, is raised to at least
        2k + 2b for symmetric and antisymmetric `a` with b vectors a pass (so max(2k + 2, 30) by
        default with one), to k + 2 and 2k + 1 for Arnoldi, and lowered to at most n.
    tol : float
        The relative residual each eigenvalue w must reach for its unit Ritz vector x:
        symmetric and antisymmetric `a`, `||a x - w x|| <= tol * max(|w|, 3.7e-11 |w_1|)` (w_1
        the largest), or `<= 64 eps sqrt(n) |w_1|`, the rounding level of a product, which a
        value near 0 (k above the rank) cannot get below (such a value is then accurate to
        that, absolutely); other `a` (Arnoldi), `||a x - w x|| <= tol * max(|w|, 3.7e-11)`,
        an absolute floor (a matrix of norm below about 1e-5 is better scaled up first).
        In (0, 1). For symmetric and other normal `a`, the relative accuracy of each
        eigenvalue. float32 `a` is multiplied in single precision: a tol below 1.19e-07 raises
        ValueError, and residuals stop near 1e-7 of the largest value (convert to float64 for
        more digits). Scales from about 1e-280 to 1e300 are handled (sums of squares are
        rescaled by powers of two, exactly); below that the products themselves lose digits
        (subnormal numbers), and the solver raises rather than return them.

    Returns
    -------
    DenseVector
        Length k, by descending magnitude (ties by real part, then imaginary part): float64 for
        symmetric `a`, complex_float64 otherwise. Antisymmetric `a`: purely imaginary values
        (real parts exactly 0), each pair +i mu before -i mu.

    Raises
    ------
    RuntimeError
        No convergence to `tol` (increase m or tol), a value that failed its residual check
        (unconverged values are never returned), or an inf or nan in `a`.
    ValueError
        Non-square `a`, k / m below 1, k above n, `tol` not in (0, 1), or below
        float32's precision for float32 `a`.
    TypeError
        A complex matrix other than the Pauli-Jordan iD (i times a real antisymmetric one), or
        k / m not an integer.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    rng = np.random.default_rng(0)
    a = rng.standard_normal((300, 300))
    s = a + a.T
    w = pc.to_numpy(pc.eigvals_arnoldi(pc.matrix(s), k=5, tol=1e-10))
    ref = np.linalg.eigvalsh(s)
    assert np.allclose(w, ref[np.argsort(-np.abs(ref))][:5])

    See Also
    --------
    eigvals : eigenvalues of a general matrix
    eigvalsh : eigenvalues of a symmetric or Hermitian matrix
    eigvals_skew : the k largest eigenvalues of a skew-symmetric matrix
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """

    return _ops.eigvals_arnoldi(a, k, m, tol, deps=_OPS_DEPS)


def solve_triangular(a: Any, b: Any) -> Any:
    """The solution X of `a @ X = b` for a triangular, diagonal or identity `a`: one triangular solve.

    `a` is a `TriangularMatrix` (or a view of one, such as its transpose), a `DiagonalMatrix` or an
    `IdentityMatrix`. The answer is `solve(a, b)`'s, which recognises the structure too: O(n^2) per
    right-hand side (`?trsm`), in NumPy's LAPACK dtype.

    Parameters
    ----------
    a : TriangularMatrix, DiagonalMatrix or IdentityMatrix
        The triangle.
    b : vector or matrix
        The right-hand side.

    Returns
    -------
    vector or matrix
        X, of `b`'s kind.

    Raises
    ------
    ValueError
        Another class of `a` (use `solve`).
    numpy.linalg.LinAlgError
        A zero on the diagonal (every strictly triangular matrix).

    Examples
    --------
    import pycauset as pc

    A = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
    A[0, 0], A[1, 1], A[2, 2], A[0, 2] = 1.0, 2.0, 4.0, 1.0
    x = pc.solve_triangular(A, pc.vector([1.0, 2.0, 3.0]))
    assert abs(x[2] - 0.75) < 1e-15

    See Also
    --------
    solve : the solution of a @ x = b
    inv : the matrix inverse
    lu : the LU decomposition with pivoting
    cholesky : the Cholesky factor
    """
    return _ops.solve_triangular(a, b, deps=_OPS_DEPS)


def pinv(a: Any) -> Any:
    """The Moore-Penrose pseudoinverse (NumPy's `linalg.pinv(a, rtol=None)`).

    `A = U S V^H` gives `A+ = V S+ U^H`, singular values at or below `max(m, n) * eps * max(s)`
    counting as zero (eps of the dtype computed in). That is NumPy's cutoff with `rtol=None`, not
    its default: NumPy 2.4's default is `rcond=1e-15` whatever the dtype, which keeps round-off
    singular values of single-precision input (a rank-2 float32 6 x 6 matrix: entries up to 6e8
    in NumPy's default pseudoinverse, up to 0.4 here and with `rtol=None`).
    Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as
    is. Through `svd` and the engine's matmul; a `DiagonalMatrix` or `IdentityMatrix` from its
    diagonal (1 / d above the cutoff, else 0), in O(n).

    Parameters
    ----------
    a : matrix or array-like
        m x n.

    Returns
    -------
    DenseMatrix or DiagonalMatrix
        n x m, in the LAPACK dtype; a `DiagonalMatrix` for a diagonal or identity `a`.

    Raises
    ------
    numpy.linalg.LinAlgError
        An infinite or nan element ("SVD did not converge").

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 0.0], [0.0, 0.0] ])   # singular: inv would raise
    print(pc.pinv(A))
    # [ [1. 0.]
    #   [0. 0.]]

    See Also
    --------
    inv : the matrix inverse
    lstsq : the least-squares solution
    svd : the singular value decomposition
    matrix_rank : the numerical rank
    """
    return _ops.pinv(a, deps=_OPS_DEPS)


def eig(a: Any, *, k: int | None = None, m: int | None = None, tol: float | None = None) -> tuple[Any, Any]:
    """The eigenvalues and right eigenvectors of a general square matrix (NumPy's `linalg.eig`).

    Every dtype, structure and view, computed with integers and bool in
    float64, float16 (which NumPy's linalg refuses) / float32 in single precision, complex_float16 / complex_float32 in
    complex64, complex128 as is. LAPACK `?geev`. The result is always complex, also when every
    eigenvalue is real (a deliberate difference: NumPy's `eig` then returns a real array).
    Single-precision input is solved in single
    precision (`sgeev` / `cgeev`); NumPy solves it in double and rounds the result, so its
    float32 eigenvalues are about 100x closer to the exact ones (n = 300: relative error 5e-8
    there, 4e-6 here). For those digits convert first: `pc.eig(a.astype("float64"))`
    (`"complex128"` for complex64). For real input, complex-conjugate eigenvalue pairs have
    complex-conjugate eigenvector columns, as NumPy. For symmetric or Hermitian input `eigh` is
    faster and exact in structure. The result is kept with the matrix (a derived value) until it changes.

    **Top-k (`k`).** `pc.eig(a, k=10)` returns only the 10 eigenpairs of largest magnitude,
    through matrix-vector products only: `a` is never copied, so it can be larger than RAM (a
    file-backed matrix, or a lazy closure over the causal bits). Symmetric and antisymmetric
    input (decided exactly) and the Pauli-Jordan iD take a block Krylov solver, any other real
    matrix implicitly restarted Arnoldi. Order: descending magnitude, ties by the larger real
    part, then the larger imaginary part; values and vectors complex128. For a non-normal
    matrix a small residual does not bound the error (the causal matrix itself is nilpotent:
    its eigenvalues are its diagonal, 0, and its eigenvectors are not computed with `k`), and
    where many eigenvalues share nearly one modulus (the edge of a random matrix's spectrum)
    Arnoldi can return a slightly smaller one in place of a larger. A real antisymmetric D
    (the Pauli-Jordan D) gives each pair +i l before -i l; D's eigenvector for +i l is iD's for
    -l, so within each pair the columns come in the other order than `eigh(1j * D, k=k)`'s.

    **Repeated eigenvalues: the top-k solver can return fewer copies than there are, with no
    error.** A Krylov solver sees as many copies of an eigenvalue as it multiplies vectors in a
    pass (one for every matrix but the causal closures from 32,768 elements, which take 4): an
    eigenvalue repeated exactly among the k largest can come back once, and the next distinct
    value follows in its place (for iD of `synthetic.product_order([12, 12, 12])`, k = 6:
    266.72, -266.72, 96.04, -96.04, 62.08, -62.08, where NumPy has 266.72, -266.72, 96.04,
    96.04, -96.04, -96.04). Every returned pair is a true
    eigenpair; what is missing cannot be detected from them. Symmetric structures do this
    (lattices, grids, product orders, highly regular posets); a sprinkle in practice does not.
    For such matrices use the full decomposition (no `k`). Eigenvalues closer than `tol`
    resolves behave the same way (as for `eigvals_arnoldi`, whose page has the measurements).
    The residual bound holds relative to `|w|`; for an eigenvalue near 0 the residual is at
    rounding level of the largest one instead.

    Parameters
    ----------
    a : matrix or array-like
        Square.
    k : int or None
        None (the default): every eigenvalue, by the dense solver above. An integer: only the
        `k` of largest magnitude, by the top-k solver (see "Top-k" above).
    m : int or None
        With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger
        `m` can converge in fewer passes and needs more memory.
    tol : float or None
        With `k`: the residual tolerance, in (0, 1) (None: 1e-6): every returned pair has
        ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below
        rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).

    Returns
    -------
    tuple
        `(w, v)`: `w` the eigenvalues, always complex (complex64 or complex128; NumPy: real when
        they all are), in LAPACK's order, `v` a
        complex matrix whose columns are the normalised right eigenvectors. With `k`: the k by
        descending magnitude, `v` n x k (complex128).

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square, or an element is inf or nan (without `k`).
    ValueError
        With `k`: k not in 1..n, m < 1, tol not in (0, 1), or a triangular matrix (its
        eigenvectors are not computed with `k`).
    TypeError
        `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose
        values are neither all real nor all imaginary.
    RuntimeError
        With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to
        `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [2.0, 1.0], [0.0, 3.0] ])
    w, v = pc.eig(A)
    # complex, as NumPy's eig of a real matrix may be
    print(w)  # [2.+0.j 3.+0.j]
    # zero: v[:, i] belongs to w[i]
    print(A @ v[:, 1] - v[:, 1] * w[1])  # [0.+0.j 0.+0.j]

    See Also
    --------
    eigvals : eigenvalues of a general matrix
    eigh : eigenpairs of a symmetric or Hermitian matrix
    eig_skew : the k largest eigenpairs of a skew-symmetric matrix
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.eig(a, k, m, tol, deps=_OPS_DEPS)


def eigvals(a: Any, *, k: int | None = None, m: int | None = None, tol: float | None = None) -> Any:
    """The eigenvalues of a general square matrix (NumPy's `linalg.eigvals`).

    Every dtype, structure and view, computed with integers and bool in
    float64, float16 (which NumPy's linalg refuses) / float32 in single precision, complex_float16 / complex_float32 in
    complex64, complex128 as is. LAPACK `?geev`; a triangular, diagonal or identity matrix's
    eigenvalues are its diagonal entries (exact, no solve). The result is always complex, also
    when every eigenvalue is real (a deliberate difference: NumPy's `eigvals` then returns a
    real array). Single-precision input is solved in
    single precision (`sgeev` / `cgeev`); NumPy solves it in double and rounds the result, so its
    float32 eigenvalues are about 100x closer to the exact ones (n = 300: relative error 5e-8
    there, 4e-6 here). For those digits convert first: `pc.eigvals(a.astype("float64"))`
    (`"complex128"` for complex64). For symmetric or Hermitian input prefer `eigvalsh`. With
    `k`, the k of largest magnitude only, out of core: as `eig` with `k` (see there), without
    the vectors.

    Parameters
    ----------
    a : matrix or array-like
        Square.
    k : int or None
        None (the default): every eigenvalue, by the dense solver above. An integer: only the
        `k` of largest magnitude, by the top-k solver (see `eig`).
    m : int or None
        With `k`: the Krylov subspace size (None: the solver's default, at least 2k). A larger
        `m` can converge in fewer passes and needs more memory.
    tol : float or None
        With `k`: the residual tolerance, in (0, 1) (None: 1e-6): every returned pair has
        ||a x - w x|| <= tol * |w| for its unit vector x, checked with a fresh product (below
        rounding level, about 64 eps sqrt(n) of the largest |w|, that level instead).

    Returns
    -------
    DenseVector
        Always complex (complex64 or complex128; NumPy: real when they all are), in LAPACK's order
        (a triangular, diagonal or identity
        matrix: the diagonal's order; NumPy promises no order either). With `k`: complex128, by
        descending magnitude.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square, or an element is inf or nan (without `k`).
    ValueError
        With `k`: k not in 1..n, m < 1 or tol not in (0, 1).
    TypeError
        `m` or `tol` without `k`; with `k`: k or m not an integer, or a complex matrix whose
        values are neither all real nor all imaginary.
    RuntimeError
        With `k`: an inf or nan in the matrix (a product is not finite), or no convergence to
        `tol` (the message says which remedy: a larger m or tol, or a scaled matrix).

    Examples
    --------
    import pycauset as pc

    R = pc.matrix([ [0.0, -1.0], [1.0, 0.0] ])   # a rotation by 90 degrees
    # +i and -i
    print(pc.eigvals(R))  # [0.+1.j 0.-1.j]

    See Also
    --------
    eig : eigenpairs of a general matrix
    eigvalsh : eigenvalues of a symmetric or Hermitian matrix
    eigvals_arnoldi : the k largest eigenvalues by a Krylov method
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.eigvals(a, k, m, tol, deps=_OPS_DEPS)


def eigvals_skew(a: Any, k: int) -> Any:
    """The `k` eigenvalues of largest magnitude of a real skew-symmetric matrix.

    A real skew-symmetric matrix (A = -A.T) has purely imaginary eigenvalues in +-i lambda pairs
    (and one zero for odd n). They come from LAPACK's Hermitian solver (`zheevd`) on the Hermitian
    `iA`, so they are purely imaginary (real parts exactly 0), and the two members of a pair are
    two eigenvalues of that solve: they agree to rounding (about 1e-14 of the largest), not bit
    for bit. Order: descending magnitude, and eigenvalues of equal magnitude (to 1e-12 of the
    largest) +i first: a simple pair is `+i lambda, -i lambda`, a twice repeated one
    `+i lambda, +i lambda, -i lambda, -i lambda`. The solve is dense
    whatever `k` is: O(n^3) time and the n x n complex `iA` in memory (n = 12,000: about 3 minutes
    and 3.3 GB), also for a lazy `0.5 * (C - C.T)`; for a few of the largest eigenvalues of a large
    matrix, `eigvals_arnoldi` iterates with matrix-vector products instead.
    For the Pauli-Jordan iD (i times a real antisymmetric matrix, as `pauli_jordan` gives) the
    values are i times those of the real matrix (imaginary parts 0), each pair `-lambda` first.

    Parameters
    ----------
    a : matrix
        Square, real and exactly skew-symmetric.
    k : int
        How many (k > n gives n).

    Returns
    -------
    DenseVector
        Complex, by descending magnitude (equal magnitudes +i first), length min(k, n).

    Raises
    ------
    TypeError
        A complex matrix other than the Pauli-Jordan iD (i times a real antisymmetric one).
    ValueError
        `a` not square, k < 1, or `a` not exactly skew-symmetric (every `A[i, j] == -A[j, i]` and a
        zero diagonal, checked element by element; the message names the first pair that
        differs), or a nan element (named as such).
    numpy.linalg.LinAlgError
        An infinite element ("Eigenvalues did not converge", as NumPy's `eigvalsh`).

    Examples
    --------
    import pycauset as pc

    w = pc.eigvals_skew(pc.matrix([ [0.0, 2.0], [-2.0, 0.0] ]), 2)
    assert sorted(round(x.imag) for x in w) == [-2, 2]

    See Also
    --------
    eig_skew : the k largest eigenpairs of a skew-symmetric matrix
    eigvalsh : eigenvalues of a symmetric or Hermitian matrix
    eigvals_arnoldi : the k largest eigenvalues by a Krylov method
    pauli_jordan : the Pauli-Jordan matrix of a causal set
    [[guides/Pauli-Jordan.md|Pauli-Jordan]]
    """

    return _ops.eigvals_skew(a, k, deps=_OPS_DEPS)


def eig_skew(a: Any, k: int) -> tuple[Any, Any]:
    """The `k` eigenpairs of largest magnitude of a real skew-symmetric matrix.

    A real skew-symmetric matrix (A = -A.T) has purely imaginary eigenvalues in +-i lambda pairs
    (and one zero for odd n). They come from LAPACK's Hermitian solver (`zheevd`) on the Hermitian
    `iA`, so they are purely imaginary (real parts exactly 0), and the two members of a pair are
    two eigenvalues of that solve: they agree to rounding (about 1e-14 of the largest), not bit
    for bit. Order: descending magnitude, and eigenvalues of equal magnitude (to 1e-12 of the
    largest) +i first: a simple pair is `+i lambda, -i lambda`, a twice repeated one
    `+i lambda, +i lambda, -i lambda, -i lambda`. The solve is dense
    whatever `k` is: O(n^3) time and the n x n complex `iA` in memory (n = 12,000: about 3 minutes
    and 3.3 GB), also for a lazy `0.5 * (C - C.T)`; for a few of the largest eigenvalues of a large
    matrix, `eigvals_arnoldi` iterates with matrix-vector products instead. The eigenvectors are
    orthonormal. This is the diagonalisation that builds the
    Sorkin-Johnston vacuum W from the Pauli-Jordan matrix.
    For the Pauli-Jordan iD (i times a real antisymmetric matrix, as `pauli_jordan` gives) the
    values are i times those of the real matrix (imaginary parts 0), each pair `-lambda` first.

    Parameters
    ----------
    a : matrix
        Square, real and exactly skew-symmetric.
    k : int
        How many (k > n gives n).

    Returns
    -------
    tuple
        `(w, v)`: `w` the complex eigenvalues by descending magnitude (length min(k, n)); `v` the
        complex n x min(k, n) matrix of the matching eigenvectors, `A v_j = w_j v_j`.

    Raises
    ------
    TypeError
        A complex matrix other than the Pauli-Jordan iD (i times a real antisymmetric one).
    ValueError
        `a` not square, k < 1, or `a` not exactly skew-symmetric (every `A[i, j] == -A[j, i]` and a
        zero diagonal, checked element by element; the message names the first pair that
        differs), or a nan element (named as such).
    numpy.linalg.LinAlgError
        An infinite element ("Eigenvalues did not converge", as NumPy's `eigvalsh`).

    Examples
    --------
    import numpy as np
    import pycauset as pc

    a = np.array([ [0.0, 2.0], [-2.0, 0.0] ])
    w, v = pc.eig_skew(pc.matrix(a), 2)
    np.testing.assert_allclose(a @ np.asarray(v), np.asarray(v) * np.asarray(w), atol=1e-12)

    See Also
    --------
    eigvals_skew : the k largest eigenvalues of a skew-symmetric matrix
    eigh : eigenpairs of a symmetric or Hermitian matrix
    pauli_jordan : the Pauli-Jordan matrix of a causal set
    [[guides/Pauli-Jordan.md|Pauli-Jordan]]
    """

    return _ops.eig_skew(a, k, deps=_OPS_DEPS)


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
    return _ops.trace(a, deps=_OPS_DEPS)


def cholesky(a: Any) -> Any:
    """The Cholesky factor L, `L @ L.H = a`, of a symmetric / Hermitian positive-definite matrix.

    As NumPy's `linalg.cholesky`: only the lower triangle is read; L is dense, in the LAPACK dtype.
    Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is. LAPACK `?potrf`.

    Parameters
    ----------
    a : matrix or array-like
        Square.

    Returns
    -------
    DenseMatrix
        L, lower triangular.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not positive definite, or not square.

    Examples
    --------
    import pycauset as pc

    A = pc.symmetric([ [4.0, 2.0], [2.0, 3.0] ])
    L = pc.cholesky(A)
    print(L)                         # lower triangular
    # [ [2.         0.        ]
    #   [1.         1.41421356]]
    print(L @ L.T)                   # A again
    # [ [4. 2.]
    #   [2. 3.]]

    See Also
    --------
    lu : the LU decomposition with pivoting
    eigh : eigenpairs of a symmetric or Hermitian matrix
    solve : the solution of a @ x = b
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.cholesky(a, deps=_OPS_DEPS)


def qr(a: Any, mode: str = 'reduced') -> Any:
    """The QR decomposition `a = Q R` (NumPy's `linalg.qr`).

    NumPy's routine on NumPy's layout (`?geqrf` + `?orgqr` / `?ungqr` on a column-major copy), so
    Q and R are NumPy's, signs included, also past a pivot that is 0 to rounding (where the sign
    of the next reflector follows the sign of a zero). R's diagonal is real. A `DiagonalMatrix`
    or `IdentityMatrix` is answered from its diagonal (LAPACK's reflectors of it: Q the identity
    for real pivots), Q and R in its class.
    Every dtype, structure and view, in NumPy's LAPACK dtype:
    integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.

    Parameters
    ----------
    a : matrix or array-like
        Any shape (m x n; k = min(m, n)).
    mode : str
        `'reduced'`: Q m x k, R k x n; `'complete'`: Q m x m, R m x n; `'r'`: R only. NumPy's
        `'raw'` is not offered.

    Returns
    -------
    tuple or matrix
        `(Q, R)`, or R for `mode='r'`.

    Raises
    ------
    ValueError
        Another mode.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    Q, R = pc.qr(A)
    print(R)                         # upper triangular
    # [ [-3.16227766 -4.42718872]
    #   [ 0.         -0.63245553]]
    # Q has orthonormal columns
    print(pc.norm(Q.T @ Q - pc.identity(2)) < 1e-12)  # True

    See Also
    --------
    lu : the LU decomposition with pivoting
    lstsq : the least-squares solution
    svd : the singular value decomposition
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.qr(a, mode=mode, deps=_OPS_DEPS)


def svd(a: Any, full_matrices: bool = True, compute_uv: bool = True) -> Any:
    """The singular value decomposition `a = U @ diag(S) @ Vh` (NumPy's `linalg.svd`): `?gesdd`.

    Any shape. Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.

    Parameters
    ----------
    a : matrix or array-like
        m x n.
    full_matrices : bool
        U m x m and Vh n x n (True), or m x k and k x n (k = min(m, n)).
    compute_uv : bool
        False returns S only (as `svdvals`).

    Returns
    -------
    tuple or DenseVector
        `(U, S, Vh)`, S the k singular values descending (real, also for complex input); or S.

    Raises
    ------
    numpy.linalg.LinAlgError
        A matrix with an infinite or nan element raises `numpy.linalg.LinAlgError("SVD did not
        converge")` on every platform (LAPACK's SVD is undefined there; NumPy's answer depends on the
        platform's LAPACK).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [3.0, 0.0], [4.0, 5.0] ])
    U, S, Vh = pc.svd(A)
    # descending
    print(S)  # [6.70820393 2.23606798]
    # A again, to rounding
    print(pc.norm(U @ pc.diag(S) @ Vh - A) < 1e-12)  # True

    See Also
    --------
    svdvals : the singular values only
    pinv : the Moore-Penrose pseudoinverse
    matrix_rank : the numerical rank
    eigh : eigenpairs of a symmetric or Hermitian matrix
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.svd(a, full_matrices=full_matrices, compute_uv=compute_uv, deps=_OPS_DEPS)


def lu(a: Any) -> Any:
    """The LU decomposition with partial pivoting, `a = P L U` (SciPy's `linalg.lu`; NumPy has none).

    A singular matrix still factors (U has a zero on its diagonal). Every dtype, structure and
    view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.
    The factorization of LAPACK `?getrf` (a recursive LU on OpenBLAS products).

    Parameters
    ----------
    a : matrix or array-like
        m x n (k = min(m, n)).

    Returns
    -------
    tuple
        `(P, L, U)`: P the m x m permutation (real dtype), L m x k unit lower triangular, U k x n
        upper triangular.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    P, L, U = pc.lu(A)
    print(P)                         # the rows were swapped (partial pivoting)
    # [ [0. 1.]
    #   [1. 0.]]
    print(L)
    # [ [1.         0.        ]
    #   [0.33333333 1.        ]]
    print(U)
    # [ [3.         4.        ]
    #   [0.         0.66666667]]
    print(P @ L @ U)                 # A again
    # [ [1. 2.]
    #   [3. 4.]]

    See Also
    --------
    solve : the solution of a @ x = b
    det : the determinant
    slogdet : sign and log of the determinant (no overflow)
    qr : the QR decomposition
    cholesky : the Cholesky factor
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.lu(a, deps=_OPS_DEPS)


def solve(a: Any, b: Any) -> Any:
    """The solution X of `a @ X = b` (NumPy's `linalg.solve`).

    NumPy's algorithm: LU with partial pivoting (the factorization of LAPACK `?getrf`, then
    triangular solves) in the operands'
    common LAPACK dtype; a triangular or diagonal `a` is one triangular solve. Every dtype,
    structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.

    Parameters
    ----------
    a : matrix or array-like
        Square.
    b : vector, matrix or array-like
        The right-hand side (its rows = `a`'s).

    Returns
    -------
    vector or matrix
        X, of `b`'s kind.

    Raises
    ------
    numpy.linalg.LinAlgError
        `a` is not square or is singular. (An inf or nan in `a` or `b` is not an error: it
        spreads through the elimination, and which elements of the result it reaches can
        differ from NumPy's, whose kernels skip different zero products.)
    ValueError
        `b`'s rows differ from `a`'s.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
    b = pc.vector([1.0, 2.0])
    x = pc.solve(A, b)
    print(x)  # [0.1 0.6]
    # b again
    print(A @ x)  # [1. 2.]
    B = pc.matrix([ [1.0, 0.0], [0.0, 1.0] ])
    print(pc.solve(A, B))            # several right-hand sides: here the inverse
    # [ [ 0.3 -0.1]
    #   [-0.2  0.4]]

    See Also
    --------
    solve_triangular : one triangular solve
    lstsq : the least-squares solution
    inv : the inverse (solve is cheaper than inv(a) @ b)
    lu : the LU decomposition with pivoting
    cholesky : the Cholesky factor
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    if _debug_enabled():
        _debug(f"solve {_matrix_desc(a)} with RHS {_matrix_desc(b)}")
    with _debug_time("solve"):
        return _ops.solve(a, b, deps=_OPS_DEPS)


def determinant(a: Any) -> Any:
    """The determinant of a square matrix (NumPy's `linalg.det`; `det` and `determinant` are two names for it).

    LU in the LAPACK dtype; structured classes use their structure (a triangular matrix multiplies
    its diagonal). Every dtype, structure and view, in NumPy's LAPACK dtype: integers and bool in float64,
    float16 (which NumPy's linalg refuses) / float32 in float32, complex_float16 / complex_float32
    in complex64, complex128 as is.

    Parameters
    ----------
    a : matrix or array-like
        Square.

    Returns
    -------
    float or complex
        `complex` for complex matrices, `float` otherwise.

    Raises
    ------
    numpy.linalg.LinAlgError
        Not square.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
    # det and determinant are one function
    print(pc.det(A))  # 10.0
    # a diagonal matrix: the product of the diagonal
    print(pc.det(pc.diag([2.0, 3.0, 4.0])))  # 24.0
    # integer input gives a float, as in NumPy
    print(pc.det(pc.matrix([ [1, 2], [3, 4] ])))  # -2.0

    See Also
    --------
    slogdet : sign and log of the determinant (no overflow)
    lu : the LU decomposition with pivoting
    inv : the matrix inverse
    trace : the sum of the diagonal
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.determinant(a, deps=_OPS_DEPS)


def svdvals(a: Any) -> Any:
    """The singular values of a matrix, descending (the S of `svd`, without U and Vh).

    Parameters
    ----------
    a : matrix or array-like
        Any shape.

    Returns
    -------
    DenseVector
        Real, descending.

    Raises
    ------
    numpy.linalg.LinAlgError
        An infinite or nan element ("SVD did not converge").

    Examples
    --------
    import pycauset as pc

    assert list(pc.svdvals(pc.matrix([ [1.0, 0.0], [0.0, 2.0] ]))) == [2.0, 1.0]

    See Also
    --------
    svd : the singular value decomposition
    norm : vector and matrix norms
    cond : the condition number
    matrix_rank : the numerical rank
    """
    return _ops.svdvals(a, deps=_OPS_DEPS)


def matrix_rank(a: Any, tol: Any = None) -> int:
    """The numerical rank: the number of singular values above `tol` (NumPy's `linalg.matrix_rank`).

    `matrix_rank` and `rank` are two names for it. Every dtype, structure and view.

    Parameters
    ----------
    a : matrix, vector or array-like
        Any shape; a vector (1-D) has rank 1 unless every element is zero, as NumPy.
    tol : float or None
        The threshold; `None` is NumPy's, `max(s) * max(m, n) * eps`.

    Returns
    -------
    int
        The rank.

    Raises
    ------
    numpy.linalg.LinAlgError
        An infinite or nan element ("SVD did not converge").

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [2.0, 4.0] ])   # the second row is twice the first
    print(pc.matrix_rank(A))  # 1
    # rank is another name for it
    print(pc.rank(pc.identity(5)))  # 5

    See Also
    --------
    svdvals : the singular values only
    pinv : the Moore-Penrose pseudoinverse
    cond : the condition number
    svd : the singular value decomposition
    """
    return _ops.matrix_rank(a, tol=tol, deps=_OPS_DEPS)


def matrix_power(a: Any, n: int) -> Any:
    """The integer power `a^n` of a square matrix (NumPy's `linalg.matrix_power`), by repeated squaring.

    `n == 0` gives the identity of `a`'s shape and dtype, `n == 1` `a` itself (as NumPy), `n < 0`
    the power of the inverse. A float or complex power is a tree of lazy products, so
    `matrix_power(A, k) @ x` is k matrix-vector products.

    Parameters
    ----------
    a : matrix
        Square.
    n : int
        The exponent.

    Returns
    -------
    matrix
        `a^n` (integer powers are exact: the dtype widens instead of wrapping).

    Raises
    ------
    TypeError
        `n` is not an integer (NumPy's message, "exponent must be an integer").
    numpy.linalg.LinAlgError
        Non-square `a`, or `n < 0` with a singular `a`.
    OverflowError
        An integer entry of `a^n` does not fit int64 (uint64 for an unsigned `a`, and for a
        non-negative `a` such as a causal matrix, whose powers are non-negative: such a result
        passing int64 is uint64, as Value Bounds says). For an `a` with negative entries, also an
        entry of an intermediate power that does not fit.

    Notes
    -----
    Integer powers are squared through matmul, whose products are exact (DType System §5.1).
    When an intermediate square of a non-negative integer or bool `a` (a causal matrix) passes
    64 bits, the power is computed again with every intermediate power capped at 64 bits, so
    the result is exact wherever it fits, even when an intermediate power does not: `C^68` of a
    70-element chain is at most 68 although `C^32` passes 2^64. Its dtype is then the smallest
    integer dtype that holds the result's values (no narrower than NumPy's matmul dtype); the
    result is dense, or a `TriangularMatrix` for an upper triangular `a`. That route is 2-3x
    slower than squaring, so it runs only when squaring overflows.

    Examples
    --------
    import numpy as np
    import pycauset as pc
    from pycauset import synthetic

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    expected = np.linalg.matrix_power(np.asarray(A), 3)
    np.testing.assert_allclose(np.asarray(pc.matrix_power(A, 3)), expected)
    C = synthetic.chain(70).C                    # a 70-element chain: C^32 passes 2^64
    assert pc.matrix_power(C, 68).max() == 68    # the paths of 68 steps

    See Also
    --------
    matmul : the matrix product
    inv : the matrix inverse
    [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
    """
    return _ops.matrix_power(a, n, deps=_OPS_DEPS)


def outer(a: Any, b: Any) -> Any:
    """The outer product of two vectors: `out[i, j] = a[i] * b[j]`, a dense matrix.

    Any dtype and view of either vector; the lengths may differ. Array-likes are flattened, as
    NumPy does. Integer results are exact (the dtype widens instead of wrapping).

    Parameters
    ----------
    a : vector or array-like
        The first vector.
    b : vector or array-like
        The second vector.

    Returns
    -------
    DenseMatrix
        Of shape `(len(a), len(b))`, in NumPy's multiply dtype or a wider integer.

    Raises
    ------
    TypeError
        A PyCauset matrix operand.

    Examples
    --------
    import pycauset as pc

    print(pc.outer(pc.vector([1.0, 2.0]), pc.vector([3.0, 4.0, 5.0])))
    # [ [ 3.  4.  5.]
    #   [ 6.  8. 10.]]

    See Also
    --------
    dot : NumPy's dot
    matmul : the matrix product
    cross : the cross product of two 3-vectors
    """
    return _ops.outer(a, b, deps=_OPS_DEPS)


def cross(a: Any, b: Any) -> Any:
    """The cross product of two vectors of length 3.

    Integer results are exact (the dtype widens instead of wrapping).

    Parameters
    ----------
    a : vector
        Length 3.
    b : vector
        Length 3.

    Returns
    -------
    DenseVector
        Length 3, in NumPy's multiply dtype or a wider integer.

    Raises
    ------
    ValueError
        A length other than 3.
    TypeError
        Two bool vectors (NumPy's subtract rejects bool).

    Examples
    --------
    import pycauset as pc

    c = pc.cross(pc.vector([1.0, 0.0, 0.0]), pc.vector([0.0, 1.0, 0.0]))
    assert list(c) == [0.0, 0.0, 1.0]

    See Also
    --------
    vecdot : the conjugate dot product of two vectors
    outer : the outer product of two vectors
    dot : NumPy's dot
    """
    return _ops.cross(a, b, deps=_OPS_DEPS)


def vecdot(a: Any, b: Any) -> Any:
    """The conjugate dot product `sum(conj(a) * b)` (NumPy's `vecdot` of two vectors).

    For real vectors this is `dot`. Computed as `a.conj().dot(b)` (the conjugate is an O(1) view).

    Parameters
    ----------
    a : vector
        Conjugated.
    b : vector
        The other vector.

    Returns
    -------
    int, float or complex
        An exact `int` for integer vectors, `float` for real, `complex` for complex.

    Examples
    --------
    import pycauset as pc

    a = pc.vector([1 + 1j, 2 + 0j])
    b = pc.vector([1 - 1j, 3 + 0j])
    assert pc.vecdot(a, b) == (1 - 1j) * (1 - 1j) + 6

    See Also
    --------
    dot : NumPy's dot
    norm : vector and matrix norms
    outer : the outer product of two vectors
    cross : the cross product of two 3-vectors
    """
    return _ops.vecdot(a, b, deps=_OPS_DEPS)

