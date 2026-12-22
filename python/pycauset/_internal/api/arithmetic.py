"""Products and element-wise operations: matmul, dot, add, subtract, multiply, divide, the
bitwise operations, invert, outer, kron, inner, tensordot, multi_dot, diff, cross, vecdot, compute_k,
and materialize."""
from __future__ import annotations

import numbers as _numbers
import operator as _operator
from typing import Any

from .. import ops as _ops
from ..context import native as _native
from ..debug import debug as _debug
from ..debug import debug_time as _debug_time
from ..debug import enabled as _debug_enabled
from ..debug import matrix_desc as _matrix_desc
from . import inplace as _inplace


def matmul(a: Any, b: Any) -> Any:
    """The matrix product `a @ b` (NumPy's `matmul`), the engine choosing the kernel by structure and dtype.

    Shapes as NumPy: `(m, k) @ (k, n)` is `(m, n)`, a matrix times a vector `(m, k) @ (k,)` is
    `(m,)`, `(k,) @ (k, n)` is `(n,)` (a transposed `(1, k)` vector gives the `(1, n)` row), two
    vectors their dot product. A transposed vector is PyCauset's own (not NumPy's): `v @ w.T`
    is the outer product and `v.T @ w` the scalar inner product, and a 1-D NumPy array beside
    one is a vector too (`ndarray(k,) @ v.T` is the `(k, n)` outer product, NumPy's `(1,) @ (1, n)`
    rule does not apply). A `BlockMatrix` operand gives a block matrix, block by block.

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
            return _ops.matmul(a, b)
    return _ops.matmul(a, b)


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
        return _ops.matmul(a, b)
    if a_is_vector and b_is_vector:
        fn = getattr(a, "dot", None)
        if fn is None:
            raise TypeError("pycauset.dot: expected a vector-like object with a .dot(other) method")
        return fn(b)

    return _ops.matmul(a, b)  # vector @ matrix is 1-D, as np.dot


def add(a: Any, b: Any, out: Any = None, *, where: Any = True) -> Any:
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
    out : matrix or vector, optional
        Where the result is written: a PyCauset object of exactly the result's class, dtype and
        shape (TypeError / ValueError otherwise; no casting; `A += x` is `add(A, x, out=A)`). Returned.
    where : bool, matrix, vector or array-like, optional
        NumPy's `where=`: the result only where it is true (it broadcasts); `out` keeps its values
        elsewhere. Needs `out` (NumPy leaves the other elements uninitialized).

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
    return _inplace.maybe_into(out, lambda: _ops.elementwise(lambda x, y: x + y, a, b, "add"), "add", where)


def subtract(a: Any, b: Any, out: Any = None, *, where: Any = True) -> Any:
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
    out : matrix or vector, optional
        Where the result is written: a PyCauset object of exactly the result's class, dtype and
        shape (TypeError / ValueError otherwise; no casting; `A += x` is `add(A, x, out=A)`). Returned.
    where : bool, matrix, vector or array-like, optional
        NumPy's `where=`: the result only where it is true (it broadcasts); `out` keeps its values
        elsewhere. Needs `out` (NumPy leaves the other elements uninitialized).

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
    return _inplace.maybe_into(out, lambda: _ops.elementwise(lambda x, y: x - y, a, b, "subtract"), "subtract", where)


def multiply(a: Any, b: Any, out: Any = None, *, where: Any = True) -> Any:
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
    out : matrix or vector, optional
        Where the result is written: a PyCauset object of exactly the result's class, dtype and
        shape (TypeError / ValueError otherwise; no casting; `A += x` is `add(A, x, out=A)`). Returned.
    where : bool, matrix, vector or array-like, optional
        NumPy's `where=`: the result only where it is true (it broadcasts); `out` keeps its values
        elsewhere. Needs `out` (NumPy leaves the other elements uninitialized).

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
    return _inplace.maybe_into(out, lambda: _ops.elementwise(lambda x, y: x * y, a, b, "multiply"), "multiply", where)


def divide(a: Any, b: Any, out: Any = None, *, where: Any = True) -> Any:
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
    out : matrix or vector, optional
        Where the result is written: a PyCauset object of exactly the result's class, dtype and
        shape (TypeError / ValueError otherwise; no casting; `A += x` is `add(A, x, out=A)`). Returned.
    where : bool, matrix, vector or array-like, optional
        NumPy's `where=`: the result only where it is true (it broadcasts); `out` keeps its values
        elsewhere. Needs `out` (NumPy leaves the other elements uninitialized).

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
    return _inplace.maybe_into(out, lambda: _ops.elementwise(lambda x, y: x / y, a, b, "divide"), "divide", where)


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
    return _native.materialize(_ops._import_operand(a))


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
    return _ops.compute_k(matrix, a)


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
    return _ops.bitwise_not(a)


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
    return _ops.bitwise_and(a, b)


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
    return _ops.bitwise_or(a, b)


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
    return _ops.bitwise_xor(a, b)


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
    return _ops.bitwise_nand(a, b)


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
    return _ops.bitwise_nor(a, b)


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
    return _ops.bitwise_xnor(a, b)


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
    return _ops.bitwise_not(a)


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
        Of shape `(len(a), len(b))`, in the dtype of `a * b`
        (PyCauset's: float32 with float64 is float32), integers wider where a product needs it.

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
    return _ops.outer(a, b)


def _operand_2d(x: Any) -> tuple[Any, int]:
    """An operand of kron / inner / tensordot / multi_dot and its NumPy ndim: a vector (1), a
    transposed vector as its (1, n) row (2), a matrix (2), an array-like imported first."""
    x = _ops._import_operand(x)
    if isinstance(x, _native.VectorBase):
        return (_native._row_matrix(x), 2) if x.is_transposed() else (x, 1)
    return x, 2


def kron(a: Any, b: Any) -> Any:
    """The Kronecker product (NumPy's `kron`): the blocks `a[i, j] * b`, as a dense matrix.

    `out[i*p + k, j*q + l] = a[i, j] * b[k, l]` for `a` of shape `(m, n)` and `b` of shape
    `(p, q)`. Any dtype, structure and view of either operand. Two vectors give a vector of
    length `len(a) * len(b)`; a vector beside a matrix is a `(1, n)` row, as NumPy's. Integer
    results are exact: every pair of values is multiplied, so the dtype is the one the products
    need (wider than NumPy's instead of wrapping; past 64 bits `OverflowError`). A scalar operand
    scales the other.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left factor.
    b : matrix, vector, array-like or scalar
        The right factor.

    Returns
    -------
    DenseMatrix or DenseVector
        Of shape `(m*p, n*q)`, in the dtype of `a * b`
        (PyCauset's: float32 with float64 is float32), integers wider where a product needs it.

    Raises
    ------
    OverflowError
        An integer product past int64 / uint64.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    A = pc.matrix([ [1, 2], [3, 4] ])
    B = pc.identity(2, dtype="int64")
    np.testing.assert_array_equal(np.asarray(pc.kron(A, B)), np.kron(np.asarray(A), np.eye(2, dtype=np.int64)))
    print(pc.kron(pc.vector([1, 10]), pc.vector([1, 2, 3])))  # [ 1  2  3 10 20 30]

    See Also
    --------
    outer : the outer product of two vectors
    multiply : the element-wise product
    """
    if isinstance(a, _numbers.Number) or isinstance(b, _numbers.Number):
        return a * b
    (x, nx), (y, ny) = _operand_2d(a), _operand_2d(b)
    out = _native._kron(_native._row_matrix(x) if nx == 1 else x, _native._row_matrix(y) if ny == 1 else y)
    return _native._ravel(out) if nx == ny == 1 else out


def inner(a: Any, b: Any) -> Any:
    """The inner product over the last axes (NumPy's `inner`): `a @ b.T` for matrices.

    Two vectors: their dot product (no conjugation), as `dot`. A matrix and a vector: `a @ v`
    (`inner(v, B)` is `B @ v`). Two matrices: `a @ b.T`, of shape `(a.rows(), b.rows())`, read
    through the transposed view (no copy). The dtype and exactness are `matmul`'s. A scalar
    operand scales the other.

    Parameters
    ----------
    a : matrix, vector, array-like or scalar
        The left operand.
    b : matrix, vector, array-like or scalar
        The right operand; its last axis has the length of `a`'s.

    Returns
    -------
    scalar, vector or matrix
        NumPy's shape: `a`'s leading axis, then `b`'s.

    Raises
    ------
    ValueError
        Last axes of different lengths.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    B = pc.matrix([ [5.0, 6.0], [7.0, 8.0], [9.0, 0.0] ])
    np.testing.assert_allclose(np.asarray(pc.inner(A, B)), np.inner(np.asarray(A), np.asarray(B)))
    print(pc.inner(pc.vector([1.0, 2.0]), pc.vector([3.0, 4.0])))  # 11.0

    See Also
    --------
    dot : NumPy's dot
    tensordot : sums over chosen axes
    vecdot : the conjugate dot product of two vectors
    """
    if isinstance(a, _numbers.Number) or isinstance(b, _numbers.Number):
        return a * b
    (x, nx), (y, ny) = _operand_2d(a), _operand_2d(b)
    if _last_len(x, nx) != _last_len(y, ny):
        raise ValueError(f"inner: shapes {_shape(x, nx)} and {_shape(y, ny)} not aligned: "
                         f"{_last_len(x, nx)} (last dim of a) != {_last_len(y, ny)} (last dim of b)")
    if nx == 1 and ny == 1:
        return x.dot(y)
    if nx == 1:
        return _ops.matmul(y, x)
    return _ops.matmul(x, y if ny == 1 else y.T)


def _shape(x: Any, ndim: int) -> tuple[int, ...]:
    return (len(x),) if ndim == 1 else (x.rows(), x.cols())


def _last_len(x: Any, ndim: int) -> int:
    return _shape(x, ndim)[-1]


def _axes_list(axes: Any, ndim: int, name: str) -> list[int]:
    """One operand's contracted axes of tensordot, each made non-negative (AxisError outside)."""
    import numpy as _np

    seq = [axes] if isinstance(axes, (int, _np.integer)) and not isinstance(axes, bool) else list(axes)
    out = []
    for ax in seq:
        ax = int(_operator.index(ax))
        if not -ndim <= ax < ndim:
            raise _np.exceptions.AxisError(ax, ndim)
        out.append(ax % ndim)
    if len(set(out)) != len(out):
        raise ValueError(f"tensordot: repeated axis in the axes of {name}")
    return out


def tensordot(a: Any, b: Any, axes: Any = 2) -> Any:
    """The sum of products over chosen axes (NumPy's `tensordot`), for vectors and matrices.

    `axes=N` sums `a`'s last N axes against `b`'s first N; a pair `(axes_a, axes_b)` names them
    (one axis of `a` against each axis of `b`, in order). The result's axes are `a`'s remaining
    ones, then `b`'s, at most two of them (PyCauset holds no 3-D arrays). The cases are engine
    calls on the operands as they are: one summed axis is `matmul` of the operands or their
    transposed views, two are `sum(a * b)` (or `a * b.T`), none is the outer product of two
    vectors. Dtypes and exactness are those calls' (integer sums are exact).

    Parameters
    ----------
    a : matrix, vector or array-like
        The first operand.
    b : matrix, vector or array-like
        The second operand.
    axes : int or pair of int sequences, default 2
        The axes summed over.

    Returns
    -------
    scalar, vector or matrix
        Of NumPy's shape.

    Raises
    ------
    ValueError
        Summed axes of different lengths, more axes than an operand has, or a result of more
        than two dimensions.
    numpy.exceptions.AxisError
        An axis outside an operand's dimensions.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    B = pc.matrix([ [5.0, 6.0], [7.0, 8.0] ])
    print(pc.tensordot(A, B))  # 70.0, the sum of A * B
    np.testing.assert_allclose(np.asarray(pc.tensordot(A, B, axes=([0], [0]))),
                               np.tensordot(np.asarray(A), np.asarray(B), axes=([0], [0])))

    See Also
    --------
    inner : the inner product over the last axes
    dot : NumPy's dot
    matmul : the matrix product
    """
    (x, nx), (y, ny) = _operand_2d(a), _operand_2d(b)
    if hasattr(axes, "__index__"):
        k = _operator.index(axes)
        if k < 0:
            raise ValueError("tensordot: axes must be at least 0")
        if k > nx or k > ny:
            raise ValueError("tensordot: shape-mismatch for sum")
        ax, bx = list(range(nx - k, nx)), list(range(k))
    else:
        try:
            axes_a, axes_b = axes
        except (TypeError, ValueError):
            raise ValueError("tensordot: axes must be an integer or a pair of axis sequences") from None
        ax, bx = _axes_list(axes_a, nx, "a"), _axes_list(axes_b, ny, "b")
        if len(ax) != len(bx):
            raise ValueError("tensordot: shape-mismatch for sum")
    sx, sy = _shape(x, nx), _shape(y, ny)
    if any(sx[i] != sy[j] for i, j in zip(ax, bx)):
        raise ValueError("tensordot: shape-mismatch for sum")
    free = (nx - len(ax)) + (ny - len(bx))
    if free > 2:
        raise ValueError(f"tensordot: the result would have {free} dimensions; PyCauset holds at most 2")
    if not ax:
        return outer(x, y)  # two vectors (any other pair has more than two free axes)
    if len(ax) == 1:
        # The summed axis last in x and first in y: their transposed views where it is not.
        x2 = x.T if nx == 2 and ax[0] == 0 else x
        y2 = y.T if ny == 2 and bx[0] == 1 else y
        if nx == 1 and ny == 1:
            return x2.dot(y2)
        return _ops.matmul(x2, y2)
    from .reductions import sum as _sum

    # Both axes of two matrices: a's axis ax[i] against b's bx[i]; b's transpose where they cross.
    return _sum(x * (y if ax[0] == bx[0] else y.T))


def multi_dot(arrays: Any) -> Any:
    """The product of two or more matrices in the cheapest order (NumPy's `linalg.multi_dot`).

    The order is NumPy's: the cost of each parenthesisation counted from the shapes (rows x inner
    x columns per product), the cheapest chosen (three matrices by NumPy's closed form, more by
    its dynamic programme, ties broken as NumPy's), then the products by `matmul`. The first
    operand may be a vector (a row), and the last (a column): the result then has one dimension
    less, as NumPy's. Values are `matmul`'s: the same dtype rules and exact integers.

    Parameters
    ----------
    arrays : sequence of matrices
        At least two; every one but the first and the last two-dimensional.

    Returns
    -------
    scalar, vector or matrix
        The product.

    Raises
    ------
    ValueError
        Fewer than two operands, or inner dimensions that differ.
    numpy.linalg.LinAlgError
        A middle operand that is not two-dimensional.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    A = pc.matrix(np.arange(6.0).reshape(3, 2))
    B = pc.matrix(np.arange(8.0).reshape(2, 4))
    C = pc.matrix(np.arange(4.0).reshape(4, 1))
    np.testing.assert_allclose(np.asarray(pc.multi_dot([A, B, C])), np.asarray(A) @ np.asarray(B) @ np.asarray(C))

    See Also
    --------
    matmul : the matrix product
    matrix_power : the power of one matrix
    """
    import numpy as _np

    ops = [_operand_2d(x) for x in arrays]
    n = len(ops)
    if n < 2:
        raise ValueError("Expecting at least two arrays.")  # NumPy's message
    for i, (_, nd) in enumerate(ops):
        if nd != 2 and 0 < i < n - 1:
            raise _np.linalg.LinAlgError(f"{nd}-dimensional array given. Array must be two-dimensional")
    # dims[i] x dims[i + 1] is operand i's shape (a first vector a row, a last one a column).
    dims = [1 if ops[0][1] == 1 else ops[0][0].rows()]
    for i, (x, nd) in enumerate(ops):
        if nd == 1:
            dims.append(len(x) if i == 0 else 1)
            if i == n - 1 and dims[-2] != len(x):
                raise ValueError(f"multi_dot: shapes not aligned: {dims[-2]} != {len(x)}")
        else:
            if x.rows() != dims[-1]:
                raise ValueError(f"multi_dot: shapes not aligned: {dims[-1]} != {x.rows()}")
            dims.append(x.cols())
    mats = [x for x, _ in ops]
    if n == 2:
        return _ops.matmul(mats[0], mats[1])
    if n == 3:  # NumPy's _multi_dot_three
        a0, a1b0, b1c0, c1 = dims
        cost1 = a0 * b1c0 * (a1b0 + c1)  # (AB)C
        cost2 = a1b0 * c1 * (a0 + b1c0)  # A(BC)
        if cost1 < cost2:
            return _ops.matmul(_ops.matmul(mats[0], mats[1]), mats[2])
        return _ops.matmul(mats[0], _ops.matmul(mats[1], mats[2]))
    # NumPy's _multi_dot_matrix_chain_order: cost[i][j] of operands i..j, split[i][j] its last split.
    cost = [[0] * n for _ in range(n)]
    split = [[0] * n for _ in range(n)]
    for length in range(1, n):
        for i in range(n - length):
            j = i + length
            cost[i][j] = None
            for k in range(i, j):
                q = cost[i][k] + cost[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]
                if cost[i][j] is None or q < cost[i][j]:
                    cost[i][j], split[i][j] = q, k

    def product(i: int, j: int) -> Any:
        if i == j:
            return mats[i]
        k = split[i][j]
        return _ops.matmul(product(i, k), product(k + 1, j))

    return product(0, n - 1)


def diff(a: Any, n: int = 1, axis: int = -1, prepend: Any = None, append: Any = None) -> Any:
    """The n-th discrete difference along an axis (NumPy's `diff`): `a[..., 1:] - a[..., :-1]`.

    As NumPy defines it: the engine's subtract of two windows of the operand (views, no copies;
    one pass over each row tile, the second window's pages the first's), `n` times; bool uses
    `!=`, as NumPy's. `prepend` / `append` are joined along the axis first (`concatenate`; a
    scalar is repeated across the other axis). Integer results are exact, as `subtract`'s: the
    dtype widens where a difference would leave NumPy's (uint8 `[0, 1]` reversed is int16 -1, not 255).

    Parameters
    ----------
    a : matrix, vector or array-like
        The operand.
    n : int
        How many times to difference; 0 returns `a`.
    axis : int
        `-1` / `1` along each row, `0` down each column (a vector's only axis is 0).
    prepend : scalar, vector, matrix or array-like, optional
        Values joined before `a` along the axis.
    append : scalar, vector, matrix or array-like, optional
        Values joined after `a` along the axis.

    Returns
    -------
    matrix or vector
        One element shorter along the axis per difference (empty past its length).

    Raises
    ------
    ValueError
        A negative `n`.
    numpy.exceptions.AxisError
        An axis outside the operand's dimensions.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    print(pc.diff(pc.vector([1, 4, 9, 16])))  # [3 5 7]
    A = pc.matrix([ [1.0, 2.0, 4.0], [7.0, 11.0, 16.0] ])
    np.testing.assert_array_equal(np.asarray(pc.diff(A, axis=0)), np.diff(np.asarray(A), axis=0))
    np.testing.assert_array_equal(np.asarray(pc.diff(A, n=2)), np.diff(np.asarray(A), n=2))

    See Also
    --------
    subtract : the element-wise difference
    """
    import numpy as _np

    n = _operator.index(n)
    if n < 0:
        raise ValueError(f"order must be non-negative but got {n!r}")  # NumPy's
    x, nd = _operand_2d(a)
    if isinstance(axis, bool) or not isinstance(axis, (int, _np.integer)):
        raise TypeError(f"diff: axis must be an integer, not {type(axis).__name__}")
    if not -nd <= int(axis) < nd:
        raise _np.exceptions.AxisError(int(axis), nd)
    ax = int(axis) % nd
    if prepend is not None or append is not None:
        from .shapes import concatenate as _concatenate

        def edge(v: Any) -> Any:
            if isinstance(v, _numbers.Number) or _np.ndim(v) == 0:
                import pycauset as _pc

                shape = (1,) if nd == 1 else ((1, x.cols()) if ax == 0 else (x.rows(), 1))
                return _pc.full(shape, v)
            return v

        parts = ([edge(prepend)] if prepend is not None else []) + [x] + ([edge(append)] if append is not None else [])
        x = _concatenate(parts, axis=ax)
        if nd == 2 and isinstance(x, _native.VectorBase):
            x = _native._row_matrix(x)
    for _ in range(n):
        if nd == 1:
            hi, lo = x[1:], x[:-1]
        elif ax == 1:
            hi, lo = x[:, 1:], x[:, :-1]
        else:
            hi, lo = x[1:, :], x[:-1, :]
        x = hi != lo if str(x.dtype) == "bool" else hi - lo
    return x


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
    return _ops.cross(a, b)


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
    return _ops.vecdot(a, b)
