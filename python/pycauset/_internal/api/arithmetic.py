"""Products and element-wise operations: matmul, dot, add, subtract, multiply, divide, the
bitwise operations, invert, outer, cross, vecdot, compute_k, and materialize."""
from __future__ import annotations

import numbers as _numbers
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


def add(a: Any, b: Any, out: Any = None) -> Any:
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
    return _inplace.maybe_into(out, lambda: _ops.elementwise(lambda x, y: x + y, a, b, "add"), "add")


def subtract(a: Any, b: Any, out: Any = None) -> Any:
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
    return _inplace.maybe_into(out, lambda: _ops.elementwise(lambda x, y: x - y, a, b, "subtract"), "subtract")


def multiply(a: Any, b: Any, out: Any = None) -> Any:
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
    return _inplace.maybe_into(out, lambda: _ops.elementwise(lambda x, y: x * y, a, b, "multiply"), "multiply")


def divide(a: Any, b: Any, out: Any = None) -> Any:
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
    return _inplace.maybe_into(out, lambda: _ops.elementwise(lambda x, y: x / y, a, b, "divide"), "divide")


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
    return _ops.outer(a, b)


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
