"""Index results: nonzero, argwhere, flatnonzero and the one-argument where, from the engine's one
index tool (math/Gather.hpp `index_positions`, which also gives `A[mask]` its positions)."""
from __future__ import annotations

from typing import Any

from .. import ops as _ops
from ..context import native as _native

_NO_VALUE = object()


def nonzero(a: Any) -> tuple:
    """The indices of the non-zero elements (NumPy's `nonzero`). Also the method `A.nonzero()`.

    A tuple of int64 vectors, one per dimension: `(rows, cols)` for a matrix, `(positions,)` for a
    vector, in row-major order (NumPy's). A bool matrix of any class or view (a causal matrix, its
    transpose, a window, `A > 0`) is read as its bits; any other dtype as `!= 0` of its values
    (nan is non-zero, -0.0 zero), without a temporary mask. The vectors are engine objects:
    file-backed when large, as any result.

    Parameters
    ----------
    a : matrix, vector or array-like
        The operand.

    Returns
    -------
    tuple of DenseVector
        int64 index vectors, as many as `a` has dimensions.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [0, 2], [3, 0] ])
    rows, cols = pc.nonzero(A)
    print(rows, cols)  # [0 1] [1 0]
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(100, seed=1).C
    i, j = C.nonzero()
    assert len(i) == pc.sum(C)

    See Also
    --------
    argwhere : the same positions as an n x 2 matrix
    flatnonzero : the same positions as flat indices
    where : with one argument, nonzero
    """
    return _native._index_positions(_ops._import_operand(a), "nonzero")


def argwhere(a: Any) -> Any:
    """The indices of the non-zero elements as rows of a matrix (NumPy's `argwhere`).

    An int64 matrix with one row per non-zero element and one column per dimension (n x 2 for a
    matrix, n x 1 for a vector), in row-major order. Written directly by the index tool: no pair
    of index vectors is made first.

    Parameters
    ----------
    a : matrix, vector or array-like
        The operand.

    Returns
    -------
    DenseMatrix
        int64, (number of non-zeros) x (dimensions of `a`).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [0, 2], [3, 0] ])
    print(pc.argwhere(A))  # [ [0 1] [1 0] ]

    See Also
    --------
    nonzero : the same positions as one vector per dimension
    """
    return _native._index_positions(_ops._import_operand(a), "argwhere")


def flatnonzero(a: Any) -> Any:
    """The flat indices of the non-zero elements (NumPy's `flatnonzero`): `i * cols + j`.

    Parameters
    ----------
    a : matrix, vector or array-like
        The operand.

    Returns
    -------
    DenseVector
        int64, in row-major order.

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [0, 2], [3, 0] ])
    print(pc.flatnonzero(A))  # [1 2]

    See Also
    --------
    nonzero : the positions as one vector per dimension
    """
    return _native._index_positions(_ops._import_operand(a), "flatnonzero")


def where(condition: Any, x: Any = _NO_VALUE, y: Any = _NO_VALUE) -> Any:
    """NumPy's `where`: `x` where `condition` is true, else `y`; with one argument, `nonzero(condition)`.

    The three operands broadcast as NumPy's (a scalar, a row, a column, a matrix); one pass of
    the engine over them, out of core included. `condition` of any dtype counts by its truth
    value (nonzero, NaN true). The dtype is NumPy's promotion of `x` and `y` (a Python scalar
    takes the other operand's kind; two Python scalars their NumPy dtypes). The class is kept
    where it holds for every condition: `where(c, T, 0)` of a triangle or diagonal `T` stays one,
    as does `where(C, a, 0)` of a causal matrix `C`; `x` and `y` symmetric under a symmetric
    condition give a symmetric result. A causal matrix as the condition with scalar `x` and `y`
    picks between two values per bit.

    Parameters
    ----------
    condition : matrix, vector, array-like or scalar
        Where to take `x` (one argument: the operand of `nonzero`; non-zero counts as True).
    x : matrix, vector, array-like or scalar
        The values where `condition` is true.
    y : matrix, vector, array-like or scalar
        The values where it is false.

    Returns
    -------
    matrix, vector or tuple of DenseVector
        The selected values; with one argument, as `nonzero`.

    Raises
    ------
    ValueError
        Only one of `x` and `y` given, or shapes that do not broadcast.
    TypeError
        An operand that is not a matrix, vector, array-like or scalar (with one argument, a
        scalar `condition` too).

    Examples
    --------
    import pycauset as pc

    v = pc.vector([0, 5, 0, 7])
    (k,) = pc.where(v > 1)
    print(k)  # [1 3]
    print(pc.where(v > 1, v, -1))  # [-1  5 -1  7]

    See Also
    --------
    nonzero : the same, for one argument
    """
    if x is _NO_VALUE and y is _NO_VALUE:
        return nonzero(condition)
    if x is _NO_VALUE or y is _NO_VALUE:
        raise ValueError("either both or neither of x and y should be given")
    from .elementwise import where3

    return where3(condition, x, y)


def _method_nonzero(self: Any) -> tuple:
    return nonzero(self)
