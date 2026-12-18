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
        int64 index vectors, as many as `a` has dimensions (a transposed vector is a (1, n) row:
        two).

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
    """NumPy's `where`. With one argument, `where(condition)` is `nonzero(condition)`.

    The three-argument form (`x` where `condition`, `y` elsewhere) is not implemented yet: it
    raises `NotImplementedError` (NumPy's own `where` on PyCauset operands is not called for it).

    Parameters
    ----------
    condition : matrix, vector or array-like
        The operand; non-zero counts as True.
    x : not supported yet
        The three-argument form's values where `condition` holds.
    y : not supported yet
        Its values elsewhere. Giving one of `x` and `y` without the other is NumPy's `ValueError`.

    Returns
    -------
    tuple of DenseVector
        As `nonzero`.

    Raises
    ------
    ValueError
        Only one of `x` and `y` given.
    NotImplementedError
        Both `x` and `y` given.

    Examples
    --------
    import pycauset as pc

    v = pc.vector([0, 5, 0, 7])
    (k,) = pc.where(v > 1)
    print(k)  # [1 3]

    See Also
    --------
    nonzero : the same, for one argument
    """
    if x is _NO_VALUE and y is _NO_VALUE:
        return nonzero(condition)
    if x is _NO_VALUE or y is _NO_VALUE:
        raise ValueError("either both or neither of x and y should be given")
    raise NotImplementedError("where(condition, x, y): the three-argument form is not implemented yet; "
                              "where(condition) is nonzero(condition)")


def _method_nonzero(self: Any) -> tuple:
    return nonzero(self)
