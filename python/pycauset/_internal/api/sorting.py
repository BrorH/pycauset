"""NumPy's sort and argsort: the engine's lines family (src/math/Sort.cpp), one line at a time."""

from __future__ import annotations

from typing import Any

from .. import ops as _ops
from ..context import native as _native
from .reductions import _axis_of


def _check_kind(name: str, kind: Any, order: Any, stable: Any) -> None:
    """NumPy's checks of kind / order / stable. Every kind gives the same result here (sort: the
    same values; argsort: always the stable order)."""
    if order is not None:
        raise ValueError("Cannot specify order when the array has no fields.")
    if kind is not None and stable is not None:
        raise ValueError("`kind` and keyword parameters can't be provided at the same time. Use only one of them.")
    if kind is not None and (not isinstance(kind, str) or not kind or kind[0].lower() not in "qhms"):
        raise ValueError(f"sort kind must be one of 'quick', 'heap', or 'stable' (got {kind!r})")


def _lines(a: Any, axis: Any, name: str, native: Any) -> Any:
    x = _ops._import_operand(a)
    if axis is None:
        m = x if isinstance(x, _native.MatrixBase) else _native._row_matrix(x)
        return _native._ravel(native(_native._row_matrix(_native._ravel(m)), 1))
    axis = _axis_of(x, axis, name)
    if isinstance(x, _native.VectorBase):
        row = _native._row_matrix(x)  # a transposed vector: its (1, n) row
        return native(row, axis) if x.is_transposed() else _native._ravel(native(row, 1))
    return native(x, axis)


def sort(a: Any, axis: int | None = -1, kind: Any = None, order: Any = None, *, stable: Any = None) -> Any:
    """A sorted copy of each line of `a` (NumPy's `sort`), in NumPy's order.

    Each row (`axis=-1` / `1`) or column (`axis=0`) is sorted on its own; `axis=None` sorts every
    element into one vector. nan sorts after every number; complex values sort by real part, then
    imaginary part, nan parts last (NumPy's order). The result is dense, of `a`'s dtype; every
    structure and view is read as its values.

    Parameters
    ----------
    a : matrix, vector or array-like
        The operand.
    axis : int or None
        `-1` / `1` each row, `0` each column (a vector's only axis is 0), `None` every element.
    kind : str, optional
        NumPy's algorithm names, accepted; every kind gives the same sorted values.
    order : None
        Structured arrays have no counterpart here; anything but None raises ValueError.
    stable : bool, optional
        Accepted as NumPy's; the values are the same either way.

    Returns
    -------
    matrix or vector
        The sorted lines, `a`'s shape (`axis=None`: a vector of every element).

    Raises
    ------
    ValueError
        `order` given, an unknown `kind`, or both `kind` and `stable`.
    AxisError
        `axis` outside `a`'s dimensions.
    """
    _check_kind("sort", kind, order, stable)
    return _lines(a, axis, "sort", _native._sort)


def argsort(a: Any, axis: int | None = -1, kind: Any = None, order: Any = None, *, stable: Any = None) -> Any:
    """The positions that sort each line of `a` (NumPy's `argsort`), int64.

    Each row (`axis=-1` / `1`) or column (`axis=0`) on its own; `axis=None` every element in
    flattened (row-major) order. NumPy's order (nan last, complex by real then imaginary part).
    Always stable: equal values keep their order, NumPy's `kind="stable"`, whatever `kind` says
    (NumPy's default quicksort may order ties differently).

    Parameters
    ----------
    a : matrix, vector or array-like
        The operand.
    axis : int or None
        `-1` / `1` each row, `0` each column (a vector's only axis is 0), `None` every element.
    kind : str, optional
        NumPy's algorithm names, accepted; the result is the stable order.
    order : None
        Structured arrays have no counterpart here; anything but None raises ValueError.
    stable : bool, optional
        Accepted as NumPy's; the result is the stable order.

    Returns
    -------
    matrix or vector
        int64 positions along the axis, `a`'s shape (`axis=None`: a vector).

    Raises
    ------
    ValueError
        `order` given, an unknown `kind`, or both `kind` and `stable`.
    AxisError
        `axis` outside `a`'s dimensions.
    """
    _check_kind("argsort", kind, order, stable)
    return _lines(a, axis, "argsort", _native._argsort)
