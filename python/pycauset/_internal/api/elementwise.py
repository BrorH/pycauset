"""Element-wise functions with parameters and parts: `pc.round(M, 2)`, `pc.clip(M, 0, 1)`,
`pc.nan_to_num(M)`, `pc.angle(M)`, `pc.real(M)`, `pc.imag(M)`, `pc.conjugate(M)`, and the
functions of three operands `pc.where(c, x, y)` and `pc.clip` with matrix bounds.

The engine's map family (math/ElementwiseMath.hpp) and the zip family's N operands
(math/Select.cpp); `np.round(M)`, `np.clip(M, ...)`, `M.round()`, `M.clip()`, `round(M)`, `M.real`
and `M.imag` call these too (methods.py installs the methods).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import ops as _ops
from ..context import native as _ctx_native
from . import binary as _binary


def _on_rows(x: Any, run: Any) -> Any:
    """run(matrix) on x, a vector as its row (the result a vector again)."""
    native = _ctx_native
    x = _ops._import_operand(x)
    if isinstance(x, native.VectorBase):
        return native._vector_of_row(run(native._row_matrix(x)), bool(x.is_transposed()))
    return run(x)


def _complex(x: Any) -> bool:
    return str(x.dtype).startswith("complex")


def round(a: Any, decimals: int = 0, out: Any = None) -> Any:  # noqa: A001 (NumPy's name)
    """Element-wise rounding to `decimals` places: `np.round` on PyCauset objects.

    `np.round(M, d)`, `np.around(M, d)`, `M.round(d)` and `round(M)` call this too. NumPy's
    values: halves to even, computed as NumPy does (x * 10**d, rounded, / 10**d in the dtype,
    so 2.675 rounds to 2.67 or 2.68 as NumPy's does); negative `decimals` round to tens,
    hundreds, ... A float or complex result keeps the dtype; an integer one too, widened where a
    value needs it (`round(127, -1)` of int8 is 130 in int16; NumPy wraps). A triangle, diagonal
    or symmetric matrix keeps its class.

    Parameters
    ----------
    a : matrix, vector or array-like
        The input; its view is applied.
    decimals : int
        The number of decimal places (negative: places left of the point).
    out : None
        Not supported (only None).

    Returns
    -------
    matrix or vector
        The rounded values.

    Raises
    ------
    TypeError
        For a bool input with `decimals` other than 0 (NumPy has no loop), or an `out`.
    """
    if out is not None:
        raise TypeError("round: out= is not supported")
    d = int(decimals)
    return _on_rows(a, lambda m: _ctx_native._elementwise_params("round", m, (d,)))


around = round


def _is_bound(v: Any) -> bool:
    return v is None or _binary._is_scalar(v)


def clip(a: Any, a_min: Any = None, a_max: Any = None, out: Any = None, *, min: Any = None, max: Any = None) -> Any:  # noqa: A002
    """Element-wise values limited to [a_min, a_max]: `np.clip` on PyCauset objects.

    `np.clip(M, lo, hi)` and `M.clip(lo, hi)` call this too. NumPy's
    `minimum(maximum(a, a_min), a_max)`: a NaN in `a` or a bound gives NaN, a_min above a_max
    gives a_max everywhere, None leaves that side open. Scalar bounds take one pass; matrix or
    array bounds broadcast (one pass over the three operands). The dtype is NumPy's
    (a Python scalar bound takes the matrix's kind); an integer result widens only where a bound
    outside the dtype is reached. A triangle or diagonal keeps its class where 0 lies within the
    bounds.

    Parameters
    ----------
    a : matrix, vector or array-like
        The input; its view is applied.
    a_min : scalar, matrix, vector, array-like or None
        The lower bound.
    a_max : scalar, matrix, vector, array-like or None
        The upper bound.
    out : None
        Not supported (only None).
    min : scalar, matrix, vector, array-like or None
        NumPy 2's name for `a_min`.
    max : scalar, matrix, vector, array-like or None
        NumPy 2's name for `a_max`.

    Returns
    -------
    matrix or vector
        The clipped values.

    Raises
    ------
    TypeError
        An `out`.
    """
    if out is not None:
        raise TypeError("clip: out= is not supported")
    lo = a_min if min is None else min
    hi = a_max if max is None else max
    if _is_bound(lo) and _is_bound(hi):
        lo = None if lo is None else _binary._scalar(lo)
        hi = None if hi is None else _binary._scalar(hi)
        return _on_rows(a, lambda m: _ctx_native._elementwise_params("clip", m, (lo, hi)))
    return _ternary("clip", a, lo, hi)


def _ternary(name: str, *operands: Any) -> Any:
    """The engine's `name` of three operands (scalars, None for an open clip bound, matrices,
    vectors as their rows: a vector result where every matrix operand is a vector)."""
    native = _ctx_native
    rows, vector, row_vector = [], True, False
    for v in operands:
        if v is None or _binary._is_scalar(v):
            rows.append(None if v is None else _binary._scalar(v))
            continue
        v = _ops._import_operand(v)
        if isinstance(v, native.VectorBase):
            row_vector = row_vector or bool(v.is_transposed())
            rows.append(native._row_matrix(v))
        else:
            vector = False
            rows.append(v)
    out = native._ternary(name, *rows)
    if vector and out.rows() == 1:
        return native._vector_of_row(out, row_vector)
    return out


def where(condition: Any, x: Any = None, y: Any = None) -> Any:
    """Elements of `x` where `condition` is true, else of `y`: `np.where(c, x, y)` on PyCauset objects.

    The three operands broadcast as NumPy's (a scalar, a row, a column, a matrix); one pass of
    the engine over them, out of core included. `condition` of any dtype counts by its truth value
    (nonzero, NaN true). The dtype is NumPy's promotion of `x` and `y` (a Python scalar takes the
    other operand's kind; two Python scalars their NumPy dtypes). The class is kept where it holds
    for every condition: `where(c, T, 0)` of a triangle or diagonal `T` stays one, as does
    `where(C, a, 0)` of a causal matrix `C`; `x` and `y` symmetric under a symmetric condition
    give a symmetric result. A causal matrix as the condition with scalar `x` and `y` picks
    between two values per bit.

    Parameters
    ----------
    condition : matrix, vector, array-like or scalar
        Where to take `x`.
    x : matrix, vector, array-like or scalar
        The values where `condition` is true.
    y : matrix, vector, array-like or scalar
        The values where it is false.

    Returns
    -------
    matrix or vector
        The selected values.

    Raises
    ------
    TypeError
        Only one of `x` and `y` given, or the one-argument form (`np.nonzero`'s; not yet in
        PyCauset), or no matrix or vector among the operands.
    ValueError
        Shapes that do not broadcast.
    """
    if x is None or y is None:
        if x is None and y is None:
            raise TypeError("where(condition) (the indices of nonzero elements) is not supported yet")
        raise TypeError("where: either both or neither of x and y should be given")
    if _binary._is_scalar(x) and _binary._is_scalar(y):
        # Two scalars: NumPy's dtype of the strong one (a NumPy scalar's own, else x's default
        # array dtype), the other one weak against it.
        if isinstance(_binary._scalar(y), np.generic) and not isinstance(_binary._scalar(x), np.generic):
            y = _ops._import_operand(np.asarray(y).reshape(1, 1))
        else:
            x = _ops._import_operand(np.asarray(x).reshape(1, 1))
    return _ternary("where", condition, x, y)


def nan_to_num(x: Any, copy: bool = True, nan: float = 0.0, posinf: float | None = None,
               neginf: float | None = None) -> Any:
    """NaN and infinities replaced by numbers: `np.nan_to_num` on PyCauset objects.

    NaN becomes `nan`, +inf `posinf` and -inf `neginf` (by default the dtype's largest and
    smallest finite values), each part of a complex value on its own, as NumPy's. Integers and
    bools are returned as a copy. A triangle or diagonal keeps its class.

    Parameters
    ----------
    x : matrix, vector or array-like
        The input; its view is applied.
    copy : bool
        Must be True: PyCauset returns a new object (NumPy's in-place form is not supported).
    nan : float
        The value for NaN.
    posinf : float or None
        The value for +inf (None: the dtype's largest finite value).
    neginf : float or None
        The value for -inf (None: the dtype's smallest finite value).

    Returns
    -------
    matrix or vector
        Of x's dtype.

    Raises
    ------
    ValueError
        `copy=False`.
    """
    if not copy:
        raise ValueError("nan_to_num: copy=False is not supported (the result is a new object)")
    p = (float(nan), None if posinf is None else float(posinf), None if neginf is None else float(neginf))
    return _on_rows(x, lambda m: _ctx_native._elementwise_params("nan_to_num", m, p))


def angle(z: Any, deg: bool = False) -> Any:
    """The argument of each element, in radians (degrees with `deg`): `np.angle` on PyCauset objects.

    `arctan2(imag, real)`: in (-pi, pi]; a real value's is 0, or pi where it is negative (and
    -0.0). The dtype is NumPy's: a complex input's real dtype, a real one's float (float16 from
    int8 and uint8, float64 from bool). A triangle or diagonal keeps its class.

    Parameters
    ----------
    z : matrix, vector or array-like
        The input; its view is applied.
    deg : bool
        Degrees instead of radians.

    Returns
    -------
    matrix or vector
        The angles.
    """
    return _on_rows(z, lambda m: _ctx_native._elementwise_params("angle", m, (bool(deg),)))


def real(val: Any) -> Any:
    """The real part of each element: `np.real` on PyCauset objects (`M.real` too).

    A complex input gives its real dtype (complex128: float64); a real input is returned as it
    is, as NumPy's. A Hermitian matrix gives a symmetric one.

    Parameters
    ----------
    val : matrix, vector or array-like
        The input; its view is applied.

    Returns
    -------
    matrix or vector
        The real parts.
    """
    x = _ops._import_operand(val)
    if not _complex(x):
        return x
    return _ctx_native._unary_math(x, "real")


def imag(val: Any) -> Any:
    """The imaginary part of each element: `np.imag` on PyCauset objects (`M.imag` too).

    A complex input gives its real dtype; a real input gives zeros of its own dtype, as NumPy's.

    Parameters
    ----------
    val : matrix, vector or array-like
        The input; its view is applied.

    Returns
    -------
    matrix or vector
        The imaginary parts.
    """
    return _ctx_native._unary_math(_ops._import_operand(val), "imag")


def conjugate(x: Any) -> Any:
    """The complex conjugate of each element: `np.conjugate` (`np.conj`) on PyCauset objects.

    A conjugated view (no copy) for a complex input, as `M.conj()`; a real input as it is, but
    bool, which gives int8 as NumPy's (it has no bool loop).

    Parameters
    ----------
    x : matrix, vector or array-like
        The input.

    Returns
    -------
    matrix or vector
        The conjugate.
    """
    x = _ops._import_operand(x)
    if str(x.dtype) == "bool":
        return x.astype("int8")
    return x.conj()


conj = conjugate


# Methods (methods.py installs them on the native classes).
def _method_round(self: Any, decimals: int = 0, out: Any = None) -> Any:
    """`pycauset.round(self, decimals)` (NumPy's ndarray.round)."""
    return round(self, decimals, out)


def _method_clip(self: Any, min: Any = None, max: Any = None, out: Any = None, **kwargs: Any) -> Any:  # noqa: A002
    """`pycauset.clip(self, min, max)` (NumPy's ndarray.clip)."""
    if kwargs:
        raise TypeError(f"clip: unsupported keyword arguments {sorted(kwargs)}")
    return clip(self, min, max, out)


def _method_dunder_round(self: Any, ndigits: int | None = None) -> Any:
    """`round(M, ndigits)`: `pycauset.round(M, ndigits or 0)`."""
    return round(self, 0 if ndigits is None else ndigits)


METHODS = {"round": _method_round, "clip": _method_clip, "__round__": _method_dunder_round}
PROPERTIES = {"real": real, "imag": imag}
