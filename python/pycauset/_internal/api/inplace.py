"""In place and `out=` (documentation/dev/design/MEMORY_PLAN.md §3.6): `A += x` (the augmented
operators) and `out=` on the element-wise functions and NumPy's ufuncs, one rule for all.

The result is computed with the matrix given as its destination (core/Destination.hpp): where
the element-wise families write it, they write it into that matrix's own storage (no new
storage, no copy); otherwise the matrix takes the result's storage (O(1)). The result must have
the destination's class, dtype and shape exactly (no casting: R2.md, decisions of 2026-12-18):
`A += x` is `pc.add(A, x, out=A)`, so an integer matrix plus a float, a triangle plus a dense
matrix, or a value the dtype cannot hold (PyCauset's integers widen instead of wrapping) raise
TypeError, and A is unchanged. A dense output is the one class that holds every other's values:
it takes a symmetric, triangular or diagonal result (`A += A.T`) by writing its values. A
storage shared with a copy (copy on write) keeps its values: the matrix gets the new one. `A @= B`
stays Python's `A = A @ B`.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

import numpy as np

from ..context import native as _native


def _describe(x: Any) -> str:
    return f"{type(x).__name__} of dtype {x.dtype} and shape {tuple(x.shape)}"


def into(out: Any, compute: Callable[[], Any], name: str, window: bool = False) -> Any:
    """`out` takes the values of `compute()`, the result of `name`; returns `out`.

    `window`: an augmented operator on a window (`A[0:5] += 1`): Python writes the result into
    the matrix it came from, so a result `out` cannot take is returned as it is.
    """
    native = (_native.MatrixBase, _native.VectorBase)
    if not isinstance(out, native):
        raise TypeError(f"{name}: out= must be a PyCauset matrix or vector, not {type(out).__name__}")
    if not getattr(out, "writeable", True):
        raise ValueError(f"{name}: the output is read-only")
    taken = False
    if isinstance(out, _native.MatrixBase):
        with _native._Destination(out) as scope:
            r = compute()
        taken = scope.taken
    else:
        r = compute()
    if r is NotImplemented:
        return NotImplemented
    # A dense output holds every class's values (A += A.T, a symmetric result); any other needs
    # the result's own class.
    dense = isinstance(out, _native.DenseMatrix) and isinstance(r, _native.MatrixBase)
    if not isinstance(r, native) or (type(r) is not type(out) and not dense) or r.dtype != out.dtype:
        what = _describe(r) if isinstance(r, native) else type(r).__name__
        raise TypeError(f"{name}: the result is a {what}; the output is a {_describe(out)} (no casting)")
    # A triangle without its diagonal holds no diagonal values (S += T): not its class. (The other
    # way, T *= S, its zero diagonal is written.)
    if isinstance(out, _native.TriangularMatrix) and isinstance(r, _native.TriangularMatrix) and \
            r.has_diagonal and not out.has_diagonal:
        raise TypeError(f"{name}: the result is a triangle with its diagonal; the output is one without (no casting)")
    if tuple(r.shape) != tuple(out.shape):
        raise ValueError(f"{name}: the result's shape {tuple(r.shape)} is not the output's {tuple(out.shape)}")
    if _native._assign(out, r, taken):
        return out
    if window:
        return r
    out[...] = r  # (another class into a dense output, a window, a view over bits: the values written)
    return out


def no_mask(where: Any) -> bool:
    """Whether NumPy's `where=` leaves every element to the result (True, a bool scalar True)."""
    return where is True or (isinstance(where, np.bool_) and bool(where))


def maybe_into(out: Any, compute: Callable[[], Any], name: str, where: Any = True) -> Any:
    """`compute()`, or written into `out` when one is given (the functions' `out=`); with
    NumPy's `where=` a mask, written only where it is true: `out` becomes `where(mask, result,
    out)`, one pass of the zip family's select over the result, the mask and `out`'s own values
    (the result is computed whole first: it must not take `out`'s storage before `out` is read)."""
    if out is None:
        if not no_mask(where):
            raise TypeError(f"{name}: where= needs out= (NumPy leaves the other elements uninitialized)")
        return compute()
    if isinstance(out, tuple):  # (NumPy's form: one output in a tuple)
        if len(out) != 1:
            raise TypeError(f"{name}: one output, not {len(out)}")
        out = out[0]
    if no_mask(where):
        return into(out, compute, name)
    r = compute()
    if r is NotImplemented:
        return NotImplemented
    native = (_native.MatrixBase, _native.VectorBase)
    if isinstance(out, native) and isinstance(r, native) and r.dtype != out.dtype:
        raise TypeError(f"{name}: the result is a {_describe(r)}; the output is a {_describe(out)} (no casting)")
    from .elementwise import where3  # (elementwise imports this module)

    return into(out, lambda: where3(where, r, out), name)


def _augmented(op: Callable[[Any, Any], Any], name: str) -> Callable[..., Any]:
    def method(self: Any, other: Any) -> Any:
        window = isinstance(self, _native.MatrixBase) and _native._is_subview(self)
        return into(self, lambda: op(self, other), name, window)

    if name == "pow":  # (the signature of __pow__, which takes a modulo)
        def method(self: Any, other: Any, modulo: Any = None) -> Any:  # noqa: F811
            if modulo is not None:
                return NotImplemented
            window = isinstance(self, _native.MatrixBase) and _native._is_subview(self)
            return into(self, lambda: op(self, other), name, window)

    method.__name__ = method.__qualname__ = f"__i{name}__"
    method.__doc__ = f"A {name}= x: the result written into A (pycauset._internal.api.inplace)."
    return method


# The augmented operators: A op= x is A op x written into A. (`A @= B` stays `A = A @ B`: a
# product reads all of A while it writes, and the stub's overloads of `@` would need their own.)
METHODS: dict[str, Any] = {
    f"__i{name}__": _augmented(op, name)
    for name, op in (
        ("add", operator.add),
        ("sub", operator.sub),
        ("mul", operator.mul),
        ("truediv", operator.truediv),
        ("floordiv", operator.floordiv),
        ("mod", operator.mod),
        ("pow", operator.pow),
        ("and", operator.and_),
        ("or", operator.or_),
        ("xor", operator.xor),
        ("lshift", operator.lshift),
        ("rshift", operator.rshift),
    )
}
