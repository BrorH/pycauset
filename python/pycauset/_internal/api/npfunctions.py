"""NumPy's functions on PyCauset objects (`__array_function__`): only `np.array_equal` and
`np.array_equiv` answer here, natively. NumPy's own versions convert both operands with
`asarray` inside `try: ... except Exception: return False`, so an export the size guard refuses
(a matrix past free memory, or `set_export_max_bytes`) became a silent `False` for two identical
matrices. Every other NumPy function behaves exactly as without this hook (its own
implementation, the export guard included); the general behaviour of `np.foo(M)` is decision 3,
still open."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import ops as _ops
from ..context import native as _native
from . import ufuncs as _ufuncs

_NATIVE = (_native.MatrixBase, _native.VectorBase)


def _operand(x: Any) -> Any:
    """x as a PyCauset object (an array-like imported); None where NumPy's asarray would fail."""
    if isinstance(x, _NATIVE):
        return x
    try:
        if np.ndim(x) == 0:  # a number or a 0-d array: compared as a scalar operand
            v = np.asarray(x)
            return v[()] if v.dtype.kind in "biufc" else None
        return _ops._import_operand(x)
    except Exception:  # (NumPy's rule: an operand it cannot read compares unequal)
        return None


def _all_equal(a: Any, b: Any, equal_nan: bool) -> bool:
    same = a == b
    if equal_nan:
        same = same | (_ufuncs.isnan(a) & _ufuncs.isnan(b))
    return bool(same.all())


def array_equal(a1: Any, a2: Any, equal_nan: bool = False) -> bool:
    """NumPy's `array_equal`: the same shape and every element equal (`equal_nan`: nan equals
    nan), computed by the engine (no export)."""
    a, b = _operand(a1), _operand(a2)
    if a is None or b is None or np.shape(a) != np.shape(b):
        return False
    return _all_equal(a, b, equal_nan)


def array_equiv(a1: Any, a2: Any) -> bool:
    """NumPy's `array_equiv`: shapes that broadcast and every broadcast element equal, computed
    by the engine (no export)."""
    a, b = _operand(a1), _operand(a2)
    if a is None or b is None:
        return False
    try:
        np.broadcast_shapes(np.shape(a), np.shape(b))
    except ValueError:
        return False
    return _all_equal(a, b, False)


_HANDLED = {np.array_equal: array_equal, np.array_equiv: array_equiv}


def array_function(self: Any, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
    """NumPy's `__array_function__`: the functions of _HANDLED natively; any other one as if this
    hook were not there (another argument type's own hook first, then NumPy's implementation)."""
    if func in _HANDLED:
        return _HANDLED[func](*args, **kwargs)
    if any(t not in (np.ndarray,) and not issubclass(t, _NATIVE) and hasattr(t, "__array_function__") for t in types):
        return NotImplemented  # (that type's hook answers, as it did before this one existed)
    return func._implementation(*args, **kwargs)
