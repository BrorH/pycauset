"""The value-bounds rule (review PLAN F1.4, maintainer decision: integer arithmetic never wraps
silently), written independently of the engine: the oracle of the atlas and of the tests.

For integer operands of + - * the interval of the result, from the operands' exact extremes,
chooses the smallest integer dtype no narrower than NumPy's; a result that needs a sign gets a
signed type that also holds NumPy's type's range; past 64 bits the engine computes in int64 /
uint64 and raises OverflowError on an actual overflow.
"""
from __future__ import annotations

import numpy as np

_INT_TYPES = [("int8", -2**7, 2**7 - 1), ("uint8", 0, 2**8 - 1), ("int16", -2**15, 2**15 - 1),
              ("uint16", 0, 2**16 - 1), ("int32", -2**31, 2**31 - 1), ("uint32", 0, 2**32 - 1),
              ("int64", -2**63, 2**63 - 1), ("uint64", 0, 2**64 - 1)]


def bounded_dtype(op_name: str, promised: str, a, b, xdt: str, ydt: str) -> str:
    """The value-bounds rule (PLAN F1.4a), written independently of the engine: for integer
    operands of + - * the interval of the result (from the operands' exact extremes) chooses the
    smallest integer dtype no narrower than NumPy's (`promised`); a result that needs a sign gets a
    signed type that holds the promised type's range; past 64 bits int64 / uint64."""
    ints = {t for t, _, _ in _INT_TYPES}
    if op_name not in ("add", "sub", "mul") or promised not in ints or b is None:
        return promised
    if not ((xdt in ints or xdt == "bool") and (ydt in ints or ydt == "bool")) or not (xdt in ints or ydt in ints):
        return promised
    if a.size == 0 or b.size == 0:
        return promised
    al, ah, bl, bh = int(a.min()), int(a.max()), int(b.min()), int(b.max())
    if op_name == "add":
        lo, hi = al + bl, ah + bh
    elif op_name == "sub":
        lo, hi = al - bh, ah - bl
    else:
        c = [al * bl, al * bh, ah * bl, ah * bh]
        lo, hi = min(c), max(c)
    fl = next(t for t in _INT_TYPES if t[0] == promised)
    fsigned, fbits = fl[1] < 0, int("".join(ch for ch in promised if ch.isdigit()))
    for name, tlo, thi in _INT_TYPES:
        bits, signed = int("".join(ch for ch in name if ch.isdigit())), tlo < 0
        if bits < fbits or (lo < 0 and not signed) or (lo >= 0 and signed != fsigned):
            continue
        if signed and not fsigned and not (tlo <= fl[1] and fl[2] <= thi):
            continue
        if tlo <= lo and hi <= thi:
            return name
    return "int64" if lo < 0 or fsigned else "uint64"



_OPS = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y,
        "+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y}
_NAMES = {"+": "add", "-": "sub", "*": "mul"}


def exact(op_name: str, a, b) -> np.ndarray:
    """The exact integer result (Python integers, no wrap)."""
    return _OPS[op_name](np.asarray(a).astype(object), np.asarray(b).astype(object))


def expected(op_name: str, promised: str, a, b, xdt: str, ydt: str):
    """(dtype, values) PyCauset gives for integer operands: the bounds-chosen dtype and the exact
    values (None for values when they do not fit int64 / uint64: OverflowError)."""
    name = _NAMES.get(op_name, op_name)
    dt = bounded_dtype(name, promised, a, b, xdt, ydt)
    vals = exact(name, a, b)
    lo, hi = next((t[1], t[2]) for t in _INT_TYPES if t[0] == dt) if dt in {t[0] for t in _INT_TYPES} else (None, None)
    if lo is not None and vals.size and (min(vals.flat) < lo or max(vals.flat) > hi):
        return dt, None
    return dt, vals
