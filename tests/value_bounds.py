"""The value-bounds rule (review PLAN F1.4, maintainer decision: integer arithmetic never wraps
silently), written independently of the engine: the oracle of the atlas and of the tests.

For integer operands of + - * the interval of the result, from the operands' exact extremes,
chooses the smallest integer dtype no narrower than NumPy's; a result that needs a sign gets a
signed type that also holds NumPy's type's range; past 64 bits the engine computes in int64 (a
range that needs a sign, or NumPy's unsigned type's family otherwise) or uint64 (a non-negative
range past int64) and raises OverflowError on an actual overflow.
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
    if op_name not in ("add", "sub", "mul", "matmul") or promised not in ints or b is None:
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
        if op_name == "matmul":  # k terms, each a product of two elements
            k = a.shape[-1]
            lo, hi = k * lo, k * hi
            if _choose(lo, hi, promised) == "uint64" and promised != "uint64" and (al < 0 or bl < 0):
                return "int64"  # a negative operand would wrap converted to uint64
    return _choose(lo, hi, promised)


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


def _choose(lo: int, hi: int, promised: str) -> str:
    """The dtype for an exact result in [lo, hi] no narrower than `promised` (int64 / uint64 past
    64 bits: the engine then raises on an actual overflow)."""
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
    return "int64" if lo < 0 or (fsigned and hi <= 2**63 - 1) else "uint64"


def _fits(vals, dt: str) -> bool:
    lo, hi = next((t[1], t[2]) for t in _INT_TYPES if t[0] == dt)
    return not vals.size or (lo <= min(vals.flat) and max(vals.flat) <= hi)


def expected_scalar(op: str, a, k: int, dtype: str):
    """(dtype, values) of `a op k` (op in + - * r- for k - a, neg for -a) for an integer matrix of
    `dtype` and a Python int k (NumPy's dtype is the matrix's): values None when they do not fit
    64 bits (OverflowError)."""
    x = np.asarray(a).astype(object)
    al, ah = (int(x.min()), int(x.max())) if x.size else (0, 0)
    if op == "+":
        lo, hi, vals = al + k, ah + k, x + k
    elif op == "-":
        lo, hi, vals = al - k, ah - k, x - k
    elif op == "r-":
        lo, hi, vals = k - ah, k - al, k - x
    elif op == "neg":
        lo, hi, vals = -ah, -al, -x
    else:
        c = [al * k, ah * k]
        lo, hi, vals = min(c), max(c), x * k
    dt = _choose(lo, hi, dtype)
    return dt, (vals if _fits(vals, dt) else None)


_SIGNED = ("int8", "int16", "int32", "int64")


def is_mixed64(xdt: str, ydt: str) -> bool:
    """uint64 with a signed integer: no integer dtype holds both (F-035b)."""
    return (xdt == "uint64" and ydt in _SIGNED) or (ydt == "uint64" and xdt in _SIGNED)


def expected_mixed64(op_name: str, a, b):
    """(dtype, values) for uint64 with a signed integer: int64 when the result's interval fits it,
    otherwise uint64 when it is non-negative, otherwise int64; values None when an element does not
    fit (OverflowError). op_name: + - * or @."""
    x, y = np.asarray(a).astype(object), np.asarray(b).astype(object)
    al, ah, bl, bh = int(x.min()), int(x.max()), int(y.min()), int(y.max())
    if op_name == "+":
        lo, hi, vals = al + bl, ah + bh, x + y
    elif op_name == "-":
        lo, hi, vals = al - bh, ah - bl, x - y
    else:
        c = [al * bl, al * bh, ah * bl, ah * bh]
        lo, hi = min(c), max(c)
        if op_name == "@":
            k = x.shape[-1]
            lo, hi, vals = k * lo, k * hi, x.dot(y)
        else:
            vals = x * y
    dt = "int64" if (-2**63 <= lo and hi <= 2**63 - 1) or lo < 0 else "uint64"
    return dt, (vals if _fits(vals, dt) else None)


def smallest_signed(hi: int) -> str:
    """The smallest signed integer dtype holding [0, hi] (a count's dtype)."""
    return _choose(0, hi, "int8")
