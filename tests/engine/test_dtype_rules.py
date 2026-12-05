"""Result dtypes of matrix (+ - * / @) matrix for every pair of real dtypes, against NumPy
with PyCauset's documented differences written out as data (documentation/internals/DType
System.md). Independent of the promotion resolver: test_conformance checks that kernels follow
the resolver, this checks that the resolver follows the rules (review 3.3 C-14).
Complex pairs follow §4.3 (the same rules on the precision; review 3.3 C-7)."""
from __future__ import annotations

import operator
import warnings

import pycauset as pc

import numpy as np
import pytest

REAL = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
        "float16", "float32", "float64"]
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv, "@": operator.matmul}
_FLOAT_RANK = {"float16": 0, "float32": 1, "float64": 2}
_FLOATS = ["float16", "float32", "float64"]
COMPLEX = ["complex_float16", "complex_float32", "complex_float64"]
_COMPLEX_OF = {"float16": "complex_float16", "float32": "complex_float32", "float64": "complex_float64"}
_REAL_OF = {v: k for k, v in _COMPLEX_OF.items()}


def _float_for_int(dt: str) -> str:
    """The narrowest float that represents an integer (or bool) dtype (DType System §2.4)."""
    if dt in ("bool", "int8", "uint8"):
        return "float16"
    if dt in ("int16", "uint16"):
        return "float32"
    return "float64"


def _expected(op: str, a: str, b: str) -> str | None:
    """The documented result dtype; None where PyCauset raises by design."""
    if a in COMPLEX or b in COMPLEX:  # §4.3: the real rule on the precision, complex result
        real = _expected("+", _REAL_OF.get(a, a), _REAL_OF.get(b, b))
        return _COMPLEX_OF[real] if real in _COMPLEX_OF else None
    fa, fb = a in _FLOATS, b in _FLOATS
    if fa and fb:  # §3: float32 with float64 is float32; float16 with a wider float is the wider (as NumPy)
        lo, hi = sorted((a, b), key=_FLOAT_RANK.get)
        return hi if lo == "float16" else lo
    if fa or fb:  # §2.4: the float must hold the integer operand
        f, i = (a, b) if fa else (b, a)
        need = _float_for_int(i)
        return f if _FLOAT_RANK[f] >= _FLOAT_RANK[need] else need
    # Integers and bool.
    if op == "/":  # §2.5: at least float32; float64 when an operand is a 32/64-bit integer
        need = max((_float_for_int(a), _float_for_int(b), "float32"), key=_FLOAT_RANK.get)
        return need
    signed = {"int8", "int16", "int32", "int64"}
    if ("uint64" in (a, b)) and (a in signed or b in signed):
        return "int64"  # §7, F-035b: exact, by the values (ones here); NumPy's float64 would round
    if a == b == "bool":
        if op == "@":
            return "int32"  # products count up to the inner dimension (C @ C narrows by n)
        return "bool" if op == "*" else "int8"  # sums count in int8 (F-013, PLAN F1.4b); a product stays 0/1
    return np.result_type(a, b).name  # NumPy's integer rules


def _operand(dt: str):
    if dt == "complex_float16":  # no NumPy dtype: fill an engine matrix
        m = pc.zeros((2, 2), dtype=dt)
        m.fill(1 + 1j)
        return m
    return pc.matrix(
        np.ones((2, 2), dtype={"complex_float32": "complex64", "complex_float64": "complex128"}.get(dt, dt))
    )


@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize("b", REAL + COMPLEX)
@pytest.mark.parametrize("a", REAL + COMPLEX)
def test_result_dtype_follows_the_documented_rules(op, a, b):
    want = _expected(op, a, b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if want is None:
            with pytest.raises((TypeError, ValueError)):
                OPS[op](_operand(a), _operand(b))
            return
        got = OPS[op](_operand(a), _operand(b))
    assert str(got.dtype) == want, f"{a} {op} {b}: {got.dtype}, documented {want}"
