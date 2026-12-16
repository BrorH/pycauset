from __future__ import annotations

import math as _math
import operator as _operator
from collections.abc import Sequence as _SequenceABC
from typing import Any

import numpy as _np


def as_count(x: Any, what: str) -> int:
    """A size or a count, as an int: an integer (NumPy's too) or a float that holds a whole number
    (`1e3`, `100.0`: sizes are often written so). bool, `2.8`, nan, inf and anything else raise
    TypeError naming `what`; the sign is the caller's to check."""
    if isinstance(x, (bool, _np.bool_)):
        raise TypeError(f"{what} must be an integer, not bool ({x!r})")
    if isinstance(x, (float, _np.floating)):
        f = float(x)
        if _math.isfinite(f) and f.is_integer():
            return int(f)
        raise TypeError(f"{what} must be an integer (a float only when it holds one, such as 1e3), not {x!r}")
    try:
        return _operator.index(x)
    except TypeError:
        raise TypeError(f"{what} must be an integer, not {type(x).__name__} ({x!r})") from None


def dimension(n: int) -> int:
    """A size the engine can hold (a signed 64-bit count): NumPy's ValueError above it, not the
    binding's raw "incompatible function arguments". Negative
    sizes are left to the engine's own ValueError."""
    if n >= 2**63:
        raise ValueError("Maximum allowed dimension exceeded")
    return n


def is_sequence_like(value: Any) -> bool:
    return isinstance(value, _SequenceABC) and not isinstance(value, (str, bytes, bytearray))


def safe_rows_cols(obj: Any) -> tuple[int, int] | None:
    """(rows, cols) of a matrix-like (`rows()`/`cols()` or a 2-tuple `shape`), else None."""
    if callable(getattr(obj, "rows", None)) and callable(getattr(obj, "cols", None)):
        return int(obj.rows()), int(obj.cols())
    shape = getattr(obj, "shape", None)
    if isinstance(shape, tuple) and len(shape) == 2:
        return int(shape[0]), int(shape[1])
    return None


def byte_count(limit: Any, what: str) -> int:
    """A non-negative integer number of bytes; anything else raises before a setting changes
    (a float is not truncated, a string and a bool are refused)."""
    try:
        n = as_count(limit, what)  # 4e9 is 4,000,000,000 bytes
    except TypeError:
        raise TypeError(f"{what}: expected an integer number of bytes or None, got {limit!r}") from None
    if n < 0:
        raise ValueError(f"{what}: must be >= 0, got {n}")
    if n >= 2**64:
        raise ValueError(f"{what}: must be below 2**64, got {n}")
    return n
