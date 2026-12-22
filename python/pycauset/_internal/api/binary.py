"""Element-wise functions of two operands: `pc.floor_divide(x, y)`, `x // y`, `np.maximum(M, N)`, ...

One engine entry (`_native._binary_function`, math/BinaryFunctions.hpp) behind three spellings: the
functions here, the operators (`//`, `%`, `<<`, `>>`, `divmod`, `**` with an array exponent;
methods.py installs them) and NumPy's ufuncs on a PyCauset object (`__array_ufunc__`, ufuncs.py).
An operand is a matrix, a vector, an array-like or a scalar (one of the two a matrix or vector);
NumPy's broadcasting, NumPy's result dtype with a scalar weak or strong as NumPy takes it.
"""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np

from .. import ops as _ops
from ..context import native as _ctx_native
from . import inplace as _inplace

# name -> what it computes (the function's docstring)
FUNCTIONS: dict[str, str] = {
    "floor_divide": "the floor of x / y (`x // y`); 0 where an integer y is 0, as NumPy's",
    "remainder": "the remainder of the floor division, with the sign of y (`x % y`, Python's)",
    "fmod": "the remainder of the division truncated toward zero, with the sign of x (C's fmod)",
    "left_shift": "x shifted left by y bits (`x << y`); exact: the dtype widens where a value needs it",
    "right_shift": "x shifted right by y bits (`x >> y`), arithmetic for signed integers",
    "power": "x to the power y (`x ** y`) element by element",
    "float_power": "x to the power y in float64 (complex128 for a complex operand)",
    "maximum": "maximum of x and y, a NaN propagated (complex numbers in NumPy's lexicographic order)",
    "minimum": "minimum of x and y, a NaN propagated (complex numbers in NumPy's lexicographic order)",
    "fmax": "maximum of x and y, a NaN ignored where the other value is not NaN",
    "fmin": "minimum of x and y, a NaN ignored where the other value is not NaN",
    "gcd": "greatest common divisor of |x| and |y| (integers)",
    "lcm": "least common multiple of |x| and |y| (integers)",
    "logical_and": "truth value of x and y (bool)",
    "logical_or": "truth value of x or y (bool)",
    "logical_xor": "truth value of x xor y (bool)",
    "hypot": "hypotenuse sqrt(x**2 + y**2), without overflow in the squares",
    "arctan2": "arc tangent of x / y in the quadrant of (y, x), in radians",
    "copysign": "magnitude of x with the sign of y",
    "logaddexp": "log(exp(x) + exp(y)), without overflow",
    "logaddexp2": "log2(2**x + 2**y), without overflow",
    "heaviside": "Heaviside step of x: 0 for x < 0, y where x is 0, 1 for x > 0",
    "nextafter": "next floating-point value after x toward y",
    "ldexp": "x * 2**y for an integer y",
}
ALIASES = {"mod": "remainder"}


def _is_scalar(x: Any) -> bool:
    return isinstance(x, (numbers.Number, np.generic)) or (isinstance(x, np.ndarray) and x.ndim == 0)


def _scalar(x: Any) -> Any:
    return x[()] if isinstance(x, np.ndarray) else x


def apply(name: str, x: Any, y: Any) -> Any:
    """f(x, y) for the function `name` of FUNCTIONS (NumPy's broadcasting)."""
    native = _ctx_native
    rows, vector, row_vector = [], True, False
    for v in (x, y):
        if _is_scalar(v):
            rows.append(_scalar(v))
            continue
        v = _ops._import_operand(v)
        if isinstance(v, native.VectorBase):
            row_vector = row_vector or bool(v.is_transposed())
            rows.append(native._row_matrix(v))
        else:
            vector = False
            rows.append(v)
    out = native._binary_function(ALIASES.get(name, name), rows[0], rows[1])
    if vector and out.rows() == 1:
        return native._vector_of_row(out, row_vector)
    return out


def divmod_(x: Any, y: Any) -> tuple[Any, Any]:
    """Element-wise quotient and remainder: `np.divmod` on PyCauset objects.

    `divmod(A, B)` and `np.divmod(A, B)` call this too. The same as
    `(pc.floor_divide(x, y), pc.remainder(x, y))`, with their dtypes, values and classes.

    Parameters
    ----------
    x : matrix, vector, array-like or scalar
        The dividend; its view is applied.
    y : matrix, vector, array-like or scalar
        The divisor (at least one of the two a matrix or vector).

    Returns
    -------
    tuple of matrix or vector
        `x // y` and `x % y`.

    Raises
    ------
    TypeError
        For complex operands, as NumPy's divmod.
    """
    return apply("floor_divide", x, y), apply("remainder", x, y)


def _make(name: str, what: str) -> Any:
    def fn(x: Any, y: Any, out: Any = None, *, where: Any = True) -> Any:
        return _inplace.maybe_into(out, lambda: apply(name, x, y), name, where)

    fn.__name__ = fn.__qualname__ = name
    fn.__doc__ = f"""Element-wise {what}: `np.{name}` on PyCauset objects.

    `np.{name}(A, B)` calls this too when either operand is a PyCauset object. The operands
    broadcast as NumPy's; the result dtype is NumPy's loop for `np.{name}` (a Python scalar
    takes the other operand's kind; bool with bool counts as int8 where NumPy has no bool loop),
    and an integer result is exact: where a value would wrap in NumPy (INT_MIN // -1, 1 << 40,
    3 ** 50, gcd(-128, 0)) the dtype widens instead, and `OverflowError` past 64 bits. A
    triangle, diagonal or symmetric operand keeps its class where the function keeps zeros
    (integer division, shifts, maximum, gcd, hypot, logical_and, ...).

    Parameters
    ----------
    x : matrix, vector, array-like or scalar
        The first operand; its view is applied.
    y : matrix, vector, array-like or scalar
        The second operand (at least one of the two a matrix or vector).
    out : matrix or vector, optional
        Where the result is written: a PyCauset object of exactly the result's class, dtype and
        shape (TypeError / ValueError otherwise; no casting). Returned.
    where : bool, matrix, vector or array-like, optional
        NumPy's `where=`: the result only where it is true (it broadcasts); `out` keeps its values
        elsewhere. Needs `out` (NumPy leaves the other elements uninitialized).

    Returns
    -------
    matrix or vector
        f of every pair of elements.

    Raises
    ------
    TypeError
        Where NumPy has no loop for the dtypes (complex for the divisions and the real float
        functions, floats for the shifts, gcd and lcm and ldexp's exponent).
    ValueError
        An integer to a negative integer power, or shapes that do not broadcast.
    OverflowError
        An exact integer result past 64 bits.
    """
    return fn


_GENERATED = {name: _make(name, what) for name, what in FUNCTIONS.items()}
floor_divide = _GENERATED["floor_divide"]
remainder = _GENERATED["remainder"]
mod = remainder
fmod = _GENERATED["fmod"]
left_shift = _GENERATED["left_shift"]
right_shift = _GENERATED["right_shift"]
power = _GENERATED["power"]
float_power = _GENERATED["float_power"]
maximum = _GENERATED["maximum"]
minimum = _GENERATED["minimum"]
fmax = _GENERATED["fmax"]
fmin = _GENERATED["fmin"]
gcd = _GENERATED["gcd"]
lcm = _GENERATED["lcm"]
logical_and = _GENERATED["logical_and"]
logical_or = _GENERATED["logical_or"]
logical_xor = _GENERATED["logical_xor"]
hypot = _GENERATED["hypot"]
arctan2 = _GENERATED["arctan2"]
copysign = _GENERATED["copysign"]
logaddexp = _GENERATED["logaddexp"]
logaddexp2 = _GENERATED["logaddexp2"]
heaviside = _GENERATED["heaviside"]
nextafter = _GENERATED["nextafter"]
ldexp = _GENERATED["ldexp"]


# The operators (methods.py installs them on the native classes).
def _operator(name: str, reflected: bool) -> Any:
    def op(self: Any, other: Any) -> Any:
        if other is None or not (
            _is_scalar(other)
            or isinstance(other, (np.ndarray, list, tuple, _ctx_native.MatrixBase, _ctx_native.VectorBase))
        ):
            return NotImplemented
        return apply(name, other, self) if reflected else apply(name, self, other)

    return op


OPERATORS = {
    "__floordiv__": _operator("floor_divide", False),
    "__rfloordiv__": _operator("floor_divide", True),
    "__mod__": _operator("remainder", False),
    "__rmod__": _operator("remainder", True),
    "__lshift__": _operator("left_shift", False),
    "__rlshift__": _operator("left_shift", True),
    "__rshift__": _operator("right_shift", False),
    "__rrshift__": _operator("right_shift", True),
    "__divmod__": lambda self, other: divmod_(self, other),
    "__rdivmod__": lambda self, other: divmod_(other, self),
}


def array_exponent(other: Any) -> bool:
    """Whether `M ** other` is the power of two arrays (else a scalar exponent: the map)."""
    return not _is_scalar(other) and isinstance(
        other, (np.ndarray, list, tuple, _ctx_native.MatrixBase, _ctx_native.VectorBase)
    )
