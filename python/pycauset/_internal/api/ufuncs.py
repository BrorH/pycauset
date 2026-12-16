"""Element-wise math functions: `pc.exp(M)`, `np.exp(M)`, `abs(M)`, ...

One engine entry (`_native._unary_math`, math/ElementwiseMath.hpp) behind three spellings: the
functions here, NumPy's ufuncs on a PyCauset matrix or vector (`__array_ufunc__`, installed by
methods.py), and `abs(M)`. NumPy's other ufuncs on a PyCauset object are refused with NumPy's
TypeError (nothing is pulled into RAM), except the ones that are operators (`np.add(A, M)` is
`A + M`, as the operator would give).
"""
from __future__ import annotations

import operator
from typing import Any

from .. import ops as _ops
from ..context import native as _ctx_native

# name -> (what it computes, whether f(0) = 0: the class of a triangle or a diagonal is kept)
FUNCTIONS: dict[str, tuple[str, bool]] = {
    "absolute": ("the absolute value |x| (the modulus of a complex number, a real result)", True),
    "sign": ("the sign: -1, 0 or 1 (x / |x| for complex numbers)", True),
    "sqrt": ("the square root (nan for a negative real value; the principal root of a complex one)", True),
    "cbrt": ("the real cube root", True),
    "square": ("x * x", True),
    "exp": ("e to the power x", False),
    "exp2": ("2 to the power x", False),
    "expm1": ("exp(x) - 1, accurate near 0", True),
    "log": ("the natural logarithm (-inf at 0, nan below for real values)", False),
    "log2": ("the base-2 logarithm", False),
    "log10": ("the base-10 logarithm", False),
    "log1p": ("log(1 + x), accurate near 0", True),
    "sin": ("the sine", True),
    "cos": ("the cosine", False),
    "tan": ("the tangent", True),
    "arcsin": ("the inverse sine", True),
    "arccos": ("the inverse cosine", False),
    "arctan": ("the inverse tangent", True),
    "sinh": ("the hyperbolic sine", True),
    "cosh": ("the hyperbolic cosine", False),
    "tanh": ("the hyperbolic tangent", True),
    "arcsinh": ("the inverse hyperbolic sine", True),
    "arccosh": ("the inverse hyperbolic cosine", False),
    "arctanh": ("the inverse hyperbolic tangent", True),
    "floor": ("the largest integer not above x", True),
    "ceil": ("the smallest integer not below x", True),
    "trunc": ("x rounded toward zero", True),
    "rint": ("x rounded to the nearest integer (halves to even)", True),
    "isnan": ("whether x is nan (bool)", True),
    "isinf": ("whether x is +inf or -inf (bool)", True),
    "isfinite": ("whether x is neither inf nor nan (bool)", False),
}
# NumPy's other names for the same functions.
ALIASES = {"abs": "absolute"}

# NumPy ufuncs that are Python operators: np.add(A, M) answers as A + M would.
_OPERATORS: dict[str, tuple[Any, Any]] = {
    "add": (operator.add, "__radd__"),
    "subtract": (operator.sub, "__rsub__"),
    "multiply": (operator.mul, "__rmul__"),
    "true_divide": (operator.truediv, "__rtruediv__"),
    "divide": (operator.truediv, "__rtruediv__"),
    "floor_divide": (operator.floordiv, "__rfloordiv__"),
    "remainder": (operator.mod, "__rmod__"),
    "power": (operator.pow, "__rpow__"),
    "matmul": (operator.matmul, "__rmatmul__"),
    "bitwise_and": (operator.and_, "__rand__"),
    "bitwise_or": (operator.or_, "__ror__"),
    "bitwise_xor": (operator.xor, "__rxor__"),
    "left_shift": (operator.lshift, "__rlshift__"),
    "right_shift": (operator.rshift, "__rrshift__"),
    "equal": (operator.eq, "__eq__"),
    "not_equal": (operator.ne, "__ne__"),
    "less": (operator.lt, "__gt__"),
    "less_equal": (operator.le, "__ge__"),
    "greater": (operator.gt, "__lt__"),
    "greater_equal": (operator.ge, "__le__"),
}
_UNARY_OPERATORS = {"negative": operator.neg, "positive": operator.pos, "invert": operator.invert}


def apply(name: str, x: Any) -> Any:
    """f(x) for the function `name` of FUNCTIONS, x a matrix, vector or array-like."""
    return _ctx_native._unary_math(_ops._import_operand(x), name)


def array_ufunc(self: Any, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
    """NumPy's ufunc protocol on a PyCauset matrix or vector (methods.py installs it)."""
    if method != "__call__" or kwargs:
        return NotImplemented
    name = ALIASES.get(ufunc.__name__, ufunc.__name__)
    native = (_ctx_native.MatrixBase, _ctx_native.VectorBase)
    if len(inputs) == 1:
        if name in FUNCTIONS:
            return apply(name, inputs[0])
        if name in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[name](inputs[0])
        return NotImplemented
    if len(inputs) == 2 and name in _OPERATORS:
        op, reflected = _OPERATORS[name]
        a, b = inputs
        if name == "power":  # the ufunc's pow / cpow for every exponent (no sqrt loop for 0.5, as `**` has)
            return a._power(b, False) if isinstance(a, native) else b._power(a, True)
        # The PyCauset operand's own method: the left one's operator, or the right one's
        # reflection (an ndarray on the left would call this ufunc again).
        if isinstance(a, native):
            return op(a, b)
        if isinstance(b, native):
            r = getattr(b, reflected)(a)
            return r
    return NotImplemented


def abs_method(self: Any) -> Any:
    """abs(M): the element-wise absolute value (pc.absolute)."""
    return apply("absolute", self)


def _make(name: str, what: str, keeps: bool) -> Any:
    keep = (
        "A triangle, a diagonal or an identity keeps its class (f(0) = 0); "
        if keeps
        else "A triangle, a diagonal or an identity gives a dense result (f(0) is not 0); "
    )

    def fn(x: Any) -> Any:
        return apply(name, x)

    fn.__name__ = fn.__qualname__ = name
    fn.__doc__ = f"""Element-wise {what}: `np.{name}` on PyCauset objects.

    `np.{name}(M)` calls this too. Values, result dtype and nan / inf follow NumPy (an integer or
    bool input gives NumPy's float dtype: float16 from bool, int8 and uint8, float32 from int16
    and uint16, float64 from wider integers); exp, log, the trigonometric functions and their
    relatives come from the platform's C library, within 4 units in the last place of NumPy's.
    {keep}a symmetric matrix stays symmetric, and an antisymmetric or Hermitian one keeps or
    changes its class by the function's symmetry (`sin` keeps antisymmetry, `cos` makes it
    symmetric).

    Parameters
    ----------
    x : matrix, vector or array-like
        The input; its view (transpose, factor, conjugation, window) is applied.

    Returns
    -------
    matrix or vector
        f of every element.

    Raises
    ------
    TypeError
        For a dtype NumPy has no loop for (np.{name} of complex for floor, ceil, trunc and cbrt;
        sign of bool).
    """
    return fn


_GENERATED = {name: _make(name, what, keeps) for name, (what, keeps) in FUNCTIONS.items()}
absolute = _GENERATED["absolute"]
abs = absolute  # noqa: A001 (NumPy's name)
sign = _GENERATED["sign"]
sqrt = _GENERATED["sqrt"]
cbrt = _GENERATED["cbrt"]
square = _GENERATED["square"]
exp = _GENERATED["exp"]
exp2 = _GENERATED["exp2"]
expm1 = _GENERATED["expm1"]
log = _GENERATED["log"]
log2 = _GENERATED["log2"]
log10 = _GENERATED["log10"]
log1p = _GENERATED["log1p"]
sin = _GENERATED["sin"]
cos = _GENERATED["cos"]
tan = _GENERATED["tan"]
arcsin = _GENERATED["arcsin"]
arccos = _GENERATED["arccos"]
arctan = _GENERATED["arctan"]
sinh = _GENERATED["sinh"]
cosh = _GENERATED["cosh"]
tanh = _GENERATED["tanh"]
arcsinh = _GENERATED["arcsinh"]
arccosh = _GENERATED["arccosh"]
arctanh = _GENERATED["arctanh"]
floor = _GENERATED["floor"]
ceil = _GENERATED["ceil"]
trunc = _GENERATED["trunc"]
rint = _GENERATED["rint"]
isnan = _GENERATED["isnan"]
isinf = _GENERATED["isinf"]
isfinite = _GENERATED["isfinite"]
