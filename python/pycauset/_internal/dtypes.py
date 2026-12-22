from __future__ import annotations

from typing import Any

_NUMPY_NAMES = {
    "int8": "int8", "int16": "int16", "int32": "int32", "int64": "int64",
    "uint8": "uint8", "uint16": "uint16", "uint32": "uint32", "uint64": "uint64",
    "float16": "float16", "float32": "float32", "float64": "float64",
    "complex64": "complex_float32", "complex128": "complex_float64", "bool": "bool",
}


# PyCauset dtype name -> the NumPy dtype its values export as (complex_float16 has none: its
# values export as complex64). The one map: matrix_api, export_guard and the block layer read it.
NUMPY_EXPORT = {
    "bool": "bool", "int8": "int8", "int16": "int16", "int32": "int32", "int64": "int64",
    "uint8": "uint8", "uint16": "uint16", "uint32": "uint32", "uint64": "uint64",
    "float16": "float16", "float32": "float32", "float64": "float64",
    "complex_float16": "complex64", "complex_float32": "complex64", "complex_float64": "complex128",
}

# The dtype name sets, defined once: every dtype (the keys above), the floating ones (real and
# complex), and the integer ones (bool, signed and unsigned).
ALL_DTYPES = frozenset(NUMPY_EXPORT)
FLOAT_DTYPES = frozenset(n for n in NUMPY_EXPORT if n.startswith(("float", "complex")))
INTEGER_DTYPES = frozenset(n for n in NUMPY_EXPORT if n == "bool" or n.startswith(("int", "uint")))
# The floating dtypes held in single (or half) precision: about 7 digits (3 for float16).
SINGLE_DTYPES = frozenset(n for n in FLOAT_DTYPES if NUMPY_EXPORT[n] in ("float16", "float32", "complex64"))


def itemsize(name: str | None) -> int | None:
    """Bytes per element of an exported array of PyCauset dtype `name` (None: unknown)."""
    import numpy as np

    return np.dtype(NUMPY_EXPORT[name]).itemsize if name in NUMPY_EXPORT else None


class DType(str):
    """A matrix's or vector's dtype: its PyCauset name ("float64", "complex_float32", ...), a
    `str`, that also compares equal to the NumPy dtype it holds and to every token the
    constructors accept: `A.dtype == np.float64`, `== "complex64"`, `== pc.complex64`. A bare string would
    never take `if A.dtype == np.float64:`.

    (`np.dtype("complex64") == A.dtype` asks NumPy first, which knows only NumPy names.)"""

    __slots__ = ()
    __hash__ = str.__hash__

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str) and str.__eq__(self, other):
            return True
        if isinstance(other, DType):
            return False
        import numpy as np

        try:
            name = normalize_dtype(other, np_module=np)
        except Exception:
            return False
        return name is not None and str.__eq__(self, name)

    def __ne__(self, other: Any) -> bool:
        return not self.__eq__(other)


def normalize_dtype(dtype: Any, *, np_module: Any | None) -> str | None:
    """Normalize user-provided dtype tokens into internal strings.

    Returns one of:
        {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
         "float16", "float32", "float64", "bool",
         "complex_float16", "complex_float32", "complex_float64"}
    or None.

    Accepted inputs include:
    - Case-insensitive PyCauset names and aliases: "int16", "INT16", "bool_", "bit", "half",
      "complex16", ...; NumPy's type codes ("f4", "<i8", ...) as NumPy reads them
    - Python builtins: int, float, bool
    - NumPy dtypes/scalars: np.int16, np.dtype("int16"), np.float32, ...
    """

    if dtype is None:
        return None

    if dtype is int:
        return "int32"
    if dtype is float:
        return "float64"
    if dtype is bool:
        return "bool"

    if isinstance(dtype, str):
        s = dtype.strip().lower()
        # PyCauset's own names and aliases. NumPy's type codes ("i8" is int64, "f4" float32,
        # "<u2" ...) go to np.dtype below: short forms here like "i8" -> int8 contradicted
        # them.
        named = {
            "int": "int32", "uint": "uint32",  # PyCauset's default integer
            "float": "float64", "half": "float16", "single": "float32", "double": "float64",
            "bool": "bool", "bool_": "bool", "bit": "bool",
            "complex": "complex_float64", "complex16": "complex_float16",
            "complex_float16": "complex_float16", "complex_float32": "complex_float32",
            "complex_float64": "complex_float64",
        }
        if s in named:
            return named[s]
        if s in _NUMPY_NAMES.values():
            return s
        dtype = dtype.strip()  # NumPy codes are case-sensitive ("f" vs "F")

    # Abstract NumPy scalar types have no dtype of their own: np.dtype() rejects them.
    abstract = {
        np_module.integer: "int32",
        np_module.signedinteger: "int32",
        np_module.floating: "float64",
        np_module.complexfloating: "complex_float64",
    }
    if isinstance(dtype, type) and dtype in abstract:
        return abstract[dtype]
    try:
        np_dtype = np_module.dtype(dtype)
    except TypeError:
        return None  # not a dtype token
    # None for what PyCauset does not store (longdouble, clongdouble, strings, objects): the
    # caller raises. longdouble was narrowed to float64 silently.
    return _NUMPY_NAMES.get(np_dtype.name)



def infer_sequence_dtype(values: list[Any], *, np_module: Any) -> str:
    """The dtype of a matrix or vector built from Python values (every element, flattened).

    NumPy decides when any element is not a plain Python number (`np.array(values).dtype`:
    NumPy is the oracle): a NumPy scalar (`np.complex64(1j)` lost its imaginary part and
    `np.int64` values were rounded through float64), and None or any other object, which NumPy
    holds in an object array and PyCauset refuses (TypeError; None was read as nan). Plain
    Python values follow the documented rules: bool,
    then Python ints -> int32, any complex -> complex_float64, else float64. Empty
    input is float64, as in NumPy.
    """
    if not values:
        return "float64"
    if any(type(v) not in (bool, int, float, complex) for v in values):
        inferred = normalize_dtype(np_module.array(values).dtype, np_module=np_module)
        if inferred is None:
            raise TypeError("matrix/vector elements must be numbers")
        return inferred
    if all(isinstance(v, bool) for v in values):
        return "bool"
    if any(isinstance(v, complex) for v in values):
        return "complex_float64"
    if all(isinstance(v, int) for v in values):
        return python_int_dtype(min(values), max(values))
    return "float64"


def python_int_dtype(lo: int, hi: int) -> str:
    """The dtype of Python integers in [lo, hi]: int32 (PyCauset's default integer), widened to
    int64 or uint64 when a value needs it, as NumPy's (2**40 is an int64);
    beyond uint64 NumPy's OverflowError."""
    if -(2**31) <= lo and hi < 2**31:
        return "int32"
    if -(2**63) <= lo and hi < 2**63:
        return "int64"
    if lo >= 0 and hi < 2**64:
        return "uint64"
    raise OverflowError(f"Python integer {hi if hi >= 2**63 else lo} out of bounds for int64 and uint64")
