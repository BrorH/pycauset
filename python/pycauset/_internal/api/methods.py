"""What the package adds to the engine classes (`install()`, once at import): the guarded NumPy
export (`__array__`), pickling, the `.dtype` wrapper, `save`, and a few ndarray methods, each
the module function or one engine call (no NumPy computation): x.sum(axis), x.mean(axis),
x.any(axis), x.all(axis), x.astype(dtype), x.copy(), x.dot(y), x.tolist(), x.max(), x.min(),
x.diagonal(), x.value_bounds. NumPy's functions call them (np.sum(x), np.mean(x), np.any(x)
dispatch to the object's method with NumPy's keywords), so they take NumPy's signature."""
from __future__ import annotations

from typing import Any

import numpy as _np

from .. import dtypes as _dtypes
from .. import export_guard as _export_guard
from .. import matrix_api as _matrix_api
from ..context import MATRIX_CLASSES, VECTOR_CLASSES
from ..context import native as _native
from . import ufuncs as _ufuncs
from .compute import _NO_VALUE, _axis_of, _extreme, _unsupported, dot, materialize, sum  # noqa: A004
from .construct import asarray, diagonal
from .io import save, to_numpy

UnitVector = _native.UnitVector
IdentityMatrix = _native.IdentityMatrix


def _guarded_array_export(self: Any, dtype: Any = None, copy: Any = None) -> Any:
    # NumPy 2 protocol: copy=False means "never copy". PyCauset storage can't be shared with
    # NumPy, so that request raises; otherwise one native copy (the size guard applies).
    if copy is False:
        raise ValueError("a pycauset matrix can't be exported to NumPy without a copy")
    return _export_guard.export_to_numpy(self, allow_huge=False, dtype=dtype, copy=True)


def _install_array_export_hook(native_type: Any) -> None:
    if native_type is None:
        return
    if getattr(native_type, "__pycauset_array_wrapped__", False):
        return
    native_type.__array__ = _guarded_array_export
    # NumPy's ufuncs: the element-wise math functions answer through the engine, the operator
    # ufuncs as the operators (ndarray + M is M.__radd__), every other one is refused with NumPy's
    # TypeError: nothing is exported behind the caller's back (ufuncs.py).
    native_type.__array_ufunc__ = _ufuncs.array_ufunc
    native_type.__abs__ = _ufuncs.abs_method
    native_type.__array_priority__ = 1e6
    setattr(native_type, "__pycauset_array_wrapped__", True)


def _unpickle(arr: Any, structure: str, has_diagonal: bool, transposed: bool, dtype: str,
              factor: Any = 1, conj: bool = False) -> Any:
    """Rebuild a pickled matrix or vector: its values (in `dtype`: complex_float16 exports as
    complex64, NumPy has no complex32), then its structure class. An identity or unit vector
    stores nothing: its factor and conjugation are pickled as they are (its value, rounded to the
    dtype, times the unit again is not the value: (1e40 * I) of complex64 is inf + 0j, and
    (inf + 0j) * 1 comes back inf + nan j)."""
    if isinstance(arr, tuple) and arr[0] == "bits":
        arr = _np.unpackbits(arr[1], axis=-1, count=arr[2][-1]).astype(_np.bool_).reshape(arr[2])
    if structure in ("unit_vector", "identity"):
        if structure == "unit_vector":
            k = int(_np.flatnonzero(arr)[0]) if _np.any(arr) else 0
            out = UnitVector(arr.shape[0], k, dtype=dtype)
        else:
            out = IdentityMatrix(arr.shape[0], arr.shape[1], dtype=dtype)
        if factor != 1:
            out = out * factor
        if conj:
            out = out.conj()
    else:
        out = asarray(arr, dtype=dtype)
        if structure not in ("dense", "vector"):
            out = _native._pack_as(out, structure, has_diagonal)
    return out.T if transposed else out


def _reduce(self: Any) -> Any:
    """Pickling (multiprocessing, joblib, copy.deepcopy): the values (an explicit copy, so the
    export ceiling does not apply) and the structure class."""
    structure = _native._structure_of(self)
    hd = getattr(self, "has_diagonal", False)
    has_diagonal = bool(hd() if callable(hd) else hd)
    # A lower (transposed) triangle is pickled as its upper storage and transposed back: its
    # logical values packed as "triangular" kept the empty upper part and lost every value.
    transposed = self.is_transposed() and (isinstance(self, _native.VectorBase) or structure == "triangular")
    arr = to_numpy(self.T if transposed else self, allow_huge=True)
    if arr.dtype == _np.bool_ and structure not in ("identity", "unit_vector"):
        # Bits, as stored: a causal matrix (or CausalSet) pickled one byte an element, 16x its
        # saved file.
        arr = ("bits", _np.packbits(arr, axis=-1), arr.shape)
    if structure in ("identity", "unit_vector"):
        factor = complex(self.scalar)
        if factor.imag == 0 and not str(self.dtype).startswith("complex"):
            factor = factor.real
            # An integer identity's factor is an integer: as a float, int32 3 * I would come back
            # a float64 diagonal.
            if not str(self.dtype).startswith("float") and float(factor).is_integer():
                factor = int(factor)
        return (_unpickle, (arr, structure, has_diagonal, transposed, str(self.dtype), factor, self.is_conjugated()))
    return (_unpickle, (arr, structure, has_diagonal, transposed, str(self.dtype)))


def _method_sum(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None, keepdims: Any = _NO_VALUE,
                initial: Any = _NO_VALUE, where: Any = _NO_VALUE) -> Any:
    """The sum of all elements, or along an axis: `pycauset.sum(self, axis)` (NumPy's ndarray.sum)."""
    _unsupported("sum", dtype=dtype, out=out, keepdims=keepdims, initial=initial, where=where)
    return sum(self, axis=axis)


def _method_mean(self: Any, axis: int | None = None, dtype: Any = None, out: Any = None, keepdims: Any = _NO_VALUE,
                 where: Any = _NO_VALUE) -> Any:
    """The mean of all elements, or along an axis (NumPy's ndarray.mean): the sum over the count."""
    _unsupported("mean", dtype=dtype, out=out, keepdims=keepdims, where=where)
    if axis is None:
        n = self.size if isinstance(self, _native.VectorBase) else self.rows() * self.cols()
        if n == 0:
            return float("nan")  # NumPy's mean of nothing (not a ZeroDivisionError)
        return sum(self) / n
    axis = _axis_of(self, axis, "mean")
    half = {"float16": "float32", "complex_float16": "complex_float32"}.get(str(self.dtype))
    if half and isinstance(self, _native.MatrixBase) and self.shape[axis] > 0:
        # NumPy adds a float16 mean in float32 (60000 + 60000 is inf in float16; their mean, 60000,
        # is not); complex_float16 likewise in complex64 (a row of 66 x 1000 is
        # inf + nan j in complex_float16). The sums of the cast (additions only: a product with ones made 0 * inf
        # parts nan, and BLAS's last bits followed the thread count), the means rounded once.
        s = sum(_native._cast(self, half), axis=axis)
        return _native._cast(s / self.shape[axis], str(self.dtype))
    try:
        s = sum(self, axis=axis)
    except OverflowError:
        # Integer column sums past 64 bits have no integer dtype; the mean is a float anyway
        # (NumPy's is float64 too).
        s = sum(_native._cast(self, "float64"), axis=axis)
    n = self.shape[axis]
    if n == 0 and not isinstance(s, (_native.MatrixBase, _native.VectorBase)):
        return float("nan")  # NumPy's mean of nothing (an empty vector's raised ZeroDivisionError)
    return s / n


def _method_contains(self: Any, x: Any) -> bool:
    """`x in M`: NumPy's `(M == x).any()`, in the comparison's dtype (a vector's elements are not
    compared as Python numbers, so 2.0**53 is not in an int64 [2**53 + 1], and a matrix's rows are
    not tested for truth)."""
    r = self == x
    return r if isinstance(r, bool) else bool(r.any())


def _method_any(self: Any, axis: int | None = None, out: Any = None, keepdims: Any = _NO_VALUE,
                where: Any = _NO_VALUE) -> Any:
    """Whether any element is non-zero, or each column / row's (NumPy's ndarray.any)."""
    _unsupported("any", out=out, keepdims=keepdims, where=where)
    if axis is None:
        return sum(self != 0) > 0
    return sum(self != 0, axis=_axis_of(self, axis, "any")) > 0


def _method_all(self: Any, axis: int | None = None, out: Any = None, keepdims: Any = _NO_VALUE,
                where: Any = _NO_VALUE) -> Any:
    """Whether every element is non-zero, or each column / row's (NumPy's ndarray.all)."""
    _unsupported("all", out=out, keepdims=keepdims, where=where)
    if axis is None:
        n = self.size if isinstance(self, _native.VectorBase) else self.rows() * self.cols()
        return sum(self != 0) == n
    axis = _axis_of(self, axis, "all")
    nz = sum(self != 0, axis=axis)
    return nz == self.shape[axis]


def _method_astype(self: Any, dtype: Any) -> Any:
    """A new matrix or vector in `dtype`, the class kept (NumPy's ndarray.astype; float to integer
    truncates toward zero, as NumPy's unsafe cast; to bool is `self != 0`)."""
    name = _matrix_api.dtype_or_raise("float64" if dtype is None else dtype)  # NumPy's astype(None)
    if name == "bool":
        out = self != 0
        # `!=` keeps a plain triangle or diagonal only; the symmetric family's pattern is
        # symmetric and a transposed triangle's a lower triangle: packed back.
        packable = isinstance(self, _native.MatrixBase) and not _native._is_subview(self)
        if packable and _native._structure_of(out) == "dense":
            structure = _native._structure_of(self)
            if structure in ("symmetric", "antisymmetric", "hermitian", "skew_hermitian"):
                return _native._pack_as(out, "symmetric", False)
            if structure == "triangular":
                hd = self.has_diagonal() if callable(self.has_diagonal) else self.has_diagonal
                return _native._pack_as(out.T, "triangular", bool(hd)).T if self.is_transposed() else \
                    _native._pack_as(out, "triangular", bool(hd))
        return out
    return _native._cast(self, name)


def _method_copy(self: Any) -> Any:
    """An independent copy with the elements stored, the class kept (NumPy's ndarray.copy)."""
    structure = _native._structure_of(self)
    if structure in ("identity", "unit_vector"):  # stores nothing: a new view (its factor is its value)
        if str(self.dtype) == "bool":  # `* 1` is int8 there; bool has no factor (the identity is I)
            return IdentityMatrix(self.rows(), self.cols(), dtype="bool") if structure == "identity" else self & True
        return self * 1
    if isinstance(self, _native.VectorBase):
        return _native._cast(self, str(self.dtype)) if str(self.dtype) != "bool" else self & True
    if self.is_lazy:  # a view or closure: its stored result (materialize keeps the class)
        out = materialize(self)
        if out is not self:
            return out
    hd = getattr(self, "has_diagonal", False)
    return _native._pack_as(self, structure, bool(hd() if callable(hd) else hd))


def _method_dot(self: Any, other: Any) -> Any:
    """`pycauset.dot(self, other)` (NumPy's ndarray.dot)."""
    return dot(self, other)


def _method_tolist(self: Any) -> Any:
    """The elements as nested Python lists (NumPy's ndarray.tolist), through the export."""
    return to_numpy(self).tolist()



def _method_max(self: Any, axis: Any = None, out: Any = None, keepdims: Any = _NO_VALUE, initial: Any = _NO_VALUE,
                where: Any = True) -> Any:
    """The largest element, or along an axis: `pycauset.max(self, axis)` (NumPy's ndarray.max)."""
    return _extreme(self, 1, "max", axis, out, keepdims, initial, where)


def _method_min(self: Any, axis: Any = None, out: Any = None, keepdims: Any = _NO_VALUE, initial: Any = _NO_VALUE,
                where: Any = True) -> Any:
    """The smallest element, or along an axis: `pycauset.min(self, axis)` (NumPy's ndarray.min)."""
    return _extreme(self, 0, "min", axis, out, keepdims, initial, where)


def _value_bounds(self: Any) -> Any:
    """``(lo, hi)``: the exact smallest and largest element. Kept with the
    object until it changes (and saved with it); computed once by a scan otherwise. ``None`` for
    complex dtypes (no order that bounds a magnitude) and when an element is nan; ``None`` for
    an empty object."""
    if str(self.dtype).startswith("complex") or 0 in self.shape:
        return None
    lo, hi = _native._extremes(self)
    if str(self.dtype) == "bool":
        return (bool(lo), bool(hi))
    if lo != lo or hi != hi:
        return None
    return (lo, hi)


def _wrap_dtype(cls: Any) -> None:
    native = cls.__dict__["dtype"]
    cls.dtype = property(lambda self: _dtypes.DType(native.__get__(self)), doc=native.__doc__)


def _method_diagonal(self: Any, offset: int = 0, axis1: int = 0, axis2: int = 1) -> Any:
    """The diagonal as a vector: `pycauset.diagonal(self, offset, axis1, axis2)` (NumPy's ndarray.diagonal)."""
    return diagonal(self, offset, axis1, axis2)



def _name_read_only_properties() -> None:
    """Give the bound classes' read-only properties their names: a property bound from a lambda
    is nameless (or "<lambda>"), so `A.T = 1` would say "property '' of 'DenseMatrix' object has
    no setter". Python 3.13 reads the name from the property; older versions name it their own
    way."""
    for cls in vars(_native).values():
        if not isinstance(cls, type):
            continue
        for name, attr in vars(cls).items():
            if isinstance(attr, property) and getattr(attr, "__name__", name)[:1] in ("", "<"):
                try:
                    attr.__name__ = name
                except (AttributeError, TypeError):  # Python < 3.13: no settable name
                    return


def install() -> None:
    matrix_base, vector_base = _native.MatrixBase, _native.VectorBase
    # The native __setitem__ takes every key and value itself (NumPy scalars included; cast
    # errors are TypeErrors through the translator). A Python wrapper re-dispatched each write
    # and tripled its cost.
    for cls in (matrix_base, vector_base, *MATRIX_CLASSES, *VECTOR_CLASSES):
        _install_array_export_hook(cls)
        cls.__reduce__ = _reduce
    for cls in (matrix_base, vector_base):
        cls.max = _method_max
        cls.min = _method_min
        cls.value_bounds = property(_value_bounds)
        cls.sum = _method_sum
        cls.mean = _method_mean
        cls.any = _method_any
        cls.__contains__ = _method_contains
        cls.all = _method_all
        cls.astype = _method_astype
        cls.copy = _method_copy
        cls.dot = _method_dot if cls is matrix_base else cls.dot
        cls.tolist = _method_tolist
        # `.dtype` is a DType: the PyCauset name, equal to NumPy's dtype too (dtypes.DType). The
        # bases define the native property; the structure classes inherit the wrapped one.
        _wrap_dtype(cls)
        cls.save = save
    matrix_base.conjugate = matrix_base.conj  # NumPy's two names, one code path
    matrix_base.diagonal = _method_diagonal
    _name_read_only_properties()  # last: the wrappers above install new properties
