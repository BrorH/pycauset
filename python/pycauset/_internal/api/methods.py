"""What the package adds to the engine classes (`install()`, once at import): the guarded NumPy
export (`__array__`), pickling, the `.dtype` wrapper, `save`, and a few ndarray methods, each
the module function or one engine call (no NumPy computation): x.sum(axis), x.prod(axis),
x.mean(axis), x.std(axis), x.var(axis), x.argmax(axis), x.argmin(axis), x.ptp(axis), x.any(axis),
x.all(axis), x.max(axis), x.min(axis), x.astype(dtype), x.copy(), x.dot(y), x.tolist(),
x.diagonal(), x.value_bounds, x.reshape(), x.ravel(), x.flatten(), x.item() and float / int /
complex of a one-element object. NumPy's functions call them (np.sum(x), np.std(x), np.argmax(x)
dispatch to the object's method with NumPy's keywords), so they take NumPy's signature."""
from __future__ import annotations

import pickle as _pickle
import typing
from typing import Any

from .. import dtypes as _dtypes
from .. import export_guard as _export_guard
from .. import matrix_api as _matrix_api
from ..context import MATRIX_CLASSES, VECTOR_CLASSES
from ..context import native as _native
from . import binary as _binary
from . import elementwise as _elementwise
from . import indexing as _indexing
from . import inplace as _inplace
from . import ufuncs as _ufuncs
from .arithmetic import dot, materialize
from .construct import diagonal
from .io import save, to_numpy
from .reductions import (
    _method_all,
    _method_any,
    _method_argmax,
    _method_argmin,
    _method_cumprod,
    _method_cumsum,
    _method_max,
    _method_mean,
    _method_min,
    _method_prod,
    _method_ptp,
    _method_std,
    _method_sum,
    _method_var,
)
from .shapes import (
    _method_complex,
    _method_flatten,
    _method_float,
    _method_int,
    _method_item,
    _method_ravel,
    _method_reshape,
)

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


def _unpickle(structure: str, dtype: str, rows: int, cols: int, data: Any, seed: int, scalar: complex,
              transposed: bool, conjugated: bool, has_diagonal: bool) -> Any:
    """Rebuild a pickled matrix or vector: new storage holding the pickled storage bytes, with
    its view (factor, transpose, conjugation) as it was."""
    return _native._storage_from(structure, dtype, rows, cols, data, seed, scalar, transposed, conjugated,
                                 has_diagonal)


def _unpickle_bit_view(bits: Any, sign: int, one: complex, zero: complex, diag: Any, dtype: str,
                       scalar: complex, transposed: bool, conjugated: bool) -> Any:
    """Rebuild a pickled view over a causal matrix's bits (C +- C.T, k * C) over its bits."""
    return _native._bit_view_from(bits, sign, one, zero, diag, dtype, scalar, transposed, conjugated)


def _reduce_ex(self: Any, protocol: typing.SupportsIndex) -> Any:
    """Pickling (multiprocessing, joblib, copy.deepcopy): the storage as stored, never the
    logical values (a diagonal pickles its diagonal, a causal matrix its bits): the class, the
    dtype, the view and the storage bytes (out of band with protocol 5). A lazy view over a
    causal matrix's bits (the Pauli-Jordan operator) pickles its bits and cells; a window its
    own elements (as `save`); a block matrix its grid of blocks."""
    if isinstance(self, _native.BlockMatrix):
        return (_native.BlockMatrix, ([[self.get_block(r, c) for c in range(self.block_cols)]
                                       for r in range(self.block_rows)], str(self.dtype)))
    is_vector = isinstance(self, _native.VectorBase)
    if not is_vector:
        parts = _native._bit_view_parts(self)
        if parts is not None:
            return (_unpickle_bit_view, (*parts, str(self.dtype), complex(self.scalar), self.is_transposed(),
                                         self.is_conjugated()))
        self = _native._materialize_for_save(self)
    transposed = not is_vector and bool(self.is_transposed())
    if is_vector:
        rows, cols = self.size, 1
    else:
        rows, cols = (self.cols(), self.rows()) if transposed else (self.rows(), self.cols())
    structure = _native._structure_of(self)
    hd = getattr(self, "has_diagonal", False)
    has_diagonal = bool(hd() if callable(hd) else hd)
    buf = _native._storage_buffer(self)
    data = _pickle.PickleBuffer(buf) if int(protocol) >= 5 else buf.tobytes()
    return (_unpickle, (structure, str(self.dtype), int(rows), int(cols), data, int(getattr(self, "seed", 0)),
                        complex(getattr(self, "scalar", 1.0)), transposed, bool(self.is_conjugated()), has_diagonal))


def _method_iter(self: Any) -> Any:
    """`iter(x)`: NumPy's: a vector's elements, a matrix's rows (`x[i]` until IndexError, CPython's
    sequence iterator over the class's element slot). Defined, not only reached through
    `__getitem__`, so `collections.abc.Iterable` and pandas see a list-like object (`pd.Series(v)`
    was one cell holding the vector)."""
    return _native._sequence_iter(self)


def _method_contains(self: Any, x: Any) -> bool:
    """`x in M`: NumPy's `(M == x).any()`, in the comparison's dtype (a vector's elements are not
    compared as Python numbers, so 2.0**53 is not in an int64 [2**53 + 1], and a matrix's rows are
    not tested for truth)."""
    r = self == x
    return r if isinstance(r, bool) else bool(r.any())


def _method_astype(self: Any, dtype: Any) -> Any:
    """A new matrix or vector in `dtype`, the class kept (NumPy's ndarray.astype; float to integer
    truncates toward zero, as NumPy's unsafe cast; to bool is `self != 0`)."""
    name = _matrix_api.dtype_or_raise("float64" if dtype is None else dtype)  # NumPy's astype(None)
    if str(self.dtype).startswith("complex") and not name.startswith("complex") and name != "bool":
        # NumPy's cast to a real dtype keeps the real part and says so (catalog 656: silent here).
        import warnings

        import numpy as np

        warnings.warn("Casting complex values to real discards the imaginary part",
                      np.exceptions.ComplexWarning, stacklevel=3)  # past the method wrapper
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
    if structure == "identity":  # stores nothing: a new view (its factor is its value)
        if str(self.dtype) == "bool":  # `* 1` is int8 there; bool has no factor (the identity is I)
            return IdentityMatrix(self.rows(), self.cols(), dtype="bool")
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


def _array_power(native_pow: Any, reflected: bool) -> Any:
    def power(self: Any, other: Any, modulo: Any = None) -> Any:
        if modulo is None and _binary.array_exponent(other):
            return _binary.apply("power", other, self) if reflected else _binary.apply("power", self, other)
        return native_pow(self, other) if modulo is None else native_pow(self, other, modulo)

    return power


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
        cls.__reduce_ex__ = _reduce_ex
    for cls in (matrix_base, vector_base):
        # // % << >> divmod, and ** with an array exponent (math/BinaryFunctions.hpp); ** with a
        # scalar exponent stays the native map (its own loops for 2 and 0.5).
        for name, method in _binary.OPERATORS.items():
            setattr(cls, name, method)
        cls.__pow__ = _array_power(cls.__pow__, False)
        cls.__rpow__ = _array_power(cls.__rpow__, True)
        # A op= x: the result written into A (inplace.py).
        for name, method in _inplace.METHODS.items():
            setattr(cls, name, method)
        for name, method in _elementwise.METHODS.items():
            setattr(cls, name, method)
        for name, fn in _elementwise.PROPERTIES.items():
            setattr(cls, name, property(fn, doc=fn.__doc__))
        cls.max = _method_max
        cls.min = _method_min
        cls.value_bounds = property(_value_bounds)
        cls.sum = _method_sum
        cls.prod = _method_prod
        cls.cumsum = _method_cumsum
        cls.cumprod = _method_cumprod
        cls.mean = _method_mean
        cls.std = _method_std
        cls.var = _method_var
        cls.argmax = _method_argmax
        cls.argmin = _method_argmin
        cls.ptp = _method_ptp
        cls.any = _method_any
        cls.__contains__ = _method_contains
        cls.__iter__ = _method_iter
        cls.all = _method_all
        cls.astype = _method_astype
        cls.copy = _method_copy
        cls.dot = _method_dot if cls is matrix_base else cls.dot
        cls.tolist = _method_tolist
        cls.reshape = _method_reshape
        cls.ravel = _method_ravel
        cls.flatten = _method_flatten
        cls.item = _method_item
        cls.__float__ = _method_float
        cls.__int__ = _method_int
        cls.__complex__ = _method_complex
        cls.nonzero = _indexing._method_nonzero
        # `.dtype` is a DType: the PyCauset name, equal to NumPy's dtype too (dtypes.DType). The
        # bases define the native property; the structure classes inherit the wrapped one.
        _wrap_dtype(cls)
        cls.save = save
    matrix_base.conjugate = matrix_base.conj  # NumPy's two names, one code path
    matrix_base.diagonal = _method_diagonal
    _name_read_only_properties()  # last: the wrappers above install new properties
