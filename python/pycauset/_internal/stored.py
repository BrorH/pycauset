"""The stored form of a matrix or vector: what save, its sections, block-matrix leaves and pickle
all write and read back. One record (`Stored`) says what the stored bytes are (structure, dtype,
shape, seed, view, has_diagonal) and, for a lazy view over a causal matrix's bits (C +- C^T, the
Pauli-Jordan operator, k * C), the view over them (`bit_view`). Every writer gets it from
`stored_form`, every reader checks it with `parse` and builds the object with `rebuild`, so the
file and the pickle cannot disagree on what an object is.

Encodings: a section's description (and a pickle) is flat: `describe`. A container's own
metadata keeps its top-level layout, the view as a map (`view`: is_transposed, is_conjugated,
scalar): `describe(top=True)`. `parse` reads both."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .container import _ELEMENT_BITS, _PAYLOAD_LAYOUT
from .context import native as _native

_NOTHING = ("identity", "unit_vector")  # stored classes of no bytes: shape and seed are their values


@dataclass(slots=True)
class Stored:
    structure: str
    dtype: str
    rows: int  # the logical shape (a vector: its length, 1)
    cols: int
    seed: int = 0
    scalar: complex = 1.0
    is_transposed: bool = False
    is_conjugated: bool = False
    has_diagonal: bool = False  # (triangular only)
    bit_view: dict | None = None  # the lazy view over these bits (`_bit_view_record`)

    @property
    def storage_shape(self) -> tuple[int, int]:
        """The shape the engine's constructors take: before the transpose."""
        if self.structure in ("vector", "unit_vector"):
            return self.rows, 1
        return (self.cols, self.rows) if self.is_transposed else (self.rows, self.cols)

    @property
    def stores_nothing(self) -> bool:
        return self.structure in _NOTHING

    @property
    def logical(self) -> tuple[str, str]:
        """The class and dtype the object comes back as (the view's, for a bit view)."""
        if self.bit_view is not None:
            return str(self.bit_view.get("structure")), str(self.bit_view.get("dtype"))
        return self.structure, self.dtype

    def min_bytes(self) -> int:
        """A lower bound of the storage's bytes, in exact integers: checked before the engine
        sizes the storage in 64-bit arithmetic (cols = 2**61 + 6 of a 1 x 6 float64 file wrapped
        to 48 bytes and read past the payload). Every layout stores at least its elements (the
        strict triangle for the packed classes)."""
        rows, cols = self.rows, self.cols
        layout = _PAYLOAD_LAYOUT[self.structure]
        count = {"raw_dense": rows * cols, "raw_diagonal": rows, "raw_triangular": rows * (rows - 1) // 2}[layout]
        if self.dtype == "bool" and layout == "raw_dense" and self.structure not in ("vector", "unit_vector"):
            srows, scols = self.storage_shape  # a dense bit matrix's stored rows are 512-bit aligned
            return srows * ((scols + 511) // 512) * 64
        return (count * _ELEMENT_BITS[self.dtype] + 7) // 8


# --------------------------------------------------------------------------- writers


def _complex_record(z: Any) -> dict[str, float]:
    z = complex(z)
    return {"real": z.real, "imag": z.imag}


def _bit_view_record(obj: Any) -> tuple[Any, dict[str, Any]] | None:
    """A lazy view over a causal matrix's bits: (its bits, a causal matrix sharing the view's
    storage; the view: its class, dtype, the closure's sign (0 for a cast view k * C), cells,
    factor and flags), or None for anything else, a written view included."""
    parts = _native._bit_view_parts(obj)
    if parts is None:
        return None
    bits, sign, one, zero, diag = parts
    rec = {"structure": _native._structure_of(obj), "dtype": str(obj.dtype), "sign": int(sign),
           "one": _complex_record(one), "zero": _complex_record(zero), "scalar": _complex_record(obj.scalar),
           "is_transposed": bool(obj.is_transposed()), "is_conjugated": bool(obj.is_conjugated())}
    if diag is not None:  # (a cast view's own diagonal; the metadata has no null)
        rec["diag"] = _complex_record(diag)
    return bits, rec


def stored_form(obj: Any) -> tuple[Stored, Any]:
    """What `obj` is stored as: (its record, the object whose storage bytes are written). A lazy
    view over a causal matrix's bits stores its bits and the view (iΔ at n = 4000: 1 MB, not the
    128 MB of its values); any other closure view or window stores its own elements, written
    out; a matrix or vector its storage as it is, with its view."""
    bit_view = None
    if isinstance(obj, _native.MatrixBase):
        found = _bit_view_record(obj)
        if found is not None:
            obj, bit_view = found
        else:
            obj = _native._materialize_for_save(obj)
    elif not isinstance(obj, _native.VectorBase):
        raise TypeError(f"save: not a PyCauset matrix or vector: {type(obj).__name__}")
    is_vector = isinstance(obj, _native.VectorBase)
    structure = _native._structure_of(obj)
    scalar = getattr(obj, "scalar", 1.0)
    return Stored(
        structure=structure,
        dtype=str(obj.dtype),
        rows=int(obj.size if is_vector else obj.rows()),  # (a transposed vector's len is 1)
        cols=1 if is_vector else int(obj.cols()),
        seed=int(getattr(obj, "seed", 0)),
        scalar=scalar,
        is_transposed=bool(obj.is_transposed()),
        is_conjugated=bool(obj.is_conjugated()),
        has_diagonal=bool(obj.has_diagonal) if structure == "triangular" else False,
        bit_view=bit_view,
    ), obj


def describe(rec: Stored, *, top: bool = False) -> dict[str, Any]:
    """The record as file metadata: flat (a section, a block's leaf, a pickle), or with the view
    as a map (`top`: a container's own metadata)."""
    scalar = rec.scalar
    scalar = _complex_record(scalar) if isinstance(scalar, complex) or not top else float(scalar)
    view = {"is_transposed": rec.is_transposed, "is_conjugated": rec.is_conjugated, "scalar": scalar}
    out: dict[str, Any] = {"structure": rec.structure, "dtype": rec.dtype, "rows": rec.rows, "cols": rec.cols,
                           "seed": rec.seed}
    if top:
        out["view"] = view
    else:
        out.update(view)
    if rec.structure == "triangular":
        # The packed layout depends on it: a diagonal-including triangle loaded as strict read
        # shifted values.
        out["has_diagonal"] = rec.has_diagonal
    if rec.bit_view is not None:
        out["bit_view"] = rec.bit_view
    return out


# --------------------------------------------------------------------------- the reader


def _scalar_from(value: Any, what: str) -> complex | float:
    if isinstance(value, dict) and "real" in value and "imag" in value:
        if not all(type(value[k]) in (int, float) for k in ("real", "imag")):
            raise ValueError(f"invalid file: {what} must be a number (got {value!r})")
        value = complex(float(value["real"]), float(value["imag"]))
    # A number (a string raised the binding's TypeError "incompatible function arguments").
    if type(value) not in (int, float, complex):
        raise ValueError(f"invalid file: {what} must be a number (got {value!r})")
    return value


def _check_bit_view(rec: Any) -> None:
    if not isinstance(rec, dict):
        raise ValueError(f"invalid file: the bit view must be a map (got {rec!r})")
    sign, dtype = rec.get("sign"), rec.get("dtype")
    flags = (rec.get("is_transposed"), rec.get("is_conjugated"))
    if type(sign) is not int or sign not in (-1, 0, 1) or not isinstance(dtype, str) or \
            any(type(f) is not bool for f in flags):
        raise ValueError(f"invalid file: the bit view's sign, dtype or flags ({sign!r}, {dtype!r}, {flags!r})")
    for key in ("one", "zero", "scalar") + (("diag",) if "diag" in rec else ()):
        _scalar_from(rec.get(key), f"the bit view's {key}")


def parse(meta: Any) -> Stored:
    """The record a file's metadata (either encoding) or a pickle describes, checked: types,
    the structure and dtype, the shape, and a factor the dtype can carry. Raises ValueError
    ("invalid file: ...") for anything else."""
    if not isinstance(meta, dict):
        raise ValueError(f"invalid file: a storage description must be a map (got {meta!r})")
    if "rows" not in meta or "cols" not in meta:
        raise ValueError("invalid file: missing rows/cols in typed metadata")
    # Integers, not anything int() takes: a string "2" is refused.
    rows, cols = meta["rows"], meta["cols"]
    if type(rows) is not int or type(cols) is not int:
        raise ValueError(f"invalid file: rows / cols must be integers (got {rows!r}, {cols!r})")
    seed = meta.get("seed", 0)
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError(f"invalid file: the seed must be a 64-bit integer (got {seed!r})")
    view = meta.get("view", meta)  # the top-level layout keeps the view in a map
    if not isinstance(view, dict):  # (a string loaded as no view: the factor was dropped)
        raise ValueError(f"invalid file: the view must be a map (got {view!r})")
    scalar = _scalar_from(view.get("scalar", 1.0), "the view's scalar factor")
    flags = (view.get("is_transposed", False), view.get("is_conjugated", False))
    if any(type(f) is not bool for f in flags):  # ("yes" and 2 loaded transposed)
        raise ValueError(f"invalid file: the view's flags must be booleans (got {flags!r})")
    structure, dtype = meta.get("structure"), meta.get("dtype")
    if not isinstance(structure, str) or structure not in _PAYLOAD_LAYOUT or not isinstance(dtype, str):
        raise ValueError(f"invalid file: unknown structure/dtype {structure!r}/{dtype!r}")
    if structure not in ("vector", "unit_vector", "dense", "identity") and rows != cols:
        raise ValueError(f"{structure} matrix requires rows == cols (got rows={rows}, cols={cols})")
    if not (0 <= rows < 2**63 and 0 <= cols < 2**63):
        raise ValueError(f"invalid file: shape {(rows, cols)} out of range")
    if dtype not in _ELEMENT_BITS:
        raise ValueError(f"invalid file: unknown dtype {dtype!r}")
    # A factor the dtype cannot carry: a complex one on real storage, a non-integer one on integer
    # storage (an int32 matrix under 0.5 loaded [[3, 4], [4, 5]], under nan or 1j zeros).
    c = complex(scalar)
    if (not dtype.startswith("complex") and c.imag != 0) or (
        dtype.startswith(("int", "uint")) and not (math.isfinite(c.real) and c.real == int(c.real) and c.imag == 0)
    ):
        raise ValueError(f"invalid file: the factor {scalar!r} on {dtype} storage")
    has_diagonal = meta.get("has_diagonal", False)
    if type(has_diagonal) is not bool:
        raise ValueError(f"invalid file: has_diagonal must be a boolean (got {has_diagonal!r})")
    bit_view = meta.get("bit_view")
    if bit_view is not None:
        _check_bit_view(bit_view)
        if (structure, dtype) != ("triangular", "bool"):
            raise ValueError("invalid file: a bit view's payload must be a causal matrix's bits")
    return Stored(structure, dtype, rows, cols, seed, scalar, flags[0], flags[1], has_diagonal, bit_view)


# --------------------------------------------------------------------------- rebuilding


def _view_over(rec: Stored, obj: Any) -> Any:
    """The record's own conjugation, then its lazy view over the bits (if any)."""
    if rec.is_conjugated:  # (the engine's constructors apply the transpose and the factor)
        obj._restore_conjugated()
    bv = rec.bit_view
    if bv is None:
        return obj
    diag = bv.get("diag")
    return _native._bit_view_from(obj, bv["sign"], complex(_scalar_from(bv["one"], "")),
                                  complex(_scalar_from(bv["zero"], "")),
                                  None if diag is None else complex(_scalar_from(diag, "")), bv["dtype"],
                                  complex(_scalar_from(bv["scalar"], "")), bv["is_transposed"], bv["is_conjugated"])


def open_stored(rec: Stored, path: str, offset: int, length: int) -> Any:
    """The object `rec` describes, mapped from `path` at `offset` (copy-on-write), whose stored
    bytes the file says are `length`: refused (ValueError) unless the storage is exactly that."""
    if rec.stores_nothing and length != 0:  # another file's header edited (a dense payload read as I)
        raise ValueError(f"invalid file: the payload is {length} bytes, but a {rec.structure} stores none")
    shape = (rec.rows, rec.cols)
    if not rec.stores_nothing and rec.min_bytes() > length:
        raise ValueError(f"invalid file: the payload is {length} bytes, but a {rec.structure} "
                         f"{rec.dtype} matrix of shape {shape} needs at least {rec.min_bytes()}")
    srows, scols = rec.storage_shape
    scalar = rec.scalar.real if isinstance(rec.scalar, complex) and rec.scalar.imag == 0 else rec.scalar
    try:
        obj = _native._open_storage(rec.structure, rec.dtype, srows, scols, str(path), int(offset), rec.seed, scalar,
                                    rec.is_transposed, rec.has_diagonal)
    except TypeError as e:  # a metadata value of a type the engine does not take
        raise ValueError(f"invalid file: the metadata's values do not open a {rec.structure} {rec.dtype} "
                         f"matrix ({e})") from None
    except RuntimeError as e:
        # A layout min_bytes bounds from below only (the bit classes' padding): the storage
        # does not fit the file (the engine raises RuntimeError "File smaller than expected").
        if "smaller than expected" not in str(e) and "too small" not in str(e):
            raise
        raise ValueError(f"invalid file: the payload is {length} bytes, smaller than a {rec.structure} "
                         f"{rec.dtype} matrix of shape {shape} needs") from e
    # Exactly the storage described: a shape larger than the payload read the metadata as values.
    if not rec.stores_nothing and _native._storage_bytes(obj) != length:
        raise ValueError(f"invalid file: the payload is {length} bytes, but a {rec.structure} "
                         f"{rec.dtype} matrix of shape {shape} needs {_native._storage_bytes(obj)}")
    return _view_over(rec, obj)


def from_bytes(rec: Stored, data: Any) -> Any:
    """The object `rec` describes, in new storage holding `data` (a pickle's)."""
    srows, scols = rec.storage_shape
    obj = _native._storage_from(rec.structure, rec.dtype, srows, scols, data, rec.seed, complex(rec.scalar),
                                rec.is_transposed, False, rec.has_diagonal)
    return _view_over(rec, obj)
