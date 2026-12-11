from __future__ import annotations

from typing import Any

from .coercion import dimension as _dimension
from .dtypes import infer_sequence_dtype as _infer_sequence_dtype
from .warnings import PyCausetDTypeWarning, PyCausetWarning
from .warnings import warn as _warn


def vector_factory(
    data: Any,
    *,
    dtype: Any,
    np_module: Any,
    storage: Any = None,
    max_in_ram_bytes: int | None = None,
) -> Any:
    """A DenseVector from 1-D data (dtype inferred when not given). The same rules as `matrix`:
    a bad dtype raises, `storage` and `max_in_ram_bytes` place it."""
    from . import matrix_api

    target = matrix_api.dtype_or_raise(dtype)
    matrix_api.check_storage(storage)

    if not isinstance(data, np_module.ndarray):
        values = list(data)
        target = target or _infer_sequence_dtype(values, np_module=np_module)
        # (complex_float16 through complex128: rounded once to half by from_array.)
        wire = "complex128" if target == "complex_float16" else matrix_api._NUMPY_DTYPE.get(target, "complex64")
        data = np_module.array(values, dtype=wire)
        if data.ndim != 1:
            raise TypeError("vector(...) expects 1D input; use matrix(...) for 2D")
    return matrix_api.from_array(data, target, storage=storage, max_in_ram_bytes=max_in_ram_bytes)


def causal_matrix_factory(
    source: Any,
    *,
    populate: bool,
    np_module: Any | None,
    TriangularMatrix: Any,
    native: Any,
    square_source: Any,
    kwargs: dict[str, Any],
) -> Any:
    source_obj: Any = source

    # Case 1: a size: an integer (Python or NumPy) or a float holding one (1e3; 4.5 raises).
    if not isinstance(source_obj, (bool, np_module.bool_)) and isinstance(
            source_obj, (int, float, np_module.integer, np_module.floating)):
        from .coercion import as_count

        n = _dimension(as_count(source_obj, "causal_matrix(n): the size"))
        if populate:
            return TriangularMatrix.random(n, p=0.5, **kwargs)
        return TriangularMatrix(n, dtype="bool", **kwargs)

    # 2-D data (NumPy arrays, nested lists, PyCauset matrices): its strict upper triangle,
    # checked and packed in the engine (no NumPy export of PyCauset input).
    if kwargs:
        raise TypeError(f"causal_matrix(data): unexpected keyword arguments {sorted(kwargs)} (they apply to a size)")
    try:
        m = square_source(source_obj, name="causal_matrix")
    except ValueError:
        raise ValueError("causal_matrix: data must be a square 2-D array") from None
    nonbinary, lower = native._causal_input_check(m)
    if nonbinary and m.dtype != "bool":
        _warn(
            "Input data contains non-binary values. They will be converted to boolean (True/False).",
            PyCausetDTypeWarning,
        )
    if lower:
        _warn(
            "Input data contains non-zero values in the lower triangle or diagonal. "
            "A causal matrix is strictly upper triangular; these values will be ignored.",
            PyCausetWarning,
        )
    bits = m if m.dtype == "bool" else (m != 0)
    return native._pack_as(bits, "triangular", False)

