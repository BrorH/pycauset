"""The package's shared objects, built once at import: the native extension and the dependency
bundle the ops layer takes. `pycauset/__init__.py` imports this after setting the OpenBLAS
environment; every other module reads `context.native` (no module imports `pycauset` itself,
which would be circular)."""
from __future__ import annotations

import os
import warnings

import numpy as np

from . import formatting as _formatting
from . import io_observability as _io_observability
from . import matrix_api as _matrix_api
from . import native as _native_mod
from . import ops as _ops

_native_mod.configure_windows_dll_search_paths(package_dir=os.path.dirname(os.path.dirname(__file__)))
native = _native_mod.import_native_extension(package="pycauset")

# One class per structure; the dtype is an attribute (A.dtype). See review/RESTRUCTURE.md 3.1 item 4.
MATRIX_CLASSES = (
    native.DenseMatrix,
    native.TriangularMatrix,
    native.DiagonalMatrix,
    native.IdentityMatrix,
    native.SymmetricMatrix,
    native.AntiSymmetricMatrix,
    native.HermitianMatrix,
    native.SkewHermitianMatrix,
)
VECTOR_CLASSES = (native.DenseVector, native.UnitVector)

IO_OBS = _io_observability.IOObservability(native)

_formatting.configure(np_module=np)
_matrix_api.configure(native=native)
_matrix_api.register_native_matrices(*MATRIX_CLASSES, *VECTOR_CLASSES, native.VectorBase)

OPS_DEPS = _ops.OpsDeps(
    native=native,
    np_module=np,
    Matrix=_matrix_api.Matrix,
    warnings_module=warnings,
    # The IO trace is off by default (maintainer: it is a record of the last named
    # call, about half of a small call's time); `set_io_trace(True)` or PYCAUSET_IO_TRACE=1.
    io_observer=IO_OBS if os.environ.get("PYCAUSET_IO_TRACE", "").strip() in ("1", "true", "yes", "on") else None,
)
