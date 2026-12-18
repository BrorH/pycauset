"""The package's shared objects, built once at import: the native extension and the IO trace
observer the ops layer reads (`io_observer`). `pycauset/__init__.py` imports this after setting the OpenBLAS
environment; every other module reads `context.native` (no module imports `pycauset` itself,
which would be circular)."""
from __future__ import annotations

import os
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from . import formatting as _formatting
from . import io_observability as _io_observability
from . import matrix_api as _matrix_api


def _windows_dll_search_paths(package_dir: str) -> None:
    """Best-effort DLL search path setup for Windows (before the extension is imported)."""
    if os.name != "nt":
        return

    add_dir = getattr(os, "add_dll_directory", None)
    if add_dir is None:
        return

    # Always add the package directory first, plus its `libs/` subdir (where a source install puts
    # the engine's BLAS DLL; the engine itself is one module, _pycauset.pyd).
    dirs: list[str] = []
    try:
        pkg = Path(package_dir).resolve()
        dirs.append(str(pkg / "libs"))
        dirs.append(str(pkg))
    except OSError:
        dirs.append(package_dir)

    # Where the extension will actually be loaded from, and its `libs/`: an editable install
    # (pip install -e ., tools/build.ps1) runs the Python files from the source tree but puts the
    # extension and its `libs/` in site-packages, which the directories above miss ("DLL load
    # failed while importing _pycauset").
    try:
        from importlib.util import find_spec

        spec = find_spec("pycauset._pycauset")
        if spec is not None and spec.origin:
            ext_dir = Path(spec.origin).resolve().parent
            dirs += [str(ext_dir / "libs"), str(ext_dir)]
    except (ImportError, ValueError, OSError):
        pass

    # The engine's BLAS (scipy-openblas64): a development build links scipy-openblas64's DLL in
    # place, so its directory must be searched. A wheel vendors the DLL (delvewheel), found first
    # through the directories above; scipy_openblas64 is then usually absent, which is fine.
    try:
        import scipy_openblas64

        dirs.append(str(Path(scipy_openblas64.get_lib_dir()).resolve()))
    except (ImportError, OSError, AttributeError):
        pass

    seen: set[str] = set()
    for d in dirs:
        if not d or d in seen:
            continue
        seen.add(d)
        try:
            add_dir(d)
        except OSError:
            pass


_windows_dll_search_paths(os.path.dirname(os.path.dirname(__file__)))
# The extension beside the package's __init__.py (a regular package's only path entry; it used to
# search build directories and load the newest `_pycauset*` by modification time, a guess that
# decided which binary ran). Developers copy the build output into the package (CLAUDE.md); on
# Linux its RUNPATH finds the BLAS (`$ORIGIN` in an install, the scipy-openblas64 package's
# directory in a source checkout).
native: Any = import_module("._pycauset", package="pycauset")

# One class per structure; the dtype is an attribute (A.dtype).
MATRIX_CLASSES = (
    native.DenseMatrix,
    native.TriangularMatrix,
    native.DiagonalMatrix,
    native.IdentityMatrix,
    native.SymmetricMatrix,
    native.AntiSymmetricMatrix,
    native.HermitianMatrix,
    native.SkewHermitianMatrix,
    native.BlockMatrix,
)
VECTOR_CLASSES = (native.DenseVector, native.UnitVector)

IO_OBS = _io_observability.IOObservability(native)

_formatting.configure(np_module=np)
_matrix_api.configure(native=native)
_matrix_api.register_native_matrices(*MATRIX_CLASSES, *VECTOR_CLASSES, native.VectorBase)

# The IO trace is off by default (it is a record of the last named call, about half of a small
# call's time); `set_io_trace(True)` or PYCAUSET_IO_TRACE=1.
io_observer = IO_OBS if os.environ.get("PYCAUSET_IO_TRACE", "").strip() in ("1", "true", "yes", "on") else None
