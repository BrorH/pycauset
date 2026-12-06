from __future__ import annotations

import os
from importlib import import_module
from pathlib import Path
from typing import Any


def configure_windows_dll_search_paths(*, package_dir: str) -> None:
    """Best-effort DLL search path setup for Windows.

    This keeps import-time behavior in one place.
    """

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


def import_native_extension(*, package: str, module: str = "._pycauset") -> Any:
    """The extension beside this package's __init__.py (a regular package's only path entry).
    It used to search build directories and load the newest `_pycauset*` by modification time, a
    guess that decided which binary ran; developers copy the build output into
    the package (CLAUDE.md); on Linux its RUNPATH finds the BLAS (`$ORIGIN` in an install, the
    scipy-openblas64 package's directory in a source checkout)."""
    return import_module(module, package=package)
