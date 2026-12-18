"""PyCauset warning categories.

These exist so users can filter/suppress PyCauset warnings without
catching all UserWarning.

Keep this module lightweight and dependency-free to avoid import cycles.
"""
import os as _os
import sys as _sys
import warnings as _warnings

_PACKAGE_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))


def warn(message: str, category: type) -> None:
    """A warning attributed to the user's line: the first frame outside the pycauset package.

    A fixed stacklevel breaks whenever a call goes through one more pycauset frame (the operation
    names of `_internal/operation_names.py` wrap every public function; plots are reached through
    pc.plot_*, CausalSet.plot_* and vis.plot_*)."""
    level, frame = 2, _sys._getframe(1)  # stacklevel 2 is warn's caller
    while frame is not None and _os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE_DIR + _os.sep):
        frame, level = frame.f_back, level + 1
    _warnings.warn(message, category, stacklevel=level)


class PyCausetWarning(UserWarning):
    """Base warning category for all PyCauset user-facing warnings."""


class PyCausetDTypeWarning(PyCausetWarning):
    """Warnings about dtype/promotion/accumulator choices."""


class PyCausetOverflowRiskWarning(PyCausetWarning):
    """Heuristic warnings about possible overflow (preflight risk checks)."""


class PyCausetPerformanceWarning(PyCausetWarning):
    """Warnings about likely performance pitfalls (e.g., a result that is large to compute or export)."""


class PyCausetLinAlgWarning(PyCausetWarning):
    """A linear-algebra result that may be inaccurate (SciPy's LinAlgWarning: sqrtm of a singular
    matrix)."""


class PyCausetStorageWarning(PyCausetWarning):
    """Warnings about storage and memory semantics (files, mmap, caches)."""
