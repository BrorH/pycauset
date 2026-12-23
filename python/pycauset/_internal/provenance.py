"""Where a result comes from: the writer record saved in every `.pycauset` file (`pc.info`) and
in every benchmark run (benchmarks/benchdb.py): PyCauset's version (and git commit in a source
checkout), the platform, Python, NumPy, the BLAS, the sampler's revision and the machine's cores
and RAM; a file's record adds the settings at its save (`settings`): the memory limit, lazy mode
and the thread count. Nothing that names the person or the machine (no user or host name, no
paths, no place)."""
from __future__ import annotations

import datetime
import os
import platform
import subprocess
from functools import lru_cache
from typing import Any

from .context import native as _native


def _git_commit() -> str | None:
    """The commit of a source checkout the package runs from (`git describe`-style, `-dirty` when
    tracked files differ); None for an installed package."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # python/
    root = os.path.dirname(here)
    if not os.path.exists(os.path.join(root, ".git")):
        return None
    try:
        out = subprocess.run(["git", "-C", root, "describe", "--always", "--dirty", "--abbrev=12"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


@lru_cache(maxsize=1)
def writer() -> dict[str, Any]:
    """The record of this process's PyCauset build and machine (computed once)."""
    import numpy as np

    from .. import __version__
    from ..spacetime import _SAMPLER_VERSION

    blas = _native._blas_info()
    out: dict[str, Any] = {
        "pycauset": str(__version__),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": str(blas.get("config") or "unknown"),
        "sampler": _SAMPLER_VERSION,
        "cores": os.cpu_count() or 0,
        "ram": int(_native._memory_pressure()["total"]),  # the governor's reading, for the record only
    }
    commit = _git_commit()
    if commit:
        out["git"] = commit
    return out


def settings() -> dict[str, Any]:
    """The settings a result is computed under, read now (they change while a process runs):
    the memory limit in bytes (0: none), lazy mode and the engine's thread count."""
    return {"memory_limit": int(_native._memory_limit()), "lazy": bool(_native._get_lazy()),
            "threads": int(_native.get_num_threads())}


def created() -> str:
    """Now, in local time with its offset from UTC, as ISO 8601 to the second
    (`2026-12-22T18:35:05+01:00`)."""
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def user_attrs(attrs: Any) -> dict[str, Any]:
    """`pc.save(..., attrs=)`: a dict of str keys whose values are bool, int, float, complex, str,
    bytes, lists / tuples and dicts of them (NumPy scalars as their Python values); anything else
    raises TypeError naming the key, before anything is written."""
    if not isinstance(attrs, dict):
        raise TypeError(f"save: attrs must be a dict, got {type(attrs).__name__}")

    def clean(v: Any, where: str) -> Any:
        import numpy as np

        if isinstance(v, np.generic) and not isinstance(v, (np.void, np.datetime64, np.timedelta64)):
            v = v.item()
        if isinstance(v, (bool, float, str, bytes)):
            return v
        if isinstance(v, int):
            if not -(2**63) <= v < 2**64:
                raise TypeError(f"save: attrs{where} = {v} does not fit in 64 bits")
            return v
        if isinstance(v, complex):
            return {"__complex__": [v.real, v.imag]}
        if isinstance(v, (list, tuple)):
            return [clean(x, f"{where}[{i}]") for i, x in enumerate(v)]
        if isinstance(v, dict):
            out = {}
            for k, x in v.items():
                if not isinstance(k, str):
                    raise TypeError(f"save: attrs{where} has a key {k!r}: keys must be strings")
                out[k] = clean(x, f"{where}[{k!r}]")
            return out
        raise TypeError(f"save: attrs{where} is a {type(v).__name__}: attrs hold bool, int, float, complex, "
                        "str, bytes, and lists and dicts of them")

    return clean(attrs, "")


def restore_attrs(v: Any) -> Any:
    """`user_attrs`' encoding read back (complex numbers)."""
    if isinstance(v, dict):
        if set(v) == {"__complex__"}:
            re, im = v["__complex__"]
            return complex(re, im)
        return {k: restore_attrs(x) for k, x in v.items()}
    if isinstance(v, list):
        return [restore_attrs(x) for x in v]
    return v
