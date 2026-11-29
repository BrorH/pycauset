"""Windows wheel repair (cibuildwheel's CIBW_REPAIR_WHEEL_COMMAND_WINDOWS).

    python tools/repair_windows_wheel.py <wheel> <dest_dir>

`delvewheel repair` copies the engine's BLAS, scipy-openblas64's `libscipy_openblas64_.dll`
(review PLAN 6.0, ONE_OPENBLAS.md), into the wheel under a mangled name (`pycauset.libs/
libscipy_openblas64_-<hash>.dll`, so it cannot be confused with another library's copy of that
name in the process) and patches the DLLs that load it. The library is found through the
scipy_openblas64 package of the Python running this script (cmd has no `$(...)` to pass the
directory on the command line).

The build installs an unmangled copy beside the core (`pycauset/libs`, CMakeLists.txt) so that a
source install (`pip install .`) runs; it is removed from the wheel first, or the wheel would
carry the library twice. `pycauset_core.dll` ships in the wheel and is analysed there
(--analyze-existing), not looked up on the system.
"""

from __future__ import annotations

import csv
import io
import os
import subprocess
import sys
import tempfile
import zipfile

UNMANGLED = "pycauset/libs/libscipy_openblas64_.dll"


def without_unmangled_blas(wheel: str, out_dir: str) -> str:
    """A copy of the wheel without UNMANGLED (and its RECORD line)."""
    out = os.path.join(out_dir, os.path.basename(wheel))
    with zipfile.ZipFile(wheel) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            if info.filename == UNMANGLED:
                continue
            data = src.read(info.filename)
            if info.filename.endswith(".dist-info/RECORD"):
                rows = [r for r in csv.reader(io.StringIO(data.decode("utf-8"))) if r and r[0] != UNMANGLED]
                buf = io.StringIO()
                csv.writer(buf, lineterminator="\n").writerows(rows)
                data = buf.getvalue().encode("utf-8")
            dst.writestr(info, data)
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    wheel, dest = argv
    import scipy_openblas64

    with tempfile.TemporaryDirectory() as tmp:
        stripped = without_unmangled_blas(wheel, tmp)
        cmd = [
            sys.executable, "-m", "delvewheel", "repair",
            "--add-path", scipy_openblas64.get_lib_dir(),
            "--analyze-existing",
            "--exclude", "pycauset_core.dll",
            "-w", dest, stripped,
        ]
        print(" ".join(cmd), flush=True)
        return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
