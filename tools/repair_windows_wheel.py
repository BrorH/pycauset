"""Windows wheel repair (cibuildwheel's CIBW_REPAIR_WHEEL_COMMAND_WINDOWS).

    python tools/repair_windows_wheel.py <wheel> <dest_dir>

`delvewheel repair` copies the engine's BLAS, scipy-openblas64's `libscipy_openblas64_.dll`
(review PLAN 6.0, ONE_OPENBLAS.md), into the wheel and patches the DLLs that load it. The
library is found through the scipy_openblas64 package of the Python running this script (cmd has
no `$(...)` to pass the directory on the command line). `pycauset_core.dll` ships inside the wheel
(`pycauset/libs`, CMakeLists.txt install rules) and is analysed there (--analyze-existing), not
looked up on the system.
"""

from __future__ import annotations

import subprocess
import sys


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    wheel, dest = argv
    import scipy_openblas64

    cmd = [
        sys.executable, "-m", "delvewheel", "repair",
        "--add-path", scipy_openblas64.get_lib_dir(),
        "--analyze-existing",
        "--exclude", "pycauset_core.dll",
        "-w", dest, wheel,
    ]
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
