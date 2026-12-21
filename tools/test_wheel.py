"""Test an installed wheel: cibuildwheel's test command (.github/workflows/wheels.yml).

    python tools/test_wheel.py <project directory>

Every wheel gets a smoke test in a clean environment: a product and a determinant through the
bundled BLAS (a wheel missing a library fails here, not on a user's machine). The wheels of one
Python version (SUITE_PYTHON) also run the engine and block-matrix suites against the installed
package: `-o pythonpath=` drops pyproject's `python/` (the source tree, which has no compiled
engine), so `import pycauset` finds the wheel.
"""

from __future__ import annotations

import subprocess
import sys

SUITE_PYTHON = (3, 12)


def main() -> int:
    project = sys.argv[1]
    import pycauset as pc  # before NumPy, as everywhere

    import numpy as np

    a = np.arange(9.0).reshape(3, 3)
    assert np.allclose(np.asarray(pc.matrix(a) @ pc.matrix(a)), a @ a)
    assert abs(pc.determinant(pc.matrix(np.eye(3) * 2)) - 8) < 1e-12
    print("pycauset", pc.__version__, "smoke test ok, from", pc.__file__, flush=True)
    if sys.version_info[:2] != SUITE_PYTHON:
        return 0
    # Not the timed tests (a wall-clock bound against NumPy), as the CI job: on a shared runner
    # they measure the runner (a fancy-indexing ratio failed so on Windows, 12.4 against 6.2).
    # No paths: pytest runs pyproject.toml's `testpaths`, the suites CI runs, so a suite added there
    # is run against the wheels too.
    return subprocess.call([sys.executable, "-m", "pytest", "-o", "pythonpath=", "-q", "-p", "no:cacheprovider",
                            "--tb=short", "-rfEs", "-m", "not timed"], cwd=project)


if __name__ == "__main__":
    sys.exit(main())
