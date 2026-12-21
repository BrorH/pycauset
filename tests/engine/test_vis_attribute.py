"""`pc.vis` as the stub declares it (hidden.md 13): an attribute of the package, imported on first
use (it imports plotly), not only after `import pycauset.vis`."""
import os
import subprocess
import sys

import pytest


def test_pc_vis_is_reached_without_importing_it():
    code = ("import sys, pycauset as pc\n"
            "assert 'pycauset.vis' not in sys.modules\n"
            "try:\n    m = pc.vis\nexcept ModuleNotFoundError as e:\n    print('missing', e.name)\n"
            "else:\n    print('ok', m.__name__)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})
    assert r.returncode == 0, r.stderr
    try:
        import plotly  # noqa: F401
    except ImportError:
        assert r.stdout.split()[0] == "missing"
    else:
        assert r.stdout.split() == ["ok", "pycauset.vis"]


def test_a_missing_name_still_raises_attribute_error():
    import pycauset as pc

    with pytest.raises(AttributeError):
        pc.not_a_name  # noqa: B018
