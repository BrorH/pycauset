"""Batch / HPC use (hidden.md 9): the backing dir, the memory limit and the progress style
from the environment, and no `\\r` progress frames in a log file (a 10-hour job's log got ~70,000)."""
import os
import subprocess
import sys

import pytest


def _run(code, tmp_path, **env):
    full = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), **env}
    for k in ("PYCAUSET_BACKING_DIR", "PYCAUSET_MEMORY_LIMIT", "PYCAUSET_PROGRESS"):
        if k not in env:
            full.pop(k, None)
    err = tmp_path / "err.log"
    with open(err, "w") as f:  # stderr a file, as `2> job.log`
        r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=full, stdout=subprocess.PIPE,
                           stderr=f, text=True)
    # read_text would turn a carriage return into a newline; Windows' text-mode stderr ends lines with \r\n
    return r, err.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n")


def test_the_environment_sets_the_backing_dir_and_limit(tmp_path):
    code = ("import pycauset as pc; print(pc._storage_root()); print(pc.get_memory_limit());"
            "pc.set_memory_limit(10); print(pc.set_memory_limit(None))")
    r, err = _run(code, tmp_path, PYCAUSET_BACKING_DIR=str(tmp_path / "scratch"), PYCAUSET_MEMORY_LIMIT="1.5K")
    assert r.returncode == 0, err
    root, limit, restored = r.stdout.split()
    assert os.path.samefile(os.path.dirname(root), tmp_path) and os.path.basename(root) == "scratch"
    assert not (tmp_path / "scratch").exists()  # created with its first file, not at import
    assert int(limit) == int(restored) == 1536


@pytest.mark.parametrize("value", ["8G", "512MiB", "1024", "2 t", "4e9", "1.5e3K"])
def test_byte_units(value):
    from pycauset._internal.api.settings import _env_bytes

    units = {"8G": 8 << 30, "512MiB": 512 << 20, "1024": 1024, "2 t": 2 << 40, "4e9": 4 * 10**9,
             "1.5e3K": 1500 * 1024}
    assert _env_bytes("X", value) == units[value]


@pytest.mark.parametrize("value", ["0", "0G", "1.3"])
def test_the_limit_variable_refuses_what_set_memory_limit_refuses(value):
    # set_memory_limit(0) raises (None is no limit) and a limit is a whole number of bytes: the
    # variable under the same rule (it meant no limit at 0, and refused 4e9, catalog 612).
    from pycauset._internal.api.settings import _env_bytes

    with pytest.raises(ValueError, match="X="):
        _env_bytes("X", value)


@pytest.mark.parametrize("name,value", [("PYCAUSET_MEMORY_LIMIT", "lots"), ("PYCAUSET_PROGRESS", "maybe")])
def test_a_bad_value_stops_the_import_naming_the_variable(tmp_path, name, value):
    r, err = _run("import pycauset", tmp_path, **{name: value})
    assert r.returncode != 0 and name in err


# Each inv must be estimated at half a second or more, so that it runs watched and draws a line
# (cpu::blocking): at n = 3000 a fast runner estimated less and drew none (PR 224's CI).
LONG = ("import time, numpy as np, pycauset as pc; pc._native._set_progress_after(0);"
        "a = pc.matrix(np.random.default_rng(0).random((4500, 4500))); t = time.time(); k = 0\n"
        "while k < 1 or time.time() - t < 2: pc.inv(a); k += 1\n"
        "print(k)")


def test_progress_in_a_log_file_is_plain_lines(tmp_path):
    r, err = _run(LONG, tmp_path)
    assert r.returncode == 0, err
    assert "\r" not in err
    lines = [ln for ln in err.splitlines() if ln.startswith("pycauset ")]
    # One when a call starts, then at most one a minute (the bar drew twice a second): each call
    # here takes about a second, so at most one line each. The import of the matrix is a call too,
    # and draws its own line where it is slow enough to be watched (the sanitizer build).
    calls = int(r.stdout.split()[-1]) + 1
    assert 1 <= len(lines) <= calls, (calls, lines)
    assert all("spent" in ln for ln in lines)


@pytest.mark.parametrize("style,frames", [("off", False), ("bar", True)])
def test_the_progress_style_is_chosen_by_the_environment(tmp_path, style, frames):
    r, err = _run(LONG, tmp_path, PYCAUSET_PROGRESS=style)
    assert r.returncode == 0, err
    assert ("\r" in err) == frames
    if style == "off":
        assert "pycauset " not in err
