"""What `pc.save` leaves on disk besides the data: the file's permissions (hidden.md 3: every
save made a 0600 file and reset a replaced file's mode) and the staging files of killed saves
(hidden.md 8: kill -9 mid-save left a hidden `.part` file of the payload's size, for ever)."""
import os
import signal
import subprocess
import sys
import textwrap

import pycauset as pc
from pycauset._internal import persistence

import numpy as np
import pytest

posix = pytest.mark.skipif(os.name == "nt", reason="POSIX modes and signals")


@posix
def test_a_new_file_gets_the_umask_mode(tmp_path):
    old = os.umask(0o022)
    try:
        pc.save(pc.matrix(np.eye(3)), tmp_path / "a.pycauset")
        np.save(tmp_path / "b.npy", np.eye(3))
    finally:
        os.umask(old)
    mode = os.stat(tmp_path / "a.pycauset").st_mode & 0o777
    assert mode == os.stat(tmp_path / "b.npy").st_mode & 0o777 == 0o644


@posix
def test_a_replaced_file_keeps_its_mode(tmp_path):
    p = tmp_path / "a.pycauset"
    pc.save(pc.matrix(np.eye(3)), p)
    os.chmod(p, 0o640)
    pc.save(pc.matrix(np.ones((2, 2))), p)
    assert os.stat(p).st_mode & 0o777 == 0o640
    np.testing.assert_array_equal(np.asarray(pc.load(p)), np.ones((2, 2)))


def _stale(directory, pid, host=None):
    name = f".x.pycauset.{host or persistence._HOST}-{pid}.{'0' * 16}.part"
    p = directory / name
    p.write_bytes(b"\0" * 1000)
    t = persistence._STARTED - 60
    os.utime(p, (t, t))
    return p


def _dead_pid():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_a_save_sweeps_the_staging_files_of_dead_saves(tmp_path):
    persistence._swept.discard(os.path.abspath(tmp_path))
    dead = _stale(tmp_path, _dead_pid())
    mine = _stale(tmp_path, os.getpid())  # this process's: a save in progress on another thread
    other_host = _stale(tmp_path, _dead_pid(), host="0badc0de")  # another machine's (shared disk)
    unrelated = tmp_path / ".notes.part"
    unrelated.write_text("keep")
    pc.save(pc.matrix(np.eye(2)), tmp_path / "y.pycauset")
    assert not dead.exists()
    assert mine.exists() and other_host.exists() and unrelated.exists()
    assert sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith(".")) == ["y.pycauset"]


@posix
def test_a_killed_save_is_swept_by_the_next_process(tmp_path):
    script = textwrap.dedent(f"""
        import os, signal, threading, numpy as np, pycauset as pc
        from pycauset._internal import persistence
        real = persistence._write_payload
        def kill_mid_write(*a):
            n = real(*a)
            os.kill(os.getpid(), signal.SIGKILL)
        persistence._write_payload = kill_mid_write
        pc.save(pc.matrix(np.ones((300, 300))), {str(tmp_path / "big.pycauset")!r})
    """)
    r = subprocess.run([sys.executable, "-c", script], env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert r.returncode == -signal.SIGKILL
    left = [p for p in tmp_path.iterdir() if p.name.endswith(".part")]
    assert len(left) == 1
    t = persistence._STARTED - 1
    os.utime(left[0], (t, t))
    persistence._swept.discard(os.path.abspath(tmp_path))
    pc.save(pc.matrix(np.eye(2)), tmp_path / "next.pycauset")
    assert not left[0].exists()
