"""A write into a scaled view folds the view's factor into its storage; when that storage cannot be
made the view's own (the copy refused: no disk, no room), the view keeps its values (stress seed
302: `V = A.T; V *= 2` on a loaded file past the memory, then a write refused for disk, and V read
the file's old values)."""

import pycauset as pc

import numpy as np
import pytest


@pytest.fixture
def starve(tmp_path):
    """starve(): from then on (until starve.undo()) every new storage goes to a file, and no file can be made (the
    backing directory is a file)."""
    old_dir, previous = pc._storage_root(), None

    def go():
        nonlocal previous
        bad = tmp_path / "gone"
        bad.mkdir()
        pc.set_backing_dir(str(bad))
        bad.rmdir()
        bad.write_text("")
        previous = pc._native._set_thread_placement(0)  # every new storage above 0 bytes in a file

    def undo():
        nonlocal previous
        if previous is not None:
            pc._native._set_thread_placement(previous)
            previous = None
        pc.set_backing_dir(old_dir)

    go.undo = undo
    try:
        yield go
    finally:
        undo()


def test_refused_write_into_scaled_view_keeps_its_values(tmp_path, starve):
    p = tmp_path / "a.npy"
    np.save(p, np.ones((600, 600)))
    A = pc.load_npy(str(p))
    V = A.T
    V *= 2  # a factor on the view: A and V share the loaded file
    starve()
    with pytest.raises(Exception):
        V[0, 0:3] = 7  # the copy V needs cannot be made
    starve.undo()
    assert pc.to_numpy(V[1:2])[0, :3].tolist() == [2.0, 2.0, 2.0]
    assert pc.to_numpy(A[1:2])[0, :3].tolist() == [1.0, 1.0, 1.0]
