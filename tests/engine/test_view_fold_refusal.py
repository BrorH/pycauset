"""A write into a scaled view folds the view's factor into its storage; when that storage cannot be
made the view's own (the copy refused: no disk, no room), the view keeps its values (stress seed
302: `V = A.T; V *= 2` on a loaded file past the memory, then a write refused for disk, and V read
the file's old values)."""
import os

import numpy as np
import pytest

import pycauset as pc


@pytest.fixture
def no_new_files(tmp_path):
    """Every new storage goes to a file, and no file can be made (the backing directory is a file)."""
    old_dir = pc._storage_root()
    bad = tmp_path / "gone"
    bad.mkdir()
    pc.set_backing_dir(str(bad))
    bad.rmdir()
    bad.write_text("")
    rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    pc.set_memory_limit(rss + (8 << 20))
    try:
        yield
    finally:
        pc.set_memory_limit(None)
        pc.set_backing_dir(old_dir)


@pytest.mark.skipif(not os.path.exists("/proc/self/statm"), reason="reads /proc")
def test_refused_write_into_scaled_view_keeps_its_values(tmp_path, no_new_files):
    p = tmp_path / "a.npy"
    np.save(p, np.ones((3000, 3000)))
    A = pc.load_npy(str(p))
    V = A.T
    V *= 2  # a factor on the view: A and V share the loaded file
    with pytest.raises(Exception):
        V[0, 0:3] = 7  # the copy V needs cannot be made
    pc.set_memory_limit(None)
    assert pc.to_numpy(V[1:2])[0, :3].tolist() == [2.0, 2.0, 2.0]
    assert pc.to_numpy(A[1:2])[0, :3].tolist() == [1.0, 1.0, 1.0]
