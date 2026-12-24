"""Small gathers run on the calling thread: a call with microseconds of work never hands a loop to
the thread pool (a worker wakes ~25-35 us after the hand-off). After PRs 587 and 597, a 64 x 64
dense flatten passed a.cols() as the work of each flat value (3.6 us to 47 us), and the symmetric
pieces route took any 32 rows of a band to the pool (S[p] 35 us to 117 us). Counted, not timed:
pycauset._native._pool_loops() is the number of loops handed to the pool's workers so far.
"""
import pycauset as pc

import numpy as np
import pytest


@pytest.fixture
def four_threads():
    before = pc.get_num_threads()
    pc.set_num_threads(4)
    yield
    pc.set_num_threads(before)


def _loops(f):
    f()  # (any one-time setup outside the count)
    k = pc._native._pool_loops()
    r = f()
    return pc._native._pool_loops() - k, r


@pytest.mark.parametrize("dtype", ["float64", "int8", "complex128"])
def test_small_gathers_do_not_wake_the_pool(four_threads, dtype):
    n = 64
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, n)).astype(dtype)
    D, S = pc.matrix(x), pc.symmetric(pc.matrix(x + x.T))
    p = rng.permutation(n)
    cases = {
        "D.flatten()": (lambda: D.flatten(), x.ravel()),
        "D[p]": (lambda: D[p], x[p]),
        "S[p]": (lambda: S[p], (x + x.T)[p]),
        "S.flatten()": (lambda: S.flatten(), (x + x.T).ravel()),
        "S[:, p]": (lambda: S[:, p], (x + x.T)[:, p]),
    }
    for name, (f, expect) in cases.items():
        loops, r = _loops(f)
        np.testing.assert_array_equal(np.asarray(r), expect, err_msg=name)
        assert loops == 0, f"{name} ({dtype}, {n} x {n}) handed {loops} loops to the pool"


def test_large_gathers_still_use_the_pool(four_threads):
    n = 1024
    x = np.random.default_rng(1).standard_normal((n, n))
    D, S = pc.matrix(x), pc.symmetric(pc.matrix(x + x.T))
    assert _loops(lambda: D.flatten())[0] > 0
    assert _loops(lambda: S.flatten())[0] > 0
