"""Windowed walks of the stored-rows source (io::Pieces::cols, core/StoredRows.hpp): a piece that uses
only columns [j0, j1) of each of its stored rows has only those bytes read on the explicit route
(the slab LU's chunks: a factor's columns from the diagonal down, or down to it), the same values
as the mapping, and the slab routines on that route the same bits as in memory."""

import numpy as np
import pytest

import pycauset as pc
from pycauset import _ledger as L
from pycauset import _native as native

from tests.engine.test_explicit_reads import _Explicit

SECTOR = 4096


def _walk(a, starts, j0, j1, backward=False):
    return np.array(native._debug_window_walk(a, starts, j0, j1, backward))


def _expected(x, starts, j0, j1):
    return np.array([x[starts[p]:starts[p + 1], j0[p]:j1[p]].sum() for p in range(len(j0))])


@pytest.mark.parametrize("backward", [False, True])
def test_a_window_reads_only_its_runs(backward):
    """Rows of 256 KB, windows of a few KB to most of a row (and one empty): the values of the
    mapping, and the bytes read those of the windows' sectors (runs whose sectors do not touch
    are reads of their own; a window's sectors rounded out at both ends)."""
    rows, cols = 96, 32768  # float64: 256 KB a row, 24 MB
    x = np.random.default_rng(1).standard_normal((rows, cols))
    starts = list(range(0, rows + 1, 8))
    j0 = [(p * 997) % 20000 for p in range(len(starts) - 1)]
    j1 = [min(cols, a + 512 + p * 1500) for p, a in enumerate(j0)]
    j1[3] = j0[3]  # (an empty window: nothing read)
    with _Explicit():
        a = pc.matrix(x)
        before = native._explicit_reads_issued()
        m = L.measure(lambda: _walk(a, starts, j0, j1, backward), a=a)
        issued = native._explicit_reads_issued() - before
    assert np.allclose(m.result, _expected(x, starts, j0, j1), rtol=1e-12, atol=1e-9)
    want = 0
    for p in range(len(j0)):
        for r in range(starts[p], starts[p + 1]):
            if j1[p] > j0[p]:
                lo, hi = (r * cols + j0[p]) * 8, (r * cols + j1[p]) * 8
                want += (hi + SECTOR - 1) // SECTOR * SECTOR - lo // SECTOR * SECTOR
    assert issued > len(j0)  # (a read per run, not per piece)
    # (The file's data starts past its header: a run's sectors may be one more.)
    assert want <= m.of("a").read <= want + 2 * SECTOR * rows, (m.of("a").read, want)


def test_windows_close_together_are_one_read():
    """Rows of 8 KB, windows that leave out less than a sector between rows (the sectors of
    consecutive runs touch): a piece's runs one read, the values the same."""
    rows, cols = 4096, 1024  # 32 MB
    x = np.random.default_rng(2).standard_normal((rows, cols))
    starts = list(range(0, rows + 1, 256))
    j0 = [p * 20 for p in range(len(starts) - 1)]
    j1 = [cols - p * 20 for p in range(len(starts) - 1)]
    with _Explicit():
        a = pc.matrix(x)
        before = native._explicit_reads_issued()
        got = _walk(a, starts, j0, j1)
        issued = native._explicit_reads_issued() - before
    assert np.allclose(got, _expected(x, starts, j0, j1), rtol=1e-12, atol=1e-9)
    assert issued <= 2 * (len(starts) - 1), issued


@pytest.fixture
def small_slabs():
    previous = native._set_slab_bytes(300 * 1024)  # n = 300 float64: slabs of 128 columns, chunks of 64
    yield
    native._set_slab_bytes(previous)


@pytest.mark.parametrize("group", [1, 2])
@pytest.mark.parametrize("dtype", ["float64", "complex64"])
def test_slab_routines_on_the_explicit_route_same_bits(small_slabs, group, dtype):
    """lu_factor (with its fix-up of L), lu, solve (its folded forward pass), lu_solve both ways,
    inv, cholesky and cho_solve past one slab: their factors read by windowed explicit reads, the
    same bits as in memory."""
    rng = np.random.default_rng(3)
    n = 300
    a = rng.standard_normal((n, n)) + n * np.eye(n)
    b = rng.standard_normal((n, 70))
    if dtype == "complex64":
        a = a + 1j * rng.standard_normal((n, n))
        b = b + 1j * rng.standard_normal((n, 70))
    a, b = a.astype(dtype), b.astype(dtype)
    spd = (a @ a.conj().T + n * np.eye(n)).astype(dtype)

    def run():
        A, B, S = pc.matrix(a), pc.matrix(b), pc.matrix(spd)
        f = pc.lu_factor(A)
        c = pc.cho_factor(S, lower=True)
        out = [f[0], f[1], *pc.lu(A), pc.solve(A, B), pc.lu_solve(f, B), pc.lu_solve(f, B, trans=1),
               pc.inv(A), pc.cholesky(S), pc.cho_solve(c, B)]
        return [np.asarray(o) for o in out]

    previous = native._set_slab_group(group)
    try:
        ram = run()
        with _Explicit():
            before = native._explicit_reads_issued()
            disk = run()
            assert native._explicit_reads_issued() > before
    finally:
        native._set_slab_group(previous)
    for r, d in zip(ram, disk, strict=True):
        assert r.dtype == d.dtype and r.shape == d.shape
        assert np.array_equal(r.view(np.uint8), d.view(np.uint8))
