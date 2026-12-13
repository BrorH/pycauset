"""Causal sets in R1: sprinkling into the d-dimensional Minkowski diamond, the order methods,
synthetic orders, validation and persistence. Geometry is checked against an independent
NumPy statement of the Minkowski interval; orders against their definitions."""
from __future__ import annotations

import math

import pycauset as pc

import numpy as np
import pytest


def _minkowski_order(x: np.ndarray) -> np.ndarray:
    """u < v iff t_v > t_u and (t_v - t_u)^2 > |x_v - x_u|^2 (NumPy reference); in 2D its
    light-cone form, t - x and t + x both larger at v (rounded per point)."""
    if x.shape[1] == 2:
        return _lightcone_rows(x, slice(0, len(x)))
    dt = x[None, :, 0] - x[:, None, 0]
    dx2 = ((x[None, :, 1:] - x[:, None, 1:]) ** 2).sum(-1)
    return (dt > 0) & (dt * dt > dx2)


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_sprinkle_is_minkowski_in_every_dimension(d):
    """F-105: d > 2 used a coordinate-wise order on a cube (not Minkowski space)."""
    c = pc.causet(n=300, spacetime=pc.spacetime.MinkowskiDiamond(d), seed=11)
    x = c.coordinates()
    assert x.shape == (300, d)
    r = np.linalg.norm(x[:, 1:], axis=1)
    assert np.all(r < np.minimum(x[:, 0], 1 - x[:, 0]))  # inside the diamond
    assert np.all(np.diff(x[:, 0]) >= 0)  # time-labelled
    np.testing.assert_array_equal(np.asarray(c.C).astype(bool), np.triu(_minkowski_order(x), 1))


def _lightcone_rows(x: np.ndarray, rows: slice) -> np.ndarray:
    """The 2D relation for a block of rows: u = t - x and v = t + x both strictly larger."""
    u, v = x[:, 0] - x[:, 1], x[:, 0] + x[:, 1]
    return (u[None, :] > u[rows, None]) & (v[None, :] > v[rows, None])


def _minkowski_rows(x: np.ndarray, rows: slice) -> np.ndarray:
    """_minkowski_order for a block of rows (dx2 summed coordinate by coordinate, in order)."""
    if x.shape[1] == 2:
        return _lightcone_rows(x, rows)
    u = x[rows]
    dt = x[None, :, 0] - u[:, None, 0]
    dx2 = np.zeros_like(dt)
    for c in range(1, x.shape[1]):
        e = x[None, :, c] - u[:, None, c]
        dx2 += e * e
    return (dt > 0) & (dt * dt > dx2)


@pytest.mark.parametrize(("d", "n"), [(2, 8000), (3, 1500), (4, 1500), (5, 1500)])
@pytest.mark.parametrize("threads", [1, 4])
def test_sprinkle_kernel_matches_the_interval_bit_for_bit(d, n, threads):
    """The sprinkler computes 64 pairs a word (AVX2 where the CPU has it), writes
    packed rows, and runs rows across threads in rounds (n = 8000: two). Its bits are exactly
    the interval's, for every row length mod 64 and any thread count."""
    previous = pc.get_num_threads()
    try:
        pc.set_num_threads(threads)
        c = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(d), seed=3)
    finally:
        pc.set_num_threads(previous)
    x = c.coordinates()
    got = np.asarray(c.C).astype(bool)
    for r0 in range(0, n, 500):
        rows = slice(r0, min(n, r0 + 500))
        want = _minkowski_rows(x, rows) & (np.arange(n)[None, :] > np.arange(rows.start, rows.stop)[:, None])
        np.testing.assert_array_equal(got[rows], want)


@pytest.mark.timed
def test_sprinkle_releases_the_gil_and_stops_on_ctrl_c():
    """The sprinkle runs without the GIL (another thread keeps going) and polls Ctrl-C between
    rounds of rows, on the calling thread."""
    import _thread
    import threading
    import time

    ticks = []
    done = threading.Event()

    def count():
        while not done.is_set():
            ticks.append(1)
            time.sleep(0.001)

    t = threading.Thread(target=count)
    t.start()
    try:
        time.sleep(0.01)
        before = len(ticks)
        pc.causet(n=25000, spacetime=pc.spacetime.MinkowskiDiamond(5), seed=1)  # ~0.1 s on 4 cores
        during = len(ticks) - before
    finally:
        done.set()
        t.join()
    assert during >= 5  # with the GIL held: 0 or 1

    timer = threading.Timer(0.05, _thread.interrupt_main)
    timer.start()
    start = time.perf_counter()
    with pytest.raises(KeyboardInterrupt):
        pc.causet(n=60000, spacetime=pc.spacetime.MinkowskiDiamond(5), seed=1)
        time.sleep(5)  # finished before the interrupt: it lands here instead (and fails the time bound)
    timer.cancel()
    assert time.perf_counter() - start < 2.0


def test_sprinkle_is_seeded_and_a_valid_order():
    a = pc.causet(n=200, spacetime=pc.spacetime.MinkowskiDiamond(3), seed=5)
    b = pc.causet(n=200, spacetime=pc.spacetime.MinkowskiDiamond(3), seed=5)
    np.testing.assert_array_equal(np.asarray(a.C), np.asarray(b.C))
    assert type(a.C).__name__ == "TriangularMatrix" and a.C.dtype == "bool"
    a.validate()  # strict partial order


@pytest.mark.parametrize("d", [2, 3, 4])
def test_diamond_volume(d):
    ball = math.pi ** ((d - 1) / 2) / math.gamma((d - 1) / 2 + 1)
    assert pc.spacetime.MinkowskiDiamond(d).volume() == pytest.approx(2 * ball * 0.5**d / d)
    assert pc.spacetime.MinkowskiDiamond(2).volume() == pytest.approx(0.5)


def test_density_sprinkle_draws_a_poisson_count():
    st = pc.spacetime.MinkowskiDiamond(2)
    ns = [pc.causet(density=1000, spacetime=st, seed=s).n for s in range(20)]
    assert abs(np.mean(ns) - 500) < 30  # E[N] = rho * volume = 500


@pytest.mark.parametrize("d", [2, 3, 4])
def test_myrheim_meyer_recovers_the_dimension(d):
    c = pc.causet(n=2000, spacetime=pc.spacetime.MinkowskiDiamond(d), seed=3)
    assert abs(c.myrheim_meyer_dimension() - d) < 0.25


def test_order_methods_on_a_chain_and_an_antichain():
    chain = pc.synthetic.chain(6)
    assert list(chain.longest_chain()) == list(range(6))
    assert chain.is_chain(range(6)) and not chain.is_antichain([0, 1])
    assert int(chain.links().sum()) == 5
    assert list(chain.past(3)) == [0, 1, 2] and list(chain.future(3)) == [4, 5]
    assert list(chain.interval(1, 4)) == [2, 3]
    assert [list(layer) for layer in chain.layers()] == [[k] for k in range(6)]
    anti = pc.synthetic.antichain(5)
    assert len(anti.longest_chain()) == 1 and anti.is_antichain(range(5))
    assert anti.relation_fraction() == 0.0 and chain.relation_fraction() == 1.0


def test_links_and_layers_of_a_sprinkle_match_the_definitions():
    c = pc.causet(n=150, seed=8)
    C = np.asarray(c.C).astype(bool)
    Ci = C.astype(np.int64)
    np.testing.assert_array_equal(c.links(), C & ~((Ci @ Ci) > 0))
    height = len(c.longest_chain())
    assert height == len(c.layers())
    assert c.is_chain(c.longest_chain())


def _ranks_reference(C: np.ndarray) -> np.ndarray:
    """Longest chain ending at each element, any labelling (a topological order first)."""
    n = len(C)
    indeg = C.sum(0).astype(int)
    order, ready = [], [int(i) for i in np.flatnonzero(indeg == 0)]
    while ready:
        i = ready.pop()
        order.append(i)
        for j in np.flatnonzero(C[i]):
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(int(j))
    rank = np.ones(n, dtype=int)
    for i in order:
        succ = np.flatnonzero(C[i])
        rank[succ] = np.maximum(rank[succ], rank[i] + 1)
    return rank


def _old_longest_chain(C: np.ndarray) -> list[int]:
    """The Python loop longest_chain was (time-labelled matrices): its tie choices."""
    n = len(C)
    dp = np.ones(n, dtype=int)
    prev = np.full(n, -1)
    for i in range(n):
        preds = np.flatnonzero(C[:i, i])
        if preds.size:
            j = int(preds[dp[preds].argmax()])
            dp[i], prev[i] = 1 + dp[j], j
    i = int(dp.argmax())
    chain = [i]
    while prev[i] != -1:
        i = int(prev[i])
        chain.append(i)
    return chain[::-1]


@pytest.mark.parametrize(("d", "n"), [(2, 700), (4, 1500)])
def test_chain_ranks_and_layers_of_a_sprinkle_are_the_definitions(d, n):
    """longest_chain / layers run natively on the bits (they exported a dense NumPy
    copy and looped in Python), rows pushed on the pool; the old loop's chain is kept."""
    c = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(d), seed=4)
    C = np.asarray(c.C).astype(bool)
    rank = _ranks_reference(C)
    layers = c.layers()
    assert len(layers) == rank.max()
    for k, layer in enumerate(layers):
        np.testing.assert_array_equal(layer, np.flatnonzero(rank == k + 1))
    assert list(c.longest_chain()) == _old_longest_chain(C)


def test_an_order_in_another_labelling_is_refused():
    """A causal set is naturally labelled (the maintainer, 2026-12-11: relabelling is R2): an
    order with relations below the diagonal (the chain 2 < 1 < 0, a relabelled sprinkle, a
    cycle) is refused when it is made, with validate=False too."""
    M = np.zeros((3, 3), bool)
    M[2, 1] = M[2, 0] = M[1, 0] = True
    s = pc.causet(n=400, spacetime=pc.spacetime.MinkowskiDiamond(3), seed=9)
    C = np.asarray(s.C).astype(bool)
    p = np.random.default_rng(0).permutation(400)
    cycle = np.zeros((3, 3), bool)
    cycle[0, 1] = cycle[1, 2] = cycle[2, 0] = True
    for order in (M, C[np.ix_(p, p)], cycle):
        for validate in (True, False):
            with pytest.raises(ValueError, match="below the diagonal"):
                pc.causet(matrix=pc.matrix(order), validate=validate)


def test_synthetic_orders_are_valid():
    for c in (pc.synthetic.transitive_percolation(0.1, 60, seed=1), pc.synthetic.product_order([3, 4])):
        c.validate()


def test_validation_rejects_bad_orders():
    with pytest.warns(pc.PyCausetWarning, match="strict causal relation"):  # the diagonal is dropped
        assert pc.causet(n=2, matrix=pc.matrix(np.eye(2, dtype=bool))).relation_fraction() == 0.0
    with pytest.raises(ValueError, match="transitive"):
        bad = np.zeros((3, 3), dtype=bool)
        bad[0, 1] = bad[1, 2] = True  # 0 < 1 < 2 without 0 < 2
        pc.causet(n=3, matrix=pc.causal_matrix(bad))


def test_F107_validation_counts_paths_exactly():
    """256 two-step paths wrapped to 0 in the old uint8 product: an intransitive order passed."""
    n = 258
    bad = np.zeros((n, n), dtype=bool)
    bad[0, 1:257] = True
    bad[1:257, 257] = True  # 256 paths 0 -> k -> 257, but no 0 < 257
    with pytest.raises(ValueError, match="transitive"):
        pc.causet(n=n, matrix=pc.causal_matrix(bad))


def test_causet_save_load_round_trip(tmp_path):
    c = pc.causet(n=120, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=9)
    path = tmp_path / "c.pycauset"
    c.save(str(path))
    back = pc.CausalSet.load(str(path))
    assert back.n == 120 and back.spacetime.dimension() == 4
    np.testing.assert_array_equal(np.asarray(back.C), np.asarray(c.C))
    np.testing.assert_allclose(back.coordinates(), c.coordinates())
