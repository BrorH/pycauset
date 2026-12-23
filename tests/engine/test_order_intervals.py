"""The intervals family (src/order/families/Intervals.cpp; M5, #12): the size of every related
pair's interval, as abundances N_k and layer relations L_k, against a NumPy reference (C @ C on the
relation) and equal on every representation (stored bits, stored points, edges)."""
from __future__ import annotations

import pycauset as pc
from pycauset.causet import _stream_seed
from pycauset.spacetime import MinkowskiDiamond

import numpy as np
import pytest

native = pc._native


def _reference(C):
    C = np.asarray(C).astype(np.int64)
    S = C @ C
    n = C.shape[0]
    counts = np.bincount(S[C == 1], minlength=max(n - 1, 1)).astype(np.int64)
    return counts, S


def _lists(dense):
    n = dense.shape[0]
    ptr, cols = [0], []
    for i in range(n):
        cols.extend((np.flatnonzero(dense[i, i + 1:]) + i + 1).tolist())
        ptr.append(len(cols))
    return np.array(ptr, dtype=np.int64), np.array(cols, dtype=np.int64)


def _points(d, n, seed):
    space = native._MinkowskiDiamond(d)
    stream = _stream_seed(seed, n, pc.spacetime.MinkowskiDiamond(d))  # st.sprinkle(n, seed=seed)'s points
    pts = np.asarray(native._sprinkle_points(space, n, stream).coordinates).reshape(n, d)
    return native._EmbeddedPoints(space, pts)


@pytest.mark.parametrize("d", [2, 3, 4])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 63, 64, 65, 130, 400])
def test_the_abundances_and_layers_are_the_reference_on_every_representation(d, n):
    st = MinkowskiDiamond(d)
    bits = st.sprinkle(n, seed=n + d).C.copy()  # the sprinkle's stored bits
    C = np.asarray(bits) if n else np.zeros((0, 0), dtype=bool)
    ref, S = _reference(C) if n else (np.zeros(1, dtype=np.int64), None)
    edges = native._Edges(n, *_lists(C)) if n else native._Edges(0, np.zeros(1), np.zeros(0))
    reps = {"bits": bits, "points": _points(d, n, n + d), "edges": edges}
    for kmax, layers in [(10**9, 0), (0, 1), (2, 3), (5, 2)]:
        got = {k: native._order_family(r, "intervals", x=(kmax, layers)) for k, r in reps.items()}
        top = min(kmax, max(n - 2, 0))
        for name, (counts, lists) in got.items():
            np.testing.assert_array_equal(counts, ref[: top + 1], err_msg=f"{name} kmax={kmax}")
            assert len(lists) == layers
            for k, (ptr, cols) in enumerate(lists):
                want = _lists((C == 1) & (S == k)) if n else (np.zeros(1), np.zeros(0))
                np.testing.assert_array_equal(ptr, want[0], err_msg=f"{name} layer {k}")
                np.testing.assert_array_equal(cols, want[1], err_msg=f"{name} layer {k}")


def test_a_matrix_built_set_and_its_public_calls():
    rng = np.random.default_rng(3)
    n = 120
    # a random order: the transitive closure of a random DAG
    A = np.triu(rng.random((n, n)) < 0.03, 1)
    C = A.copy()
    for k in range(n):
        C |= np.outer(C[:, k], C[k, :])
    c = pc.causet(C)
    ref, S = _reference(C)
    np.testing.assert_array_equal(c.interval_abundances(), ref[: n - 1])
    np.testing.assert_array_equal(c.interval_abundances(3), ref[:4])
    np.testing.assert_array_equal(c.interval_abundances(10**6), ref[: n - 1])
    layers = c.interval_layers(3)
    assert len(layers) == 3
    for k, Lk in enumerate(layers):
        assert native._edges_lists(Lk) is not None  # (until something reads its bits)
        np.testing.assert_array_equal(np.asarray(Lk), (C == 1) & (S == k))
    np.testing.assert_array_equal(np.asarray(layers[0]), np.asarray(c.L))
    assert c.interval_layers(0) == []
    with pytest.raises(ValueError):
        c.interval_abundances(-1)
    with pytest.raises(ValueError):
        c.interval_layers(-2)


def test_tiny_sets():
    for n in (0, 1, 2, 3):
        c = MinkowskiDiamond(2).sprinkle(n, seed=4)
        ab = c.interval_abundances()
        assert ab.dtype == np.int64 and len(ab) == max(n - 2, 0) + 1
        assert int(ab.sum()) == (int(pc.sum(c.C)) if n else 0)
        assert len(c.interval_layers(4)) == 4


def test_a_sprinkle_counts_from_the_bits_it_builds_as_planned():
    c = MinkowskiDiamond(4).sprinkle(1200, seed=9)
    r = pc.causet(MinkowskiDiamond(4).sprinkle(1200, seed=9).C.copy())  # its order as stored bits
    a = c.interval_abundances(4)  # (the bits fit the room: tests/engine/conftest.py's _order_room)
    assert not c.C._pending  # rows and columns on demand: the bits were built first (planned)
    np.testing.assert_array_equal(a, r.interval_abundances(4))
    hits = native._derived_cache_stats()[0]
    np.testing.assert_array_equal(c.interval_abundances(4), a)
    assert native._derived_cache_stats()[0] > hits


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("n", [65, 129, 700])
def test_a_small_bound_on_a_dense_order_walks_the_futures_with_the_same_counts(d, n):
    """Catalog 640: a small kmax on a dense order takes the futures walk (kmax + 1 bit planes;
    every related pair was read whatever kmax: 2D n = 150,000 46 s for the link count). Every
    bound up to 15, with its layers, is the reference."""
    bits = MinkowskiDiamond(d).sprinkle(n, seed=n * d).C.copy()
    C = np.asarray(bits)
    ref, S = _reference(C)
    for kmax in range(16):
        layers = min(kmax + 1, 4)
        counts, lists = native._order_family(bits, "intervals", x=(kmax, layers))
        np.testing.assert_array_equal(counts, ref[: kmax + 1], err_msg=f"kmax={kmax}")
        for k, (ptr, cols) in enumerate(lists):
            want = _lists((C == 1) & (S == k))
            np.testing.assert_array_equal(ptr, want[0], err_msg=f"kmax={kmax} layer {k}")
            np.testing.assert_array_equal(cols, want[1], err_msg=f"kmax={kmax} layer {k}")


def test_a_small_bound_on_a_relation_that_is_not_transitive_raises():
    """The futures walk counts only on a transitive relation (the counted elements' futures lie
    in i's); a relation with i -> k -> j and no i -> j raises, as the links walk does."""
    bits = MinkowskiDiamond(2).sprinkle(300, seed=7).C.copy()
    C = np.asarray(bits)
    i, j = next((i, j) for i, j in zip(*np.nonzero(C)) if j - i > 2 and (C[i, i + 1:j] & C[i + 1:j, j]).any())
    bits[int(i), int(j)] = False
    with pytest.raises(ValueError, match="not transitive"):
        native._order_family(bits, "intervals", x=(0, 1))
