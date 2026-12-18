"""The dominance cube (`pc.spacetime.KOrder(k)`, M7, #14): the conformance suite of a space
(documentation/internals/Order Layer.md, "Spaces") and route equality. Its sprinkles are random
k-orders."""
from __future__ import annotations

import pickle

import pycauset as pc
from pycauset.spacetime import KOrder

import numpy as np
import pytest

native = pc._native


def _pair_reference(P):
    return np.all(P[None, :, :] > P[:, None, :], axis=2)  # [i, j]: i precedes j


def _tied_points(k, n, seed):
    """Time-sorted points with many equal coordinates (ties: never related)."""
    rng = np.random.default_rng(seed)
    P = rng.integers(0, 6, (n, k)).astype(np.float64) / 6.0
    return P[np.argsort(P[:, 0], kind="stable")]


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("kind", ["sprinkled", "ties"])
def test_the_row_test_is_the_pair_test_in_both_directions(k, kind):
    space = native._DominanceCube(k)
    n = 300
    if kind == "sprinkled":
        P = np.array(native._make_coordinates(space, n, 7, list(range(n))), dtype=np.float64).reshape(n, k)
    else:
        P = _tied_points(k, n, k)
    ref = _pair_reference(P)
    for i in (0, 1, 63, 64, 150, n - 1):
        later = np.unpackbits(np.asarray(native._row_test(space, P, i, 0, n, True)).view(np.uint8),
                              bitorder="little")[:n].astype(bool)
        earlier = np.unpackbits(np.asarray(native._row_test(space, P, i, 0, n, False)).view(np.uint8),
                                bitorder="little")[:n].astype(bool)
        np.testing.assert_array_equal(earlier, ref[i, :])
        np.testing.assert_array_equal(later, ref[:, i])
    for i, j in [(0, 5), (3, 2), (10, 10)]:
        assert space.causality(P[i].tolist(), P[j].tolist()) == ref[i, j]


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_sprinkles_are_random_k_orders(k):
    c = KOrder(k).sprinkle(4000, seed=k)
    X = np.array(c.coordinates())
    assert X.shape == (4000, k) and np.all((X >= 0) & (X < 1))
    assert np.all(np.diff(X[:, 0]) >= 0)  # labelled by the first coordinate
    assert abs(X.mean() - 0.5) < 0.02
    # P(u precedes v) = 2^-k: the fraction of related pairs is 2^(1-k).
    assert abs(c.relation_fraction() - 2.0 ** (1 - k)) < 0.03


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("ties", [False, True])
def test_every_family_gives_the_same_values_on_points_and_on_stored_bits(k, ties):
    space = native._DominanceCube(k)
    n = 700
    if ties:
        P = _tied_points(k, n, 3)
    else:
        P = np.array(native._make_coordinates(space, n, 2, list(range(n))), dtype=np.float64).reshape(n, k)
    ref = np.triu(_pair_reference(P), 1)
    S = pc.causal_matrix(ref)
    E = native._EmbeddedPoints(space, np.ascontiguousarray(P))
    rng = np.random.default_rng(1)
    x = rng.standard_normal((n, 4))
    cases = [("product", dict(x=x[:, 0])), ("product", dict(x=x[:, 0], transposed=True)),
             ("closure", dict(x=x, sign=-1)), ("relation_count", {}), ("chain_ranks", {}),
             ("links", {}), ("materialise", {}), ("intervals", dict(x=(3, 2)))]
    for fam, kw in cases:
        a, b = native._order_family(S, fam, **kw), native._order_family(E, fam, **kw)
        if isinstance(a, tuple):
            np.testing.assert_array_equal(a[0], b[0], err_msg=fam)
            for la, lb in zip(a[1], b[1]):
                np.testing.assert_array_equal(la[0], lb[0], err_msg=fam)
                np.testing.assert_array_equal(la[1], lb[1], err_msg=fam)
        elif isinstance(a, int):
            assert a == b, fam
        else:
            np.testing.assert_array_equal(np.asarray(b), np.asarray(a), err_msg=fam)


def test_a_k_order_is_a_set_like_any_other(tmp_path):
    st = KOrder(2)
    c = st.sprinkle(1500, seed=9)
    x = pc.vector(np.linspace(-1, 1, 1500))
    before = pc.set_order_route("bits")
    try:  # the same points, answered from their stored bits
        r = st.sprinkle(1500, seed=9)
        r_x, r_layer, r_C = np.asarray(r.C @ x), r.layers()[0].tolist(), np.asarray(r.C)
    finally:
        pc.set_order_route(before)
    assert c.C._pending
    np.testing.assert_array_equal(np.asarray(c.C @ x), r_x)
    assert c.layers()[0].tolist() == r_layer
    assert c.C._pending  # 2D: the dominance sweeps
    assert 1.8 < c.myrheim_meyer_dimension() < 2.2
    path = tmp_path / "k.pycauset"
    pc.save(c, path)
    d = pc.load(path)
    assert d.spacetime == st and d.seed == 9
    np.testing.assert_array_equal(np.asarray(d.C), r_C)
    assert pickle.loads(pickle.dumps(st)) == st and st != KOrder(3) and hash(st) == hash(KOrder(2))
    assert st.is_causal([0.1, 0.2], [0.3, 0.4]) and not st.is_causal([0.1, 0.5], [0.3, 0.4])
    with pytest.raises(ValueError):
        KOrder(0)
    with pytest.raises(TypeError):
        KOrder(2.5)
