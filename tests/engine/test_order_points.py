"""Embedded points, the order layer's points representation (src/order/EmbeddedPoints.cpp; M3, #10).

Two parts (documentation/internals/Order Layer.md, "Spaces" and "Testing"):

* The space conformance suite, for the Minkowski diamond in d = 2..5. The row test must equal the
  pair test bit for bit, in both directions, on random pairs and on pairs near the light cone. The
  time key must hold (u before v implies t_u < t_v). Sampling must be uniform in the diamond.
* Route equality. Every family over embedded points must give exactly what it gives over the
  stored bits of a sprinkle of the same points. That is the same integers and the same exactly
  summed floats, with any thread count. The points route makes rows on demand and always takes
  the row pass; the stored route takes the serial loop, byte tables or row pass by size. So this
  also crosses the routes.
"""
from __future__ import annotations

import math
import warnings

import pycauset as pc
from pycauset.causet import _stream_seed

import numpy as np
import pytest

native = pc._native


def _space(d):
    return native._MinkowskiDiamond(d)


def _points(space, n, seed):
    """The points of `MinkowskiDiamond(d).sprinkle(n, seed=seed)`."""
    st = pc.spacetime.MinkowskiDiamond(space.dimension())
    pts = np.asarray(native._sprinkle_points(space, n, _stream_seed(seed, n, st)).coordinates)
    return np.array(pts, dtype=np.float64).reshape(n, space.dimension())


def _row_reference(space, pts, i, j0, j1, later):
    """The pair test, one pair at a time, packed as the row test packs it."""
    words = np.zeros((j1 - j0 + 63) // 64, dtype=np.uint64)
    u = list(pts[i])
    for k in range(j1 - j0):
        v = list(pts[j0 + k])
        if space.causality(v, u) if later else space.causality(u, v):
            words[k // 64] |= np.uint64(1) << np.uint64(k % 64)
    return words


def _near_null(d, n, seed):
    """Points near each other's light cones: pairs on, just inside and just outside the cone (one
    ulp of the spatial step either way), ties in time, and a few far-apart points, sorted by time."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        u = np.empty(d)
        u[0] = rng.uniform(0.2, 0.4)
        u[1:] = rng.uniform(-0.05, 0.05, d - 1)
        dt = rng.uniform(1e-3, 0.2)
        direction = rng.standard_normal(d - 1)
        direction /= np.linalg.norm(direction)
        for scale in (1.0, np.nextafter(1.0, 0.0), np.nextafter(1.0, 2.0)):
            v = np.empty(d)
            v[0] = u[0] + dt
            v[1:] = u[1:] + direction * dt * scale
            out += [u.copy(), v]
        w = u.copy()
        w[1:] += rng.uniform(-0.01, 0.01, d - 1)  # a tie in time
        out.append(w)
    pts = np.array(out[:n])
    return pts[np.argsort(pts[:, 0], kind="stable")]


# ---- the space conformance suite -------------------------------------------------------------------


@pytest.mark.parametrize("d", [2, 3, 4, 5])
@pytest.mark.parametrize("kind", ["sprinkled", "near_null"])
def test_the_row_test_is_the_pair_test_bit_for_bit_in_both_directions(d, kind):
    space = _space(d)
    n = 300
    pts = _points(space, n, 5) if kind == "sprinkled" else _near_null(d, n, 5)
    rng = np.random.default_rng(d)
    cases = [(0, 0, n), (n - 1, 0, n), (5, 6, n), (100, 37, 37), (100, 0, 1), (200, 0, 129)]
    cases += [(int(i), int(min(a, b)), int(max(a, b))) for i, a, b in rng.integers(0, n, (40, 3))]
    for i, j0, j1 in cases:
        for later in (False, True):
            got = native._row_test(space, pts, i, j0, j1, later)
            want = _row_reference(space, pts, i, j0, j1, later)
            np.testing.assert_array_equal(got, want, err_msg=f"{i} {j0} {j1} {later}")


@pytest.mark.parametrize("d", [2, 3, 4, 5])
@pytest.mark.parametrize("kind", ["sprinkled", "near_null"])
def test_any_precedes_is_the_pair_test(d, kind):
    # The space's list test (the links' probe): some point of points[p0:p1] precedes v, exactly
    # as causality() says, for ranges of every length around the eight-point blocks.
    space = _space(d)
    n = 200
    pts = _points(space, n, 6) if kind == "sprinkled" else _near_null(d, n, 6)
    rng = np.random.default_rng(d + 10)
    for _ in range(300):
        j = int(rng.integers(0, n))
        p0 = int(rng.integers(0, n))
        p1 = min(n, p0 + int(rng.choice([0, 1, 7, 8, 9, 16, 17, 40, n])))
        want = any(space.causality(list(pts[k]), list(pts[j])) for k in range(p0, p1))
        assert native._any_precedes(space, pts, p0, p1, pts[j]) == want, (j, p0, p1)


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_near_null_pairs_are_decided_both_ways(d):
    # The suite's near-null points hold related and unrelated pairs at the cone's edge (|dx| / dt
    # within 1e-12 of 1), else the test above would not be probing the edge.
    space = _space(d)
    pts = _near_null(d, 120, 7)
    seen = set()
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dt = pts[j][0] - pts[i][0]
            if dt > 0 and abs(np.linalg.norm(pts[j][1:] - pts[i][1:]) / dt - 1) < 1e-12:
                seen.add(space.causality(list(pts[i]), list(pts[j])))
    assert seen == {True, False}


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_the_time_key_holds(d):
    # u before v implies t_u < t_v (so natural labelling is a sort by time, and only pairs i < j
    # are tested), on sprinkled and near-null pairs.
    space = _space(d)
    for pts in (_points(space, 200, 2), _near_null(d, 200, 2)):
        for i in range(0, len(pts), 7):
            for j in range(len(pts)):
                if space.causality(list(pts[i]), list(pts[j])):
                    assert pts[i][0] < pts[j][0]


@pytest.mark.parametrize("d", [2, 3, 4])
def test_sampling_is_uniform_in_the_diamond(d):
    # Fixed seed. Every point lies in the diamond; the time marginal of the diamond is
    # proportional to min(t, 1 - t)^(d - 1), so E[t] = 1/2 and P(t < 1/2) = 1/2, and the spatial
    # coordinates are symmetric. Bounds of 5 standard errors.
    space = _space(d)
    n = 20000
    pts = _points(space, n, 11)
    t, x = pts[:, 0], pts[:, 1:]
    r = np.linalg.norm(x, axis=1)
    assert np.all(r < np.minimum(t, 1 - t))
    se = 0.5 / math.sqrt(n)
    assert abs(np.mean(t < 0.5) - 0.5) < 5 * se
    assert np.all(np.abs(np.mean(x, axis=0)) < 5 * np.std(x, axis=0) / math.sqrt(n))
    # The radial law in d = 2: |x| < min(t, 1 - t), the density uniform in (t, x), so
    # P(|x| < h) for the diamond is 1 - (1 - 2h)^2 at h <= 1/2.
    if d == 2:
        h = 0.2
        assert abs(np.mean(r < h) - (1 - (1 - 2 * h) ** 2)) < 5 * se


# ---- route equality: embedded points against stored bits ------------------------------------------


def _both(d, n, seed):
    """The stored bits of a sprinkle (written out from its points, then copied) and the same
    points as embedded points."""
    space = _space(d)
    pts = _points(space, n, seed)
    with warnings.catch_warnings():  # a wide set's bits pass the build notice's size
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
        bits = pc.spacetime.MinkowskiDiamond(d).sprinkle(n, seed=seed).C.copy()
    return bits, native._EmbeddedPoints(space, pts)


def _family_cases(n, rng):
    x = rng.standard_normal((n, 16))
    x[::5] *= 2.0**30  # a spread of magnitudes: double sums in different orders differ
    yield "product", dict(x=x[:, 0])
    yield "product", dict(x=x[:, 0], transposed=True)
    yield "product", dict(x=x[:, :8], transposed=True)
    yield "product", dict(x=x[:, :4], one_digit=True)
    for w in (1, 4, 16):
        yield "closure", dict(x=x[:, :w], sign=-1)
        yield "closure", dict(x=x[:, :w], sign=1, one_digit=True)
    yield "product_int", dict(x=rng.integers(-(2**40), 2**40, n))
    yield "product_int", dict(x=rng.integers(-(2**40), 2**40, n), transposed=True)
    yield "count_product", dict(x=rng.random(n) < 0.5)
    yield "count_product", dict(x=rng.random(n) < 0.5, transposed=True)
    yield "relation_count", {}
    yield "chain_ranks", {}
    yield "links", {}
    yield "materialise", {}


@pytest.mark.parametrize("d", [2, 4])
@pytest.mark.parametrize("n", [0, 1, 2, 63, 64, 65, 700, 2500])
def test_every_family_gives_the_same_values_on_points_and_on_stored_bits(d, n):
    C, P = _both(d, n, 13)
    assert len(P) == n
    for fam, kw in _family_cases(n, np.random.default_rng(n)):
        a = native._order_family(C, fam, **kw)
        b = native._order_family(P, fam, **kw)
        if isinstance(a, int):
            assert a == b, fam
        else:
            np.testing.assert_array_equal(np.asarray(b), np.asarray(a), err_msg=f"{fam} {kw.keys()}")


@pytest.mark.parametrize("threads", [1, 3, None])
def test_the_points_route_does_not_depend_on_the_thread_count(threads):
    C, P = _both(3, 1500, 4)
    x = np.random.default_rng(4).standard_normal((1500, 8))
    before = pc.get_num_threads()
    try:
        if threads:
            pc.set_num_threads(threads)
        for fam, kw in [("closure", dict(x=x, sign=-1)), ("chain_ranks", {}), ("relation_count", {}), ("links", {})]:
            np.testing.assert_array_equal(np.asarray(native._order_family(P, fam, **kw)),
                                          np.asarray(native._order_family(C, fam, **kw)))
    finally:
        pc.set_num_threads(before)


def test_a_wide_set_takes_the_row_pass_on_both_and_agrees():
    # From 32768 columns the stored route's products take the row pass too (kRowPassCols): the two
    # representations meet on the same route, with blocks of rows of different sizes.
    C, P = _both(2, 33000, 6)
    x = np.random.default_rng(6).standard_normal((33000, 4))
    for kw in (dict(x=x, sign=-1), dict(x=x, sign=-1, one_digit=True)):
        want = native._order_family(C, "closure", **kw)
        np.testing.assert_array_equal(native._order_family(P, "closure", **kw), want)
    assert native._order_family(P, "relation_count") == native._order_family(C, "relation_count")


def test_the_pair_test_is_the_stored_bit():
    C, P = _both(4, 200, 9)
    for i in range(0, 200, 3):
        for j in range(200):
            assert P.pair(i, j) == (i < j and bool(C[i, j]))


def test_points_out_of_time_order_are_refused():
    space = _space(2)
    pts = _points(space, 50, 1)[::-1].copy()
    with pytest.raises(ValueError, match="natural labelling"):
        native._EmbeddedPoints(space, pts)
    bad = _points(space, 50, 1)
    bad[10, 0] = np.nan
    with pytest.raises(ValueError, match="natural labelling"):
        native._EmbeddedPoints(space, bad)
    with pytest.raises(ValueError, match="n x 2"):
        native._EmbeddedPoints(space, np.zeros((5, 3)))


# ---- the 2D dominance chart: exact shortcuts --------------------------------------------------------


def _stored_from_pair_test(space, pts):
    """Stored bits of arbitrary sorted 2D points, made by the pair test's arithmetic in NumPy (dt =
    t_j - t_i, dx = x_j - x_i, related iff dt > 0 and dt * dt > 0.0 + dx * dx: causality() for d = 2,
    elementwise, no fused multiply-add), checked against causality() itself on a sample."""
    t, x = pts[:, 0], pts[:, 1]
    dt = t[None, :] - t[:, None]
    dx = x[None, :] - x[:, None]
    dense = (dt > 0) & (dt * dt > 0.0 + dx * dx)
    rng = np.random.default_rng(0)
    for i, j in rng.integers(0, len(pts), (300, 2)):
        assert dense[i, j] == space.causality(list(pts[i]), list(pts[j]))
    return pc.causal_matrix(dense)


def _lattice(n, seed):
    """Points of a coarse dyadic lattice among random ones: many pairs exactly on the light cone
    (t_j - t_i = |x_j - x_i|), ties in t, a and b, some points repeated."""
    rng = np.random.default_rng(seed)
    m = n // 10
    t = np.concatenate([rng.integers(0, 16, m) / 16.0, rng.uniform(0, 1, n - m)])
    x = np.concatenate([rng.integers(-8, 9, m) / 16.0, rng.uniform(-0.5, 0.5, n - m)])
    pts = np.stack([t, x], axis=1)
    return pts[np.argsort(pts[:, 0], kind="stable")]


def _route(fn):
    """fn() and the order layer's route entries of the kernel log."""
    native._debug_kernel_log_start()
    out = fn()
    return out, sorted({k for k in native._debug_kernel_log_stop() if k.startswith("order.")})


LINKS_DIFFER = "order.rows: the chart's order differs near the cone"


def _scaled(pts, s):
    return pts * s


@pytest.mark.parametrize(
    ("kind", "route"),
    [("near_null", "order.sweep"), ("lattice", "order.sweep"), ("tiny", "order.rows: near-cone pairs"),
     ("huge", "order.sweep"), ("sprinkled_shifted", "order.sweep"), ("all_null", "order.rows: near-cone pairs")],
)
def test_the_chart_routes_give_the_pair_tests_values_on_hard_points(kind, route):
    # Points that put many pairs at the chart's margin: on the cone exactly (a lattice among random
    # points), within an ulp of it (near_null), at magnitudes where the margin is set by underflow
    # (tiny: every pair is within the margin) or close to the chart's limit (huge), away from the
    # origin (a sprinkle shifted by 10^6: the margin is 64 ulps of 10^6), and the whole set on a
    # lattice (all_null). Every family with the chart equals the stored bits; the sweep runs where
    # few pairs are near the cone, and the rows where most are (the same values).
    space = _space(2)
    if kind == "near_null":
        pts = _near_null(2, 300, 3)
    elif kind == "lattice":
        pts = _lattice(1500, 3)
    elif kind == "tiny":
        pts = _scaled(_near_null(2, 200, 4), 2.0**-1000)
    elif kind == "huge":
        pts = _scaled(_near_null(2, 200, 5), 2.0**390)
    elif kind == "all_null":
        rng = np.random.default_rng(8)
        pts = np.stack([rng.integers(0, 16, 3000) / 16.0, rng.integers(-8, 9, 3000) / 16.0], axis=1)
        pts = pts[np.argsort(pts[:, 0], kind="stable")]
    else:
        pts = _points(space, 300, 6) + np.array([1e6, -3e5])
    P = native._EmbeddedPoints(space, pts)
    assert P.has_chart
    C = _stored_from_pair_test(space, pts)
    n = len(pts)
    for fam, kw in _family_cases(n, np.random.default_rng(1)):
        if fam == "materialise":
            continue  # no chart shortcut (the rows)
        got, log = _route(lambda fam=fam, kw=kw: native._order_family(P, fam, **kw))
        # The links' sweep also needs the chart's own order to be the pair test's near the cone:
        # points within an ulp of the cone (near_null, and huge, scaled from them) take the rows.
        # Where the chart declines the links, they come from the probe (the walk over points).
        want = [LINKS_DIFFER if fam == "links" and kind in ("near_null", "huge") else route]
        if fam == "links" and want[0] != "order.sweep":
            want.append("order.links: probe")
        assert sorted(log) == sorted(want), (fam, log)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(native._order_family(C, fam, **kw)),
                                      err_msg=f"{kind} {fam}")


def test_beyond_the_charts_range_there_is_no_chart():
    space = _space(2)
    pts = _scaled(_near_null(2, 50, 5), 2.0**420)
    assert not native._EmbeddedPoints(space, pts).has_chart
    assert not native._EmbeddedPoints(_space(3), _near_null(3, 50, 5)).has_chart


@pytest.mark.parametrize("n", [1000, 20000])
def test_the_chart_and_the_rows_agree_on_a_sprinkle(n):
    space = _space(2)
    pts = _points(space, n, 21)
    P, R = native._EmbeddedPoints(space, pts), native._EmbeddedPoints(space, pts, chart=False)
    x = np.random.default_rng(2).standard_normal((n, 8))
    for fam, kw in [("product", dict(x=x[:, 0])), ("product", dict(x=x, transposed=True)),
                    ("closure", dict(x=x, sign=-1, one_digit=True)), ("relation_count", {}),
                    ("count_product", dict(x=x[:, 1] > 0, transposed=True)), ("chain_ranks", {}), ("links", {})]:
        np.testing.assert_array_equal(np.asarray(native._order_family(P, fam, **kw)),
                                      np.asarray(native._order_family(R, fam, **kw)), err_msg=fam)


def test_the_links_sweep_does_not_depend_on_the_thread_count():
    # The sweep runs in slabs of the elements by a, one per thread from 2^14 elements a slab.
    space = _space(2)
    pts = _points(space, 70000, 5)
    before = pc.get_num_threads()
    got = []
    try:
        for threads in (1, 3, before):
            pc.set_num_threads(threads)
            out, log = _route(lambda: native._order_family(native._EmbeddedPoints(space, pts), "links"))
            assert log == ["order.sweep"]
            got.append(np.asarray(out))
    finally:
        pc.set_num_threads(before)
    for g in got[1:]:
        np.testing.assert_array_equal(g, got[0])


@pytest.mark.parametrize("m", [3, 40000, None])
def test_the_links_sweep_on_a_dominance_square_with_ties(m):
    # KOrder(2)'s points (the cube's chart, delta = 0) on a grid of m values a coordinate: ties in a
    # and b relate nothing. A coarse grid puts most pairs in the windows (the probe); a fine one has
    # a hundred ties (the sweep's path for ties); continuous values (None) its path without.
    cube = native._DominanceCube(2)
    rng = np.random.default_rng(7)
    pts = rng.random((3000, 2)) if m is None else rng.integers(0, m, (3000, 2)) / m
    pts = pts[np.argsort(pts[:, 0], kind="stable")]
    dense = (pts[None, :, 0] > pts[:, None, 0]) & (pts[None, :, 1] > pts[:, None, 1])
    got, log = _route(lambda: native._order_family(native._EmbeddedPoints(cube, pts), "links"))
    assert sorted(log) == (["order.links: probe", "order.rows: near-cone pairs"] if m == 3 else ["order.sweep"])
    np.testing.assert_array_equal(np.asarray(got), np.asarray(native._order_family(pc.causal_matrix(dense), "links")))


def test_a_2d_sprinkles_links_come_from_the_sweep_without_its_bits():
    # The public call: the links of a 2D sprinkle never build the causal matrix's bits (the sweep
    # needs none); forcing the bits gives the same links.
    st = pc.spacetime.MinkowskiDiamond(2)
    c = st.sprinkle(5000, seed=3)
    native._debug_kernel_log_start()
    L = np.asarray(c.links())
    assert "order.sweep" in native._debug_kernel_log_stop()
    assert c.C._pending
    before = pc.set_order_route("bits")
    try:
        want = np.asarray(st.sprinkle(5000, seed=3).links())
    finally:
        pc.set_order_route(before)
    np.testing.assert_array_equal(L, want)


@pytest.mark.parametrize("d", [3, 4, 5])
def test_links_of_near_null_points_are_the_stored_bits_links(d):
    # The probe's walk (points without a chart) against the walk over the stored bits of the same
    # points, on points at the cone's edge.
    space = _space(d)
    pts = _near_null(d, 600, 11)
    P = native._EmbeddedPoints(space, pts)
    bits = pc.causal_matrix(_dense_of(P))
    np.testing.assert_array_equal(np.asarray(native._order_family(P, "links")),
                                  np.asarray(native._order_family(bits, "links")))


def _dense_of(P):
    n = len(P)
    return np.array([[bool(P.pair(i, j)) for j in range(n)] for i in range(n)])


def test_a_large_4d_sprinkles_links_are_probed_without_its_bits():
    # From 2^16 elements the planner takes the probe over building the bits (n^2 / 16 bytes): the
    # public call leaves the causal matrix pending, and a smaller set's bits route agrees.
    st = pc.spacetime.MinkowskiDiamond(4)
    c = st.sprinkle(1 << 16, seed=8)
    native._debug_kernel_log_start()
    L = c.links()
    assert "order.links: probe" in native._debug_kernel_log_stop()
    assert c.C._pending
    assert int(pc.sum(L)) > 0


def test_a_4d_sprinkles_probed_links_are_its_bits_links():
    st = pc.spacetime.MinkowskiDiamond(4)
    before = pc.set_order_route("points")
    try:
        c = st.sprinkle(3000, seed=9)
        native._debug_kernel_log_start()
        L = np.asarray(c.links())
        assert "order.links: probe" in native._debug_kernel_log_stop()
        assert c.C._pending
        pc.set_order_route("bits")
        want = np.asarray(st.sprinkle(3000, seed=9).links())
    finally:
        pc.set_order_route(before)
    np.testing.assert_array_equal(L, want)


def test_materialised_points_are_the_sprinkles_stored_bits_word_for_word():
    # The materialise family writes a relation out as stored bits: points give exactly the words a
    # sprinkle of the same points stores (padding included), for wide sets and any thread count,
    # and those bits are the interval's (rows checked against NumPy).
    for d, n in [(2, 33000), (4, 5000)]:
        C, P = _both(d, n, 17)
        x = np.asarray(P.coordinates)
        for i in (0, 1, 63, 64, n // 2, n - 65, n - 1):
            dt = x[:, 0] - x[i, 0]
            dx2 = ((x[:, 1:] - x[i, 1:]) ** 2).sum(-1)
            want = (dt > 0) & (dt * dt > dx2) & (np.arange(n) > i)
            np.testing.assert_array_equal(np.asarray(C[i, :]).astype(bool), want, err_msg=f"d={d} row {i}")
        before = pc.get_num_threads()
        try:
            for threads in (1, before):
                pc.set_num_threads(threads)
                want = native._order_family(C, "materialise")
                np.testing.assert_array_equal(native._order_family(P, "materialise"), want)
        finally:
            pc.set_num_threads(before)
