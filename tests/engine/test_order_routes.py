"""Forced routes for sets of stored points (`pc.set_order_route`) and the decisions in the IO
trace: every route gives the same values, bit for bit (Order Layer.md, principle 6)."""
import warnings

import pycauset as pc
from pycauset._internal.context import native
from pycauset.spacetime import MinkowskiDiamond

import numpy as np
import pytest

ROUTES = ("auto", "points", "points-rows", "bits")
requires_lazy = pytest.mark.skipif(not native._get_lazy(), reason="closures are written out with PYCAUSET_LAZY=0")


@pytest.fixture(autouse=True)
def _restore():
    before = pc.set_order_route("auto")
    trace = pc.set_io_trace(True)
    yield
    pc.set_order_route(before)
    pc.set_io_trace(trace)


def _order_entries():
    return {k for k in pc.last_io_trace()["kernels"] if k.startswith("order.")}


def _answers(c):
    n = c.n
    x = pc.vector(np.linspace(-1.0, 2.0, n))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
        return {
            "Cx": np.asarray(pc.matmul(c.C, x)),
            "CTx": np.asarray(pc.matmul(c.C.T, x)),
            "sum": int(pc.sum(c.C)),
            "links": int(pc.sum(c.links())),
            "layers": [list(map(int, layer)) for layer in c.layers()],
            "chain": list(c.longest_chain()),
            "past": c.past(n // 2),
            "future": c.future(n // 3),
        }


@pytest.mark.parametrize("d", [2, 3, 4])
def test_every_route_gives_the_same_values(d):
    ref = None
    for route in ROUTES:
        pc.set_order_route(route)
        got = _answers(MinkowskiDiamond(d).sprinkle(1500, seed=d))
        if ref is None:
            ref = got
            continue
        for key, v in got.items():
            same = np.array_equal(v, ref[key]) if isinstance(v, np.ndarray) else v == ref[key]
            assert same, (route, key)


@requires_lazy
@pytest.mark.parametrize("d", [2, 4])
def test_every_route_gives_the_same_eigenvalues(d):
    ref = None
    for route in ROUTES:
        pc.set_order_route(route)
        c = MinkowskiDiamond(d).sprinkle(3000, seed=10 + d)
        ev = np.asarray(pc.eigvalsh(1j * (c.C - c.C.T), k=6))
        if ref is None:
            ref = ev
        np.testing.assert_array_equal(ev, ref, err_msg=route)


@requires_lazy
def test_the_planner_builds_in_4d_and_points_forbids_it():
    c = MinkowskiDiamond(4).sprinkle(3000, seed=1)
    pc.eigvalsh(1j * (c.C - c.C.T), k=6)
    seen = _order_entries()
    assert not c.C._pending
    assert any(k.startswith("order.plan: build the bits") for k in seen)
    assert "order.build: bits, planned" in seen

    pc.set_order_route("points")
    c = MinkowskiDiamond(4).sprinkle(3000, seed=1)
    pc.eigvalsh(1j * (c.C - c.C.T), k=6)
    assert c.C._pending
    assert _order_entries() == {"order.route: points, rows"}


def test_the_trace_names_the_route():
    c2 = MinkowskiDiamond(2).sprinkle(500, seed=2)
    x = pc.vector(np.ones(500))
    pc.matmul(c2.C, x)
    assert _order_entries() == {"order.route: points, dominance chart", "order.sweep"}
    pc.matmul(MinkowskiDiamond(3).sprinkle(500, seed=2).C, x)
    assert _order_entries() == {"order.route: points, rows"}
    pc.set_order_route("points-rows")
    pc.matmul(c2.C, x)
    assert _order_entries() == {"order.route: points, rows (forced)"}
    pc.set_order_route("bits")
    pc.matmul(c2.C, x)
    assert _order_entries() == {"order.route: bits (forced)", "order.build: bits, planned"}
    assert not c2.C._pending
    pc.matmul(c2.C, x)  # built: the stored bits, no route to choose
    assert _order_entries() == set()


def test_a_build_on_read_is_traced():
    c = MinkowskiDiamond(3).sprinkle(400, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
        pc.bitwise_and(c.C, c.C)
    assert "order.build: bits, on read" in pc.last_io_trace()["kernels"]


def test_points_still_builds_where_there_is_no_points_route():
    pc.set_order_route("points")
    c = MinkowskiDiamond(3).sprinkle(300, seed=4)
    a = pc.to_numpy(c.C)
    assert not c.C._pending and a.shape == (300, 300)


def test_the_switch_returns_the_previous_route_and_checks_its_argument():
    assert pc.set_order_route("bits") == "auto"
    assert pc.set_order_route("points-rows") == "bits"
    assert pc.set_order_route("auto") == "points-rows"
    with pytest.raises(ValueError, match="points-rows"):
        pc.set_order_route("fast")
    with pytest.raises(TypeError):
        pc.set_order_route(None)
    assert pc.set_order_route("auto") == "auto"
