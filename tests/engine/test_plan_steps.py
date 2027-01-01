"""The preview of a whole call (core/MemoryPlan.hpp, Plan::Steps; MEMORY_PLAN.md §3.2): `_plan_preview(fn, room)` gives
every governing plan the call would make, in order, and does no work; `_plan_steps(fn)` the ones a real run makes.

For every public operation (the cases of test_operation_routes.py) the preview is never under what ran: each step of the
run is in it, with at least the run's bytes and peak. A step sized by an answer the preview does not have (how many
elements a mask takes) is marked `at_most`."""
import contextlib

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import eager, pinned_room
from tests.engine import test_operation_routes as routes

nat = pc._native
MB = 1 << 20
N = 400  # (1.28 MB a float64 matrix: past the trivial plan)


@pytest.fixture(scope="module")
def o():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(routes, "N", N)
        yield routes._operands()


@pytest.fixture(autouse=True)
def nothing_kept():
    """Each call computes: a kept value has no plan."""
    before = nat._set_derived_cache(False)
    yield
    nat._set_derived_cache(before)


def _ops(d):
    return [[p["op"] for p in s["parts"]] for s in d["steps"]] if d else []


def _never_under(call, room):
    planned, ran = nat._plan_preview(call, room), nat._plan_steps(call)
    if ran is None:
        return planned, ran
    assert planned is not None, ran["text"]
    at = f"\npreview: {planned['text']}\nrun:     {ran['text']}"
    steps = _ops(planned)  # (more than ran: a check that fails ends the call early; a lazy operand may come sooner)
    for s in _ops(ran):
        assert s in steps, at
        steps.remove(s)
    if len(planned["steps"]) != len(ran["steps"]):
        assert planned["at_most"], at
    for what in ("read", "write", "peak"):
        assert planned[what] >= ran[what] * 0.999, what + at
    return planned, ran


@pytest.mark.parametrize("label", sorted(set(routes.CASES) - {"build"}))
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_a_preview_is_never_under_the_run(label, lazy, o, tmp_path):
    with contextlib.nullcontext() if lazy else eager():
        _never_under(lambda: routes.CASES[label](o, tmp_path), 1 << 40)


def _mask(n, density):
    return pc.matrix(np.random.default_rng(5).random((n, n)) < density, storage="disk")


@pytest.mark.parametrize("density", [0.5, 1.0])
def test_a_mask_write_shows_the_write(density):
    """The bits are counted under a plan of their own (the preview ended there and said 0 bytes written); the write is
    planned at every bit set, which is exact when they are."""
    n = 3200
    with eager(), pinned_room(8 * MB):
        mask = _mask(n, density)
        a = pc.matrix(np.ones((n, n)), storage="disk")

        def write():
            a[mask] = 0.0

        planned, ran = _never_under(write, 8 * MB)
        assert len(planned["steps"]) == len(ran["steps"]) == 2 and planned["whole"]
        assert [s["at_most"] for s in planned["steps"]] == [False, True]
        assert planned["write"] >= n * n * 8 * density
        if density == 1.0:
            assert planned["write"] == ran["write"]
        taken, _ = _never_under(lambda: a[mask], 8 * MB)
        assert taken["write"] >= n * n * 8


WRITES = {
    "save": (pc.save, lambda a: a),
    "save_npy": (pc.save_npy, lambda a: a),
    "save_npy, a panel at a time": (lambda a, p: pc.save_npy(a, p, dtype="float32"), lambda a: a),
    "save_npy, written out": (pc.save_npy, pc.triu),
}


@pytest.mark.parametrize("name", WRITES)
@pytest.mark.parametrize("room", [6 * MB, 1 << 40])
def test_a_copy_out_plans_both_sides(name, room, tmp_path):
    """The stored matrix read once and the file written once, in one plan, and the file's bytes as it says; a preview
    writes none and leaves the file that is there."""
    write, form = WRITES[name]
    with eager(), pinned_room(room):
        a = form(pc.matrix(np.random.default_rng(3).random((1500, 1500)), storage="disk"))
        path = tmp_path / "x.npy"
        path.write_bytes(b"the user's")
        planned = nat._plan_preview(lambda: write(a, path), room)
        assert path.read_bytes() == b"the user's" and len(list(tmp_path.iterdir())) == 1
        ran = nat._plan_steps(lambda: write(a, path))
    assert len(planned["steps"]) == len(ran["steps"]) == 1, ran["text"]
    (operand,) = [s for s in planned["storages"] if s["kind"] == "operand"]
    assert operand["bytes"] == nat._storage_bytes(a) and planned["read"] >= ran["read"]
    assert planned["write"] == ran["write"]
    assert 0 <= path.stat().st_size - planned["write"] <= 1 << 16  # (the header and the metadata)
    if name in ("save", "save_npy"):  # (the others hold a panel whatever the room)
        assert planned["peak"] <= room


@pytest.mark.parametrize("name", ["save a product", "a product of products", "a sum's product", "a product's inverse"])
@pytest.mark.parametrize("room", [64 * MB, 1 << 40])
def test_lazy_results_are_steps_too(name, room, tmp_path):
    rng = np.random.default_rng(4)
    a, b, c = (pc.matrix(rng.random((1000, 1000)), storage="disk") for _ in range(3))
    calls = {
        "save a product": lambda: pc.save(a @ b, tmp_path / "p.pycauset"),
        "a product of products": lambda: pc.materialize((a @ b) @ c),
        "a sum's product": lambda: pc.materialize((a + b) @ c),
        "a product's inverse": lambda: pc.inv(a @ b),
    }
    with pinned_room(room):
        _never_under(calls[name], room)


def test_a_preview_changes_nothing():
    """No value kept, no operand touched, a lazy operand still lazy: each answers as if it had not been previewed."""
    x = np.random.default_rng(6).random((500, 500))
    a, b = pc.matrix(x), pc.matrix(x)
    lazy = a @ b
    nat._set_derived_cache(True)

    def calls():
        c = a
        c += b
        pc.norm(a), pc.max(a), pc.inv(a), pc.cond(a), pc.materialize(lazy)

    d = nat._plan_preview(calls, 1 << 40)
    assert len(d["steps"]) >= 4, d["text"]
    assert lazy._pending
    np.testing.assert_array_equal(np.asarray(a), x)
    assert pc.max(a) == x.max()
    np.testing.assert_allclose(pc.norm(a), np.linalg.norm(x))
    np.testing.assert_allclose(pc.cond(a), np.linalg.cond(x), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(lazy), x @ x)


def test_a_result_in_memory_is_off_the_later_steps_room():
    """Two sums of 8 MB with room for 20: the second is planned with the first in memory, and its peak holds it."""
    a = pc.matrix(np.ones((1000, 1000)))
    with eager():
        d = nat._plan_preview(lambda: [a + a, a + a, a + a], 20 * MB)
    first, second, third = d["steps"]
    size = 8_000_000
    assert first["peak"] >= size and second["peak"] >= 2 * size
    (out,) = [s for s in third["storages"] if s["kind"] == "result"]
    assert not out["kept"] and third["write"] >= size, d["text"]


def test_an_error_of_the_call_is_raised():
    with pytest.raises(ValueError):
        nat._plan_preview(lambda: pc.inv(pc.matrix(np.ones((500, 400)))), 1 << 40)


def test_the_largest_account_record_is_kept():
    """Two calls within the account's tolerance: the one that took more is the worst (the smaller claim's was)."""
    nat._account_check(True)
    try:
        nat._plan_account(reset=True)
        took = []
        for n in (1500, 400, 900):
            a = pc.matrix(np.random.default_rng(n).random((n, n)))
            with eager():
                _ = a @ a
            took.append(nat._plan_account())
        worst = nat._plan_account(worst=True)
    finally:
        nat._account_check(False)
    if all(t["within"] for t in took):
        assert worst["unaccounted"] >= max(t["unaccounted"] for t in took)
