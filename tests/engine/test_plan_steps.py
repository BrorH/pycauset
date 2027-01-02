"""The preview of a whole call (core/MemoryPlan.hpp, Plan::Steps; MEMORY_PLAN.md §3.2): `_plan_preview(fn, room)` gives
every governing plan the call would make, in order, and does no work; `_plan_steps(fn)` the ones a real run makes.

For every public operation (the cases of test_operation_routes.py) the preview is never under what ran: each step of the
run is in it, with at least the run's bytes and peak. A step sized by an answer the preview does not have (how many
elements a mask takes) is marked `at_most`."""
import contextlib
import functools
import os
import subprocess
import sys

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import eager, lazy_results, pinned_room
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
    # (A small call is a step of the preview alone, where it reads what an earlier step would have made.)
    few = sum(max([s["work"], *(x["bytes"] for x in s["storages"])]) < MB for s in planned["steps"])
    if not 0 <= len(planned["steps"]) - len(ran["steps"]) <= few:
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


MEASURED = """
import re, sys
from pathlib import Path
import numpy as np, pycauset as pc

def held(what):
    return int(re.search(what + r":\\s+(\\d+)", Path("/proc/self/status").read_text())[1]) << 10

def chain():
    s = M(M(b.T @ a) @ b)
    x = M(a @ a)
    s = M(s @ s)
    return M(x + x), s

pc.set_memory_pool(0)  # (a freed block kept for the next use would hide what that holds)
M, rng = pc.materialize, np.random.default_rng(3)
a, b = pc.matrix(rng.random((3000, 3000))), pc.matrix(rng.random((3000, 5)))
t = M(pc.triu(a))
calls = {"small, large, small, large": chain}
for name, m, dtype in (("converted", a, "float32"), ("written out", t, None), ("both", t, "float32")):
    calls[name] = lambda m=m, dtype=dtype: pc.save_npy(m, sys.argv[1], dtype=dtype)
for name, call in calls.items():
    call()
    planned = pc._native._plan_preview(call, 1 << 40)
    Path("/proc/self/clear_refs").write_text("5")  # (the peak starts again)
    before = held("VmRSS")
    call()
    took = held("VmHWM") - before
    print(name, planned["whole"], planned["peak"], took)
    assert took <= planned["peak"] * 1.1 and planned["peak"] <= took * 1.25, (name, planned["text"], took)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_the_previewed_peak_is_the_measured_one(tmp_path):
    """A save's panels (their arrays, and the panel where it is a matrix of its own) are in no plan's claim: the preview
    said 0 to 75 MB where the save held 108 to 144. A small step on what an earlier one made ended the preview: 0 MB
    where the large steps after it held 144. (A process of its own: what others freed or hold moves the figure.)"""
    run = subprocess.run([sys.executable, "-c", MEASURED, str(tmp_path / "x.npy")], capture_output=True, text=True,
                         env=os.environ | {"PYTHONPATH": os.path.dirname(os.path.dirname(pc.__file__))})
    assert run.returncode == 0, run.stdout + run.stderr


M = pc.materialize
CHAINS = {
    "products onto a few columns": lambda a, b: M(b @ M(M(b.T @ a @ b) @ b.T)),
    "a solve of the small one": lambda a, b: M(b @ pc.solve(M(M(b.T @ a) @ b), b.T)),
    "a sum of the small one": lambda a, b: M(b @ M((M(b.T @ a @ b) + 1.0) @ b.T)),
}


@pytest.mark.parametrize("name", CHAINS)
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_a_small_step_does_not_end_the_preview(name, lazy):
    """A small call weighs no plan in a run; in a preview, one that reads what an earlier step would have made is a step
    too, or the large steps after it are missed (0 MB previewed, 17 MB held)."""
    rng = np.random.default_rng(11)
    a, b = pc.matrix(rng.random((1500, 1500))), pc.matrix(rng.random((1500, 5)))
    with lazy_results(lazy):
        planned, ran = _never_under(lambda: CHAINS[name](a, b), 1 << 40)
    assert planned["whole"] and ran["peak"] >= 1500 * 1500 * 8, planned["text"]
    assert planned["peak"] <= ran["peak"] * 1.1, (planned["text"], ran["text"])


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
    with lazy_results():  # (a pending operand in both modes)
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


def _bytes(held):
    """What the operands hold: each one's values, by name."""
    return {k: np.asarray(x).tobytes() for k, x in vars(held).items()
            if isinstance(x, (nat.MatrixBase, nat.VectorBase, np.ndarray))}


@functools.cache
def _held(n):
    o = routes._operands()
    return o, _bytes(o), pc.matrix(np.random.default_rng(1).random((N, N)))


@pytest.fixture(params=[routes.N, 300, N], ids=["tiny", "under 1 MiB", "planned"])
def sized(request, monkeypatch):
    monkeypatch.setattr(routes, "N", request.param)
    return _held(request.param)


@pytest.mark.parametrize("label", sorted(set(routes.CASES) - {"build"}))
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_no_operation_writes_in_a_preview(label, lazy, sized, tmp_path):
    """Every public operation, alone and after a step that was unwound: the operands are bit for bit as they were, the
    files too. (Small calls make no plan, so they run: on what the preview made, never on the user's.)"""
    o, before, x = sized
    (tmp_path / "x.pycauset").write_bytes(b"the user's")

    def after_a_step():
        pc.materialize(x + x)
        routes.CASES[label](o, tmp_path)

    with contextlib.nullcontext() if lazy else eager():
        for call in (lambda: routes.CASES[label](o, tmp_path), after_a_step):
            try:
                nat._plan_preview(call, 1 << 40)
            except (ValueError, OSError):  # (a case that saves, then loads what the preview did not write)
                pass
    assert _bytes(o) == before
    assert (tmp_path / "x.pycauset").read_bytes() == b"the user's"


def _symmetric(n):
    m = np.random.default_rng(0).random((n, n)) < 0.1
    return pc.symmetric(m | m.T)


# A write into the user's object `c` of n x n: an assumed answer, an imagined operand, a number a step would have given.
INTO = {
    "a mask": (2400, lambda c, a: c.__setitem__(_symmetric(2400), True)),
    "a comparison": (1000, lambda c, a: c.__setitem__(slice(None), a > 0.5)),
    "a check": (1000, lambda c, a: c.__setitem__(slice(None), pc.isnan(a))),
    "its own mask": (1000, lambda c, a: c.__setitem__(a > 0.9, True)),
    "in place": (1000, lambda c, a: c.__imul__(a > 0.5)),
    "an element": (4, lambda c, a: c.__setitem__((0, 0), pc.sum(a) > 0)),
    "rows": (1000, lambda c, a: (pc.sum(a), c.__setitem__(slice(0, 9), True))),
    "a fill": (1000, lambda c, a: c.fill(1)),
    "a fill after a step": (1000, lambda c, a: (pc.sum(a), c.fill(1))),
    "the diagonal": (1000, lambda c, a: (pc.sum(a), c.fill_diagonal(1) if hasattr(c, "fill_diagonal") else None)),
}


@pytest.mark.parametrize("name", INTO)
@pytest.mark.parametrize("dtype", ["bool", "int8", "float64"])
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("shared", [False, True], ids=["its own storage", "shared"])
def test_a_preview_writes_nothing_of_the_users(name, dtype, lazy, shared):
    n, write = INTO[name]
    a = pc.matrix(np.random.default_rng(2).random((1000, 1000)))
    c = pc.matrix((np.random.default_rng(3).random((n, n)) < 0.5).astype(dtype))
    other = c.copy() if shared else None
    before = np.asarray(c).tobytes()
    with contextlib.nullcontext() if lazy else eager():
        with contextlib.suppress(TypeError):  # (an in-place operation its dtype cannot hold)
            nat._plan_preview(lambda: write(c, a), 1 << 40)
    assert np.asarray(c).tobytes() == before
    if shared:
        assert np.asarray(other).tobytes() == before


def test_a_preview_closes_nothing_of_the_users():
    x = np.random.default_rng(4).random((30, 30))
    a = pc.matrix(x)
    for held in (a, a.T, pc.vector(x[0]), pc.block([[a], [a]]), pc.identity(30)):
        before = np.asarray(held).tobytes()
        nat._plan_preview(held.close, 1 << 40)
        nat._plan_preview(lambda h=held: (pc.materialize(h + h).close(), h.close()), 1 << 40)
        assert np.asarray(held).tobytes() == before


@pytest.mark.parametrize("n", [2400, 3100])
@pytest.mark.parametrize("dtype", ["bool", "int8", "float64"])
def test_a_masked_read_is_previewed(n, dtype):
    """(The positions of a mask were answered with an empty result, and the preview crashed.)"""
    mask = _symmetric(n)
    b = pc.matrix((np.random.default_rng(3).random((n, n)) < 0.5).astype(dtype))
    for m in (mask, pc.matrix(np.asarray(mask))):
        nat._plan_preview(lambda m=m: b[m], 1 << 40)
        nat._plan_preview(lambda m=m: b[m].sum(), 1 << 40)


def test_an_assumed_count_refuses_nothing():
    """The values given for a mask are not as many as the preview assumes: the run takes them."""
    a = pc.matrix(np.zeros((1000, 1000)))
    mask = pc.matrix(np.random.default_rng(3).random((3000, 3000)) < 0.5)
    b = pc.matrix(np.zeros((3000, 3000)))
    planned = nat._plan_preview(lambda: b.__setitem__(mask, np.ones(int(pc.sum(mask)))), 1 << 40)
    assert len(planned["steps"]) >= 1 and not planned["whole"]  # (ended at the count)
    with pytest.raises(ValueError):
        nat._plan_preview(lambda: a.__setitem__(slice(None), np.ones(3)), 1 << 40)


SMALL = {
    "product": lambda a, b: a @ b,
    "turned product": lambda a, b: a @ b.T,
    "solve": pc.solve,
    "inv": lambda a, b: pc.inv(a),
    "lu": lambda a, b: pc.lu(a),
    "qr": lambda a, b: pc.qr(a),
    "svd": lambda a, b: pc.svd(a),
    "eigh": lambda a, b: pc.eigh(a + a.T),
    "sum": lambda a, b: pc.sum(a),
    "add": lambda a, b: a + b,
}


@pytest.mark.parametrize("name", SMALL)
def test_a_small_call_weighs_no_plan(name):
    """One rule for every entry, by what the call reads, makes and holds, whichever kind of cost it states: below 1 MiB
    each, there is nothing to choose (a 4 x 4 product paid 13,000 of its 31,000 instructions for a plan)."""
    rng = np.random.default_rng(8)
    with eager():
        for n, planned in ((8, False), (N, True)):
            a, b = (pc.matrix(rng.random((n, n)) + n * np.eye(n)) for _ in range(2))
            assert (nat._plan_steps(lambda: SMALL[name](a, b)) is not None) == planned


@pytest.mark.parametrize("save", [pc.save_npy, pc.save])
def test_a_small_save_is_not_made(save, tmp_path):
    path = tmp_path / "u"
    path.write_bytes(b"the user's")
    nat._plan_preview(lambda: save(pc.matrix(np.eye(4)), path), 1 << 40)
    assert path.read_bytes() == b"the user's" and len(list(tmp_path.iterdir())) == 1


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
