"""The grid test (LAYER_ENFORCEMENT.md §4.4): predicted <= bound.

For the core rows the plan can preview, over a grid of sizes and rooms, the plan's decision
(`_plan_preview`: the call runs to its governing plan, which decides at the room and unwinds; no
data is read) predicts no more device bytes than the row's read classes allow (`_bound`,
core/ReadBound.hpp), and no more peak memory than the room. This is the link that would have failed
on the inverse at n = 54,000 before anything ran (the result kept, the factor read 7 times).

Operands are files of the real size that nothing has written (`pc.empty(..., storage="disk")`), so
real sizes cost no writing or reading here.
"""
import gc

import pycauset as pc

import pytest

nat = pc._native
GB = 1 << 30
MB = 1 << 20
READS = {label: reads for label, _, reads, _ in nat._operators()}


@pytest.fixture(autouse=True)
def _free_files():
    yield
    gc.collect()  # (the operands' files go with them)


def _disk(n, m=None, dtype="float64"):
    return pc.empty((n, n if m is None else m), dtype=dtype, storage="disk")


def _sizes(d):
    ops = [s["bytes"] for s in d["storages"] if s["kind"] == "operand"]
    temps = sum(s["bytes"] for s in d["storages"] if s["kind"] == "temp")
    result = sum(s["bytes"] for s in d["storages"] if s["kind"] == "result")
    return ops, temps, result


def _check(label, fn, room, rows, operands, applied=None, factor=None):
    d = nat._plan_preview(fn, room)
    assert d is not None, f"{label}: no plan was made"
    if d["refused"]:
        return d
    _, temps, result = _sizes(d)
    ops = operands  # (the shapes the test made: a cost that names none of its operands is bounded all the same)
    f = temps if factor is None else factor(result, temps)
    a = result if applied is None else applied
    br, bw = nat._bound(list(READS[label]), ops, result, room, result_rows=rows, factor=f, applied=a,
                        work=d["work"])
    at = f"{label} at room {room / GB:.2f} GB"
    assert d["read"] <= br * 1.001, f"{at} reads past its class: {d['read']:.4g} > {br:.4g}; {d['text']}"
    assert d["write"] <= bw * 1.001, f"{at} writes past its class: {d['write']:.4g} > {bw:.4g}; {d['text']}"
    assert d["peak"] <= room, f"{label}: peak {d['peak']} past room {room}; {d['text']}"
    return d


# The engine sizes a file against the free disk whether or not it is written, so the sizes stay
# under what a CI runner has free (two 3.2 GB operands): the regimes are set by the room as a
# multiple of a matrix, which the fractions span, not by n. n = 54,000 itself waits for a preview
# from the cost alone.
SIZES = [8_000, 20_000]
ROOM_FRACTIONS = [0.3, 0.6, 1.1, 1.6, 2.2, 3.5, 8.0]  # rooms as multiples of one n x n float64 matrix

# The cells whose prediction is past their class today (2026-12-25), each with its cause. A list
# that only shrinks: a cell that comes under its bound fails here (strict) until it leaves the list.
_LU_COLUMNS = ("the slab LU reads A's column slabs out of a row-major file: 1.25 passes at n = 8000 and 1.6 at "
               "20,000 where its RAM route keeps the whole factor and one sequential read would do")
_GEMM_ROOM = "the product's route reads 3 passes at any room: below one operand it does not size its passes to the room"
KNOWN = {
    ("inverse", 20_000, 1.6): _LU_COLUMNS, ("inverse", 8_000, 2.2): _LU_COLUMNS,
    ("inverse", 20_000, 2.2): _LU_COLUMNS, ("inverse", 8_000, 3.5): _LU_COLUMNS,
    ("LU decomposition", 8_000, 1.1): _LU_COLUMNS, ("LU decomposition", 20_000, 1.1): _LU_COLUMNS,
    ("LU decomposition", 8_000, 1.6): _LU_COLUMNS, ("LU decomposition", 20_000, 1.6): _LU_COLUMNS,
    ("matrix product", 8_000, 0.3): _GEMM_ROOM, ("matrix product", 8_000, 0.6): _GEMM_ROOM,
}


def _known(request, label, n, frac):
    why = KNOWN.get((label, n, frac))
    if why:
        request.applymarker(pytest.mark.xfail(reason=why, strict=True))


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("frac", ROOM_FRACTIONS)
def test_inverse(n, frac, request):
    _known(request, "inverse", n, frac)
    a = _disk(n)
    room = int(frac * n * n * 8)
    _check("inverse", lambda: pc.inv(a), room, n, [n * n * 8])


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("frac", ROOM_FRACTIONS)
def test_linear_solve(n, frac, request):
    _known(request, "linear solve", n, frac)
    a, b = _disk(n), _disk(n, n // 4)
    room = int(frac * n * n * 8)
    _check("linear solve", lambda: pc.solve(a, b), room, n, [n * n * 8, n * (n // 4) * 8], applied=n * (n // 4) * 8,
           factor=lambda result, temps: max(temps, n * n * 8))


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("frac", ROOM_FRACTIONS)
def test_lu(n, frac, request):
    _known(request, "LU decomposition", n, frac)
    a = _disk(n)
    room = int(frac * n * n * 8)
    # (the factor is the result: made once, applied to nothing)
    _check("LU decomposition", lambda: pc.lu_factor(a), room, n, [n * n * 8], applied=0,
           factor=lambda result, temps: max(result, temps))


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("frac", ROOM_FRACTIONS)
def test_matrix_product(n, frac, request):
    _known(request, "matrix product", n, frac)
    a, b = _disk(n), _disk(n)
    room = int(frac * n * n * 8)
    _check("matrix product", lambda: pc.materialize(a @ b), room, n, [n * n * 8, n * n * 8])


def test_more_room_never_predicts_more_than_the_bound_allows_at_less():
    """The bound falls as the room grows; so must the prediction (a minimum over candidates)."""
    n = 20_000
    a = _disk(n)
    last = None
    for frac in ROOM_FRACTIONS:
        d = nat._plan_preview(lambda: pc.inv(a), int(frac * n * n * 8))
        total = d["read"] + d["write"]
        if last is not None:
            assert total <= last * 1.001 + MB, (frac, d["text"])
        last = total
