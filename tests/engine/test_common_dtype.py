"""The dtype several operands have together: one rule (promotion::common) behind where, clip, the
joins, grids and multi_dot. NumPy's result_type is the oracle, with PyCauset's two documented
differences: float32 with float64 is float32, and no integer dtype holds uint64 with a signed one
(DType System.md). Then the failing cases of the bug hunt of 2026-12-28 (14 to 19, 22, 26, 29, 30)."""
from __future__ import annotations

import itertools

import pycauset as pc
from pycauset import _pycauset as native

import numpy as np
import pytest

INTS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
DTYPES = ["bool", *INTS, "float16", "float32", "float64", "complex64", "complex128"]
SINGLE = {"float32", "complex64"}
NARROWER = {"float64": "float32", "complex128": "complex64"}

pytestmark = pytest.mark.filterwarnings("ignore")


def _expected(dtypes) -> str | None:
    """NumPy's result_type under the house rules; None where PyCauset refuses."""
    if all(d == "bool" or d in INTS for d in dtypes):
        if "uint64" in dtypes and any(d.startswith("int") for d in dtypes):
            return None
    elif SINGLE & set(dtypes):  # float32 with float64 is float32, an integer still held
        dtypes = [NARROWER.get(d, d) for d in dtypes]
    return np.result_type(*dtypes).name


def _same(got, want, rtol=0.0):
    g = np.asarray(got)
    assert g.dtype == want.dtype, (g.dtype, want.dtype)
    np.testing.assert_allclose(g, want, rtol=rtol, atol=0.0)


@pytest.mark.parametrize("size", (1, 2, 3, 4))
def test_the_common_dtype_is_numpys_whatever_the_order(size):
    for combo in itertools.combinations_with_replacement(DTYPES, size):
        want = _expected(combo)
        orders = set(itertools.permutations(combo)) if size < 4 else {combo, combo[::-1], combo[2:] + combo[:2]}
        for order in orders:
            if want is None:
                with pytest.raises(ValueError, match="no integer dtype holds both"):
                    native._common_dtype(list(order))
            else:
                assert native._common_dtype(list(order)) == want, order


def test_every_operation_of_several_operands_uses_the_rule():
    dtypes = ("bool", "int8", "uint16", "int32", "float16", "float32", "float64", "complex64")
    for combo in itertools.product(dtypes, repeat=3):
        want = _expected(combo)
        a, b, c = (pc.ones((2, 2), dtype=d) for d in combo)
        assert pc.concatenate([a, b, c]).dtype == want, combo
        assert pc.block([[a, b], [c, a]]).dtype == want, combo
        assert np.asarray(pc.block([[a, b], [c, a]])).dtype == want, combo
        assert pc.where(a, b, c).dtype == _expected(combo[1:]), combo
        if "complex64" not in combo:
            assert pc.clip(a, b, c).dtype == want, combo


# ---- joins and grids (14, 16, 19) --------------------------------------------------------------------


@pytest.mark.parametrize("order", list(itertools.permutations(range(4)))[::5])
def test_a_grid_of_integers_and_singles_keeps_the_integers(order):
    a = np.full((4, 4), 16777217, dtype=np.int32)
    b = np.full((4, 4), 0.5, dtype=np.float32)
    x = [[a, b, b, b][k] for k in order]
    got = pc.block([[pc.matrix(x[0]), pc.matrix(x[1])], [pc.matrix(x[2]), pc.matrix(x[3])]])
    _same(got, np.block([[x[0], x[1]], [x[2], x[3]]]))


@pytest.mark.parametrize("join", ("concatenate", "hstack", "vstack"))
def test_a_join_may_ask_for_a_wider_float(join):
    a = np.arange(16, dtype=np.float32).reshape(4, 4) / 8
    _same(getattr(pc, join)([pc.matrix(a), pc.matrix(a)], dtype="float64"), getattr(np, join)([a, a], dtype=np.float64))
    got = getattr(pc, join)([pc.matrix(a), pc.matrix(a.astype(np.complex64))], dtype="complex128")
    _same(got, getattr(np, join)([a, a.astype(np.complex64)], dtype=np.complex128))
    with pytest.raises(ValueError, match="do not promote into"):  # (a narrower kind is refused)
        getattr(pc, join)([pc.matrix(a.astype(np.complex64)), pc.matrix(a)], dtype="float64")


def test_uneven_block_rows_share_one_dtype():
    f32 = np.ones((4, 4), dtype=np.float32)
    f64 = np.full((4, 8), 0.1)
    i32 = np.arange(48, dtype=np.int32).reshape(4, 12) + 16777217
    got = pc.block([[pc.matrix(f32), pc.matrix(f64)], [pc.matrix(i32)]])
    want = np.block([[f32, f64], [i32]])
    _same(got, want)
    _same(got * 2.0, want * 2.0)
    # Two singles in one row beside the integers of the other: still float64.
    ones, last = np.ones((4, 8), np.float32), np.ones((1, 12), np.float32)
    got = pc.block([[pc.matrix(i32)], [pc.matrix(f32), pc.matrix(ones)], [pc.matrix(last)]])
    assert got.dtype == "float64" and np.asarray(got)[0, 0] == 16777217


# ---- clip (17, 18) -----------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ("int32", "int64"))
def test_clip_of_integers_with_two_single_bounds(dtype):
    a = np.arange(25, dtype=dtype).reshape(5, 5) + 100000001
    _same(pc.clip(pc.matrix(a), np.float32(0), np.float32(2e9)), np.clip(a, np.float32(0), np.float32(2e9)))


def test_clip_holds_each_integer_bound_on_its_own():
    a = np.array([[1.5, -7.25, 300.0], [40000.0, 2.0, -0.5]], dtype=np.float32)
    lo = np.array([[-1, -2, -3], [0, 3, 0]], dtype=np.int16)
    hi = np.array([[1, 5, 200], [30000, 9, 4]], dtype=np.uint16)
    _same(pc.clip(pc.matrix(a), pc.matrix(lo), pc.matrix(hi)), np.clip(a, lo, hi))


def test_a_plain_number_is_weak_against_all_the_others():
    a = np.arange(6, dtype=np.int8).reshape(2, 3)
    _same(pc.clip(pc.matrix(a), np.float16(1), 2.5), np.clip(a, np.float16(1), 2.5))
    # (a Python float makes them float64: no integer has to hold int8 and uint64)
    _same(pc.clip(pc.matrix(a), 0.5, np.uint64(3)), np.clip(a, 0.5, np.uint64(3)))
    with pytest.raises(ValueError, match="int8 and uint64"):
        pc.clip(pc.matrix(a), 0, np.uint64(3))
    c = a > 2
    _same(pc.where(pc.matrix(c), np.float16(1), 2.5), np.where(c, np.float16(1), 2.5))


# ---- a chain of products (15) ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape", ((2, 3, 2, 5), (5, 2, 3, 2), (1, 9, 9, 9), (9, 9, 9, 1), (2, 3, 2, 5, 4), (5, 4, 3, 2, 1))
)
def test_the_dtype_of_a_chain_does_not_depend_on_its_order(shape):
    rng = np.random.default_rng(3)
    dtypes = ("int8", "int32", "float16", "float32", "float64", "complex64")
    for combo in itertools.product(dtypes, repeat=len(shape) - 1):
        if len(shape) == 5 and len(set(combo)) < 3:
            continue
        ops = [rng.integers(0, 4, (shape[k], shape[k + 1])).astype(d) for k, d in enumerate(combo)]
        got = pc.multi_dot([pc.matrix(x) for x in ops])
        if all(d.startswith("int") for d in combo):
            assert got.dtype.startswith("int")
        else:
            assert got.dtype == _expected(combo), combo
        np.testing.assert_allclose(np.asarray(got), np.linalg.multi_dot([x.astype(complex) for x in ops]), rtol=1e-2)


def test_a_chain_keeps_integers_a_single_cannot_hold():
    a = (2**24 + 1 + 2 * np.arange(64, dtype=np.int32)).astype(np.int32).reshape(1, 64)
    b = np.eye(64, dtype=np.float32)
    want = np.linalg.multi_dot([a, b, b[::-1]])
    _same(pc.multi_dot([pc.matrix(a), pc.matrix(b), pc.matrix(b[::-1].copy())]), want)
    v = np.ones(64, dtype=np.float32)
    got = pc.multi_dot([pc.vector(a[0]), pc.matrix(b), pc.vector(v)])  # (a number)
    assert np.asarray(got).dtype == np.float64 and float(got) == float(np.linalg.multi_dot([a[0], b, v]))


# ---- a plain number, converted once (22, 26, 29, 30) -------------------------------------------------


@pytest.mark.parametrize("fn", ("copysign", "hypot", "arctan2", "logaddexp", "heaviside", "nextafter"))
def test_a_python_int_does_not_widen_a_float_function(fn):
    for dtype, k in itertools.product(("bool", *INTS), (-1, 3, 300, 70000)):
        a = np.array([[1, 0, 1], [0, 1, 1]], dtype=dtype)
        f, g = getattr(np, fn), getattr(pc, fn)
        _same(g(pc.matrix(a), k), f(a, k), rtol=1e-3 if f(a, k).dtype == np.float16 else 1e-6)
        _same(g(k, pc.matrix(a)), f(k, a), rtol=1e-3 if f(k, a).dtype == np.float16 else 1e-6)


@pytest.mark.parametrize("dtype", ("float16", "float32", "float64", "int8", "complex64"))
@pytest.mark.parametrize("p", (2.1, 0.1, 3, np.float32(2.1), 1.5 + 0.1j))
def test_float_power_reads_the_whole_number(dtype, p):
    a = (np.arange(40) % 9 + 2).reshape(5, 8).astype(dtype)
    _same(pc.float_power(pc.matrix(a), p), np.float_power(a, p), rtol=1e-13)
    _same(pc.float_power(p, pc.matrix(a)), np.float_power(p, a), rtol=1e-13)


@pytest.mark.parametrize("fn", ("logical_and", "logical_or", "logical_xor"))
@pytest.mark.parametrize("k", (1e-8, 1e-300, 0.0, -0.0, float("nan"), 1e-9j, 256, 0))
def test_a_logical_function_takes_the_numbers_own_truth(fn, k):
    for dtype in ("bool", "int8", "float16", "float32", "float64", "complex64"):
        a = (np.arange(50) % 3).astype(dtype)
        _same(getattr(pc, fn)(pc.vector(a), k), getattr(np, fn)(a, k))
        _same(getattr(pc, fn)(k, pc.vector(a)), getattr(np, fn)(k, a))


@pytest.mark.parametrize("k", (1e-9, 0.0, 2, 0, True, float("nan"), np.float64(1e-300), 1e-9j))
def test_where_takes_the_truth_of_a_number(k):
    x, y = np.full((5, 5), 2.0, dtype=np.float16), np.full((5, 5), 3.0, dtype=np.float16)
    _same(pc.where(k, pc.matrix(x), pc.matrix(y)), np.where(k, x, y))
    i = x.astype(np.int8)
    _same(pc.where(k, pc.matrix(i), pc.matrix(-i)), np.where(k, i, -i))
