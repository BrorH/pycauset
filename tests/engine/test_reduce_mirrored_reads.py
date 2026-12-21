"""Reductions that read mirrored storage once or about once: an antisymmetric integer matrix's whole
reductions from its stored half (each element standing for its mirror, the class's negation), and
the rows of transposed storage through the access planner's bands (the symmetric family's
rows: their values)."""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native


def _antisymmetric(dtype, n=700, seed=3):
    hi = int(np.iinfo(dtype).max)
    up = np.triu(np.random.default_rng(seed).integers(-hi, hi, size=(n, n), endpoint=True, dtype=np.int64), 1)
    up[1, 5], up[2, 9] = hi, -hi  # (the extremes: their mirrors too)
    m = pc.antisymmetric((up - up.T).astype(dtype))
    assert isinstance(m, nat.AntiSymmetricMatrix)
    return m, np.asarray(m)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_antisymmetric_integer_sum_min_max(dtype):
    m, ref = _antisymmetric(dtype)
    assert int(pc.sum(m)) == int(ref.sum(dtype=object))
    assert int(pc.max(m)) == int(ref.max())
    assert int(pc.min(m)) == int(ref.min())


@pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")
@pytest.mark.parametrize("op", [pc.sum, pc.max])
def test_antisymmetric_integer_reductions_read_the_stored_half_once(op):
    m, _ = _antisymmetric(np.int32, n=1500)
    nat._debug_read_gate_start([m], 1 / 8, 16)
    try:
        op(m)
    finally:
        g = nat._debug_read_gate_stop()
    assert g["faults"] <= 1.1 * g["stored_pages"]


def _mirrored(kind, n=1448, seed=5):
    a = np.random.default_rng(seed).standard_normal((n, n))
    if kind == "symmetric":
        return pc.symmetric(a + a.T), a + a.T
    if kind == "antisymmetric":
        return pc.antisymmetric(a - a.T), a - a.T
    return pc.matrix(a).T, a.T  # a transposed dense storage


@pytest.mark.parametrize("kind", ["symmetric", "antisymmetric", "transposed"])
@pytest.mark.parametrize("op", ["max", "argmax", "min"])
def test_row_reductions_of_mirrored_storage_by_the_planner(kind, op):
    m, ref = _mirrored(kind)
    got = np.asarray(getattr(pc, op)(m, axis=1))
    np.testing.assert_array_equal(got, getattr(np, op)(ref, axis=1))


@pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")
@pytest.mark.parametrize("kind", ["transposed"])
def test_row_reductions_of_mirrored_storage_read_each_page_about_twice(kind):
    m, _ = _mirrored(kind)
    nat._debug_read_gate_start([m], 1 / 8, 16)
    try:
        pc.argmax(m, axis=1)
    finally:
        g = nat._debug_read_gate_stop()
    assert g["faults"] <= 2.5 * g["stored_pages"]
