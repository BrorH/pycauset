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


def _skew(a):
    n = a.shape[0]
    m = pc.SkewHermitianMatrix(n, dtype="complex128")
    for i in range(n):
        for j in range(i, n):
            m[i, j] = complex(a[i, j])
    return m


def _mirrored_complex(kind, n=200, seed=7):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    if kind == "hermitian":
        return pc.hermitian(a + a.conj().T), a + a.conj().T
    if kind == "skew_hermitian":
        return _skew(a - a.conj().T), a - a.conj().T
    return pc.antisymmetric(a - a.T), a - a.T


# Whole-matrix reductions over the stored half: positions of the mirror (a stored row's column
# below the diagonal), the product, the variance and complex sums with the class's mirror.
@pytest.mark.parametrize("op", ["argmax", "argmin", "prod", "var", "std"])
def test_antisymmetric_whole_reductions_from_the_stored_half(op):
    m, ref = _mirrored("antisymmetric", n=301)
    got, want = getattr(pc, op)(m), getattr(np, op)(ref)
    if op.startswith("arg"):
        assert int(got) == int(want)
    else:
        np.testing.assert_allclose(float(got), want, rtol=1e-9)


@pytest.mark.parametrize("kind", ["hermitian", "skew_hermitian"])
def test_unit_modulus_products_take_the_mirror_and_its_sign(kind):
    # Off the diagonal |x| = 1: x conj(x) = 1, x (-conj(x)) = -1 per pair, so the product is the
    # diagonal's times (-1)^pairs for the skew kind (n = 7: 21 pairs).
    n = 7
    rng = np.random.default_rng(11)
    up = np.triu(np.exp(1j * rng.uniform(0, 2 * np.pi, (n, n))), 1)
    a = up + (up.conj().T if kind == "hermitian" else -up.conj().T)
    a += np.eye(n) * (1.0 if kind == "hermitian" else 1j)
    m = pc.hermitian(a) if kind == "hermitian" else _skew(a)
    np.testing.assert_allclose(complex(pc.prod(m)), np.prod(a), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ["antisymmetric", "hermitian", "skew_hermitian"])
@pytest.mark.parametrize("op", ["argmax", "argmin", "sum", "mean", "var", "max", "min", "ptp"])
def test_complex_mirrored_whole_reductions(kind, op):
    m, ref = _mirrored_complex(kind)
    got, want = getattr(pc, op)(m), getattr(np, op)(ref)
    if op.startswith("arg"):
        assert int(got) == int(want)
    else:
        np.testing.assert_allclose(complex(got), want, rtol=1e-9, atol=1e-9)


def test_argmax_of_the_mirror_keeps_the_first_in_c_order():
    # The largest value only in the lower half (the mirror of the stored least), twice, and a tie
    # with an upper element that comes later in C order.
    n = 50
    up = np.zeros((n, n))
    up[3, 40], up[7, 9] = -5.0, -5.0  # mirrors (40, 3) and (9, 7): 5.0, (9, 7) first in C order
    up[20, 30] = 4.0
    a = up - up.T
    m = pc.antisymmetric(a)
    assert int(pc.argmax(m)) == int(np.argmax(a)) == 9 * n + 7
    assert int(pc.argmin(m)) == int(np.argmin(a))
    a[11, 12], a[12, 11] = np.nan, np.nan
    m = pc.antisymmetric(a)
    assert int(pc.argmax(m)) == int(np.argmax(a)) == 11 * n + 12


@pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")
@pytest.mark.parametrize("op", ["argmax", "prod", "var"])
def test_antisymmetric_whole_reductions_read_the_stored_half_once(op):
    m, _ = _mirrored("antisymmetric", n=1448, seed=9)
    nat._set_derived_cache(False)  # (a result kept from another test reads nothing)
    nat._debug_read_gate_start([m], 1 / 8, 16)
    try:
        getattr(pc, op)(m)
    finally:
        g = nat._debug_read_gate_stop()
        nat._set_derived_cache(True)
    assert g["faults"] <= 1.1 * g["stored_pages"]


# The symmetric family's line reductions from the order where they read the stored rows once
# (ReduceFamily.hpp kMirroredRows; counts from 3,000): the route the read gate's operands are too
# small to take (its budget, tests/atlas/reads.py RULES).
@pytest.fixture(scope="module")
def large_mirrored():
    n = 6144
    b = np.random.default_rng(13).standard_normal((n, n)).astype(np.float32)
    return {"symmetric": pc.symmetric(b + b.T), "antisymmetric": pc.antisymmetric(b - b.T)}


@pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")
@pytest.mark.parametrize("kind", ["symmetric", "antisymmetric"])
@pytest.mark.parametrize("op", ["max", "argmax", "var", "count_nonzero"])
@pytest.mark.parametrize("view", ["plain", "T"])
def test_large_mirrored_line_reductions_read_the_stored_rows_once(large_mirrored, kind, op, view):
    m = large_mirrored[kind]
    x = m.T if view == "T" else m
    nat._set_derived_cache(False)
    nat._debug_read_gate_start([m], 1 / 8, 16)
    try:
        getattr(pc, op)(x, axis=1)
    finally:
        g = nat._debug_read_gate_stop()
        nat._set_derived_cache(True)
    assert g["faults"] <= 1.5 * g["stored_pages"]


# A file (placed there by its size or the memory limit) takes the stored rows at every size: the
# read gate's budget (whole rows below 6,144) is for storage in RAM only. The gate cannot take a
# mapped file's pages away, so the route is checked here, and its reads by the test above.
@pytest.mark.parametrize("kind", ["symmetric", "antisymmetric"])
@pytest.mark.parametrize("op", ["max", "argmax", "var", "count_nonzero"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("view", ["plain", "T"])
def test_a_file_reads_the_stored_rows_at_every_size(kind, op, axis, view):
    n = 1448
    b = np.random.default_rng(17).standard_normal((n, n))
    ref = b + b.T if kind == "symmetric" else b - b.T
    margin, placement = nat._get_ram_safety_margin(), nat._set_thread_placement(0)
    nat._set_ram_safety_margin(1 << 62)  # (every new object in a file: test_memory_pressure.py's _NoRam)
    try:
        m = pc.symmetric(ref) if kind == "symmetric" else pc.antisymmetric(ref)
    finally:
        nat._set_ram_safety_margin(margin)
        nat._set_thread_placement(placement)
    assert m.backing_file not in ("", ":memory:")
    x, r = (m.T, ref.T) if view == "T" else (m, ref)
    nat._set_derived_cache(False)
    nat._debug_kernel_log_start()
    try:
        got = np.asarray(getattr(pc, op)(x, axis=axis))
    finally:
        log = nat._debug_kernel_log_stop()
        nat._set_derived_cache(True)
    assert "reduce.mirrored_lines" in log, log
    want = getattr(np, op)(r, axis=axis)
    if op == "var":
        np.testing.assert_allclose(got, want, rtol=1e-12)
    else:
        np.testing.assert_array_equal(got, want)



@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int8, np.complex128])
def test_a_transposed_dense_file_is_gathered_in_the_planners_pieces(dtype):
    # A.T[p] of a dense file (any row order, columns in any order too) was read in 32 x 32 tiles,
    # a value of 32 stored rows' pages per tile: past the memory each page 16 times through the
    # read gate (n = 1448, window 1/8). A file is read in the planner's mirror pieces, rows and
    # columns taken sorted (once); in memory the tiles stay (2-10x faster there). The view stays on
    # the copy either way.
    n = 1300
    rng = np.random.default_rng(8)
    a = rng.integers(-9, 9, (n, 900)).astype(dtype)
    previous = nat._set_thread_placement(1)
    try:
        m = pc.matrix(a).T
    finally:
        nat._set_thread_placement(previous)
    ref = a.T
    p, r = rng.permutation(900), rng.integers(0, 900, 2000)
    q = np.array([899, 0, 450, 450, 3])
    for get, want in [(lambda: m[p], ref[p]), (lambda: (m * 2)[p], (ref * 2)[p]), (lambda: m[:, p[:700]], ref[:, p[:700]]),
                      (lambda: m[r, 3:900], ref[r, 3:900]), (lambda: m[q][:, q], ref[q][:, q]),
                      (lambda: m[::-1, ::-3], ref[::-1, ::-3])]:
        got = get()
        np.testing.assert_array_equal(np.asarray(got), want)
    m[p]
    assert nat._debug_last_kernel_trace() == "gather_dense.pieces"
