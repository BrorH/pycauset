"""A transposed operand read in its stored order (planner D2): argmax / argmin of a transposed dense
matrix or triangle (reduce::Transposed: positions mapped, the first of equal values kept by
position) and a transposed triangle copied into a triangle (tril, triu of T.T: the value reader's
mirror tiles), NumPy's values, each page read about once through the read gate."""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native
pytestmark = pytest.mark.usefixtures("roomy")  # (the read gate takes RAM storage only)


def _gated_reads(objs, f):
    nat._debug_read_gate_start(objs, 1 / 8, 16)
    try:
        r = f()
        if isinstance(r, (nat.MatrixBase, nat.VectorBase)):
            nat.materialize(r)
    finally:
        g = nat._debug_read_gate_stop()
    return g["faults"] / g["stored_pages"], r


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int8, np.int64, np.complex128])
@pytest.mark.parametrize("kind", ["dense", "triangular", "strict"])
def test_argmax_of_a_transpose_keeps_numpys_first_position(dtype, kind):
    rng = np.random.default_rng(5)
    for n, m in ((7, 7), (64, 64), (300, 300), (5, 130), (130, 5)):
        if kind != "dense" and n != m:
            continue
        a = rng.integers(-3, 4, size=(n, m)).astype(dtype)  # (many ties: the first one counts)
        if np.iscomplexobj(a):
            a = a + 1j * rng.integers(-2, 3, size=(n, m))
        M = pc.matrix(a) if kind == "dense" else pc.triu(pc.matrix(a), 1 if kind == "strict" else 0)
        ref = a if kind == "dense" else np.triu(a, 1 if kind == "strict" else 0)
        for view, r in ((M.T, ref.T), (M.T * 2, ref.T * 2)):
            assert pc.argmax(view) == np.argmax(r) and pc.argmin(view) == np.argmin(r), (n, m)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_argmax_of_a_transpose_takes_the_first_nan_by_position(dtype):
    rng = np.random.default_rng(6)
    a = rng.standard_normal((200, 200)).astype(dtype)
    for spots in ([(150, 3), (4, 120)], [(0, 199)], [(199, 0), (3, 3)]):
        b = a.copy()
        for i, j in spots:
            b[i, j] = np.nan
        M = pc.matrix(b)
        assert pc.argmax(M.T) == np.argmax(b.T) and pc.argmin(M.T) == np.argmin(b.T)
        U = pc.triu(M)
        assert pc.argmax(U.T) == np.argmax(np.triu(b).T)


@pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")
def test_a_transpose_is_read_in_stored_order():
    n = 1448  # (8 bytes: every line across the stored order touches more pages than the window)
    a = np.random.default_rng(7).standard_normal((n, n))
    A = pc.matrix(a)
    T = pc.triu(A)
    reads, pos = _gated_reads([A], lambda: pc.argmax(A.T))
    assert pos == np.argmax(a.T) and reads < 1.5
    reads, pos = _gated_reads([T], lambda: pc.argmin(T.T))
    assert pos == np.argmin(np.triu(a).T) and reads < 1.5
    for f, ref in ((lambda: pc.tril(T), np.diag(np.diag(a))), (lambda: pc.triu(T.T), np.diag(np.diag(a))),
                   (lambda: pc.tril(T, -1), np.zeros((n, n)))):
        reads, r = _gated_reads([T], f)
        np.testing.assert_array_equal(np.asarray(r), ref)
        assert reads < 1.5


@pytest.mark.parametrize("kind", ["dense", "triangular"])
def test_complex_extremes_of_a_transpose_keep_the_first_nan_in_row_major_order(kind):
    rng = np.random.default_rng(9)
    for n, m in ((7, 7), (130, 130), (5, 130), (130, 5)):
        if kind != "dense" and n != m:
            continue
        for _ in range(4):
            a = (rng.integers(-3, 4, (n, m)) + 1j * rng.integers(-3, 4, (n, m))).astype(np.complex128)
            for _ in range(int(rng.integers(0, 4))):  # (payloads that tell the nans apart)
                i, j = rng.integers(0, n), rng.integers(0, m)
                k = int(rng.integers(0, 9))
                a[i, j] = complex(np.nan, k) if rng.random() < 0.5 else complex(k, np.nan)
            M = pc.matrix(a) if kind == "dense" else pc.triu(pc.matrix(a))
            ref = np.ascontiguousarray((a if kind == "dense" else np.triu(a)).T)  # (row-major: the logical order)
            for f, g in ((pc.max, np.max), (pc.min, np.min)):
                np.testing.assert_array_equal(np.complex128(f(M.T)), g(ref))
            np.testing.assert_array_equal(np.complex128(pc.ptp(M.T)), np.ptp(ref))


@pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")
def test_complex_extremes_of_a_transpose_read_in_stored_order():
    rng = np.random.default_rng(10)
    a = rng.standard_normal((1024, 1024)) + 1j * rng.standard_normal((1024, 1024))
    a[700, 3], a[2, 900] = complex(np.nan, 1), complex(2, np.nan)  # (logical order: (900, 2) after (3, 700))
    A = pc.matrix(a)
    reads, r = _gated_reads([A], lambda: pc.max(A.T))
    np.testing.assert_array_equal(np.complex128(r), np.max(np.ascontiguousarray(a.T)))
    assert reads < 1.5
