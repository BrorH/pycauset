"""where and clip of transposed operands run on the transposes (zip::runs_transposed, the result
transposed back): the condition y != 0 of a transposed y is a transposed bool matrix, which the
three-operand loop could only read across its stored rows, so it read x.T and y.T by logical rows
(9-16 reads of their storage in the read gate). NumPy's values and classes, each page read about once."""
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


def _operand(a, kind):
    M = pc.matrix(a)
    return {"dense": M, "upper": pc.triu(M), "lower": pc.tril(M)}[kind]


def _ref(a, kind):
    return {"dense": a, "upper": np.triu(a), "lower": np.tril(a)}[kind]


@pytest.mark.parametrize("dtype", [np.float64, np.int8, np.complex128])
@pytest.mark.parametrize("kx", ["dense", "upper", "lower"])
@pytest.mark.parametrize("ky", ["dense", "upper"])
def test_where_and_clip_of_transposes_match_numpy(dtype, kx, ky):
    rng = np.random.default_rng(3)
    for n, m in ((9, 9), (130, 130)):
        a = rng.integers(-3, 4, size=(n, m)).astype(dtype)
        b = rng.integers(-3, 4, size=(n, m)).astype(dtype)
        x, y, ra, rb = _operand(a, kx), _operand(b, ky), _ref(a, kx), _ref(b, ky)
        cases = [
            (lambda: pc.where(y.T, x.T, y.T), lambda: np.where(rb.T, ra.T, rb.T)),
            (lambda: pc.where(y.T, x.T, 1), lambda: np.where(rb.T, ra.T, 1)),
            (lambda: pc.where(y.T, x, y.T), lambda: np.where(rb.T, ra, rb.T)),  # (one not transposed)
            (lambda: pc.where(y.T > 0, 2.5, 0.0), lambda: np.where(rb.T > 0, 2.5, 0.0)),
        ]
        if dtype != np.complex128:
            cases += [(lambda: pc.clip(x.T, y.T, 3), lambda: np.clip(ra.T, rb.T, 3)),
                      (lambda: pc.clip(x.T, 0, y.T), lambda: np.clip(ra.T, 0, rb.T)),
                      (lambda: pc.clip(x.T, y.T, y.T * 2), lambda: np.clip(ra.T, rb.T, rb.T * 2))]
        for f, ref in cases:
            r, want = f(), ref()
            np.testing.assert_array_equal(np.asarray(r), want)
            assert np.asarray(r).dtype == want.dtype


def test_where_of_transposed_triangles_keeps_the_triangle():
    a = np.random.default_rng(4).standard_normal((50, 50))
    U, V = pc.triu(pc.matrix(a)), pc.triu(pc.matrix(a * 2))
    r = pc.where(V.T, U.T, V.T)  # 0 where both are: lower, as NumPy's values
    assert type(r).__name__ == "TriangularMatrix"
    np.testing.assert_array_equal(np.asarray(r), np.where(np.triu(a * 2).T, np.triu(a).T, np.triu(a * 2).T))


@pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")
def test_where_and_clip_of_transposes_read_in_stored_order():
    n = 1448  # (8 bytes: every line across the stored order touches more pages than the window)
    rng = np.random.default_rng(8)
    a, b = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    A, B = pc.matrix(a), pc.matrix(b)
    for f, ref, most in ((lambda: pc.where(B.T, A.T, 1), np.where(b.T, a.T, 1), 1.5),
                         (lambda: pc.where(B.T > 0, A.T, B.T), np.where(b.T > 0, a.T, b.T), 2.5),  # (B twice)
                         (lambda: pc.clip(A.T, B.T, 3), np.clip(a.T, b.T, 3), 1.5)):
        reads, r = _gated_reads([A, B], f)
        np.testing.assert_array_equal(np.asarray(r), ref)
        assert reads < most
