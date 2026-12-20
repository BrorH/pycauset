"""Mirror tiles (documentation/dev/design/MEMORY_PLAN.md §3.4.2, memory plan step 6): an operand
whose rows are its storage's columns (a transposed dense matrix) is read a square tile at a time,
in RAM and from a file alike. The values are the operand's, element by element: every route
equals NumPy exactly, at shapes that are not multiples of the tile (512) and through windows,
factors and conjugation."""

import pycauset as pc  # before NumPy

import numpy as np
import pytest

from tests.conftest import requires_lazy

native = pc._native


def _make(a, file):
    previous = native._set_thread_placement(1 if file else 0)
    try:
        return pc.matrix(a)
    finally:
        native._set_thread_placement(previous)


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int16, np.complex128])
def test_transposed_operands_by_tiles_equal_numpy(file, dtype):
    rng = np.random.default_rng(7)
    n, m = 1100, 600  # (two tiles and a part one way, one and a part the other)
    def make(shape):
        x = rng.integers(-9, 9, size=shape).astype(dtype)
        if np.iscomplexobj(x):
            x = x + 1j * rng.integers(-9, 9, size=shape)
        return x
    a, b, s = make((n, m)), make((m, n)), make((n, n))
    A, B, S = _make(a, file), _make(b, file), _make(s, file)
    cases = [
        (A.T.copy(), a.T),
        (B.T + A, b.T + a),
        (A * (2 * B).T, a * (2 * b).T),
        (S + S.T, s + s.T),
        (S - S.T, s - s.T),
        (S.T[100:700, 37:1090].copy(), s.T[100:700, 37:1090]),
        (S[3:1003, 5:1005].T + S[3:1003, 5:1005], s[3:1003, 5:1005].T + s[3:1003, 5:1005]),
        (pc.where(S.T > S, S.T, S), np.where(s.T > s, s.T, s)),  # three operands, two transposed
    ]
    if np.iscomplexobj(a):
        cases.append((S.H + S, s.conj().T + s))
    for got, want in cases:
        np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
def test_the_symmetry_check_reads_by_tiles(file):
    rng = np.random.default_rng(3)
    n = 1300
    x = rng.random((n, n))
    s = x + x.T
    S = _make(s, file)
    assert native._has_structure(S, "symmetric", 0.0, 0.0)
    t = s.copy()
    t[1290, 520] += 1.0  # one pair off, in the last band of tiles
    T = _make(t, file)
    assert not native._has_structure(T, "symmetric", 0.0, 0.0)
    assert native._has_structure(_make(x - x.T, file), "antisymmetric", 0.0, 0.0)
    w = s[10:1210, 10:1210]  # a principal window
    assert native._has_structure(_make(s, file)[10:1210, 10:1210], "symmetric", 0.0, 0.0) and np.array_equal(w, w.T)


@requires_lazy
@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
def test_trace_of_a_product_by_bands(file):
    # trace(A @ B) = sum(A * B^T) by bands of rows (memory plan step 7): the product is never
    # formed, nor A * B^T whole. Integer values: every sum is exact, so each route equals NumPy.
    rng = np.random.default_rng(11)
    for n, k, dtype in ((1100, 16500, np.float64), (700, 300, np.complex128), (600, 900, np.float32)):
        a = rng.integers(-9, 9, size=(n, k)).astype(dtype)
        b = rng.integers(-9, 9, size=(k, n)).astype(dtype)
        if np.iscomplexobj(a):
            a, b = a + 1j * rng.integers(-9, 9, size=(n, k)), b + 1j * rng.integers(-9, 9, size=(k, n))
        A, B = _make(a, file), _make(b, file)
        P = A @ B
        assert pc.trace(P) == np.trace(a @ b) and P.is_lazy
        assert native._debug_last_kernel_trace() == "lazy.trace"
        assert pc.trace(2 * (A[:, 5:k - 3] @ B[5:k - 3]).T) == 2 * np.trace(a[:, 5:k - 3] @ b[5:k - 3])
        if np.iscomplexobj(a):
            assert pc.trace(A @ B.H.H) == np.trace(a @ b)
        del A, B, P


@requires_lazy
@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
def test_trace_of_a_matrix_times_itself_reads_it_once(file):
    # trace(A @ A) (550): R^T is L's own storage transposed, so tile (I, J) pairs with (J, I) and
    # each element is read once (an off-diagonal tile counted twice). Integer values: exact.
    rng = np.random.default_rng(12)
    for n, dtype in ((2300, np.float64), (1500, np.complex128), (1200, np.float32)):
        a = rng.integers(-9, 9, size=(n, n)).astype(dtype)
        if np.iscomplexobj(a):
            a = a + 1j * rng.integers(-9, 9, size=(n, n))
        A = _make(a, file)
        assert pc.trace(A @ A) == np.trace(a @ a)
        assert native._debug_last_kernel_trace() == "lazy.trace"
        assert pc.trace((3 * A) @ A) == 3 * np.trace(a @ a)
        assert pc.trace(A.conj() @ A.conj()) == np.trace(a.conj() @ a.conj())
        assert pc.trace(A.conj() @ A) == np.trace(a.conj() @ a)  # (conjugated unlike: the general route)
        del A
