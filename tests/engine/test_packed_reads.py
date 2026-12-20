"""Packed storage read by its stored rows (catalog 566, 571): a principal window of a packed
matrix is copied from its stored rows' first values in its own class, and its diagonals are read
by their pages only, in RAM and from a file alike. Values equal NumPy exactly, views included."""

import pycauset as pc  # before NumPy

import numpy as np
import pytest

native = pc._native


def _packed(kind, n, dtype, file):
    rng = np.random.default_rng(11)
    a = rng.integers(-9, 9, (n, n)).astype(dtype)
    if np.iscomplexobj(a):
        a = (a + 1j * rng.integers(-9, 9, (n, n))).astype(dtype)
    previous = native._set_thread_placement(1 if file else 0)
    try:
        if kind == "symmetric":
            ref = a + a.T
            return pc.symmetric(ref), ref
        if kind == "antisymmetric":
            ref = a - a.T
            return pc.antisymmetric(ref), ref
        if kind == "hermitian":
            ref = a + a.conj().T
            return pc.hermitian(ref), ref
        ref = np.triu(a)
        return pc.triu(pc.matrix(a)), ref
    finally:
        native._set_thread_placement(previous)


CASES = [("symmetric", np.float64), ("symmetric", np.float32), ("antisymmetric", np.float64),
         ("hermitian", np.complex128), ("hermitian", np.complex64), ("triangular", np.float64)]


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("kind,dtype", CASES + [("symmetric", np.uint16), ("triangular", np.int32)])
def test_principal_windows_of_packed_storage_keep_the_class(kind, dtype, file):
    n = 301
    M, ref = _packed(kind, n, dtype, file)
    views = [(M, ref), (M * 2.5, ref * 2.5)]
    if kind != "triangular":  # a transposed triangle is not packed as a window (a lower one)
        views += [(M.T, ref.T)]
    if np.iscomplexobj(ref):
        views += [(M.conj(), ref.conj())]
    for V, r in views:
        for sl in (slice(0, n // 2), slice(n // 3, n), slice(5, n - 7), slice(n - 1, n)):
            W = V[sl, sl]
            assert native._debug_last_kernel_trace() == "gather.packed_principal_window"
            assert type(W) is type(M)
            np.testing.assert_array_equal(np.asarray(W), r[sl, sl])


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("kind,dtype", CASES + [("symmetric", np.uint16)])
def test_diagonals_of_packed_storage(kind, dtype, file):
    n = 2600  # past one chunk of runs (1,024) asked for ahead
    M, ref = _packed(kind, n, dtype, file)
    for V, r in ((M, ref), (M * 2.5, ref * 2.5), (M.T, ref.T)):
        assert np.asarray(pc.trace(V)) == np.trace(r)
        for k in (0, 1, -3, n - 2):
            np.testing.assert_array_equal(np.asarray(pc.diagonal(V, k)), np.diagonal(r, k))


WINDOWS = [(slice(None), slice(0, 200)), (slice(200, None), slice(None)), (slice(37, 351), slice(90, 400)),
           (slice(0, 180), slice(220, 400)), (slice(220, 400), slice(0, 180)), (slice(3, 395), slice(2, 398))]


@pytest.mark.parametrize("file", [False, True], ids=["ram", "file"])
@pytest.mark.parametrize("kind,dtype", CASES)
def test_a_window_of_packed_storage_times_a_vector_reads_it_where_it_is_used(kind, dtype, file):
    # S[R, C] @ x by the packed kernel over the stored rows the window reaches: NumPy's values, no
    # term outside the window (a stored inf there, times x's zero, would be nan).
    n = 400
    M, ref = _packed(kind, n, dtype, file)
    if kind != "triangular":
        M[399, 398] = np.inf
        ref[399, 398] = np.inf
        mirror = {"hermitian": np.conj(ref[399, 398]), "antisymmetric": -np.inf}
        ref[398, 399] = mirror.get(kind, np.inf)
    rng = np.random.default_rng(3)
    views = [(M, ref)] + ([(M.T, ref.T)] if kind != "hermitian" else [])
    for V, r in views:
        for rs, cs in WINDOWS:
            W, w = V[rs, cs], r[rs, cs]
            x = rng.integers(-5, 5, w.shape[1]).astype(dtype)
            got = np.asarray(W @ pc.vector(x))
            # (Smaller windows are gathered; so is a view with a factor, the antisymmetric M.T.)
            if np.isfinite(w).all() and w.size >= 1 << 16 and (V is M or kind != "antisymmetric"):
                assert native._debug_last_kernel_trace() == "cpu.matvec.packed_window"
            with np.errstate(all="ignore"):
                np.testing.assert_allclose(got, w @ x, rtol=1e-5 if dtype in (np.float32, np.complex64) else 1e-12)
            xl = rng.integers(-5, 5, w.shape[0]).astype(dtype)
            with np.errstate(all="ignore"):
                np.testing.assert_allclose(np.asarray(pc.vector(xl) @ W), xl @ w,
                                           rtol=1e-5 if dtype in (np.float32, np.complex64) else 1e-12)
            np.testing.assert_array_equal(np.asarray(W), w)  # realized: the same values
