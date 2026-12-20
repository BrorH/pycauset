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
        a = a + 1j * rng.integers(-9, 9, (n, n))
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
@pytest.mark.parametrize("kind,dtype", CASES)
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
@pytest.mark.parametrize("kind,dtype", CASES)
def test_diagonals_of_packed_storage(kind, dtype, file):
    n = 2600  # past one chunk of runs (1,024) asked for ahead
    M, ref = _packed(kind, n, dtype, file)
    for V, r in ((M, ref), (M * 2.5, ref * 2.5), (M.T, ref.T)):
        assert np.asarray(pc.trace(V)) == np.trace(r)
        for k in (0, 1, -3, n - 2):
            np.testing.assert_array_equal(np.asarray(pc.diagonal(V, k)), np.diagonal(r, k))
