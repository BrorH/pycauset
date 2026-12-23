"""The docs test's round-3 engine findings (catalog 673-677; analysis/docs-test-2 in the project files)."""
from __future__ import annotations

from fractions import Fraction

import pycauset as pc

import numpy as np
import pytest


@pytest.mark.parametrize("array", [
    np.array([[1 + 2j, 3 - 4j]], dtype=np.clongdouble),
    np.ones((2, 2), np.longdouble),
    np.array([[1, 2]], dtype="<U3"),
    np.zeros(3, dtype=[("x", "f8")]),
], ids=["complex256", "float128", "str", "record"])
def test_a_file_of_a_dtype_pycauset_does_not_store_is_refused_as_pc_matrix_refuses_it(tmp_path, array):
    """Catalog 673: load_npy / load_npz / convert_file read such a file as float64 (a complex
    file's imaginary parts dropped, strings parsed as numbers) with only a cast warning."""
    if array.dtype.kind in "fc" and np.dtype(np.longdouble).itemsize == 8:
        pytest.skip("long double is float64 here (MSVC): a stored dtype")
    npy, npz = tmp_path / "a.npy", tmp_path / "a.npz"
    np.save(npy, array)
    np.savez(npz, a=array)
    for call in (lambda: pc.load_npy(npy), lambda: pc.load_npy(npy, mmap_mode=None), lambda: pc.load_npz(npz),
                 lambda: pc.convert_file(npy, tmp_path / "a.pycauset")):
        with pytest.raises(TypeError, match="Unsupported NumPy dtype"):
            call()
    assert not (tmp_path / "a.pycauset").exists()


@pytest.mark.parametrize("cls, block", [
    (pc.SymmetricMatrix, [[1.0, 2.0], [3.0, 4.0]]),
    (pc.AntiSymmetricMatrix, [[0.0, 2.0], [3.0, 0.0]]),
    (pc.HermitianMatrix, [[1.0, 2j], [5.0, 1.0]]),
])
def test_a_block_whose_mirrored_pairs_disagree_is_refused_and_writes_nothing(cls, block):
    """Catalog 674: the later element of each pair was kept without a word (S[:, :] =
    [[1, 2], [3, 4]] stored 3 at (0, 1))."""
    M = cls(2) if cls is not pc.HermitianMatrix else cls(2, dtype="complex_float64")
    before = np.asarray(M).copy()
    with pytest.raises(ValueError, match="mirrors"):
        M[:, :] = block
    np.testing.assert_array_equal(np.asarray(M), before)
    with pytest.raises(ValueError, match="mirrors"):
        M[[0, 1], [1, 0]] = [block[0][1], block[1][0]]


@pytest.mark.parametrize("dtype", ["float16", "complex_float16"])
def test_a_half_type_block_whose_mirrored_pairs_disagree_is_refused(dtype):
    """Catalog 674, half types: they took the general element loop, which checks each alone."""
    S = pc.SymmetricMatrix(2, dtype=dtype)
    with pytest.raises(ValueError, match="mirrors"):
        S[:, :] = [[1, 2], [3, 4]]
    with pytest.raises(ValueError, match="mirrors"):
        S[:, :] = np.array([[1, 2], [3, 4]], dtype="float16")
    assert np.asarray(S).tolist() == [[0, 0], [0, 0]]
    S[:, :] = np.array([[1, 2], [2, 4]], dtype="float16")
    assert np.asarray(S).tolist() == [[1, 2], [2, 4]]


def test_blocks_of_the_class_and_disjoint_blocks_are_written():
    S = pc.SymmetricMatrix(4)
    S[:, :] = [[1, 2, 3, 4], [2, 5, 6, 7], [3, 6, 8, 9], [4, 7, 9, 0]]
    S[0:2, 2:4] = [[10, 11], [12, 13]]  # (no position and its mirror both in the block)
    e = np.array([[1, 2, 10, 11], [2, 5, 12, 13], [10, 12, 8, 9], [11, 13, 9, 0]], float)
    np.testing.assert_array_equal(np.asarray(S), e)
    A = pc.AntiSymmetricMatrix(3)
    A[:, :] = [[0, 1, -2], [-1, 0, 3], [2, -3, 0]]
    A[1:3, 1:3] = 0.0
    assert np.asarray(A).tolist() == [[0, 1, -2], [-1, 0, 0], [2, 0, 0]]
    H = pc.HermitianMatrix(2, dtype="complex_float64")
    H[:, :] = [[1, 2j], [-2j, 3]]
    assert np.asarray(H)[0, 1] == 2j


@pytest.mark.parametrize("d", [2.9, 4.7, 3.98])
def test_pauli_jordan_takes_no_non_integral_dimension(d):
    """Catalog 675: the method took int(d), so d = 2.9 of a 4D set gave the 2D matrix."""
    c = pc.spacetime.MinkowskiDiamond(4).sprinkle(50, seed=1)
    with pytest.raises(ValueError, match="2 and 4 dimensions"):
        c.pauli_jordan(d=d)
    with pytest.raises(ValueError, match="2 and 4 dimensions"):
        pc.pauli_jordan(c, d=d)
    with pytest.raises(TypeError, match="must be a number"):
        c.pauli_jordan(d="4")
    assert c.pauli_jordan(d=4.0).shape == c.pauli_jordan(d=4).shape


def _exact_var(a):
    m = sum(Fraction(x) for x in a) / len(a)
    return float(sum((Fraction(x) - m) ** 2 for x in a) / len(a))


@pytest.mark.parametrize("offset", [0.0, 1e6, 1e9, 1e10])
def test_var_keeps_numpys_accuracy_far_from_zero(offset):
    """Catalog 676: var(1e9 + noise) was 4.5e-9 off (NumPy's two passes: 5.6e-16): each span's
    sum was formed unshifted."""
    a = offset + np.random.default_rng(1).standard_normal(20_000)
    exact = _exact_var(a)
    assert abs(pc.var(pc.vector(a)) - exact) / exact < 1e-13
    assert abs(pc.var(pc.matrix(a.reshape(100, 200))) - exact) / exact < 1e-13
    cols = a.reshape(100, 200)
    # Along an axis against the exact values (NumPy's own are 1e-11 off at 1e10 here).
    by_cols = np.array([_exact_var(cols[:, j]) for j in range(0, 200, 25)])
    by_rows = np.sqrt([_exact_var(cols[i]) for i in range(0, 100, 25)])
    np.testing.assert_allclose(np.asarray(pc.var(pc.matrix(cols), axis=0))[::25], by_cols, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(pc.std(pc.matrix(cols), axis=1))[::25], by_rows, rtol=1e-13)


@pytest.mark.parametrize("fn", [np.hypot, np.arctan2, np.logaddexp, np.copysign, np.heaviside, np.nextafter])
def test_a_bool_matrix_with_a_python_int_in_a_float_function_is_numpys_float64(fn):
    """Catalog 677: the int counted as int8, so the result was float16 (3 digits)."""
    b = np.array([[True, False], [True, True]])
    B = pc.matrix(b)
    got, want = fn(B, 3), fn(b, 3)
    assert got.dtype == "float64" and want.dtype == np.float64
    np.testing.assert_array_equal(np.asarray(got), want)
    assert fn(B, B).dtype == fn(b, b).dtype.name  # (bool with bool stays NumPy's float16)
