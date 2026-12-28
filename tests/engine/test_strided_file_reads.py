"""Narrow reads of a mapped file (bug catalog 551): a column, a diagonal or a window of a few
columns asks the OS for the pages of its runs only (core::read_soon_runs), not the read-around of
each fault. The hint changes no value: these read the same as NumPy, from a file whose rows are
more than a page apart (n = 700 float64: 5.6 KB rows), forward and backward."""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np

N = 700


@pytest.fixture(scope="module", params=["float64", "float32", "complex128"])
def loaded(request, tmp_path_factory):
    rng = np.random.default_rng(551)
    a = rng.random((N, N))
    if request.param == "complex128":
        a = a + 1j * rng.random((N, N))
    a = a.astype(request.param)
    path = tmp_path_factory.mktemp("strided") / f"a_{request.param}.pycauset"
    pc.save(pc.matrix(a), str(path))
    m = pc.load(str(path))
    assert m.backing_file and m.backing_file != ":memory:"
    return a, m


def test_columns_and_transposed_rows_of_a_file_read_its_values(loaded):
    a, m = loaded
    np.testing.assert_array_equal(to_np(m[:, 5]), a[:, 5])
    np.testing.assert_array_equal(to_np(m[::-1, 5]), a[::-1, 5])
    np.testing.assert_array_equal(to_np(m[5:690:3, 7]), a[5:690:3, 7])
    np.testing.assert_array_equal(to_np(m.T[9]), a.T[9])


def test_the_diagonals_of_a_file_read_its_values(loaded):
    a, m = loaded
    np.testing.assert_array_equal(to_np(pc.diagonal(m)), np.diagonal(a))
    np.testing.assert_array_equal(to_np(pc.diagonal(m.T)), np.diagonal(a.T))
    np.testing.assert_allclose(complex(pc.trace(m)), np.trace(a), rtol=1e-6)


def test_narrow_windows_of_a_file_read_its_values(loaded):
    a, m = loaded
    x = np.arange(1, 9, dtype=a.dtype)
    np.testing.assert_array_equal(to_np(m[:, :8].copy()), a[:, :8])
    np.testing.assert_array_equal(to_np(m[:, 300:308] + 1), a[:, 300:308] + 1)
    np.testing.assert_allclose(complex(pc.sum(m[:, 3:11])), a[:, 3:11].sum(), rtol=1e-5)
    np.testing.assert_allclose(to_np(m[:, :8] @ pc.vector(x)), a[:, :8] @ x, rtol=1e-5)
    np.testing.assert_array_equal(to_np(m[:, : N // 2].copy()), a[:, : N // 2])


def test_points_of_a_file_read_its_values(loaded):
    a, m = loaded
    rng = np.random.default_rng(5510)
    i, j = rng.integers(0, N, 3000), rng.integers(0, N, 3000)
    np.testing.assert_array_equal(to_np(m[i, j]), a[i, j])
    np.testing.assert_array_equal(to_np(m.T[i, j]), a.T[i, j])


def test_few_and_many_positions_of_a_vector_on_a_file_read_its_values(loaded, tmp_path):
    """Few positions ask for their own pages, as many as there are pages for the whole span once
    (core::read_soon_whole, catalog 876), PyCauset's and NumPy's positions by the same route."""
    a, m = loaded
    x = a.ravel()
    path = str(tmp_path / "v.pycauset")
    pc.save(pc.vector(x), path)
    v = pc.load(path)
    rng = np.random.default_rng(876)
    for count in (3, x.size // 4):
        p = rng.integers(-x.size, x.size, count)
        for key in (p, pc.vector(p), (pc.vector(p),)):
            np.testing.assert_array_equal(to_np(v[key]), x[p])
        i, j = rng.integers(0, N, count), rng.integers(0, N, count)
        np.testing.assert_array_equal(to_np(m[i, j]), a[i, j])
        np.testing.assert_array_equal(to_np(m.T[i, j]), a.T[i, j])
        np.testing.assert_array_equal(to_np(m[:, 100:300][i, j % 200]), a[:, 100:300][i, j % 200])
