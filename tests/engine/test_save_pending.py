"""A lazy product saved is computed straight into the file's payload section (catalog 530): no
temporary file first, the same bytes as saving the computed product, and the saved object then
reads the file (copy-on-write, as a loaded one)."""

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy

pytestmark = requires_lazy


@pytest.fixture
def ab():
    rng = np.random.default_rng(7)
    return rng.standard_normal((300, 80)), rng.standard_normal((80, 280))


def _bytes(path):
    return open(path, "rb").read()


def _payload_of(path):
    return np.asarray(pc.load(path))


@pytest.mark.parametrize("view", ["plain", "transposed", "scaled"])
def test_saved_lazy_product_equals_the_computed_one(ab, tmp_path, force_disk, view):
    a, b = ab
    A, B = pc.matrix(a), pc.matrix(b)

    def make():
        C = A @ B
        return {"plain": C, "transposed": C.T, "scaled": 2.0 * C}[view]

    lazy = make()
    assert lazy._pending
    created = pc._native._files_created_bytes()
    pc.save(lazy, tmp_path / "lazy.pycauset")
    # The section is the only storage written: no temporary file for the product.
    assert pc._native._files_created_bytes() == created
    assert not lazy._pending  # it reads the saved file now
    computed = make()
    computed[0, 0]  # realized
    pc.save(computed, tmp_path / "eager.pycauset")
    np.testing.assert_array_equal(_payload_of(tmp_path / "lazy.pycauset"), _payload_of(tmp_path / "eager.pycauset"))
    np.testing.assert_array_equal(np.asarray(lazy), np.asarray(computed))


def test_the_saved_product_is_a_copy_on_write_of_the_file(ab, tmp_path, force_disk):
    a, b = ab
    C = pc.matrix(a) @ pc.matrix(b)
    f = tmp_path / "c.pycauset"
    pc.save(C, f)
    before = _bytes(f)
    C[0, 0] = 12345.0  # a write stays in memory: the file keeps the saved values
    assert C[0, 0] == 12345.0
    assert _bytes(f) == before
    assert pc.load(f)[0, 0] == pytest.approx((a @ b)[0, 0])
    pc.save(C, f)  # over the file it maps
    assert pc.load(f)[0, 0] == 12345.0


def test_a_lazy_product_in_ram_is_saved_as_before(ab, tmp_path):
    a, b = ab
    C = pc.matrix(a) @ pc.matrix(b)
    pc.save(C, tmp_path / "c.pycauset")
    saved = _payload_of(tmp_path / "c.pycauset")
    np.testing.assert_array_equal(saved, np.asarray(C))  # the same bytes
    np.testing.assert_allclose(saved, a @ b, rtol=1e-12, atol=1e-12)  # NumPy's BLAS: to rounding


def test_a_lazy_operand_of_an_in_place_sum_is_not_written_into_the_destination(ab):
    a, b = ab
    A, B = pc.matrix(a), pc.matrix(b)
    X = pc.matrix(np.ones((300, 280)))
    P = A @ B
    assert P._pending
    X += P  # P is computed inside the sum, into its own storage
    np.testing.assert_array_equal(np.asarray(X), 1.0 + np.asarray(P))
