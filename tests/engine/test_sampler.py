"""The sampler (spacetime._SAMPLER_VERSION): the points a seed gives, the same on every platform;
sprinkles of different sizes independent; the version recorded in files."""
import warnings

import pycauset as pc
from pycauset._internal import container
from pycauset.spacetime import _SAMPLER_VERSION, DeSitter, KOrder, MinkowskiDiamond

import numpy as np
import pytest

# Version 2's points, as hex floats. Comparisons and products only (no libm call decides them),
# so every platform gives these bits. A change here is a new sampler version: bump
# _SAMPLER_VERSION and write the new points.
GOLDEN = {
    "MinkowskiDiamond(dimension=2)": [
        ["0x1.350f1cd2cc71fp-1", "-0x1.9598a14c6fb10p-3"],
        ["0x1.562f7d6aaf39fp-1", "-0x1.a48c4cb1d6738p-3"],
        ["0x1.73cb29ce8af11p-1", "0x1.252a3d376a760p-4"]],
    "MinkowskiDiamond(dimension=4)": [
        ["0x1.8f85127118410p-2", "-0x1.e238f252e59bcp-3", "-0x1.1f21301472d00p-4", "0x1.5bb3f649b9fe0p-5"],
        ["0x1.027a211412808p-1", "0x1.62658c8fbbdd6p-2", "-0x1.c0e869c400a9cp-3", "0x1.443617f5d1608p-3"],
        ["0x1.14e85767db92fp-1", "0x1.a56e515b39c08p-2", "-0x1.dc1fa3850b690p-5", "-0x1.1c344df79b8c4p-3"]],
    "KOrder(k=3)": [
        ["0x1.9939f675702cep-2", "0x1.2b5fe655c0b32p-2", "0x1.7620b1417b4c6p-1"],
        ["0x1.484b5efe34ab7p-1", "0x1.d0f5627654ec6p-1", "0x1.23ac28ae0014cp-3"],
        ["0x1.d902b3e8a4078p-1", "0x1.d0c73c2df40b9p-1", "0x1.65c561ba63ea0p-1"]],
}


@pytest.mark.parametrize("st", [MinkowskiDiamond(2), MinkowskiDiamond(4), KOrder(3)], ids=repr)
def test_a_seed_gives_the_same_points_on_every_platform(st):
    assert _SAMPLER_VERSION == 2
    got = [[float(x).hex() for x in row] for row in np.asarray(st.sprinkle(3, seed=7).coordinates())]
    assert got == GOLDEN[repr(st)]


@pytest.mark.parametrize("st", [MinkowskiDiamond(2), MinkowskiDiamond(4), KOrder(2), DeSitter(2)], ids=repr)
def test_sprinkles_of_different_sizes_share_no_points(st):
    # One stream for every n made sprinkle(1000, seed=1) the first 1000 points of
    # sprinkle(4000, seed=1): a finite-size study with a fixed seed got nested samples.
    small = {tuple(r) for r in np.asarray(st.sprinkle(1000, seed=1).coordinates()).tolist()}
    large = {tuple(r) for r in np.asarray(st.sprinkle(4000, seed=1).coordinates()).tolist()}
    assert not small & large
    again = {tuple(r) for r in np.asarray(st.sprinkle(1000, seed=1).coordinates()).tolist()}
    assert again == small


def test_one_seed_in_different_spaces_gives_unrelated_points():
    a = np.asarray(KOrder(2).sprinkle(200, seed=3).coordinates())
    b = np.asarray(KOrder(3).sprinkle(200, seed=3).coordinates())[:, :2]
    assert not np.isin(a, b).any()


def test_a_density_sprinkle_is_reproducible():
    st = MinkowskiDiamond(2)
    a, b = st.sprinkle(density=400.0, seed=5), st.sprinkle(density=400.0, seed=5)
    assert a.n == b.n and np.array_equal(np.asarray(a.coordinates()), np.asarray(b.coordinates()))


def test_files_record_the_sampler_and_refuse_a_seed_from_another(tmp_path, monkeypatch):
    import pycauset.spacetime as spacetime

    st = MinkowskiDiamond(3)
    c = st.sprinkle(50, seed=11)
    path = tmp_path / "c.pycauset"
    pc.save(c, path)
    assert container._read_active_slot_and_typed_metadata(path)[2]["sampler"] == _SAMPLER_VERSION
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = pc.load(path)
    assert d.seed == 11
    np.testing.assert_array_equal(np.asarray(d.coordinates()), np.asarray(c.coordinates()))
    # The same points saved by a PyCauset of another sampler version: loaded as saved, but the
    # seed is dropped, since here it gives other points.
    old = tmp_path / "old.pycauset"
    monkeypatch.setattr(spacetime, "_SAMPLER_VERSION", 1)
    pc.save(c, old)
    monkeypatch.undo()
    assert container._read_active_slot_and_typed_metadata(old)[2]["sampler"] == 1
    with pytest.warns(pc.PyCausetStorageWarning, match="sampler version 1"):
        e = pc.load(old)
    assert e.seed is None
    np.testing.assert_array_equal(np.asarray(e.coordinates()), np.asarray(c.coordinates()))


# Above MinkowskiDiamond's rejection limit (d >= 7) the points come through pow, log and cos:
# the same to the last few bits, not bit for bit, between C libraries.
GOLDEN_DIRECT_D8 = [
    ["0x1.e591b55444ab0p-2", "0x1.7b3aa9f3b7c0cp-3", "0x1.f0fa71cd07d7fp-4", "-0x1.250a973b1282fp-3",
     "-0x1.eff6880ed03cbp-3", "0x1.7ad9cca501914p-3", "-0x1.1882aa4338405p-4", "0x1.2b0a8bc31b37ap-4"],
    ["0x1.26bc1e04c611ap-1", "-0x1.f3764da11bc77p-4", "-0x1.383f4076ed14bp-4", "0x1.3809604af61aep-6",
     "0x1.260f3e2dbdcf9p-3", "0x1.a583823b062c2p-3", "-0x1.385526581d5b3p-4", "0x1.acff728bea5a6p-5"]]


def test_a_high_dimensional_seed_gives_the_same_points_to_rounding():
    got = np.asarray(MinkowskiDiamond(8).sprinkle(2, seed=7).coordinates())
    want = np.array([[float.fromhex(x) for x in row] for row in GOLDEN_DIRECT_D8])
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("d", [6, 7, 8, 12])
def test_the_diamond_is_sampled_uniformly_on_both_sides_of_the_rejection_limit(d):
    # Uniform in the diamond: (2h)^d and (r / h)^(d-1) are uniform on [0, 1] (h = min(t, 1 - t)
    # the slice's radius, r the point's), t below and above 1/2 equally likely, directions isotropic.
    X = np.asarray(MinkowskiDiamond(d).sprinkle(40_000, seed=d).coordinates())
    h = np.minimum(X[:, 0], 1.0 - X[:, 0])
    r = np.linalg.norm(X[:, 1:], axis=1)
    edges = np.linspace(0.0, 1.0, 11)
    for u in ((2 * h) ** d, (r / h) ** (d - 1)):
        counts = np.histogram(u, bins=edges)[0]
        chi2 = float(np.sum((counts - 4000) ** 2 / 4000))
        assert chi2 < 40, counts  # 9 degrees of freedom
    assert abs(np.mean(X[:, 0] < 0.5) - 0.5) < 0.01
    direction = X[:, 1:] / r[:, None]
    np.testing.assert_allclose((direction ** 2).mean(axis=0) * (d - 1), 1.0, atol=0.05)
    assert np.all(MinkowskiDiamond(d)._inside(X))


@pytest.mark.timed
def test_a_sprinkle_in_twenty_dimensions_takes_milliseconds():
    # Rejection from the box: acceptance 4e-9 at d = 20 (catalog 49), so forever.
    import time

    t = time.perf_counter()
    c = MinkowskiDiamond(20).sprinkle(2000, seed=1)
    assert time.perf_counter() - t < 2.0
    assert np.all(MinkowskiDiamond(20)._inside(np.asarray(c.coordinates())))


@pytest.mark.parametrize("d", [2, 4, 20, 300, 400, 10**4])
def test_the_volume_and_its_log_in_every_dimension(d):
    # catalog 209: the volume was 0.0 from d ~ 400 and nan at 10**6, and .density raised
    # ZeroDivisionError.
    import math

    st = MinkowskiDiamond(d)
    k = d - 1
    log_v = math.log(2) + k / 2 * math.log(math.pi) - math.lgamma(k / 2 + 1) - d * math.log(2) - math.log(d)
    assert st.log_volume() == pytest.approx(log_v, rel=1e-13)
    if log_v > -700:
        assert st.volume() == pytest.approx(math.exp(log_v), rel=1e-12)
    else:
        assert st.volume() == 0.0
    c = st.sprinkle(3, seed=1)
    assert c.density > 0 and not math.isnan(c.density)


def test_a_conformal_space_has_its_own_sampler_version(tmp_path):
    # DeSitter and FLRW changed their sampling alone (eta from its density, 2026-12-18): their
    # files say 3, and the other spaces keep the shared version (their seeds still hold).
    import pycauset.spacetime as spacetime

    assert spacetime._sampler_version(MinkowskiDiamond(2)) == _SAMPLER_VERSION == 2
    assert spacetime._sampler_version(DeSitter(2)) == 3
    c = DeSitter(3, eta0=-10.0, eta1=-0.1).sprinkle(40, seed=5)
    path = tmp_path / "ds.pycauset"
    pc.save(c, path)
    assert container._read_active_slot_and_typed_metadata(path)[2]["sampler"] == 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pc.load(path).seed == 5
