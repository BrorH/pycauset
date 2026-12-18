"""Conformally flat spaces on a diamond of their conformal chart (M7, #14): `DeSitter` (the flat
patch) and `FLRW` (flat slices, a = t^p). The order is Minkowski's in the conformal chart; the
conformance suite checks the volume, the sampling density and the order."""
from __future__ import annotations

import math
import pickle

import pycauset as pc
from pycauset.spacetime import FLRW, DeSitter, MinkowskiDiamond

import numpy as np
import pytest

native = pc._native

SPACES = [
    lambda d: DeSitter(d, eta0=-2.0, eta1=-1.0),
    lambda d: DeSitter(d, eta0=-3.0, eta1=-0.5, ell=2.0),
    lambda d: FLRW(d, p=2.0 / 3.0, eta0=1.0, eta1=2.0),
    lambda d: FLRW(d, p=0.5, eta0=0.2, eta1=3.0),
    lambda d: FLRW(d, p=0.0, eta0=1.0, eta1=2.0),
]


def _volume_reference(st, m=200_001):
    """The volume by a fine trapezoid rule over eta (the integrand is smooth on each half)."""
    d = st.dimension()
    e0, e1 = st._eta
    eta = np.linspace(e0, e1, m)
    r = np.minimum(eta - e0, e1 - eta)
    f = st.conformal_factor(eta) ** d * r ** (d - 1)
    ball = math.pi ** ((d - 1) / 2) / math.gamma((d - 1) / 2 + 1)
    return ball * float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(eta)))


@pytest.mark.parametrize("make", SPACES)
@pytest.mark.parametrize("d", [2, 3, 4])
def test_the_volume_is_the_integral_of_the_volume_element(make, d):
    st = make(d)
    assert st.volume() == pytest.approx(_volume_reference(st), rel=1e-8)


def test_p_zero_is_the_minkowski_diamond():
    for d in (2, 3, 4):
        st = FLRW(d, p=0.0, eta0=0.5, eta1=1.5)
        assert st.volume() == pytest.approx(MinkowskiDiamond(d).volume(), rel=1e-12)
        assert st.conformal_factor(1.0) == 1.0


@pytest.mark.parametrize("make", SPACES[:4])
@pytest.mark.parametrize("d", [2, 4])
def test_sampling_follows_the_volume_element(make, d):
    st = make(d)
    n = 40_000
    X = np.array(st.sprinkle(n, seed=1).coordinates())
    e0, e1 = st._eta
    assert np.all(st._inside(X))
    assert np.all(np.diff(X[:, 0]) >= 0)  # labelled in conformal time
    edges = np.linspace(e0, e1, 11)
    eta = np.linspace(e0, e1, 100_001)
    dens = st.conformal_factor(eta) ** d * np.minimum(eta - e0, e1 - eta) ** (d - 1)
    cdf = np.concatenate([[0.0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(eta))])
    cdf /= cdf[-1]
    expected = np.diff(np.interp(edges, eta, cdf)) * n
    counts = np.histogram(X[:, 0], bins=edges)[0]
    chi2 = float(np.sum((counts - expected) ** 2 / np.maximum(expected, 1)))
    assert chi2 < 40, (counts, expected)  # 9 degrees of freedom


@pytest.mark.parametrize("make", SPACES[:3])
@pytest.mark.parametrize("d", [2, 3, 4])
def test_the_order_is_minkowskis_in_the_conformal_chart_on_every_route(make, d):
    st = make(d)
    c = st.sprinkle(700, seed=d)
    X = np.array(c.coordinates())
    dt = X[None, :, 0] - X[:, None, 0]
    dx2 = np.sum((X[None, :, 1:] - X[:, None, 1:]) ** 2, axis=2)
    ref = (dt > 0) & (dt * dt > dx2)
    r = pc.CausalSet(n=700, spacetime=st, seed=d)  # the bits sprinkle of the same points
    np.testing.assert_array_equal(np.asarray(r.C), ref)
    x = pc.vector(np.linspace(-1.0, 1.0, 700))
    np.testing.assert_array_equal(np.asarray(c.C @ x), np.asarray(r.C @ x))
    assert c.C._pending
    assert list(c.longest_chain()) == list(r.longest_chain())
    np.testing.assert_array_equal(np.asarray(c.C), ref)
    if d == 2:  # the null coordinates' chart, as the diamond's
        pc.set_io_trace(True)
        try:
            c2 = st.sprinkle(700, seed=d)
            np.asarray(pc.matmul(c2.C, x))
            assert "order.route: points, dominance chart" in pc.last_io_trace()["kernels"]
        finally:
            pc.set_io_trace(False)


def test_files_pickles_and_arguments(tmp_path):
    for st in (DeSitter(3, eta0=-3.0, eta1=-1.5, ell=2.0), FLRW(4, p=0.5, eta0=1.0, eta1=1.5)):
        c = st.sprinkle(300, seed=4)
        path = tmp_path / "c.pycauset"
        pc.save(c, path)
        d = pc.load(path)
        assert d.spacetime == st and repr(d.spacetime) == repr(st)
        np.testing.assert_array_equal(np.asarray(d.coordinates()), np.asarray(c.coordinates()))
        assert pickle.loads(pickle.dumps(st)) == st and hash(pickle.loads(pickle.dumps(st))) == hash(st)
        assert pickle.loads(pickle.dumps(c)).spacetime == st
    assert DeSitter(2) != DeSitter(2, ell=2.0) and FLRW(2) != FLRW(3)
    for bad in (lambda: DeSitter(2, eta0=-1.0, eta1=0.5), lambda: DeSitter(2, eta0=-1.0, eta1=-2.0),
                lambda: DeSitter(2, ell=0.0), lambda: FLRW(2, p=1.0), lambda: FLRW(2, eta0=-1.0),
                lambda: FLRW(1)):
        with pytest.raises(ValueError):
            bad()
