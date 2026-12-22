"""Causal set research workflows end to end: chains of operations as a researcher runs them
(sprinkle, causal matrix, links, intervals, propagators, Pauli-Jordan, Sorkin-Johnston vacuum,
entanglement entropy, Benincasa-Dowker operators, unions of sets, saving partway and going on),
each result checked against an independent NumPy calculation from the coordinates or the bits,
never against PyCauset itself. The single operations have their own tests; these pin how they
combine (the workflow hunt of 2026-12-22 found every chain here right on r2 04df2ad)."""
from __future__ import annotations

import math

import pycauset as pc
from pycauset.spacetime import FLRW, DeSitter, KOrder, MinkowskiDiamond

import numpy as np
import pytest

N = pc.to_numpy


def _order_from_points(x: np.ndarray) -> np.ndarray:
    """i < j iff t_j - t_i > |x_j - x_i| (time and space coordinates; conformal for de Sitter / FLRW)."""
    dt = x[None, :, 0] - x[:, None, 0]
    dx2 = ((x[None, :, 1:] - x[:, None, 1:]) ** 2).sum(-1)
    return (dt > 0) & (dt * dt > dx2)


def _links(c: np.ndarray) -> np.ndarray:
    cf = c.astype(np.float64)  # BLAS; counts below 2**53 are exact
    return c & ((cf @ cf) == 0)


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def _sj_wightman(idelta: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(idelta)
    p = w > 0
    return (v[:, p] * w[p]) @ v[:, p].conj().T


@pytest.mark.parametrize(
    "space", [MinkowskiDiamond(2), MinkowskiDiamond(3), MinkowskiDiamond(4), DeSitter(2), FLRW(3)],
    ids=repr)
def test_sprinkle_to_links_intervals_chains(space):
    c = space.sprinkle(300, seed=8)
    order = _order_from_points(np.asarray(c.coordinates()))
    np.testing.assert_array_equal(N(c.C).astype(bool), order)
    np.testing.assert_array_equal(N(c.links()).astype(bool), _links(order))
    p = order.astype(np.int64) @ order.astype(np.int64)
    np.testing.assert_array_equal(N(c.C @ c.C).astype(np.int64), p)
    ab = c.interval_abundances(4)
    np.testing.assert_array_equal(ab, np.bincount(p[order], minlength=5)[:5])
    for k, layer in enumerate(c.interval_layers(3)):
        np.testing.assert_array_equal(N(layer).astype(bool), order & (p == k))
    x, y = 3, int(np.flatnonzero(order[3])[-1])
    np.testing.assert_array_equal(c.interval(x, y), np.flatnonzero(order[x] & order[:, y]))
    # height by dynamic programming over the time labels
    h = np.ones(300, int)
    for j in range(300):
        before = np.flatnonzero(order[:j, j])
        if len(before):
            h[j] = h[before].max() + 1
    chain = c.longest_chain()
    assert len(chain) == h.max() == len(c.layers())
    assert all(order[a, b] for a, b in zip(chain[:-1], chain[1:]))
    assert c.relation_fraction() == pytest.approx(order.sum() / (300 * 299 / 2), rel=1e-14)
    np.testing.assert_array_equal(N(pc.sum(c.C, axis=0)), order.sum(0))


@pytest.mark.parametrize("k", [2, 3])
def test_korder_is_the_coordinate_product_order(k):
    c = KOrder(k).sprinkle(250, seed=k)
    x = np.asarray(c.coordinates())
    np.testing.assert_array_equal(N(c.C).astype(bool), np.all(x[None] > x[:, None], axis=-1))


@pytest.mark.parametrize("cdtype, tol", [("complex128", 1e-10), ("complex64", 1e-4)])
def test_2d_pauli_jordan_to_sj_vacuum(cdtype, tol):
    """iD = (i/2)(C - C^T); its positive part W from the eigenvectors, built with PyCauset
    products; W - W^T = iD, W positive semi-definite, trace W = sum of positive eigenvalues."""
    n = 240
    c = MinkowskiDiamond(2).sprinkle(n, seed=5)
    cn = N(c.C).astype(float)
    ref = 0.5j * (cn - cn.T)
    iD = c.pauli_jordan().astype(cdtype)
    assert _rel(N(iD), ref) < tol
    w, v = pc.eigh(iD)
    wn = N(w)
    npos = int((wn > 0).sum())
    vp = v[:, n - npos:]
    W = vp @ pc.diag(w[n - npos:]) @ vp.H
    wref = _sj_wightman(ref)
    assert _rel(N(W), wref) < tol
    assert _rel(N(W - W.T), ref) < tol
    lam = np.linalg.eigvalsh(ref)
    assert abs(complex(pc.trace(W)) - lam[lam > 0].sum()) < tol * lam[lam > 0].sum()
    # the leading modes alone (a truncated SJ state)
    wk, vk = pc.eigh(iD, k=4)
    top = lam[np.argsort(-np.abs(lam), kind="stable")][:4]
    np.testing.assert_allclose(np.sort(N(wk)), np.sort(top), rtol=max(tol, 1e-6))
    vkn = N(vk)
    assert np.linalg.norm(ref @ vkn - vkn * N(wk)) < 10 * max(tol, 1e-6) * abs(lam).max()


def test_4d_pauli_jordan_from_links_and_density_through_restrict():
    c = MinkowskiDiamond(4).sprinkle(500, seed=3)
    a = math.sqrt(c.density) / (2 * math.pi * math.sqrt(6))
    ln = N(c.links()).astype(float)
    ref = 1j * a * (ln - ln.T)
    assert _rel(N(c.pauli_jordan()), ref) < 1e-13
    assert _rel(N(pc.pauli_jordan(c.C, d=4, density=c.density)), ref) < 1e-13
    lam = np.linalg.eigvalsh(ref)
    np.testing.assert_allclose(N(pc.eigvalsh(c.pauli_jordan())), lam, atol=1e-10 * abs(lam).max())
    # an Alexandrov interval as a set of its own keeps the parent's density
    order = N(c.C).astype(bool)
    sub = c.restrict(c.interval(0, int(np.flatnonzero(order[0])[-1])))
    ls = N(sub.links()).astype(float)
    assert sub.density == pytest.approx(c.density)
    assert _rel(N(sub.pauli_jordan()), 1j * a * (ls - ls.T)) < 1e-13


def test_sj_entanglement_entropy_of_a_sub_diamond():
    """Sorkin's spacetime entropy S = sum mu log|mu| of W_R v = mu iD_R v on the image of iD_R,
    for a sub-diamond R: restrict gives iD_R, PyCauset's eigh and eigvals solve the problem."""
    c = MinkowskiDiamond(2).sprinkle(400, seed=2)
    cn = N(c.C).astype(float)
    ref = 0.5j * (cn - cn.T)
    wfull = _sj_wightman(ref)
    x = np.asarray(c.coordinates())
    u, v = x[:, 0] + x[:, 1], x[:, 0] - x[:, 1]
    region = np.flatnonzero((np.abs(u - 0.5) < 0.25) & (np.abs(v - 0.5) < 0.25))
    assert len(region) > 40
    wr = wfull[np.ix_(region, region)]

    def entropy(mu):
        mu = np.real(mu)
        mu = mu[np.abs(mu) > 1e-12]
        return float(np.sum(mu * np.log(np.abs(mu))))

    dw, dv = np.linalg.eigh(ref[np.ix_(region, region)])
    keep = np.abs(dw) > 1e-8 * np.abs(dw).max()
    q = dv[:, keep]
    s_ref = entropy(np.linalg.eigvals(np.diag(1 / dw[keep]) @ (q.conj().T @ wr @ q)))

    sub = c.restrict(region)
    pw, pv = pc.eigh(sub.pauli_jordan())
    pwn = N(pw)
    cols = np.flatnonzero(np.abs(pwn) > 1e-8 * np.abs(pwn).max())
    qp = pc.matrix(N(pv)[:, cols])
    m = pc.diag(pc.vector(1 / pwn[cols].astype(complex))) @ (qp.H @ pc.matrix(wr) @ qp)
    assert entropy(N(pc.eigvals(m))) == pytest.approx(s_ref, rel=1e-8)


@pytest.mark.parametrize("d, coef, diag", [(2, (1, -2, 1), -0.5), (4, (1, -9, 16, -8), -1.0)])
def test_benincasa_dowker_operator_from_interval_layers(d, coef, diag, tmp_path):
    """B = pref (diag I + sum_k coef_k L_k^T), L_k the pairs with k elements between, built from
    interval_layers with lazy sums; saved, reloaded and applied to a field."""
    n = 300
    c = MinkowskiDiamond(d).sprinkle(n, seed=d)
    rho = c.density
    pref = 4 * rho if d == 2 else 4 / math.sqrt(6) * math.sqrt(rho)
    order = N(c.C).astype(bool)
    p = order.astype(np.int64) @ order.astype(np.int64)
    ref = diag * np.eye(n) + sum(k * (order & (p == j)).T for j, k in enumerate(coef))
    ref = pref * ref
    B = diag * pc.identity(n)
    for k, layer in zip(coef, c.interval_layers(len(coef))):
        B = B + k * layer.T
    B = pref * B
    assert _rel(N(B), ref) < 1e-13
    phi = np.asarray(c.coordinates())[:, 0] ** 2
    assert _rel(N(B @ pc.vector(phi)), ref @ phi) < 1e-13
    pc.save(B, tmp_path / "B.pycauset")
    back = pc.load(tmp_path / "B.pycauset")
    assert _rel(N(back @ pc.vector(phi)), ref @ phi) < 1e-13


def test_massive_retarded_propagator_compute_k():
    c = MinkowskiDiamond(2).sprinkle(300, seed=7)
    cn = N(c.C).astype(float)
    for a in (2.0, 0.3, -5.0):
        ref = cn @ np.linalg.inv(a * np.eye(300) + cn)
        assert _rel(N(pc.compute_k(c.C, a)), ref) < 1e-9
        assert _rel(N(pc.compute_k(c.C.T, a)), ref.T) < 1e-9


def test_unions_of_sets_as_block_matrices():
    """Parallel (block diagonal) and series (everything in the first before the second)
    compositions of two sets of different dimensions, as a causal set of their own."""
    c1 = MinkowskiDiamond(2).sprinkle(130, seed=1)
    c2 = MinkowskiDiamond(4).sprinkle(90, seed=2)
    o1, o2 = N(c1.C).astype(bool), N(c2.C).astype(bool)
    for before in (False, True):
        top = pc.ones((130, 90), dtype="bool") if before else pc.zeros((130, 90), dtype="bool")
        g = pc.block([[c1.C, top], [pc.zeros((90, 130), dtype="bool"), c2.C]])
        ref = np.block([[o1, np.full((130, 90), before)], [np.zeros((90, 130), bool), o2]])
        np.testing.assert_array_equal(N(g).astype(bool), ref)
        np.testing.assert_array_equal(N(g @ g).astype(np.int64), ref.astype(np.int64) @ ref.astype(np.int64))
        u = pc.causet(g)
        np.testing.assert_array_equal(N(u.links()).astype(bool), _links(ref))
        assert _rel(N(pc.pauli_jordan(u, d=2)), 0.5j * (ref.astype(float) - ref.T)) < 1e-14
        p = ref.astype(np.int64) @ ref.astype(np.int64)
        np.testing.assert_array_equal(u.interval_abundances(5), np.bincount(p[ref], minlength=6)[:6])
    # the two Pauli-Jordan matrices side by side: the spectrum is the union
    d1, d2 = c1.pauli_jordan(), c2.pauli_jordan()
    g = pc.block([[d1, pc.zeros((130, 90), dtype="complex128")], [pc.zeros((90, 130), dtype="complex128"), d2]])
    lam = np.sort(np.concatenate([np.linalg.eigvalsh(N(d1)), np.linalg.eigvalsh(N(d2))]))
    np.testing.assert_allclose(N(pc.eigvalsh(g)), lam, atol=1e-10 * abs(lam).max())
    top = lam[np.argsort(-np.abs(lam), kind="stable")][:4]
    np.testing.assert_allclose(np.sort(N(pc.eigvalsh(g, k=4))), np.sort(top), rtol=1e-6)


@pytest.mark.parametrize("dtype, tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_float_causal_matrix_products_and_spectra(dtype, tol):
    n = 400
    c = MinkowskiDiamond(2).sprinkle(n, seed=4)
    cn = N(c.C).astype(np.float64)
    f = c.C.astype(dtype)
    v = np.random.default_rng(0).standard_normal(n)
    r = N(f @ pc.vector(v.astype(dtype)))
    assert r.dtype == np.dtype(dtype) and _rel(r, cn @ v) < tol
    np.testing.assert_array_equal(N(f @ f), (cn @ cn).astype(dtype))  # counts, exact in both
    lam = np.linalg.eigvalsh(cn + cn.T)
    w = N(pc.eigvalsh(f + f.T))
    assert w.dtype == np.dtype(dtype)
    np.testing.assert_allclose(w, lam, atol=10 * tol * abs(lam).max())
    skew = N(pc.eigvals_skew(0.5 * (f - f.T), 4))
    pj = np.sort(np.abs(np.linalg.eigvalsh(0.5j * (cn - cn.T))))[-4:]
    np.testing.assert_allclose(np.sort(np.abs(skew)), pj, rtol=10 * tol)


def test_save_partway_reload_and_continue(tmp_path):
    """Save the set, its links, iD and the eigenvectors; reload each and finish W."""
    n = 300
    c = MinkowskiDiamond(2).sprinkle(n, seed=9)
    order = N(c.C).astype(bool)
    c.save(tmp_path / "c.pycauset")
    c2 = pc.load(tmp_path / "c.pycauset")
    np.testing.assert_array_equal(N(c2.C).astype(bool), order)
    np.testing.assert_array_equal(np.asarray(c2.coordinates()), np.asarray(c.coordinates()))
    assert c2.density == c.density
    pc.save(c2.links(), tmp_path / "L.pycauset")
    np.testing.assert_array_equal(N(pc.load(tmp_path / "L.pycauset")).astype(bool), _links(order))
    pc.save(c2.pauli_jordan(), tmp_path / "iD.pycauset")
    iD = pc.load(tmp_path / "iD.pycauset")
    ref = 0.5j * (order.astype(float) - order.T)
    assert _rel(N(iD), ref) < 1e-15
    w, v = pc.eigh(iD)
    pc.save(w, tmp_path / "w.pycauset")
    pc.save(v, tmp_path / "v.pycauset")
    w, v = pc.load(tmp_path / "w.pycauset"), pc.load(tmp_path / "v.pycauset")
    npos = int((N(w) > 0).sum())
    vp = v[:, n - npos:]
    W = vp @ pc.diag(w[n - npos:]) @ vp.H
    pc.save(W, tmp_path / "W.pycauset")
    back = pc.load(tmp_path / "W.pycauset")
    assert _rel(N(back), _sj_wightman(ref)) < 1e-10
    assert _rel(N(back - back.T), ref) < 1e-10


def test_workflow_past_the_memory_limit():
    """The bits (2.25 MB) above a small limit: relations, links, abundances and the SJ top
    eigenpairs, checked against NumPy from the coordinates."""
    n = 6000
    old = pc.get_memory_limit()
    try:
        pc.set_memory_limit(1)
        c = MinkowskiDiamond(2).sprinkle(n, seed=11)
        x = np.asarray(c.coordinates())
        v = np.random.default_rng(0).standard_normal(n)
        order = _order_from_points(x)
        assert c.relation_fraction() == pytest.approx(order.sum() / (n * (n - 1) / 2), rel=1e-14)
        np.testing.assert_allclose(N(c.C @ pc.vector(v), allow_huge=True), order @ v, rtol=1e-12, atol=1e-9)
        nlinks = int(_links(order).sum())
        assert int(pc.sum(c.links())) == nlinks
        assert c.interval_abundances(1)[0] == nlinks
        w, vec = pc.eigh(c.pauli_jordan(), k=4)
        w, vec = N(w, allow_huge=True), N(vec, allow_huge=True)
        ref = 0.5j * (order.astype(float) - order.T)
        for j in range(4):
            assert np.linalg.norm(ref @ vec[:, j] - w[j] * vec[:, j]) < 1e-5 * abs(w[j])
        assert w[0] == pytest.approx(-w[1]) and w[2] == pytest.approx(-w[3])  # +-lambda pairs
    finally:
        pc.set_memory_limit(old)
