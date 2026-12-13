"""The R1 workloads' answers at the sizes the benchmark times them (benchmarks/causal.py).

The benchmark compares times and never the results. Here every workload row's result is
compared with NumPy's on the same causal set, at the benchmark's sizes. Not in the default
gate (minutes, gigabytes): `python -m pytest tests/scale -q -p no:cacheprovider`.
PYCAUSET_SCALE=full adds n = 20,000 (order) and 3,000 (Pauli-Jordan).
"""
from __future__ import annotations

import os

import pycauset as pc  # before NumPy

import numpy as np
import pytest

from tests.conftest import to_np

FULL = os.environ.get("PYCAUSET_SCALE", "") == "full"
ORDER_N = [2000, 8000] + ([20000] if FULL else [])
PJ_N = [1000] + ([3000] if FULL else [])


def _ranks(Cb):
    """rank[j] = length of the longest chain ending at j (C upper triangular)."""
    rank = np.ones(Cb.shape[0], dtype=np.int64)
    for j in range(1, Cb.shape[0]):
        col = Cb[:j, j]
        if col.any():
            rank[j] = rank[:j][col].max() + 1
    return rank


@pytest.fixture(scope="module", params=[(d, n) for d in (2, 4) for n in ORDER_N], ids=lambda p: f"{p[0]}D-n{p[1]}")
def order(request):
    d, n = request.param
    cs = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(d), seed=1234)
    Cb = to_np(cs.C).astype(bool)
    return d, n, cs, Cb


def test_causal_matrix_is_a_strict_partial_order(order):
    d, n, cs, Cb = order
    assert Cb.shape == (n, n)
    assert not np.tril(Cb).any()  # labelled in time order: strictly upper triangular
    two_step = (Cb.astype(np.float32) @ Cb.astype(np.float32)) > 0
    assert not (two_step & ~Cb).any()  # transitive


def test_causal_matrix_matches_the_coordinates(order):
    d, n, cs, Cb = order
    pts = np.asarray(cs.coordinates(force=True))
    assert pts.shape == (n, d)
    ref = np.zeros((n, n), dtype=bool)
    for i0 in range(0, n, 512):
        p = pts[i0:i0 + 512, None, :]
        if d == 2:  # the light-cone form (MinkowskiDiamond::causality)
            t, x = pts[None, :, 0], pts[None, :, 1]
            ref[i0:i0 + 512] = (t - x > p[..., 0] - p[..., 1]) & (t + x > p[..., 0] + p[..., 1])
            continue
        dt = pts[None, :, 0] - p[..., 0]
        ref[i0:i0 + 512] = (dt > 0) & (dt * dt > np.sum((pts[None, :, 1:] - p[..., 1:]) ** 2, axis=-1))
    assert np.array_equal(Cb, ref)


def test_relation_fraction(order):
    d, n, cs, Cb = order
    assert cs.relation_fraction() == pytest.approx(np.count_nonzero(Cb) / (n * (n - 1) / 2), rel=1e-12)


def test_links(order):
    d, n, cs, Cb = order
    Cf = Cb.astype(np.float32)
    assert np.array_equal(to_np(cs.links()).astype(bool), Cb & ((Cf @ Cf) == 0))


def test_interval_sizes(order):
    d, n, cs, Cb = order
    C = cs.C
    got = to_np(pc.materialize(C @ C))
    Cf = Cb.astype(np.float32)  # exact: counts < 2^24
    assert np.array_equal(got.astype(np.int64), (Cf @ Cf).astype(np.int64))


def test_three_chains(order):
    d, n, cs, Cb = order
    if n > 8000 and not FULL:
        pytest.skip("minutes")
    got = to_np(pc.matrix_power(cs.C, 3))
    Cd = Cb.astype(np.float64)  # exact: counts < 2^53
    assert np.array_equal(got.astype(np.int64), (Cd @ Cd @ Cd).astype(np.int64))


def test_future_and_past_sizes(order):
    d, n, cs, Cb = order
    C = cs.C
    assert np.array_equal(to_np(C @ pc.ones(n, dtype="float64")), Cb.sum(axis=1).astype(np.float64))
    assert np.array_equal(to_np(C.T @ pc.ones(n, dtype="float64")), Cb.sum(axis=0).astype(np.float64))
    assert int(pc.sum(C)) == int(np.count_nonzero(Cb))


def test_longest_chain_and_layers(order):
    d, n, cs, Cb = order
    rank = _ranks(Cb)
    chain = np.asarray(cs.longest_chain())
    assert len(chain) == rank.max()
    assert all(Cb[a, b] for a, b in zip(chain[:-1], chain[1:]))
    layers = cs.layers()
    assert len(layers) == rank.max()
    for k, layer in enumerate(layers):
        assert np.array_equal(np.sort(np.asarray(layer)), np.flatnonzero(rank == k + 1))


def test_dimension_estimate(order):
    d, n, cs, Cb = order
    assert cs.myrheim_meyer_dimension() == pytest.approx(d, abs=0.15)


def test_save_and_load(order, tmp_path):
    d, n, cs, Cb = order
    path = tmp_path / "set.pycauset"
    cs.save(str(path))
    back = pc.CausalSet.load(str(path))
    assert np.array_equal(to_np(back.C).astype(bool), Cb)
    assert np.array_equal(np.asarray(back.coordinates(force=True)), np.asarray(cs.coordinates(force=True)))


# --- Pauli-Jordan ---------------------------------------------------------------------------

@pytest.fixture(scope="module", params=PJ_N, ids=lambda n: f"n{n}")
def pj(request):
    n = request.param
    cs = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=1234)
    C = cs.C
    Cd = to_np(C).astype(np.float64)
    iD_np = 0.5j * (Cd - Cd.T)
    return n, C, iD_np, np.linalg.eigvalsh(iD_np)


def test_pauli_jordan_matrix_and_product(pj):
    n, C, iD_np, w = pj
    iD = 0.5j * (C - C.T)
    assert np.array_equal(to_np(iD), iD_np)
    assert np.array_equal(to_np(pc.materialize(0.5j * (C - C.T))), iD_np)
    v = np.linspace(-1, 1, n) + 1j * np.linspace(2, -3, n)
    assert np.allclose(to_np(iD @ pc.vector(v)), iD_np @ v, rtol=1e-12, atol=1e-9)


def test_pauli_jordan_spectrum(pj):
    n, C, iD_np, w = pj
    scale = np.abs(w).max()
    iD = 0.5j * (C - C.T)
    assert np.allclose(np.sort(to_np(pc.eigvalsh(iD)).real), w, atol=1e-10 * scale)
    iD64 = (C - C.T).astype("complex_float32") * np.complex64(0.5j)
    assert np.allclose(np.sort(to_np(pc.eigvalsh(iD64)).real), w, atol=2e-4 * scale)
    vals, vecs = pc.eigh(iD)
    vals, vecs = to_np(vals), to_np(vecs)
    assert np.allclose(iD_np @ vecs, vecs * vals, atol=1e-9 * scale)
    assert np.allclose(vecs.conj().T @ vecs, np.eye(n), atol=1e-9)


def test_pauli_jordan_skew_and_top_k(pj):
    n, C, iD_np, w = pj
    scale = np.abs(w).max()
    A = 0.5 * (C - C.T)
    skew = to_np(pc.eigvals_skew(A, n))  # eigenvalues of the real antisymmetric D: i times w
    assert np.allclose(skew.real, 0, atol=1e-9 * scale)
    assert np.allclose(np.sort(skew.imag), w, atol=1e-9 * scale)
    k = 20
    top = to_np(pc.eigvals_arnoldi(A, k))
    want = np.sort(np.abs(w))[-k:]
    assert np.allclose(np.sort(np.abs(top)), want, atol=1e-7 * scale)
