"""The closure family (src/order/families/Closure.cpp) and the synthetic generators built on it.

NumPy is the oracle: the closure of the same direct relations by Warshall's algorithm, and for
transitive percolation the engine's pair draws recomputed here (SplitMix64 in Python integers).
"""

import math

import pycauset as pc
from pycauset import synthetic
from pycauset._internal.context import native
from pycauset.causet import _stream_key

import numpy as np
import pytest

M64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def to_np(c):
    return np.asarray(pc.to_numpy(c), dtype=bool)


def warshall(D):
    C = D.copy()
    for k in range(C.shape[0]):
        C |= C[:, k, None] & C[None, k, :]
    return C


def mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def percolation_draws(n, p, key):
    """The direct relations transitive percolation draws: pair (i, j) when the (j - i)-th output
    of row i's SplitMix64 stream is below p * 2^64."""
    threshold = int(math.ldexp(p, 64))
    D = np.zeros((n, n), bool)
    for i in range(n):
        row = mix((key + (i + 1) * GAMMA) & M64)
        for j in range(i + 1, n):
            D[i, j] = p >= 1 or mix((row + (j - i) * GAMMA) & M64) < threshold
    return D


def random_direct(n, density, rng):
    return np.triu(rng.random((n, n)) < density, 1)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 63, 64, 65, 127, 129, 200])
@pytest.mark.parametrize("density", [0.0, 0.02, 0.2, 1.0])
def test_closure_of_stored_bits_equals_warshall(n, density):
    D = random_direct(n, density, np.random.default_rng(n * 31 + int(density * 100)))
    C = native._closure(pc.causal_matrix(D))
    assert to_np(C).shape == (n, n)
    assert np.array_equal(to_np(C), warshall(D))


@pytest.mark.parametrize("n", [1, 5, 64, 130, 300])
def test_closure_of_edges_equals_warshall(n):
    D = random_direct(n, 3.0 / max(n, 1), np.random.default_rng(n))
    rows, cols = np.nonzero(D)
    ptr = np.zeros(n + 1, np.uint64)
    np.cumsum(np.bincount(rows, minlength=n), out=ptr[1:])
    edges = native._Edges(n, ptr, cols.astype(np.uint32))
    assert np.array_equal(to_np(native._closure(edges._matrix())), warshall(D))


def test_closure_of_a_closed_order_is_itself():
    from pycauset.spacetime import MinkowskiDiamond

    c = MinkowskiDiamond(2).sprinkle(300, seed=4)
    assert np.array_equal(to_np(native._closure(c.C)), to_np(c.C))


@pytest.mark.parametrize("n", [0, 1, 2, 70, 150])
@pytest.mark.parametrize("p", [0.0, 0.01, 0.1, 0.5, 1.0, 2.0**-12])
def test_percolation_is_the_closure_of_its_draws(n, p):
    seed = 7
    key = _stream_key(f"percolation v{synthetic._PERCOLATION_VERSION}", seed, n, repr(p))
    c = synthetic.transitive_percolation(p, n, seed=seed)
    assert np.array_equal(to_np(c.C), warshall(percolation_draws(n, p, key)))
    assert c.seed == seed
    c.validate()  # transitive by construction: validate agrees (it raises otherwise)


def test_percolation_is_reproducible_and_sizes_are_independent():
    a = synthetic.transitive_percolation(0.2, 100, seed=3)
    assert np.array_equal(to_np(a.C), to_np(synthetic.transitive_percolation(0.2, 100, seed=a.seed).C))
    b = synthetic.transitive_percolation(0.2, 101, seed=3)
    assert not np.array_equal(to_np(a.C), to_np(b.C)[:100, :100])


def test_percolation_relation_density_matches_the_model():
    # Pairs (i, i + 1) are related only directly: a Bernoulli(p) sample of n - 1 draws.
    n, p = 20000, 0.3
    C = synthetic.transitive_percolation(p, n, seed=1).C
    hits = sum(bool(C[i, i + 1]) for i in range(0, n - 1, 7))
    trials = len(range(0, n - 1, 7))
    assert abs(hits / trials - p) < 5 * math.sqrt(p * (1 - p) / trials)


@pytest.mark.parametrize("n", [0, 1, 2, 65, 130])
def test_chain(n):
    assert np.array_equal(to_np(synthetic.chain(n).C), np.triu(np.ones((n, n), bool), 1))


@pytest.mark.parametrize("dims", [(), (0,), (3,), (2, 3), (4, 1, 3), (3, 3, 3), (70,), (9, 8)])
def test_product_order(dims):
    n = math.prod(dims)
    expect = np.ones((n, n), bool)
    for x in np.unravel_index(np.arange(n), dims) if dims else ():
        expect &= x[:, None] <= x[None, :]
    np.fill_diagonal(expect, False)
    assert np.array_equal(to_np(synthetic.product_order(dims).C), expect)


def test_poset_closes_and_keeps_repeats_once():
    c = synthetic.poset([(0, 1), (1, 2), (0, 1), (3, 4)], n=6)
    D = np.zeros((6, 6), bool)
    for i, j in [(0, 1), (1, 2), (3, 4)]:
        D[i, j] = True
    assert np.array_equal(to_np(c.C), warshall(D))
    assert len(synthetic.poset([])) == 0


def test_poset_string_is_closed():
    c = pc.CausalSet("a < b, b < c, c < d")
    assert int(pc.sum(c.C)) == 6
