"""Edges, the order layer's third representation (src/order/Edges.cpp; M5, #12): a sparse strict
upper triangle as sorted lists. The links of a causal set are held this way (`c.L`).

* Route equality: every family over edges gives exactly what it gives over the stored bits of the
  same relation (the lists' shortcuts: products, counts and ranks in O(edges); the row blocks
  expanded from the lists for the rest, and with `points-rows`, which hides the lists).
* The links matrix: lists behind a read-only bool triangle with pending storage, kept in the
  causal matrix's derived-value cache; products, sums, ranks and the closures L +- L^T, the 4D
  Pauli-Jordan matrix's, read the lists without building L's bits.
"""
from __future__ import annotations

import warnings

import pycauset as pc
from pycauset.spacetime import MinkowskiDiamond

import numpy as np
import pytest

native = pc._native
requires_lazy = pytest.mark.skipif(not native._get_lazy(), reason="closures are written out with PYCAUSET_LAZY=0")


@pytest.fixture
def notice_every_build():
    old = native._set_build_notice_bytes(0)
    native._take_build_notices()
    yield
    native._set_build_notice_bytes(old)


@pytest.fixture(autouse=True)
def _restore_route():
    before = pc.set_order_route("auto")
    yield
    pc.set_order_route(before)


def _lists(dense):
    """(ptr, cols) of a strict upper triangle given as a dense 0 / 1 array."""
    n = dense.shape[0]
    ptr, cols = [0], []
    for i in range(n):
        js = np.flatnonzero(dense[i, i + 1:]) + i + 1
        cols.extend(js.tolist())
        ptr.append(len(cols))
    return np.array(ptr, dtype=np.uint64), np.array(cols, dtype=np.uint32)


def _random_triangle(n, p, seed):
    rng = np.random.default_rng(seed)
    return np.triu(rng.random((n, n)) < p, 1)


def _family_cases(n, rng, transitive):
    x = rng.standard_normal((n, 16))
    x[::5] *= 2.0**30
    yield "product", dict(x=x[:, 0])
    yield "product", dict(x=x[:, 0], transposed=True)
    yield "product", dict(x=x[:, :8], transposed=True)
    yield "product", dict(x=x[:, :4], one_digit=True)
    for w in (1, 4, 16):
        yield "closure", dict(x=x[:, :w], sign=-1)
        yield "closure", dict(x=x[:, :w], sign=1, one_digit=True)
    yield "product_int", dict(x=rng.integers(-(2**40), 2**40, n))
    yield "product_int", dict(x=rng.integers(-(2**40), 2**40, n), transposed=True)
    yield "count_product", dict(x=rng.random(n) < 0.5)
    yield "count_product", dict(x=rng.random(n) < 0.5, transposed=True)
    yield "relation_count", {}
    yield "chain_ranks", {}
    if transitive:
        yield "links", {}
    yield "materialise", {}


def _check_families(dense, transitive):
    n = dense.shape[0]
    ptr, cols = _lists(dense)
    E = native._Edges(n, ptr, cols)
    assert len(E) == n and E.edges == len(cols)
    B = native._order_family(E, "materialise")  # the row blocks expanded from the lists
    S = pc.causal_matrix(dense.astype(bool))
    for fam, kw in _family_cases(n, np.random.default_rng(n), transitive):
        a = native._order_family(S, fam, **kw)
        b = native._order_family(E, fam, **kw)
        if isinstance(a, int):
            assert a == b, fam
        else:
            np.testing.assert_array_equal(np.asarray(b), np.asarray(a), err_msg=f"{fam} {kw.keys()}")
    return B


@pytest.mark.parametrize("n", [1, 2, 63, 64, 65, 700])
@pytest.mark.parametrize("p", [0.0, 0.01, 0.2])
def test_every_family_gives_the_same_values_on_edges_and_on_stored_bits(n, p):
    _check_families(_random_triangle(n, p, n), transitive=False)


@pytest.mark.parametrize("d", [2, 4])
def test_a_causal_order_held_as_edges_answers_every_family(d):
    C = np.asarray(pc.CausalSet(n=600, spacetime=MinkowskiDiamond(d), seed=3).C)
    _check_families(C, transitive=True)


def test_bad_lists_are_refused():
    with pytest.raises(ValueError, match="not strictly increasing"):
        native._Edges(3, np.array([0, 2, 2, 2]), np.array([2, 1]))
    with pytest.raises(ValueError, match="not strictly increasing"):
        native._Edges(3, np.array([0, 1, 1, 1]), np.array([0]))  # below the diagonal
    with pytest.raises(ValueError, match="do not match"):
        native._Edges(3, np.array([0, 1, 1]), np.array([2]))


@pytest.mark.parametrize("d", [2, 3, 4])
def test_the_links_are_lists_equal_to_the_bit_formula(d):
    c = MinkowskiDiamond(d).sprinkle(800, seed=d)
    L = c.L
    ptr, cols = native._edges_lists(L)
    C = np.asarray(c.C).astype(np.int64)
    ref = (C == 1) & ((C @ C) == 0)
    rp, rc = _lists(ref)
    np.testing.assert_array_equal(ptr, rp.astype(np.int64))
    np.testing.assert_array_equal(cols, rc.astype(np.int64))
    np.testing.assert_array_equal(np.asarray(L), ref)


def test_the_links_are_kept_and_read_only():
    c = MinkowskiDiamond(4).sprinkle(1000, seed=1)
    L1 = c.L
    hits = native._derived_cache_stats()[0]
    L2 = c.L
    assert native._derived_cache_stats()[0] > hits
    a, b = native._edges_lists(L1), native._edges_lists(L2)
    np.testing.assert_array_equal(a[1], b[1])
    with pytest.raises(Exception):
        L1[0, 1] = True
    M = L1.copy()  # a copy is the user's: writable stored bits
    M[0, 1] = not M[0, 1]
    assert native._edges_lists(M) is None


@requires_lazy
def test_the_links_answer_from_their_lists_without_bits(notice_every_build):
    c = MinkowskiDiamond(4).sprinkle(1500, seed=5)
    r = pc.CausalSet(n=1500, spacetime=MinkowskiDiamond(4), seed=5)
    L = c.L
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
        R = pc.causal_matrix(np.asarray(r.L))  # the same links as stored bits
    x = pc.vector(np.random.default_rng(2).standard_normal(1500))
    with warnings.catch_warnings():
        warnings.simplefilter("error", pc.PyCausetPerformanceWarning)
        for name, op in {
            "L @ x": lambda M: M @ x,
            "L.T @ x": lambda M: M.T @ x,
            "x @ L": lambda M: x @ M,
            "sum": lambda M: pc.sum(M),
            "(L - L.T) @ x": lambda M: (M - M.T) @ x,
            "0.5 (L + L.T) @ x": lambda M: (0.5 * (M + M.T)) @ x,
            "elements": lambda M: [M[i, j] for i in range(0, 1500, 37) for j in range(0, 1500, 41)],
            "ranks": lambda M: native._chain_ranks(M),
        }.items():
            a, b = op(L), op(R)
            if isinstance(a, list):
                assert a == b, name
            else:
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=name)
            assert L._pending, f"{name} built the bits"
    assert native._take_build_notices() == []
    with pytest.warns(pc.PyCausetPerformanceWarning, match="held as lists"):
        np.asarray(L)
    assert not L._pending


@requires_lazy
def test_the_4d_pauli_jordan_eigenvalues_are_the_stored_links_bit_for_bit():
    st = MinkowskiDiamond(4)
    c = st.sprinkle(3000, seed=4)
    iD = c.pauli_jordan()
    ev = np.asarray(pc.eigvalsh(iD, k=6))
    L = c.L
    assert L._pending  # the eigensolver read the lists
    R = pc.causal_matrix(np.asarray(L))
    a = float(np.sqrt(c.density) / (2 * np.pi * np.sqrt(6)))
    ref = np.asarray(pc.eigvalsh(1j * a * (R - R.T), k=6))
    np.testing.assert_array_equal(ev, ref)


def test_forced_routes_give_the_same_links_values():
    out = {}
    for route in ("auto", "points", "points-rows", "bits"):
        pc.set_order_route(route)
        c = MinkowskiDiamond(4).sprinkle(900, seed=8)
        x = pc.vector(np.linspace(-1.0, 1.0, 900))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
            out[route] = (np.asarray((c.L - c.L.T) @ x), int(pc.sum(c.L)), list(native._chain_ranks(c.L)))
    for route, v in out.items():
        np.testing.assert_array_equal(v[0], out["auto"][0], err_msg=route)
        assert v[1:] == out["auto"][1:], route
