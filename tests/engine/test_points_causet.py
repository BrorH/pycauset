"""Causal sets of stored points (M4, #11; documentation/internals/Order Layer.md, "The causal
matrix of a representation").

`st.sprinkle(n, seed)` stores the points; `c.C` is the causal matrix of the points, whose bits
are built only by an operation that needs them. The oracle is a set built from the stored bits
of the same sprinkle (`causet(st.sprinkle(n, seed=seed).C.copy())`, the stored route): the same
order, so every value must agree with it exactly, and the operations the order layer answers must
leave the bits unbuilt (`C._pending`).
"""
from __future__ import annotations

import pickle
import warnings

import pycauset as pc
from pycauset.causet import _stream_seed
from pycauset.spacetime import MinkowskiDiamond

import numpy as np
import pytest

native = pc._native

# The closures C - C.T and C + C.T are lazy views (over the points) only with lazy results on;
# PYCAUSET_LAZY=0 writes them out (their write-out builds the bits, as planned).
requires_lazy = pytest.mark.skipif(not native._get_lazy(), reason="closures are lazy views only with lazy results")


@pytest.fixture
def notice_every_build():
    """Announce every unplanned build (the default threshold is 64 MiB of bits)."""
    old = native._set_build_notice_bytes(0)
    native._take_build_notices()
    yield
    native._set_build_notice_bytes(old)


def _pair(d, n, seed=7):
    """A sprinkle (its bits not built) and a set of the same order as stored bits."""
    st = MinkowskiDiamond(d)
    with warnings.catch_warnings():  # the oracle's bits: built on purpose, of any size
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
        bits = st.sprinkle(n, seed=seed).C.copy()
    return st.sprinkle(n, seed=seed), pc.causet(bits, spacetime=st, validate=False)


def _interval_order(x):
    """u < v iff t_v > t_u and (t_v - t_u)^2 > |x_v - x_u|^2, above the diagonal (NumPy)."""
    dt = x[None, :, 0] - x[:, None, 0]
    dx2 = ((x[None, :, 1:] - x[:, None, 1:]) ** 2).sum(-1)
    return np.triu((dt > 0) & (dt * dt > dx2), 1)


def _same(a, b):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("d", [2, 3, 4])
@pytest.mark.parametrize("n", [0, 1, 2, 65, 700])
def test_a_sprinkle_stores_its_points_and_its_order_is_theirs(d, n):
    c, r = _pair(d, n)
    assert c.n == n and len(c) == n and c.seed == 7 and c.spacetime == MinkowskiDiamond(d)
    assert c.coordinates().shape == (n, d)
    stream = _stream_seed(7, n, MinkowskiDiamond(d))
    x = np.asarray(native._sprinkle_points(MinkowskiDiamond(d)._native_spacetime(), n, stream).coordinates)
    _same(c.coordinates(), x.reshape(n, d))
    if n:
        _same(c.coordinates([0, -1]), x[[0, -1]])
    assert c.C._pending
    assert pc.sum(c.C != r.C) == 0  # (a comparison reads every element: builds the bits)
    if n:
        _same(np.asarray(c.C).astype(bool), _interval_order(x))
    assert list(c.labels) == list(range(n))


@requires_lazy
@pytest.mark.parametrize("d", [2, 4])
def test_the_order_layers_operations_answer_from_the_points(d, notice_every_build):
    n = 1500
    c, r = _pair(d, n)
    x = pc.vector(np.random.default_rng(1).standard_normal(n))
    ops = {
        "C @ x": lambda C: C @ x,
        "C.T @ x": lambda C: C.T @ x,
        "x @ C": lambda C: x @ C,
        "sum": lambda C: pc.sum(C),
        "(C - C.T) @ x": lambda C: (C - C.T) @ x,
        "0.5 (C + C.T) @ x": lambda C: (0.5 * (C + C.T)) @ x,
        "0.25 C @ x": lambda C: (0.25 * C) @ x,
        "elements": lambda C: [C[i, j] for i in range(0, n, 97) for j in range(0, n, 89)],
        "transposed elements": lambda C: [C.T[i, j] for i in range(0, n, 97) for j in range(0, n, 89)],
        "ranks": lambda C: native._chain_ranks(C),
        "longest chain": lambda C: native._longest_chain(C),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", pc.PyCausetPerformanceWarning)
        for name, op in ops.items():
            a, b = op(c.C), op(r.C)
            if isinstance(a, list):
                assert a == b, name
            else:
                _same(a, b)
            assert c.C._pending, f"{name} built the bits"
        # The methods of the set read rows and columns from the points too.
        for e in (0, 17, n // 2, n - 1):
            _same(c.past(e), r.past(e))
            _same(c.future(e), r.future(e))
        _same(c.interval(3, n - 5), r.interval(3, n - 5))
        assert [list(layer) for layer in c.layers()] == [list(layer) for layer in r.layers()]
        assert c.relation_fraction() == r.relation_fraction()
        assert c.is_chain(list(c.longest_chain())) and c.is_antichain(list(c.layers()[0][:5]))
        assert c.C._pending
        # The links: in 2D the chart's sweep, from the points; otherwise they ask for rows on demand
        # (each row from the points costs n pair tests every time), so the planner builds the bits
        # first, as planned (no notice). Either way the links are lists.
        a, b = native._edges_lists(c.L), native._edges_lists(r.L)
        _same(a[0], b[0])
        _same(a[1], b[1])
        assert c.C._pending == (d == 2)
    assert native._take_build_notices() == []


@requires_lazy  # (eager: 1j * (C - C.T) is a 25.6 GB dense matrix at n = 40,000)
def test_2d_eigenvalues_run_on_the_points_and_agree_bit_for_bit(notice_every_build):
    c, r = _pair(2, 40000, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pc.PyCausetPerformanceWarning)
        a = np.asarray(pc.eigvalsh(1j * (c.C - c.C.T), k=6))
    _same(a, pc.eigvalsh(1j * (r.C - r.C.T), k=6))
    assert c.C._pending  # (the chart: faster than the bits, never built)


@requires_lazy
def test_4d_eigenvalues_build_the_bits_as_planned_and_agree(notice_every_build):
    c, r = _pair(4, 40000, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pc.PyCausetPerformanceWarning)  # planned: no notice
        a = np.asarray(pc.eigvalsh(1j * (c.C - c.C.T), k=6))
    _same(a, pc.eigvalsh(1j * (r.C - r.C.T), k=6))
    assert not c.C._pending  # (no chart: the bits pay within a few passes)


@requires_lazy  # PYCAUSET_LAZY=0 writes C - C^T out first: that write-out is announced
def test_a_dense_eigensolver_builds_the_bits_without_a_notice(notice_every_build):
    c, r = _pair(4, 400)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pc.PyCausetPerformanceWarning)
        _same(pc.eigvalsh(1j * (c.C - c.C.T)), pc.eigvalsh(1j * (r.C - r.C.T)))


def test_an_operation_that_reads_every_element_builds_the_bits_once_with_a_notice(notice_every_build):
    c, r = _pair(4, 900)
    with pytest.warns(pc.PyCausetPerformanceWarning, match="building the bits of the causal matrix") as w:
        _same(np.asarray(c.C), np.asarray(r.C))
    assert len([m for m in w if issubclass(m.category, pc.PyCausetPerformanceWarning)]) == 1
    assert not c.C._pending
    with warnings.catch_warnings():
        warnings.simplefilter("error", pc.PyCausetPerformanceWarning)  # once per set
        _same(c.C @ c.C, r.C @ r.C)


def test_the_path_count_builds_the_bits_as_planned(notice_every_build, roomy):
    # C @ C reads its operands through the order layer (the paths family): B's rows on demand,
    # so the planner builds the bits first, as planned (no notice). It was the one operation
    # whose pool workers touched the bits first (announced after the operation).
    c, r = _pair(4, 900)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pc.PyCausetPerformanceWarning)
        _same(c.C @ c.C, r.C @ r.C)
    assert not c.C._pending
    assert native._take_build_notices() == []


def test_an_error_filter_stops_the_build_and_the_set_stays_on_its_points(notice_every_build):
    c, r = _pair(4, 900)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pc.PyCausetPerformanceWarning)
        with pytest.raises(pc.PyCausetPerformanceWarning):
            np.asarray(c.C)
    assert c.C._pending
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
        _same(np.asarray(c.C), np.asarray(r.C))  # the next read builds them


def test_small_builds_are_not_announced():
    c, r = _pair(4, 900)  # 50 kB of bits, below the 64 MiB default
    with warnings.catch_warnings():
        warnings.simplefilter("error", pc.PyCausetPerformanceWarning)
        _same(np.asarray(c.C), np.asarray(r.C))


def test_a_sprinkle_is_read_only_and_its_copies_are_writable():
    s = MinkowskiDiamond(2).sprinkle(200, seed=7)
    assert not s.C.writeable
    with pytest.raises(ValueError, match="read-only"):
        s.C[0, 5] = True
    D = s.C.copy()
    assert D.writeable
    D[0, 5] = not bool(D[0, 5])
    assert bool(D[0, 5]) != bool(s.C[0, 5])
    T = s.C.T  # a view writes to its own copy of the storage
    T[5, 0] = not bool(T[5, 0])
    assert bool(T[5, 0]) != bool(s.C[0, 5])


def test_a_set_built_from_a_matrix_leaves_the_users_matrix_writable():
    M = MinkowskiDiamond(2).sprinkle(50, seed=1).C.copy()
    s = pc.CausalSet(matrix=M)
    before = bool(M[0, 49])
    M[0, 49] = not before
    assert bool(s.C[0, 49]) == before  # the set keeps its order


@pytest.mark.parametrize("d", [2, 4])
def test_saving_writes_the_points_and_the_results(tmp_path, d):
    c, r = _pair(d, 1200)
    total = pc.sum(c.C)
    ev = np.asarray(pc.eigvalsh(1j * (c.C - c.C.T)))  # (the full spectrum is a derived value; top-k is not)
    f = tmp_path / "c.pycauset"
    c.save(f)
    # The points, the spectrum and small metadata, not the bits (90 kB), which the spectrum built.
    assert f.stat().st_size < 1200 * d * 8 + 1200 * 8 + 64 * 1024
    c2 = pc.load(f)
    assert isinstance(c2, pc.CausalSet) and c2.seed == 7 and c2.spacetime == MinkowskiDiamond(d)
    _same(c2.coordinates(), c.coordinates())
    assert c2.C._pending and not c2.C.writeable
    hits = native._derived_cache_stats()[0]
    assert pc.sum(c2.C) == total
    _same(pc.eigvalsh(1j * (c2.C - c2.C.T)), ev)
    # The saved results, not recomputed (eagerly, 1j * (C - C.T) is a new matrix with its own cache).
    assert native._derived_cache_stats()[0] >= hits + (2 if native._get_lazy() else 1)
    assert pc.sum(c2.C != r.C) == 0


def test_keep_matrix_also_writes_the_bits(tmp_path):
    c, r = _pair(4, 3000)
    f = tmp_path / "c.pycauset"
    with warnings.catch_warnings():
        warnings.simplefilter("error", pc.PyCausetPerformanceWarning)  # asked for: no notice
        native._set_build_notice_bytes(0)
        try:
            c.save(f, keep_matrix=True)
        finally:
            native._set_build_notice_bytes(64 << 20)
    c2 = pc.load(f)
    assert not c2.C._pending and not c2.C.writeable
    _same(c2.coordinates(), c.coordinates())
    assert pc.sum(c2.C != r.C) == 0 and c2.seed == 7


def test_a_pickled_set_carries_its_points():
    c, r = _pair(3, 500)
    c2 = pickle.loads(pickle.dumps(c))
    assert repr(c2) == repr(c) and c2.C._pending
    _same(c2.coordinates(), c.coordinates())
    _same(c2.C @ pc.vector(np.ones(500)), r.C @ pc.vector(np.ones(500)))


def test_the_sprinkle_checks_its_arguments():
    st = MinkowskiDiamond(2)
    with pytest.raises(ValueError):
        st.sprinkle(-1)
    with pytest.raises(TypeError):
        st.sprinkle(2.5)
    with pytest.raises(TypeError):
        st.sprinkle(True)
    with pytest.raises(TypeError):
        st.sprinkle(10, seed=1.5)
    assert st.sprinkle(1e3, seed="a").n == 1000
    a, b = st.sprinkle(100), st.sprinkle(100)
    assert a.seed != b.seed  # a fresh seed each time, kept
    _same(st.sprinkle(100, seed=a.seed).coordinates(), a.coordinates())
    assert "points in MinkowskiDiamond" in repr(a)
