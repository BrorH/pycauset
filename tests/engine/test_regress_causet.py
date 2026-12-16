"""Regression tests of causal sets, spacetimes, posets and their plots."""
from __future__ import annotations

import operator
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy, to_np
from tests.engine._regress import _assert_eigenpairs, _topk_reference, native


# F-053: links used a NumPy uint8 product; path counts of 256 wrapped to 0 -> false links.
# The link matrix is now an engine bit kernel (math/CausalMatrix.cpp).
def _closure(c: np.ndarray) -> np.ndarray:
    """Transitive closure of a strictly upper boolean matrix (NumPy reference)."""
    r = c.copy()
    while True:
        nxt = r | ((r.astype(np.int64) @ r.astype(np.int64)) > 0)
        if np.array_equal(nxt, r):
            return r
        r = nxt


def _degenerate_skew():
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    j = np.array([[0.0, 1.0], [-1.0, 0.0]])
    blocks = np.zeros((6, 6))
    blocks[0:2, 0:2], blocks[2:4, 2:4], blocks[4:6, 4:6] = j, j, 2 * j
    a = q @ blocks @ q.T
    return (a - a.T) / 2  # exactly skew in floating point


def _exports():
    from pycauset._internal import export_guard

    return export_guard.export_count


def test_pauli_jordan_like_spectrum_from_packed_result():
    c = pc.causal_matrix(60, seed=7)
    a = to_np(c).astype(np.float64)
    d = c - c.T
    w = np.sort(np.abs(to_np(pc.eigvals_skew(d, 6))))
    ref = np.sort(np.abs(np.linalg.eigvals(a - a.T)))[-6:]
    np.testing.assert_allclose(np.sort(w), np.sort(ref), rtol=1e-8)


@pytest.mark.parametrize("n,seed", [(150, 1), (400, 7)])
def test_links_match_the_definition(n, seed):
    rng = np.random.default_rng(seed)
    c = _closure(np.triu(rng.random((n, n)) < 3.0 / n, 1))
    ci = c.astype(np.int64)
    got = np.asarray(native._transitive_reduction(pc.causal_matrix(c))).astype(bool)
    np.testing.assert_array_equal(got, c & ~((ci @ ci) > 0))


def test_3_4_C3_eig_skew_vectors_are_orthonormal_and_orders_agree():
    """Review 3.4 C-3: eig_skew used ?geev, whose eigenvectors are not orthogonal within a
    repeated eigenvalue (V^H V - I up to 0.2), and its order differed from eigvals_skew's."""
    a = _degenerate_skew()
    w, v = pc.eig_skew(pc.matrix(a), 6)
    w, v = np.asarray(w), np.asarray(v)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(a @ v, v * w, atol=1e-12)
    np.testing.assert_allclose(w, np.asarray(pc.eigvals_skew(pc.matrix(a), 6)), atol=1e-12)  # same order
    np.testing.assert_allclose(w.imag, [2, -2, 1, 1, -1, -1], atol=1e-12)  # +i first per cluster
    # The Sorkin-Johnston W from the positive part, against numpy's Hermitian solver.
    pos = w.imag > 0
    W = (v[:, pos] * w.imag[pos]) @ v[:, pos].conj().T
    mu, u = np.linalg.eigh(1j * a)
    Wn = (u[:, mu > 0] * mu[mu > 0]) @ u[:, mu > 0].conj().T
    np.testing.assert_allclose(W, Wn.conj(), atol=1e-12)


def test_3_8_C4_structured_constructors_do_not_export_pycauset_input():
    """Review 3.8 C-4: pc.symmetric / antisymmetric / hermitian / diagonal / causal_matrix of a
    PyCauset matrix exported it to NumPy (one export each; above set_export_max_bytes they raised)."""
    s = np.array([[1.0, 2.0, 3.0], [2.0, 5.0, 6.0], [3.0, 6.0, 9.0]])
    k = np.array([[0.0, 2.0, -1.0], [-2.0, 0.0, 4.0], [1.0, -4.0, 0.0]])
    h = np.array([[1.0, 2 + 1j], [2 - 1j, 3.0]])
    c = np.triu(np.ones((4, 4), dtype=bool), 1)
    cases = [
        (pc.symmetric, s), (pc.antisymmetric, k), (pc.hermitian, h), (pc.hermitian, s),
        (pc.diag, s), (pc.diagonal, s), (pc.causal_matrix, c), (pc.causal_matrix, c.astype(np.int32)),
    ]
    inputs = [(f, pc.matrix(x), x) for f, x in cases] + [
        (pc.diag, pc.vector(np.arange(1.0, 5.0)), np.arange(1.0, 5.0))
    ]
    for f, x, ref in inputs:
        before = _exports()
        got = f(x)
        assert _exports() == before, f.__name__
        want = f(ref)  # the same values from NumPy input
        assert type(got) is type(want) and got.dtype == want.dtype
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_3_7_C14_public_surface():
    """Review 3.7 C-14: pc.asarray was the native ndarray-only importer; pc.set_storage_root
    bypassed the Python runtime; any attribute could be set on a matrix."""
    A = pc.matrix(np.eye(2))
    assert pc.asarray(A) is A
    np.testing.assert_array_equal(np.asarray(pc.asarray([[1, 2], [3, 4]])), [[1, 2], [3, 4]])
    assert pc.asarray([1.0, 2.0]).shape == (2,)
    assert pc.asarray(A, dtype="float32").dtype == "float32"
    with pytest.raises(ValueError):
        pc.asarray(np.zeros((2, 2, 2)))
    assert "set_storage_root" not in pc.__all__ and not hasattr(pc._native, "set_storage_root")
    with pytest.raises(AttributeError):
        A.shpae = (9, 9)
    # Duplicates of the module functions are gone (NumPy's ndarray has none of them either).
    for name in ("eig", "eigh", "eigvals", "eigvalsh", "matmul", "determinant", "slogdet"):
        assert not hasattr(pc.MatrixBase, name)
    # Every native signature names its arguments and Python types (C++ names leaked into them).
    bad = []
    for k in dir(pc._native):
        o = getattr(pc._native, k)
        members = [(k, o)] + ([(f"{k}.{m}", getattr(o, m, None)) for m in dir(o)] if isinstance(o, type) else [])
        for name, member in members:
            doc = getattr(member, "__doc__", None) or ""
            if "arg0" in doc or "pycauset::" in doc or "std::" in doc:
                bad.append(name)
    assert not bad, bad[:10]


def test_links_is_the_engine_triangle():
    # Maintainer decision: CausalSet.links() returns the packed bool triangle (it
    # was a dense NumPy bool array).
    c = pc.causet(n=60, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=3)
    L = c.links()
    assert isinstance(L, pc.TriangularMatrix) and L.dtype == "bool"
    C = to_np(c.C)
    ci = C.astype(np.int64)
    np.testing.assert_array_equal(to_np(L), C & ~((ci @ ci) > 0))
    assert int(L.sum()) == int(np.count_nonzero(C & ~((ci @ ci) > 0)))


def test_phase_4_1_public_methods_the_coverage_run_found_unexecuted():
    # Session 11 coverage pass: public methods no test called.
    from pycauset._internal.container import _Cursor, _decode_value, _encode_value
    from pycauset._internal.submatrix_view import SubmatrixView

    c = pc.causet(n=12, seed=4)
    assert len(c) == 12 and repr(c).startswith("<CausalSet n=12")
    st = pc.spacetime.MinkowskiDiamond(2)
    assert repr(st) == "MinkowskiDiamond(dimension=2)"
    assert st.is_causal([0.1, 0.0], [0.6, 0.05]) and not st.is_causal([0.1, 0.0], [0.2, 0.4])
    v = SubmatrixView(pc.matrix(np.arange(9.0).reshape(3, 3)), 1, 1, 2, 2)
    assert str(v) == repr(v)
    for value in (-5, -(2**63), 2**64 - 1, 3, True, 1.5):
        assert _decode_value(_Cursor(_encode_value(value))) == value


def test_causet_from_a_matrix_alone_takes_its_size():
    # pc.causet(matrix=C) raised "Must provide either 'n' or 'density'".
    C = pc.causet(n=30, seed=2).causal_matrix  # a transitive order (validated)
    c = pc.causet(matrix=C)
    # The set's matrix shares C's storage (no copy; copy on write) and is the set's source.
    assert len(c) == 30 and native._storage_version(c.causal_matrix) == native._storage_version(C)
    assert c.causal_matrix.writeable
    with pytest.raises(ValueError):
        pc.causet(n=31, matrix=C)


def test_scalar_ops_flat_vectorized_and_transposed_in_storage_order():
    # Scalar ops over packed / dense storage dispatch the op outside the loop (apply_span's bound
    # a local: int8 stores no longer alias it), the widened kernels too, and a transposed dense or
    # triangular source is computed in its storage's orientation then viewed transposed.
    rng = np.random.default_rng(23)
    n = 67
    for dt, npdt in (("int8", np.int8), ("uint8", np.uint8), ("int16", np.int16), ("float32", np.float32)):
        info = np.iinfo(npdt) if np.issubdtype(npdt, np.integer) else None
        lo, hi = (info.min, info.max) if info else (-50, 50)
        vals = rng.integers(lo, hi, (n, n), endpoint=True).astype(np.float64)
        D = pc.matrix(vals.astype(npdt))
        S = pc.SymmetricMatrix(n, dtype=dt)
        pc._native._debug_fill(S, (np.triu(vals) + np.triu(vals, 1).T).astype(np.complex128))
        T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=False)
        pc._native._debug_fill(T, np.triu(vals, 1).astype(np.complex128))
        for M in (D, S, T):
            for X in (M, M.T, M * 2, M.T * 3):
                x = np.asarray(X).astype(np.float64)
                for f in (lambda u: u + 3, lambda u: u - 3, lambda u: 3 - u, lambda u: u * 2, lambda u: 300 - u):
                    got = f(X)
                    want = f(x)
                    g = np.asarray(got).astype(np.float64)
                    if info:
                        np.testing.assert_array_equal(g, want)
                    else:
                        np.testing.assert_allclose(g, want, rtol=1e-6)
    # A conversion (multiply by the integer 1) materializes in the logical orientation: svd of a
    # transposed view recursed on a transposed result.
    a = rng.standard_normal((5, 3))
    np.testing.assert_allclose(np.asarray(pc.svdvals(pc.matrix(a).T)), np.linalg.svd(a.T, compute_uv=False))
    t = np.triu(rng.standard_normal((4, 4))) + 4 * np.eye(4)
    np.testing.assert_allclose(np.asarray(pc.inv(pc.matrix(t).T)), np.linalg.inv(t.T), rtol=1e-12, atol=1e-12)


def test_poset_refuses_pairs_it_cannot_represent():
    # poset() dropped every pair with i >= j or an index out of range without a word:
    # poset([(2, 1), (1, 0)]) was three unrelated elements, a cycle was accepted.
    import pycauset.synthetic as synthetic

    assert to_np(synthetic.poset([(0, 1), (1, 2)]).C).astype(int).tolist() == [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
    assert synthetic.poset([], n=3).n == 3
    for bad in ([(2, 1), (1, 0)], [(0, 1), (1, 0)], [(0, 0)]):
        with pytest.raises(ValueError, match="i >= j"):
            synthetic.poset(bad)
    with pytest.raises(ValueError, match="outside"):
        synthetic.poset([(0, 5)], n=3)
    with pytest.raises(ValueError, match="outside"):
        synthetic.poset([(-1, 2)])


def test_dimension_estimate_never_returns_a_search_bound():
    # The bisection returned dmin or dmax when the relation fraction had no root between
    # them: 8.0 for a set with no relations, 3.0 for a 2D sprinkle searched from dmin = 3.
    import pycauset.synthetic as synthetic

    cs = pc.causet(n=800, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=3)
    assert cs.myrheim_meyer_dimension() == pytest.approx(2.0, abs=0.2)
    assert cs.myrheim_meyer_dimension(dmin=1.5, dmax=2.5) == pytest.approx(cs.myrheim_meyer_dimension(), abs=1e-9)
    with pytest.raises(ValueError, match="no dimension between"):
        cs.myrheim_meyer_dimension(dmin=3)
    with pytest.raises(ValueError, match="dmin < dmax"):
        cs.myrheim_meyer_dimension(dmin=5, dmax=2)
    with pytest.raises(ValueError, match="no dimension between"):
        synthetic.antichain(10).myrheim_meyer_dimension()
    assert synthetic.chain(10).myrheim_meyer_dimension() == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError, match="fewer than two"):
        synthetic.chain(1).myrheim_meyer_dimension()


def test_causal_set_arguments_are_checked_in_words():
    # n = 2.5 was 2, n = "10" was 10, a density next to n was ignored, and a negative n or seed
    # printed the binding's "incompatible function arguments"; past(50.7) was past(50) and
    # is_chain([500]) on 100 elements was True.
    for bad in (2.5, "10", None.__class__):
        with pytest.raises(TypeError, match="n must be an integer"):
            pc.causet(n=bad, seed=1)
    with pytest.raises(ValueError, match="negative"):
        pc.causet(n=-5, seed=1)
    with pytest.raises(ValueError, match="not both"):
        pc.causet(n=10, density=5.0, seed=1)
    for bad in (-1.0, 0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="density"):
            pc.causet(density=bad, seed=1)
    for bad in (-1, 2**70):
        with pytest.raises(ValueError, match="seed"):
            pc.causet(n=10, seed=bad)
    with pytest.raises(TypeError, match="spacetime"):
        pc.causet(n=10, spacetime=4, seed=1)
    with pytest.raises(ValueError, match="does not match n"):
        pc.CausalSet(5, matrix=np.zeros((4, 4), bool))
    cs = pc.causet(n=np.int64(100), seed=1)
    assert cs.n == 100
    assert np.array_equal(cs.past(-1), cs.past(99))
    for call in (lambda: cs.past(50.7), lambda: cs.future("3")):
        with pytest.raises(TypeError, match="integer index"):
            call()
    for call in (lambda: cs.past(100), lambda: cs.is_chain([500]), lambda: cs.is_antichain([0, 600]),
                 lambda: cs.interval(0, 100)):
        with pytest.raises(IndexError, match="out of range"):
            call()
    assert pc.causet(n=0, seed=1).n == 0


def test_a_causal_set_tells_its_seed():
    # The guide said a CausalSet holds its seed; there was no way to read it, so a sprinkle
    # made without a seed could not be made again.
    c = pc.causet(n=200, spacetime=pc.spacetime.MinkowskiDiamond(2))
    again = pc.causet(n=200, spacetime=c.spacetime, seed=c.seed)
    assert np.array_equal(to_np(c.C), to_np(again.C)) and f"seed={c.seed}" in repr(c)
    assert pc.causet(n=10, seed=7).seed == 7
    named = pc.causet(n=50, seed="run A")
    assert np.array_equal(to_np(named.C), to_np(pc.causet(n=50, seed=named.seed).C))
    import pycauset.synthetic as synthetic

    assert synthetic.chain(5).seed is None and "seed" not in repr(synthetic.chain(5))


def test_complex_order_with_a_nan_imaginary_part_is_numpys():
    # <, <=, >, >= of complex values with a nan imaginary part: the real parts decided
    # ((1 + nan j) < 2 was True); NumPy lets them decide only when neither imaginary part is nan.
    n = np.array([complex(np.inf, np.nan), complex(1, np.nan), complex(-5, np.nan), complex(2, np.nan), 3 + 0j, 2 + 1j])
    o = np.array([2, complex(2, np.nan), 1 + 0j, complex(2, np.nan), complex(1, np.nan), 2 + 0j])
    with np.errstate(invalid="ignore"):
        for op in (operator.lt, operator.le, operator.gt, operator.ge):
            assert to_np(op(pc.vector(n), 2)).tolist() == op(n, 2).tolist()
            assert to_np(op(pc.vector(n), pc.vector(o))).tolist() == op(n, o).tolist()
            a, b = n.reshape(2, 3), o.reshape(2, 3)
            assert to_np(op(pc.matrix(a), pc.matrix(b))).tolist() == op(a, b).tolist()
            c64 = a.astype(np.complex64)
            assert to_np(op(pc.matrix(c64), 2)).tolist() == op(c64, 2).tolist()


def test_a_causal_set_takes_a_bool_matrix_only():
    # CausalSet(matrix=M) accepted any matrix whose non-zeros formed an order and computed on its
    # values: relation_fraction() was 3.0 for 3 * C and -1.0 for -C; links() then raised an
    # internal "_transitive_reduction expects ..." TypeError, also for a dense bool order.
    C3 = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetDTypeWarning)
        valued = [3 * C3, C3 + C3, pc.matrix(-np.triu(np.ones((3, 3)), 1)),
                  pc.matrix(0.5 * np.triu(np.ones((3, 3)), 1))]
    for M in valued:
        for validate in (True, False):
            with pytest.raises(ValueError, match="0 and 1 only"):
                pc.CausalSet(matrix=M, validate=validate)
    c = pc.CausalSet(matrix=C3)
    assert c.relation_fraction() == 1.0 and int(c.links().sum()) == 2
    # A dense bool order is packed into a causal matrix (its links() said "time order").
    dense = pc.CausalSet(matrix=pc.matrix(np.triu(np.ones((3, 3), bool), 1)))
    assert dense.relation_fraction() == 1.0 and int(dense.links().sum()) == 2


def test_a_causal_set_from_an_array():
    # pc.causet(matrix=ndarray) and a list of lists said "Must provide either 'n' or 'density'";
    # then a TypeError asked for a PyCauset matrix; now they are read as 0 / 1 data.
    for data in (np.triu(np.ones((3, 3), bool), 1), [[0, 1], [0, 0]]):
        assert pc.causet(matrix=data).relation_fraction() == 1.0


def test_a_causal_set_from_a_matrix_refuses_a_density():
    # CausalSet(matrix=C3, density=4.0) drew a Poisson n and compared it with the matrix ("shape
    # (3, 3) does not match n (2)"), or accepted it when the draw happened to be 3.
    C3 = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    with pytest.raises(ValueError, match="density applies to sprinkling"):
        pc.CausalSet(matrix=C3, density=4.0)


def test_causet_takes_validate_as_causal_set_does():
    # pc.causet is "the same as pycauset.CausalSet(...)" but refused validate=False.
    M = np.zeros((3, 3), bool)
    M[0, 1] = M[1, 2] = True  # not transitive
    c = pc.causet(matrix=pc.causal_matrix(M), validate=False)
    assert len(c) == 3
    with pytest.raises(ValueError, match="not transitive"):
        pc.causet(matrix=pc.causal_matrix(M))


def test_a_causal_set_where_a_matrix_is_expected_says_so():
    # pc.eigvalsh(c) and pc.matrix_power(c, 2) said "matrix() expects 2-D input, got 0-D" (NumPy
    # made the CausalSet a 0-d object array).
    c = pc.causet(n=5, seed=1)
    for call in (lambda: pc.eigvalsh(c), lambda: pc.matrix_power(c, 2), lambda: pc.sum(c),
                 lambda: pc.trace(c)):
        with pytest.raises(TypeError, match="pass its causal matrix, c.C"):
            call()


def test_plots_of_an_empty_set():
    # plot_embedding of a set of no elements (or with max_points=0) raised IndexError ("tuple
    # index out of range": coordinates() had shape (0,)).
    pytest.importorskip("plotly")
    empty, c = pc.causet(n=0, seed=1), pc.causet(n=10, seed=3)
    for fig in (empty.plot_embedding(), empty.plot_hasse(), empty.plot_causal_matrix()):
        assert type(fig).__name__ == "Figure"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)  # "a subset of 0 elements"
        for fig in (c.plot_embedding(max_points=0), c.plot_hasse(max_points=0)):
            assert type(fig).__name__ == "Figure"


def test_synthetic_random_orders_take_string_seeds_and_keep_them():
    # transitive_percolation / random_dag_order refused a string seed (pc.causet takes one:
    # "SeedSequence expects int") and the set did not keep its seed (c.seed was None), so a set
    # made without a seed could not be made again.
    import pycauset.synthetic as synthetic

    a = synthetic.transitive_percolation(0.3, 40, seed="run A")
    assert isinstance(a.seed, int) and f"seed={a.seed}" in repr(a)
    again = synthetic.transitive_percolation(0.3, 40, seed=a.seed)
    assert np.array_equal(to_np(a.C), to_np(again.C)) and again.seed == a.seed
    drawn = synthetic.random_dag_order(0.3, 40)
    assert np.array_equal(to_np(drawn.C), to_np(synthetic.random_dag_order(0.3, 40, seed=drawn.seed).C))
    assert synthetic.transitive_percolation(0.3, 40, seed=5).seed == 5
    with pytest.raises(ValueError, match=r"between 0 and 2\*\*64"):
        synthetic.transitive_percolation(0.3, 40, seed=-1)
    assert synthetic.chain(5).seed is None and synthetic.poset([(0, 1)]).seed is None
    # A NumPy integer is an integer seed (the generators took one before; pc.causet refused it).
    numpy_seeded = synthetic.transitive_percolation(0.3, 40, seed=np.int64(5))
    assert type(numpy_seeded.seed) is int and numpy_seeded.seed == 5
    assert np.array_equal(to_np(numpy_seeded.C), to_np(synthetic.transitive_percolation(0.3, 40, seed=5).C))
    assert np.array_equal(to_np(pc.causet(n=30, seed=np.uint64(5)).C), to_np(pc.causet(n=30, seed=5).C))


def test_synthetic_percolation_refuses_a_p_that_is_no_probability():
    # transitive_percolation(2, n) related every pair, p = -1 and p = nan none, without a word.
    import pycauset.synthetic as synthetic

    for p in (2, -0.5, float("nan")):
        with pytest.raises(ValueError, match="probability"):
            synthetic.transitive_percolation(p, 5, seed=1)
        with pytest.raises(ValueError, match="probability"):
            synthetic.random_dag_order(p, 5, seed=1)
    with pytest.raises(TypeError, match="real number"):
        synthetic.transitive_percolation("0.5", 5, seed=1)
    assert int(pc.sum(synthetic.transitive_percolation(1, 5, seed=1).C)) == 10
    assert int(pc.sum(synthetic.transitive_percolation(np.float32(0.0), 5, seed=1).C)) == 0


def test_synthetic_sizes_are_checked_in_words():
    # A negative size reached NumPy ("negative dimensions are not allowed"); product_order
    # truncated a float chain length (2.5 was 2).
    import pycauset.synthetic as synthetic

    makers = (synthetic.chain, synthetic.antichain, lambda n: synthetic.transitive_percolation(0.5, n, seed=1))
    for make in makers:
        with pytest.raises(ValueError, match="must not be negative"):
            make(-1)
        with pytest.raises(TypeError, match="integer"):
            make(2.5)
        assert make(0).n == 0
    with pytest.raises(ValueError, match="must not be negative"):
        synthetic.product_order([2, -1])
    with pytest.raises(TypeError, match="integer"):
        synthetic.product_order([2.5, 2])
    with pytest.raises(ValueError, match="must not be negative"):
        synthetic.poset([], n=-1)


def test_product_order_of_no_chains_is_one_element():
    # product_order(()) raised NumPy's "multiple indices are not supported for 0d arrays"; the
    # empty product of chains is the one-element order.
    import pycauset.synthetic as synthetic

    one = synthetic.product_order(())
    assert one.n == 1 and int(pc.sum(one.C)) == 0
    grid = synthetic.product_order((2, 3, 2))
    points = list(np.ndindex(2, 3, 2))
    want = np.array([[a != b and all(x <= y for x, y in zip(a, b)) for b in points] for a in points])
    assert np.array_equal(to_np(grid.C).astype(bool), want)


def test_poset_refuses_bool_elements():
    # poset([(True, 2)]) took True as element 1.
    import pycauset.synthetic as synthetic

    for bad in ([(True, 2)], [(0, np.True_)]):
        with pytest.raises(TypeError, match="bool"):
            synthetic.poset(bad)
    assert synthetic.poset([(1, 2)]).n == 3


def test_minkowski_diamond_takes_an_integer_dimension():
    # MinkowskiDiamond(2.5) was the 2-D diamond and MinkowskiDiamond('3') the 3-D one (int()).
    for bad in (2.5, "3", True):
        with pytest.raises(TypeError, match="dimension must be an integer"):
            pc.spacetime.MinkowskiDiamond(bad)
    assert pc.spacetime.MinkowskiDiamond(np.int64(3)).dimension() == 3
    with pytest.raises(ValueError, match=">= 2"):
        pc.spacetime.MinkowskiDiamond(1)


def test_order_errors_print_on_a_cp1252_console():
    # The transitivity and antisymmetry errors held the arrows and the precedes sign: printing
    # them on a cp1252 Windows console raised UnicodeEncodeError instead.
    M = np.zeros((3, 3), bool)
    M[0, 1] = M[1, 2] = True
    with pytest.raises(ValueError, match="not transitive") as info:
        pc.causet(matrix=pc.causal_matrix(M))
    str(info.value).encode("cp1252")
    sym = np.zeros((2, 2), bool)
    sym[0, 1] = sym[1, 0] = True
    with pytest.raises(ValueError, match="below the diagonal") as info:
        pc.causet(matrix=pc.matrix(sym))
    str(info.value).encode("cp1252")


def test_links_of_an_order_that_is_not_transitive_raise():
    # links() kept a pair joined by a 2-chain when the matrix was not transitive (validate=False,
    # or writes into c.C): the kernel ORs only the links' futures, which is C & ~(C @ C > 0) for
    # a transitive order only. It now checks transitivity on the way and raises ValueError.
    M = np.zeros((4, 4), bool)
    M[0, 1] = M[0, 2] = M[0, 3] = M[1, 2] = M[2, 3] = True  # 1 -> 2 -> 3 without 1 -> 3
    with pytest.raises(ValueError, match="not transitive"):
        pc.CausalSet(matrix=pc.causal_matrix(M), validate=False).links()
    rng = np.random.default_rng(45)
    for n in (5, 63, 64, 65, 130):
        for _ in range(10):
            a = _closure(np.triu(rng.random((n, n)) < 4.0 / n, 1))
            ai = a.astype(np.int64)
            np.testing.assert_array_equal(to_np(pc.CausalSet(matrix=pc.causal_matrix(a)).links()),
                                          a & ~((ai @ ai) > 0))
            idx = np.argwhere(a)
            if len(idx) == 0:
                continue
            b = a.copy()
            b[tuple(idx[rng.integers(len(idx))])] = False  # one relation dropped: maybe not transitive
            bi = b.astype(np.int64)
            c = pc.CausalSet(matrix=pc.causal_matrix(b), validate=False)
            if (((bi @ bi) > 0) & ~b).any():
                with pytest.raises(ValueError, match="not transitive"):
                    c.links()
            else:
                np.testing.assert_array_equal(to_np(c.links()), b & ~((bi @ bi) > 0))
    c = pc.causet(n=100, seed=3)
    C = to_np(c.C)
    Ci = C.astype(np.int64)
    i, j = np.argwhere(C & ((Ci @ Ci) > 0))[0]  # a relation with an element between
    M = c.C.copy()  # (a set's own matrix is read-only)
    M[int(i), int(j)] = False
    with pytest.raises(ValueError, match="not transitive"):
        pc.CausalSet(matrix=M, validate=False).links()


def test_skew_eigenvalues_order_and_pairs():
    # eigvals_skew / eig_skew promised "exact pairs, +i first": the pairs agree to rounding,
    # and a repeated pair comes out +i, +i, -i, -i (equal magnitudes, +i first).
    j = np.array([[0.0, 1.0], [-1.0, 0.0]])
    w = to_np(pc.eigvals_skew(pc.matrix(np.kron(np.eye(2), j)), 4))
    np.testing.assert_allclose(w, [1j, 1j, -1j, -1j], atol=1e-14)
    assert np.all(w.real == 0)
    x = np.random.default_rng(1).standard_normal((31, 31))
    w = to_np(pc.eigvals_skew(pc.matrix(x - x.T), 31))
    assert np.all(w.real == 0) and np.all(w.imag[0:30:2] > 0)
    np.testing.assert_allclose(w[0:30:2], -w[1:30:2], atol=1e-13 * np.abs(w).max())


def test_matrix_power_refuses_a_vector_and_one_dimensional_input():
    # A vector was squared through matmul into its dot product.
    for a in (pc.vector([1.0, 2.0, 3.0]), [2.0], np.array([1.0, 2.0]), 2.0):
        with pytest.raises(np.linalg.LinAlgError, match="at least two-dimensional"):
            pc.matrix_power(a, 2)
    M = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    for n in (float("nan"), np.array([2]), 2.0):
        with pytest.raises(TypeError, match="exponent must be an integer"):
            pc.matrix_power(M, n)


def test_tuples_and_pycauset_vectors_index_as_arrays():
    # NumPy takes a tuple inside a key, and any integer or bool array, as an index array.
    a = np.arange(12.0).reshape(3, 4)
    M = pc.matrix(a)
    assert np.array_equal(np.asarray(M[(0, 1), (1, 2)]), a[(0, 1), (1, 2)])
    assert np.array_equal(np.asarray(M[pc.vector([0, 2])]), a[[0, 2]])
    assert np.array_equal(np.asarray(M[pc.vector([True, False, True])]), a[[True, False, True]])
    w = pc.vector([10.0, 20.0, 30.0])
    assert np.array_equal(np.asarray(w[pc.vector([2, 0])]), [30.0, 10.0])
    with pytest.raises(IndexError):
        w[pc.vector([0.5])]
    with pytest.raises(IndexError, match="too many indices"):
        w[(0, 1)]


def test_a_vector_compared_with_a_two_dimensional_operand_is_two_dimensional():
    # V < M with M of shape (1, n) gave shape (n,); NumPy gives (1, n).
    vals = np.array([1, 2, 3])
    rights = [pc.matrix(np.full((1, 3), 2)), np.full((1, 3), 2), np.full((2, 3), 2), np.full(3, 2), 2]
    for v, a in ((pc.vector(vals), vals), (pc.UnitVector(3, 1), np.array([0.0, 1.0, 0.0]))):
        for r in rights:
            want = a < (np.asarray(r) if isinstance(r, pc.MatrixBase) else r)
            for got in (v < r, v == r):
                assert tuple(got.shape) == want.shape, (type(r), got.shape)
            np.testing.assert_array_equal(np.asarray(v < r), want)


def test_causet_argument_checks_of_tester_d():
    # causal_matrix's seed went to pybind11 unchecked (a signature dump; True was 1).
    for bad, err in ((-1, ValueError), (2**64, ValueError), (1.0, TypeError), (True, TypeError)):
        with pytest.raises(err, match="seed"):
            pc.causal_matrix(4, seed=bad)
    a = np.asarray(pc.causal_matrix(40, seed=np.uint64(5)))
    np.testing.assert_array_equal(a, np.asarray(pc.causal_matrix(40, seed=5)))
    s1, s2 = pc.causal_matrix(40, seed="run A"), pc.causal_matrix(40, seed="run A")
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    # NumPy scalars as density were "not a positive finite number".
    assert pc.causet(density=np.float32(50.0), seed=1).n == pc.causet(density=50, seed=1).n
    assert pc.causet(density=np.int64(50), seed=1).n == pc.causet(density=50.0, seed=1).n
    for bad in (True, "5"):
        with pytest.raises(TypeError, match="density"):
            pc.causet(density=bad, seed=1)
    # Points of the wrong length, string bounds, a non-square matrix.
    st3 = pc.spacetime.MinkowskiDiamond(3)
    with pytest.raises(ValueError, match="coordinates"):
        st3.is_causal(np.array([0.0, 0.0]), np.array([0.5, 0.1]))
    assert st3.is_causal([0.0, 0.0, 0.0], [0.5, 0.1, 0.0])
    c = pc.causet(n=100, seed=1)
    with pytest.raises(TypeError, match="dmin"):
        c.myrheim_meyer_dimension(dmin="1")
    with pytest.raises(ValueError, match="square"):
        pc.causet(matrix=pc.zeros((3, 4), dtype="bool"))
    # No pairs, no fraction.
    assert np.isnan(pc.synthetic.chain(1).relation_fraction()) and np.isnan(pc.synthetic.chain(0).relation_fraction())
    assert pc.synthetic.chain(2).relation_fraction() == 1.0


def test_a_zero_dimensional_array_is_a_scalar_operand():
    """A 0-d array was refused by vector arithmetic (TypeError) and by every
    comparison ("Unsupported array rank"); matrix arithmetic took it. NumPy: a scalar."""
    v, M, z = pc.vector([1.0, 2.0]), pc.matrix([[1.0, 2.0], [3.0, 4.0]]), np.array(2.0)
    vn, Mn = np.array([1.0, 2.0]), np.array([[1.0, 2.0], [3.0, 4.0]])
    for got, want in ((v * z, vn * z), (z * v, z * vn), (v - z, vn - z), (v < z, vn < z), (v == z, vn == z),
                      (M < z, Mn < z), (z < M, z < Mn), (M != z, Mn != z)):
        assert to_np(got).dtype == want.dtype
        np.testing.assert_array_equal(to_np(got), want)
    i8 = pc.vector([1, 2], dtype="int8") * np.array(2, dtype=np.int8)
    assert i8.dtype == "int8" and i8.tolist() == [2, 4]


def test_matrix_takes_rows_of_one_dimensional_arrays_vectors_and_ranges():
    # They raised "vector(...) expects 1D input; use matrix(...)" (in a call to matrix).
    a = np.array([1, -2, 3], np.int8)
    for M in (pc.matrix([a, a]), pc.array([a, a]), pc.matrix([pc.vector(a), pc.vector(a)])):
        assert M.dtype == "int8" and np.asarray(M).tolist() == [[1, -2, 3], [1, -2, 3]]
    assert pc.matrix([range(3), range(3)]).dtype == "int32"  # Python integers, as lists of them
    assert pc.matrix([a, a], dtype="float32").dtype == "float32"
    with pytest.raises(ValueError):
        pc.matrix([a, np.ones(2)])
    with pytest.raises(TypeError):
        pc.matrix([np.ones((2, 2))])


def test_linear_algebra_of_one_dimensional_input_raises_numpys_linalg_error():
    # A vector or 1-D list raised "matrix() expects 2-D input, got 1-D" (ValueError).
    v = pc.vector([1.0, 2.0])
    fs = (pc.det, pc.inv, pc.slogdet, pc.eigvals, pc.eigvalsh, pc.svdvals, pc.cholesky, pc.qr, pc.pinv, pc.cond,
          pc.svd, pc.eig, pc.eigh, lambda x: pc.eigvals_arnoldi(x, 1))
    for f in fs:
        for x in (v, [1.0, 2.0], np.array([1.0, 2.0])):
            with pytest.raises(np.linalg.LinAlgError, match="1-dimensional array given"):
                f(x)
    with pytest.raises(np.linalg.LinAlgError):
        pc.lstsq(pc.matrix(np.ones((3, 2))), pc.vector([1.0, 2.0]))
    assert pc.det(pc.matrix([[1.0, 2.0], [3.0, 4.0]])) == pytest.approx(-2.0)


def test_causet_arguments_myrheim_meyer_bounds_compute_k_and_diamond_equality():
    # Dmax >= 115 raised OverflowError (gamma(3d/2)), dmax=inf "fraction nan".
    # 206: compute_k(C, "2") / compute_k(C, True) were taken as 2.0 / 1.0. 208: two equal diamonds
    # compared unequal, so a loaded set's spacetime never equalled the original's.
    c = pc.causet(200, seed=203)
    assert c.myrheim_meyer_dimension(dmax=200) == pytest.approx(c.myrheim_meyer_dimension(), abs=1e-6)
    with pytest.raises(ValueError, match="finite"):
        c.myrheim_meyer_dimension(dmax=float("inf"))
    for a in ("2", True, None):
        with pytest.raises(TypeError, match="real number"):
            pc.compute_k(c.C, a)
    assert pc.compute_k(c.C, np.float64(2.0)) is not None
    from pycauset.spacetime import MinkowskiDiamond
    assert MinkowskiDiamond(3) == MinkowskiDiamond(3) and MinkowskiDiamond(2) != MinkowskiDiamond(3)
    assert len({MinkowskiDiamond(4), MinkowskiDiamond(4)}) == 1


def test_a_plot_past_the_export_ceiling_gives_a_plots_advice():
    # The plotters raised the export guard's MemoryError, advising allow_huge through
    # to_numpy, which a plot cannot take. Now: max_points or the ceiling.
    pytest.importorskip("plotly")
    c = pc.causet(300, seed=207)
    pc.set_export_max_bytes(1000)  # (the default is no ceiling)
    try:
        with pytest.raises(MemoryError, match="max_points") as e:
            pc.plot_causal_matrix(c, max_points=None)
        assert "allow_huge" not in str(e.value)
    finally:
        pc.set_export_max_bytes(None)


def test_plot_embedding_checks_max_relations():
    # max_relations=-1, 2.5 and True reached NumPy's errors, None a comparison
    # TypeError (max_points=None means all; max_relations=None now too).
    pytest.importorskip("plotly")
    c = pc.causet(40, seed=204)
    for bad, err in ((-1, ValueError), (2.5, TypeError), (True, TypeError), ("3", TypeError)):
        with pytest.raises(err, match="max_relations"):
            pc.plot_embedding(c, show_relations=True, max_relations=bad)
    assert pc.plot_embedding(c, show_relations=True, max_relations=None) is not None
    assert pc.plot_embedding(c, show_relations=True, max_relations=np.int64(5)) is not None


def test_raw_messages_of_the_causet_api_are_its_own():
    # MinkowskiDiamond(2**70) gave pybind11's signature dump, causet(spacetime=the
    # class) "missing 'self'", plot_* of a matrix "no attribute 'n'", is_causal of 2-D arrays
    # "only 0-dimensional arrays", poset of malformed relations "'int' object is not iterable".
    from pycauset import synthetic
    from pycauset.spacetime import MinkowskiDiamond
    with pytest.raises(ValueError, match="too large"):
        MinkowskiDiamond(2**70)
    with pytest.raises(TypeError, match="not the class"):
        pc.causet(10, spacetime=MinkowskiDiamond)
    with pytest.raises(ValueError, match="1-D"):
        MinkowskiDiamond(2).is_causal(np.zeros((2, 2)), np.zeros((2, 2)))
    assert MinkowskiDiamond(2).is_causal(np.array([0.1, 0.0]), [0.9, 0.0])
    with pytest.raises(TypeError, match="pairs"):
        synthetic.poset(3)
    with pytest.raises(ValueError, match="pair"):
        synthetic.poset([(0, 1, 2)])
    if __import__("importlib").util.find_spec("plotly"):
        for f in (pc.plot_causal_matrix, pc.plot_embedding, pc.plot_hasse):
            with pytest.raises(TypeError, match="takes a CausalSet"):
                f(pc.causal_matrix(4))


def test_the_function_forms_take_a_zero_dimensional_array_as_the_operators_do():
    # pc.add / subtract / multiply / divide / bitwise_* imported a 0-d
    # ndarray as a matrix ("expects 2-D input, got 0-D"); the operators take it as a scalar.
    M, Mi = pc.matrix([[1.0, 2.0]]), pc.matrix([[1, 6]])
    k, ki = np.array(2.0), np.array(3)
    for f, op in ((pc.add, operator.add), (pc.subtract, operator.sub), (pc.multiply, operator.mul),
                  (pc.divide, operator.truediv)):
        assert np.array_equal(np.asarray(f(M, k)), np.asarray(op(M, k)))
        assert np.array_equal(np.asarray(f(k, M)), np.asarray(op(k, M)))
    for f, op in ((pc.bitwise_and, operator.and_), (pc.bitwise_or, operator.or_), (pc.bitwise_xor, operator.xor)):
        assert np.array_equal(np.asarray(f(Mi, ki)), np.asarray(op(Mi, ki)))
    with pytest.raises(TypeError, match="at least one operand"):
        pc.add(k, k)


def test_a_matrix_with_a_spacetime_and_seed_must_be_their_sprinkle():
    # causet(matrix=M, spacetime=st, seed=s) took a seed that did not make M, and
    # coordinates() (regenerated from st and s) contradicted the order. With validate it must be
    # their sprinkle; that compare (O(n^2)) also stands in for the O(n^3) order check.
    st = pc.spacetime.MinkowskiDiamond(2)
    M = pc.causet(n=100, spacetime=st, seed=7).causal_matrix
    c = pc.causet(matrix=M, spacetime=st, seed=7)
    sprinkled = pc.causet(n=100, spacetime=st, seed=7)
    assert np.array_equal(pc.to_numpy(c.coordinates()), pc.to_numpy(sprinkled.coordinates()))
    with pytest.raises(ValueError, match="not the sprinkle"):
        pc.causet(matrix=M, spacetime=st, seed=8)
    with pytest.raises(ValueError, match="not the sprinkle"):
        pc.causet(matrix=M, spacetime=pc.spacetime.MinkowskiDiamond(3), seed=7)
    pc.causet(matrix=M, spacetime=st, seed=8, validate=False)  # trusted, as documented


def test_a_sprinkled_order_refuses_writes_and_keeps_its_seed_and_coordinates(tmp_path):
    # After c.C[i, j] = False the set (and its saved file) kept seed=1 and the
    # sprinkle's coordinates, which contradict the written order. M4 (#11): every set is
    # read-only, so its order is always the one its seed makes; a copy of C is writable.
    c = pc.causet(n=50, seed=1)
    i, j = map(int, c.longest_chain()[:2])
    with pytest.raises(ValueError, match="read-only"):
        c.C[i, j] = False
    assert c.seed == 1 and c.C[i, j] and c.coordinates().shape == (50, 2)
    D = c.C.copy()
    D[i, j] = False
    assert not D[i, j] and c.C[i, j]
    c.save(tmp_path / "w.pycauset")
    d = pc.CausalSet.load(tmp_path / "w.pycauset")
    assert d.seed == 1 and d.C[i, j] and not d.C.writeable
    p = pc.synthetic.transitive_percolation(0.5, 10, seed=3)
    with pytest.raises(ValueError, match="read-only"):
        p.C[0, 9] = not p.C[0, 9]
    assert p.seed == 3


@requires_lazy
def test_a_single_or_half_precision_chain_of_factors_does_not_fold_past_its_range():
    # The fold rule judged the range in float64, so a float32 / float16 chain folded
    # through inf and through values below its normal range, where NumPy's steps give inf or 0.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = np.array([[3e38, 1.0]], dtype=np.float32)
        M = pc.matrix(a)
        np.testing.assert_array_equal(to_np((2 * M) / 4), (a * 2) / 4)
        b = np.array([[1e-20]], dtype=np.float32)
        np.testing.assert_array_equal(to_np((pc.matrix(b) * 1e-30) * 1e30), (b * np.float32(1e-30)) * np.float32(1e30))
        h = np.array([[-6e-08]], dtype=np.float16)
        got = to_np(2 * (0.5 * pc.matrix(h)))
        assert got[0, 0] == 0.0 and np.signbit(got[0, 0])
        S = pc.matrix(np.array([[3e38, 1.0], [1.0, 2.0]], dtype=np.float32))
        np.testing.assert_array_equal(to_np((3 * S.T) / 4), (np.float32([[3e38, 1], [1, 2]]).T * 3) / 4)


def test_empty_signed_and_uint64_products_and_numpy_string_norm_orders():
    a = pc.vector(np.array([], np.int8))
    b = pc.vector(np.array([], np.uint64))
    assert pc.dot(a, b) == 0
    assert pc.vecdot(a, b) == 0
    m = pc.matrix(np.zeros((2, 0), np.int8)) @ pc.matrix(np.zeros((0, 2), np.uint64))
    assert np.asarray(m).tolist() == [[0, 0], [0, 0]]
    A = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    assert pc.norm(A, "f") == pytest.approx(np.linalg.norm(np.asarray(A), "f"))
    for o in ("inf", "-inf", "1", "-1", "2", "-2", "F"):
        with pytest.raises(ValueError):
            pc.norm(A, o)
    w = pc.vector(np.array([3037000500, -1], np.int64))
    with pytest.raises(OverflowError, match="int64"):
        pc.dot(w, w)


def test_top_k_eigen_solvers_take_the_pauli_jordan_operator():
    """eigvals_skew(iD, 5) of iD = 0.5j * (C - C.T) raised
    "real matrices only", as did eig_skew and eigvals_arnoldi; only the full eigvalsh worked. iD
    is i times the real closure 0.5 (C - C.T), decided from its constants: the solvers take that
    and multiply the eigenvalues by i."""
    C = pc.causet(n=300, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=2).C
    for M in (0.5j * (C - C.T), (0.5j * (C - C.T)).T, -0.5j * (C - C.T)):
        want = np.linalg.eigvalsh(np.asarray(M))
        want = np.sort(want[np.argsort(-np.abs(want))][:6])
        for w in (pc.eigvals_skew(M, 6), pc.eigvals_arnoldi(M, 6)):
            w = np.asarray(w)
            assert w.dtype == np.complex128 and np.all(w.imag == 0)
            np.testing.assert_allclose(np.sort(w.real), want, atol=1e-8)
        w, V = pc.eig_skew(M, 4)
        V, w = np.asarray(V), np.asarray(w)
        assert np.abs(np.asarray(M) @ V - V * w).max() < 1e-10
    with pytest.raises(TypeError, match="real matrices only"):  # other complex matrices: not yet
        pc.eigvals_skew(pc.matrix(np.array([[0, 1j], [1, 0]])), 1)


def test_the_named_pauli_jordan_function():
    from tests.conftest import LAZY

    """VERIFY 452: pc.pauli_jordan(c) and
    c.pauli_jordan() build iΔ, 0.5j (C - C.T) in 2D and 1j a (L - L.T), a = sqrt(rho) / (2 pi
    sqrt 6), in 4D: lazy complex128 views over the bits, which the eigensolvers take."""
    c = pc.causet(n=200, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=1)
    Cn = np.asarray(c.C).astype(float)
    for iD in (pc.pauli_jordan(c), c.pauli_jordan(), pc.pauli_jordan(c.C)):
        assert type(iD).__name__ == "AntiSymmetricMatrix" and iD.dtype == "complex_float64"
        assert iD.is_lazy or not LAZY
        np.testing.assert_allclose(np.asarray(iD), 0.5j * (Cn - Cn.T))
    w = np.sort(np.asarray(pc.eigvals_skew(c.pauli_jordan(), 4)).real)
    ref = np.linalg.eigvalsh(0.5j * (Cn - Cn.T))
    np.testing.assert_allclose(w, np.sort(ref[np.argsort(-np.abs(ref))][:4]), atol=1e-8)
    c4 = pc.causet(n=400, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
    L = np.asarray(c4.links()).astype(float)
    a = np.sqrt(c4.density) / (2 * np.pi * np.sqrt(6))
    np.testing.assert_allclose(np.asarray(pc.pauli_jordan(c4)), 1j * a * (L - L.T))
    np.testing.assert_allclose(np.asarray(pc.pauli_jordan(c4.C, d=4, density=c4.density)), 1j * a * (L - L.T))
    with pytest.raises(ValueError, match="density"):
        pc.pauli_jordan(c4.C, d=4)
    with pytest.raises(ValueError, match="2 and 4 dimensions"):
        pc.pauli_jordan(c, d=3)
    with pytest.raises(TypeError):
        pc.pauli_jordan(np.eye(2))


def test_a_causal_set_from_a_causal_matrix():
    """pc.causet(C) takes a causal matrix as its first argument (it said "n must be an integer" and
    printed the whole matrix); 0 / 1 arrays and lists too; the strict relation is kept, set
    diagonal entries are dropped with a warning; relations below the diagonal are refused."""
    import warnings

    import pycauset as pc

    import numpy as np
    import pytest

    c = pc.causet(8, seed=3)
    # A read-only view of the same storage (no copy).
    assert pc._native._storage_version(pc.causet(c.C).C) == pc._native._storage_version(c.C)
    assert repr(pc.causet(c.C)) == "<CausalSet n=8>"
    assert pc.causet(np.asarray(c.C).astype(np.int64)).n == 8
    chain = [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = pc.causet(chain)
    assert d.relation_fraction() == 1.0 and d.seed is None
    for diag in ([[1, 1, 1], [0, 1, 1], [0, 0, 1]], [[1, 1, 1], [0, 0, 1], [0, 0, 0]]):
        with pytest.warns(pc.PyCausetWarning, match="strict causal relation") as w:
            e = pc.causet(diag)
        assert w[0].filename == __file__
        assert np.array_equal(np.asarray(e.C), np.asarray(d.C))
    with pytest.raises(ValueError, match="below the diagonal"):
        pc.causet([[0, 0], [1, 0]])
    with pytest.raises(ValueError, match="0 and 1 only"):
        pc.causet([[0, 2], [0, 0]])
    with pytest.raises(ValueError, match="transitive"):
        pc.causet([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    with pytest.raises(TypeError, match="n must be an integer, not str"):
        pc.causet("10")


def test_pc_plot_draws_a_set_without_coordinates_in_layers():
    """pc.plot(c) is the Hasse diagram; a set built from a matrix (no coordinates) is drawn in
    layers instead of raising."""
    import pytest

    pytest.importorskip("plotly")
    import pycauset as pc

    d = pc.causet([[0, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    fig = pc.plot(d)
    nodes = fig.data[1]
    assert list(nodes.y) == [0, 1, 2, 1] and list(nodes.x) == [0, -0.5, 0, 0.5]
    assert pc.plot(pc.causet(30, seed=1)).layout.yaxis.title.text == "t"


def test_top_k_eigenvectors_of_the_pauli_jordan_matrix_out_of_core():
    """eigh(iD, k): real values, complex unit eigenvectors, the same values as eigvalsh(iD, k), the
    causal matrix in a file (it is read through products only)."""
    previous = pc.get_memory_threshold()
    pc.set_memory_threshold(1 << 16)
    try:
        c = pc.causet(2000, seed=5)
        assert c.C.is_file_backed() if hasattr(c.C, "is_file_backed") else True
        iD = pc.pauli_jordan(c)
        w, V = pc.eigh(iD, k=8)
    finally:
        pc.set_memory_threshold(previous)
    A = np.asarray(iD)
    assert w.dtype == "float64" and V.dtype == "complex_float64"
    # (The +- pairs are equal in magnitude to rounding: NumPy's order within a pair is its rounding's.)
    np.testing.assert_allclose(np.sort(np.asarray(w)), np.sort(_topk_reference(A, 8, True)), rtol=1e-6)
    _assert_eigenpairs(A, w, V, 8)
    np.testing.assert_array_equal(np.asarray(pc.eigvalsh(iD, k=8)), np.asarray(w))
    Vn = np.asarray(V)
    np.testing.assert_allclose(Vn.conj().T @ Vn, np.eye(8), atol=1e-10)
    assert np.asarray(w)[0] > 0 and np.asarray(w)[1] == -np.asarray(w)[0]  # ties: positive first


def test_sizes_and_counts_take_whole_number_floats():
    """The maintainer (Windows notes, 2026-12-11): `pc.causet(1e3)` was refused (1e3 is a float).
    A float that holds a whole number is a size or count wherever one is taken: the causal set's
    n, shapes, the causal-matrix size, a spacetime's dimension, the synthetic orders, the eigen
    functions' k and m, thread counts, byte limits, and the native constructors. 2.8, nan, inf and
    bool still raise TypeError."""
    assert pc.causet(1e3, seed=1).n == 1000 and pc.causet(100.0).n == 100
    assert pc.zeros(3.0).shape == (3,) and pc.zeros((2.0, np.float32(3))).shape == (2, 3)
    assert pc.causal_matrix(4.0, populate=False).shape == (4, 4)
    assert pc.spacetime.MinkowskiDiamond(4.0).dimension() == 4 and pc.synthetic.chain(5.0).n == 5
    S = pc.matrix(np.diag([3.0, 2.0, 1.0]))
    assert list(pc.eigvalsh(S, k=2.0)) == [3.0, 2.0]
    assert pc.DenseMatrix(2.0, 3.0).shape == (2, 3) and pc.TriangularMatrix(4.0).shape == (4, 4)
    assert pc.DenseVector(np.float64(5)).shape == (5,)
    for bad in (2.8, 100.0001, float("nan"), float("inf"), True):
        with pytest.raises(TypeError):
            pc.causet(bad)
        with pytest.raises(TypeError):
            pc.DenseMatrix(bad, 2)
    with pytest.raises(TypeError):
        pc.zeros(2.5)


def test_the_link_matrix_is_c_dot_l():
    """The maintainer (Windows notes, 2026-12-11): `c.C` is the causal matrix, and there was no
    `c.L` for the link matrix (`c.links()` only)."""
    c = pc.causet(300, seed=4)
    np.testing.assert_array_equal(np.asarray(c.L), np.asarray(c.links()))
    assert type(c.L).__name__ == "TriangularMatrix" and c.L.dtype == "bool"


def test_pauli_jordan_refuses_a_density_for_a_2d_set():
    """The second top-k tester's F5: pc.pauli_jordan(c2d, density=5.0) ignored the density
    silently (the 2D iD = (i/2)(C - C^T) has none); a 2D set's own density is not used either."""
    c = pc.causet(200, seed=1)
    with pytest.raises(ValueError, match="density applies to d = 4"):
        pc.pauli_jordan(c, density=5.0)
    np.testing.assert_allclose(np.asarray(pc.pauli_jordan(c)), np.asarray(c.pauli_jordan()))


def test_a_causal_set_spacetime_must_be_a_region_from_pycauset_spacetime():
    class Duck:
        def volume(self):
            return 1.0

        def dimension(self):
            return 2

    with pytest.raises(TypeError, match="pycauset.spacetime"):
        pc.CausalSet(n=5, spacetime=Duck())
    with pytest.raises(TypeError, match="not the class"):
        pc.CausalSet(n=5, spacetime=pc.spacetime.MinkowskiDiamond)
