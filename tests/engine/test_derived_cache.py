"""Derived-value cache (documentation/dev/design/DERIVED_CACHE.md, D.1-D.2): whole-matrix scalar
results are kept on the storage and dropped by any write. A cached answer must always equal
what NumPy gives for the data as it is now."""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

native = pc._native


def _hits():
    return native._derived_cache_stats()[0]


@pytest.fixture
def m():
    rng = np.random.default_rng(4)
    a = rng.standard_normal((6, 6)) + 6 * np.eye(6)
    return pc.matrix(a), a


def test_second_call_is_served_from_the_cache(m):
    mat, a = m
    first = pc.determinant(mat)
    before = _hits()
    second = pc.determinant(mat)
    assert _hits() == before + 1
    assert second == first
    assert second == pytest.approx(np.linalg.det(a))


@pytest.mark.parametrize("write", ["setitem", "slice", "fill", "set_identity"])
def test_every_write_drops_the_cache(m, write):
    mat, a = m
    for f in (pc.determinant, pc.trace, pc.sum, pc.norm):
        f(mat)  # fill the cache
    v0 = native._storage_version(mat)
    if write == "setitem":
        mat[0, 0] = 100.0
        a = a.copy(); a[0, 0] = 100.0
    elif write == "slice":
        mat[1:3, 1:3] = np.ones((2, 2))
        a = a.copy(); a[1:3, 1:3] = 1.0
    elif write == "fill":
        mat.fill(2.0)
        a = np.full_like(a, 2.0)
    else:
        mat.set_identity()
        a = np.eye(6)
    assert native._storage_version(mat) != v0
    assert complex(pc.determinant(mat)) == pytest.approx(np.linalg.det(a))
    assert pc.trace(mat) == pytest.approx(np.trace(a))
    assert pc.sum(mat) == pytest.approx(a.sum())
    assert pc.norm(mat) == pytest.approx(np.linalg.norm(a))


def test_views_have_their_own_entries_and_windows_none(m):
    mat, a = m
    for view, ref in [(mat.T, a.T), (mat * 2.0, a * 2.0), (mat * -1.0, -a)]:
        assert complex(pc.determinant(view)) == pytest.approx(np.linalg.det(ref))
        assert complex(pc.determinant(view)) == pytest.approx(np.linalg.det(ref))  # warm
    w = mat[1:4, 1:4]
    before = _hits()
    pc.determinant(w)
    pc.determinant(w)
    assert _hits() == before  # windows are not cached
    assert complex(pc.determinant(w)) == pytest.approx(np.linalg.det(a[1:4, 1:4]))


def test_copy_on_write_keeps_each_side_right(m):
    mat, a = m
    t = mat.T  # shares the storage until a write
    assert pc.sum(t) == pytest.approx(a.sum())
    mat[0, 1] = 50.0  # mat copies; t keeps the old values
    a2 = a.copy(); a2[0, 1] = 50.0
    assert pc.sum(mat) == pytest.approx(a2.sum())
    assert pc.sum(t) == pytest.approx(a.sum())  # the cached value of the old storage still holds


def test_integer_and_vector_results(m):
    i = pc.matrix(np.arange(16, dtype=np.int64).reshape(4, 4))
    assert pc.sum(i) == 120 and pc.sum(i) == 120
    i[3, 3] = 0
    assert pc.sum(i) == 105
    v = pc.vector(np.arange(5.0))
    assert pc.sum(v) == 10.0 and pc.sum(v) == 10.0
    v[0] = 100.0
    assert pc.sum(v) == 110.0


def test_rank_and_norm_parameters_are_part_of_the_key(m):
    mat, a = m
    assert pc.norm(mat, "fro") == pytest.approx(np.linalg.norm(a, "fro"))
    assert pc.norm(mat, 1) == pytest.approx(np.linalg.norm(a, 1))
    assert pc.norm(mat, 1) == pytest.approx(np.linalg.norm(a, 1))
    assert pc.matrix_rank(mat) == np.linalg.matrix_rank(a)
    assert pc.matrix_rank(mat, tol=1e3) == np.linalg.matrix_rank(a, tol=1e3)


def test_closure_over_causal_bits_follows_its_source():
    c = pc.causal_matrix(np.triu(np.ones((5, 5), dtype=bool), 1))
    s = c + c.T
    assert pc.sum(s) == 20 and pc.sum(c) == 10
    c[0, 1] = False
    assert pc.sum(c) == 9
    assert pc.sum(s) == int(np.asarray(s).sum())


def test_off_switch():
    mat = pc.matrix(np.eye(3) * 2)
    native._set_derived_cache(False)
    try:
        before = _hits()
        pc.determinant(mat)
        pc.determinant(mat)
        assert _hits() == before
    finally:
        native._set_derived_cache(True)


def test_eigenvalue_vectors_are_cached_and_returned_as_independent_copies(m):
    mat, a = m
    s = mat + mat.T
    sa = a + a.T
    w1 = pc.eigvalsh(s)
    before = _hits()
    w2 = pc.eigvalsh(s)
    assert _hits() == before + 1
    np.testing.assert_allclose(np.asarray(w2), np.linalg.eigvalsh(sa))
    w2[0] = 12345.0  # a write to one returned vector must not reach the cache or the others
    np.testing.assert_allclose(np.asarray(pc.eigvalsh(s)), np.linalg.eigvalsh(sa))
    np.testing.assert_allclose(np.asarray(w1), np.linalg.eigvalsh(sa))
    pc.eigvals(mat)
    np.testing.assert_allclose(np.sort_complex(np.asarray(pc.eigvals(mat))), np.sort_complex(np.linalg.eigvals(a)))
    mat[0, 0] = -3.0
    a2 = a.copy(); a2[0, 0] = -3.0
    np.testing.assert_allclose(np.sort_complex(np.asarray(pc.eigvals(mat))), np.sort_complex(np.linalg.eigvals(a2)))


def test_derived_values_are_saved_with_the_file(tmp_path):
    rng = np.random.default_rng(9)
    a = rng.standard_normal((5, 5)) + 5 * np.eye(5)
    mat = pc.matrix(a)
    det, total = pc.determinant(mat), pc.sum(mat)
    pc.determinant(mat.T)  # a view's entry travels too
    big = pc.matrix(np.full((3, 3), 2**62, dtype=np.int64))
    big_sum = pc.sum(big)  # 9 * 2^62 does not fit 64 bits
    pc.save(mat, tmp_path / "m.pycauset")
    pc.save(big, tmp_path / "b.pycauset")
    m2 = pc.load(tmp_path / "m.pycauset")
    before = _hits()
    assert pc.determinant(m2) == det and pc.sum(m2) == total
    assert complex(pc.determinant(m2.T)) == pytest.approx(np.linalg.det(a.T))
    assert _hits() >= before + 3  # served from the file's entries, not recomputed
    b2 = pc.load(tmp_path / "b.pycauset")
    assert pc.sum(b2) == big_sum == 9 * 2**62
    m2[0, 0] = 0.0  # a loaded snapshot copies on write: the entries go
    a2 = a.copy(); a2[0, 0] = 0.0
    assert complex(pc.determinant(m2)) == pytest.approx(np.linalg.det(a2))
    assert pc.load(tmp_path / "m.pycauset") is not None  # the file still holds the original
    assert pc.determinant(pc.load(tmp_path / "m.pycauset")) == det


def test_saving_a_window_or_a_scaled_view_keeps_values_right(tmp_path):
    rng = np.random.default_rng(10)
    a = rng.standard_normal((6, 6)) + 6 * np.eye(6)
    mat = pc.matrix(a)
    pc.determinant(mat)
    pc.save(mat[1:4, 1:4], tmp_path / "w.pycauset")
    w = pc.load(tmp_path / "w.pycauset")
    assert complex(pc.determinant(w)) == pytest.approx(np.linalg.det(a[1:4, 1:4]))
    s = mat * 3.0
    pc.save(s, tmp_path / "s.pycauset")
    assert complex(pc.determinant(pc.load(tmp_path / "s.pycauset"))) == pytest.approx(np.linalg.det(3 * a))


def test_D2_singular_values_are_cached(m):
    """Svdvals (and every compute_uv=False SVD) came from LAPACK on each call."""
    mat, a = m
    s1 = pc.svdvals(mat)
    before = _hits()
    s2 = pc.svdvals(mat)
    assert _hits() == before + 1
    np.testing.assert_allclose(np.asarray(s2), np.linalg.svd(a, compute_uv=False))
    s2[0] = -1.0  # an independent copy
    np.testing.assert_allclose(np.asarray(pc.svd(mat, compute_uv=False)), np.linalg.svd(a, compute_uv=False))
    np.testing.assert_allclose(np.asarray(s1), np.linalg.svd(a, compute_uv=False))
    np.testing.assert_allclose(np.asarray(pc.svdvals(mat.T * 2)), np.linalg.svd(a.T * 2, compute_uv=False))
    mat[0, 0] = 9.0  # a write invalidates
    a2 = a.copy(); a2[0, 0] = 9.0
    np.testing.assert_allclose(np.asarray(pc.svdvals(mat)), np.linalg.svd(a2, compute_uv=False))
    i = pc.matrix(np.array([[3, 0], [0, 4]], np.int8))
    np.testing.assert_allclose(np.asarray(pc.svdvals(i)), [4.0, 3.0])
    assert pc.svdvals(i).dtype == "float64"


def test_D4_inverse_and_eigenvectors_are_cached_while_small(m):
    """The inverse and (values, vectors) of eig / eigh are kept on the storage like the
    scalar results, as independent copy-on-write copies, only while small and in RAM (a kept
    result lives as long as its matrix)."""
    mat, a = m
    i1 = pc.inv(mat)
    before = _hits()
    i2 = pc.inv(mat)
    assert _hits() == before + 1
    np.testing.assert_allclose(np.asarray(i2), np.linalg.inv(a))
    i2[0, 0] = 123.0  # a write to a returned inverse reaches neither the cache nor i1
    np.testing.assert_allclose(np.asarray(pc.inv(mat)), np.linalg.inv(a))
    np.testing.assert_allclose(np.asarray(i1), np.linalg.inv(a))
    s = mat + mat.T
    w1, v1 = pc.eigh(s)
    before = _hits()
    w2, v2 = pc.eigh(s)
    assert _hits() == before + 1
    np.testing.assert_array_equal(np.asarray(w2), np.asarray(w1))
    np.testing.assert_array_equal(np.asarray(v2), np.asarray(v1))
    w, v = pc.eig(mat)
    before = _hits()
    w3, v3 = pc.eig(mat)
    assert _hits() == before + 1
    av = a @ np.asarray(v3)
    np.testing.assert_allclose(av, np.asarray(v3) * np.asarray(w3), atol=1e-9)
    mat[0, 1] = 5.0  # a write drops every entry
    a2 = a.copy(); a2[0, 1] = 5.0
    np.testing.assert_allclose(np.asarray(pc.inv(mat)), np.linalg.inv(a2))
    # above the size cap (64 MiB): computed, not kept
    big = pc.matrix(np.eye(3000) * 2.0)  # inverse 72 MB
    pc.inv(big)
    before = _hits()
    pc.inv(big)
    assert _hits() == before


def test_D4_factorizations_are_cached(m):
    """Cholesky, lu, qr and the full svd are kept like the inverse (independent
    copies; separate entries per qr mode / svd full_matrices)."""
    mat, a = m
    spd = pc.matrix(a @ a.T + 6 * np.eye(a.shape[0]))
    cases = {
        "cholesky": lambda: (pc.cholesky(spd),),
        "lu": lambda: tuple(pc.lu(mat)),
        "qr": lambda: tuple(pc.qr(mat)),
        "qr complete": lambda: tuple(pc.qr(mat, mode="complete")),
        "svd": lambda: tuple(pc.svd(mat)),
        "svd reduced": lambda: tuple(pc.svd(mat, full_matrices=False)),
    }
    for name, f in cases.items():
        first = [np.asarray(x).copy() for x in f()]
        before = _hits()
        again = f()
        assert _hits() == before + 1, name
        for x, y in zip(again, first):
            np.testing.assert_array_equal(np.asarray(x), y)
        if isinstance(again[0], pc.MatrixBase):
            again[0][0, 0] = 99.0  # independent of the cache
        for x, y in zip(f(), first):
            np.testing.assert_array_equal(np.asarray(x), y)
    q, r = pc.qr(mat)
    np.testing.assert_allclose(np.asarray(q) @ np.asarray(r), a, atol=1e-10)
    p, l, u = pc.lu(mat)
    np.testing.assert_allclose((np.asarray(l) @ np.asarray(u))[np.asarray(p)], a, atol=1e-10)


def _to_np(x):
    if isinstance(x, tuple):
        return [_to_np(y) for y in x]
    return pc.to_numpy(x, allow_huge=True)


D4_OPS = {
    "inv": lambda m: pc.inv(m),
    "eigvals": lambda m: pc.eigvals(m),
    "eig": lambda m: pc.eig(m),
    "svd": lambda m: pc.svd(m),
    "lu": lambda m: pc.lu(m),
    "qr": lambda m: pc.qr(m),
}


def test_D4_matrix_valued_results_are_saved_as_container_sections(tmp_path):
    """Eigenvalue vectors, the inverse, eigenvectors and factorizations travel with the
    file as payload sections; a loaded matrix serves them from its cache, bit for bit."""
    rng = np.random.default_rng(12)
    a = rng.standard_normal((6, 6)) + 6 * np.eye(6)
    mat = pc.matrix(a)
    ref = {k: _to_np(f(mat)) for k, f in D4_OPS.items()}
    sym = pc.matrix(a + a.T)
    ref_eigh = _to_np(pc.eigh(sym))
    pc.save(mat, tmp_path / "m.pycauset")
    pc.save(sym, tmp_path / "s.pycauset")
    loaded = pc.load(tmp_path / "m.pycauset")
    for k, f in D4_OPS.items():
        before = _hits()
        got = _to_np(f(loaded))
        assert _hits() == before + 1, k  # from the file, not recomputed
        for x, y in zip(got if isinstance(got, list) else [got], ref[k] if isinstance(ref[k], list) else [ref[k]]):
            np.testing.assert_array_equal(x, y, err_msg=k)
    s2 = pc.load(tmp_path / "s.pycauset")
    before = _hits()
    got = _to_np(pc.eigh(s2))
    assert _hits() == before + 1
    for x, y in zip(got, ref_eigh):
        np.testing.assert_array_equal(x, y)


def test_D4_saved_sections_are_never_served_stale(tmp_path):
    """A write to the loaded matrix drops them; a returned result is an independent copy; a
    section whose bytes changed in the file is dropped (and recomputed) while the payload and the
    other sections are still trusted."""
    rng = np.random.default_rng(13)
    a = rng.standard_normal((5, 5)) + 5 * np.eye(5)
    mat = pc.matrix(a)
    inv_a = np.linalg.inv(a)
    pc.inv(mat)
    pc.eigvals(mat)
    p = tmp_path / "m.pycauset"
    pc.save(mat, p)

    loaded = pc.load(p)
    first = pc.inv(loaded)
    first[0, 0] = 99.0  # the caller's copy
    np.testing.assert_allclose(_to_np(pc.inv(loaded)), inv_a, rtol=1e-12)
    loaded[0, 0] = 1.0  # copy on write: the entries go
    a2 = a.copy()
    a2[0, 0] = 1.0
    np.testing.assert_allclose(_to_np(pc.inv(loaded)), np.linalg.inv(a2), rtol=1e-12)

    from pycauset._internal import container
    meta = container._read_active_slot_and_typed_metadata(p)[2]
    inv_part = next(e for e in meta["derived_objects"] if e["key"].startswith("inv|"))["parts"][0]
    # Flip the first byte of the saved inverse in place: `loaded` maps the file, and Windows
    # refuses to truncate a mapped file (write_bytes: OSError EINVAL).
    with p.open("r+b") as f:
        f.seek(inv_part["offset"])
        b = f.read(1)[0]
        f.seek(inv_part["offset"])
        f.write(bytes([b ^ 0x40]))
    tampered = pc.load(p)
    before = _hits()
    np.testing.assert_allclose(_to_np(pc.inv(tampered)), inv_a, rtol=1e-12)  # recomputed
    assert _hits() == before
    np.testing.assert_allclose(np.sort_complex(_to_np(pc.eigvals(tampered))), np.sort_complex(np.linalg.eigvals(a)))
    assert _hits() == before + 1  # the eigenvalue section is still trusted


def test_L4_scaled_and_transposed_views_are_derived_from_a_cached_answer():
    # A view's quantity comes from another view's cached one
    # (m = r * op(m0)), within a few roundings of computing it; transposition alone is exact.
    rng = np.random.default_rng(31)
    a = rng.standard_normal((40, 40)) + 4 * np.eye(40)
    A = pc.matrix(a)
    det = complex(pc.determinant(A))
    sl = pc.slogdet(A)
    pc.trace(A), pc.sum(A), pc.norm(A, 1), pc.norm(A, "fro"), pc.matrix_rank(A)
    ev = np.asarray(pc.eigvals(A))
    sv = np.asarray(pc.svdvals(A))
    inv = np.asarray(pc.inv(A))
    before = _hits()
    # Transposition: the same answers, bit for bit (det(A.T) = det(A), norm_1(A.T) = norm_inf(A)).
    assert complex(pc.determinant(A.T)) == det
    assert float(pc.norm(A.T, np.inf)) == float(pc.norm(A, 1))
    np.testing.assert_array_equal(np.asarray(pc.inv(A.T)), inv.T)
    assert _hits() >= before + 3
    # eigvals is not derived through a transposition of a general matrix: LAPACK orders A.T's
    # eigenvalues differently; A.T's answer is a fresh one.
    np.testing.assert_array_equal(np.asarray(pc.eigvals(A.T)), np.asarray(pc.eigvals(pc.matrix(a.T.copy()))))
    assert sorted(np.asarray(pc.eigvals(A.T)), key=lambda x: (x.real, x.imag)) == pytest.approx(
        sorted(ev, key=lambda x: (x.real, x.imag)), rel=1e-10)
    # Complex factors on complex storage (a real matrix times a complex number is new storage).
    z = a + 0.5j * rng.standard_normal((40, 40))
    Z = pc.matrix(z)
    for f in (pc.determinant, pc.slogdet, pc.trace, pc.sum, pc.matrix_rank, pc.eigvals, pc.svdvals, pc.inv):
        f(Z)
    pc.norm(Z, 1), pc.norm(Z, np.inf)  # (the transposed views' 1-norm is Z's inf-norm)
    for X, x in ((A * 2.5, a * 2.5), (A * -0.75, a * -0.75), (Z * 1.5j, z * 1.5j), (Z * (-2 + 1j), z * (-2 + 1j)),
                 (Z.conj() * 0.5, z.conj() * 0.5), (Z.conj().T, z.conj().T)):
        before = _hits()
        assert complex(pc.determinant(X)) == pytest.approx(np.linalg.det(x), rel=1e-12)
        s, l = pc.slogdet(X)
        ws, wl = np.linalg.slogdet(x)
        assert complex(s) == pytest.approx(complex(ws), abs=1e-12) and float(l) == pytest.approx(wl, rel=1e-13)
        assert complex(pc.trace(X)) == pytest.approx(np.trace(x), rel=1e-13)
        assert complex(pc.sum(X)) == pytest.approx(np.sum(x), rel=1e-12, abs=1e-12)
        assert float(pc.norm(X, 1)) == pytest.approx(np.linalg.norm(x, 1), rel=1e-14)
        assert float(pc.norm(X.T, np.inf)) == pytest.approx(np.linalg.norm(x, 1), rel=1e-14)
        assert int(pc.matrix_rank(X)) == 40
        np.testing.assert_allclose(np.sort_complex(np.asarray(pc.eigvals(X))), np.sort_complex(np.linalg.eigvals(x)),
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(pc.svdvals(X)), np.linalg.svd(x, compute_uv=False), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(pc.inv(X)), np.linalg.inv(x), rtol=1e-12, atol=1e-14)
        # every one derived, none computed, except eigvals through a transposition
        assert _hits() >= before + (9 if X.is_transposed() else 10)
        assert complex(pc.determinant(X)) == complex(pc.determinant(X))  # cached: the same bits again
    _ = sl, sv
    # A write drops the records with every other entry.
    A[0, 0] = 100.0
    a[0, 0] = 100.0
    assert complex(pc.determinant(A * 2.0)) == pytest.approx(np.linalg.det(2 * a), rel=1e-12)


def test_L4_closures_share_answers_across_scalings_and_dtypes():
    # Pauli-Jordan conventions: i/2 (C - C^T), (C - C^T), 0.5 (C - C^T) are one pattern times a
    # factor (float64 and complex128 share answers).
    rng = np.random.default_rng(32)
    n = 60
    up = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(up, dtype="bool"), "triangular", False)
    c = up.astype(float)
    iD = 0.5j * (C - C.T)
    w = np.asarray(pc.eigvals(iD))
    np.testing.assert_allclose(np.sort(w.real), np.sort(np.linalg.eigvals(0.5j * (c - c.T)).real), atol=1e-10)
    before = _hits()
    for k, X in ((0.5, 0.5 * (C - C.T)), (-1j, -1j * (C - C.T)), (0.25j, 0.25j * (C - C.T))):
        x = k * (c - c.T)
        np.testing.assert_allclose(np.sort_complex(np.round(np.asarray(pc.eigvals(X)), 8)),
                                   np.sort_complex(np.round(np.linalg.eigvals(x), 8)),
                                   atol=1e-10)
        np.testing.assert_allclose(np.asarray(pc.svdvals(X)), np.linalg.svd(x, compute_uv=False), atol=1e-10)
    assert _hits() >= before + 3 or not native._get_lazy()  # (eager closures are separate storage)


def test_L4_eigvalsh_reverses_for_negative_factors_and_integers_only_transpose():
    rng = np.random.default_rng(33)
    h = rng.standard_normal((30, 30))
    h = h + h.T
    H = pc.matrix(h)
    pc.eigvalsh(H)
    before = _hits()
    np.testing.assert_allclose(np.asarray(pc.eigvalsh(H * -3.0)), np.linalg.eigvalsh(-3 * h), rtol=1e-12, atol=1e-12)
    assert _hits() == before + 1
    # A dense matrix that is not symmetric: eigvalsh reads one triangle, so A.T is computed.
    g = rng.standard_normal((30, 30))
    G = pc.matrix(g)
    pc.eigvalsh(G)
    np.testing.assert_allclose(np.asarray(pc.eigvalsh(G.T)), np.linalg.eigvalsh(g.T), rtol=1e-12, atol=1e-12)
    # Integer views: only a transposition (an integer factor wraps as NumPy's).
    k = rng.integers(-5, 5, (8, 8)).astype(np.int32)
    K = pc.matrix(k)
    pc.trace(K), pc.sum(K)
    before = _hits()
    assert int(pc.trace(K.T)) == int(np.trace(k)) and int(pc.sum(K.T)) == int(k.sum())
    assert _hits() == before + 2
    assert int(pc.trace(K * 3)) == int(np.trace(3 * k))


def test_L4_integer_closures_join_float64_and_det_beyond_double_range():
    # C - C^T (int8) is computed in float64 for eigenvalues, so its answers serve its float and
    # complex scalings; det(k A) with k^n outside double range keeps the exponent apart.
    rng = np.random.default_rng(34)
    n = 50
    up = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(up, dtype="bool"), "triangular", False)
    c = up.astype(float)
    pc.eigvals(C - C.T), pc.svdvals(C - C.T)
    before = _hits()
    X, x = 0.5j * (C - C.T), 0.5j * (c - c.T)
    np.testing.assert_allclose(np.sort(np.asarray(pc.eigvals(X)).real), np.sort(np.linalg.eigvals(x).real), atol=1e-10)
    np.testing.assert_allclose(np.asarray(pc.svdvals(X)), np.linalg.svd(x, compute_uv=False), atol=1e-10)
    assert _hits() == before + 2 or not native._get_lazy()
    assert int(pc.sum(C - C.T)) == 0  # integer sums stay exact (computed)
    a = rng.standard_normal((200, 200))
    A = pc.matrix(a)
    pc.determinant(A)
    before = _hits()
    assert complex(pc.determinant(A * 0.01)) == pytest.approx(np.linalg.det(0.01 * a), rel=1e-12)  # 0.01**200 = 0
    assert _hits() == before + 1


@pytest.mark.parametrize("make", ["sprinkle", "bits", "antichain"])
def test_saved_links_are_lists_served_after_load(tmp_path, make):
    """A causal set's links (derived value `links`, an edges relation) are saved as their lists
    (signature E: ptr and cols, about 12 bytes a link) and answer links() after load without the
    walk; a tampered list section is dropped and the links recomputed."""
    from pycauset._internal import container
    from pycauset.spacetime import MinkowskiDiamond

    if make == "antichain":
        c = pc.synthetic.antichain(5)
    else:
        c = MinkowskiDiamond(4).sprinkle(600, seed=3)
        if make == "bits":
            c = pc.CausalSet(matrix=pc.causal_matrix(np.asarray(pc.to_numpy(c.C), dtype=bool)))
    want = _to_np(c.links())
    p = tmp_path / "c.pycauset"
    pc.save(c, p)
    meta = container._read_active_slot_and_typed_metadata(p)[2]
    entry = next(e for e in meta["derived_objects"] if e["key"].startswith("links"))
    assert entry["signature"] == "E"
    assert [part["dtype"] for part in entry["parts"]] == ["uint64", "uint32"]

    loaded = pc.load(p)
    before = _hits()
    np.testing.assert_array_equal(_to_np(loaded.links()), want)
    assert _hits() == before + 1

    if make == "sprinkle":
        cols = entry["parts"][1]
        with p.open("r+b") as f:
            f.seek(cols["offset"])
            b = f.read(1)[0]
            f.seek(cols["offset"])
            f.write(bytes([b ^ 0x01]))
        tampered = pc.load(p)
        before = _hits()
        np.testing.assert_array_equal(_to_np(tampered.links()), want)  # recomputed
        assert _hits() == before
