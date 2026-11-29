"""Derived-value cache (review/features/DERIVED_CACHE.md, D.1-D.2): whole-matrix scalar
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


@pytest.mark.parametrize("write", ["setitem", "set", "slice", "fill", "set_identity"])
def test_every_write_drops_the_cache(m, write):
    mat, a = m
    for f in (pc.determinant, pc.trace, pc.sum, pc.norm):
        f(mat)  # fill the cache
    v0 = native._storage_version(mat)
    if write == "setitem":
        mat[0, 0] = 100.0
        a = a.copy(); a[0, 0] = 100.0
    elif write == "set":
        mat.set(2, 3, -7.0)
        a = a.copy(); a[2, 3] = -7.0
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
    """PLAN D.2: svdvals (and every compute_uv=False SVD) came from LAPACK on each call."""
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
    """PLAN D.4: the inverse and (values, vectors) of eig / eigh are kept on the storage like the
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
    """PLAN D.4: cholesky, lu, qr and the full svd are kept like the inverse (independent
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
    np.testing.assert_allclose(np.asarray(p) @ np.asarray(l) @ np.asarray(u), a, atol=1e-10)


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
    """PLAN D.4: eigenvalue vectors, the inverse, eigenvectors and factorizations travel with the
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

    from pycauset._internal import persistence
    meta = persistence._read_active_slot_and_typed_metadata(p)[2]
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
