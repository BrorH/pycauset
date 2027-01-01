"""Fancy indexing: index arrays, masks, row and column selections and their assignment.

Integer-array and mask indexing went element by element through get() / set() (a copy-on-write
check and a storage-version bump per element): B[idx] of a 200 x 200 float64 took 127 us, NumPy
3.6; B[B > 0] 1.5 ms, NumPy 0.16. math/Gather.cpp reads and writes the storage in one pass. These
tests pin the values for every class, dtype and view, the errors, the copy-on-write rules, and
the review's points (review of the fancy-indexing design): one scheduling rule (ParallelBlocks),
the GIL released only around raw-pointer loops, one definition of "plain", index arrays in a
non-native byte order.
"""
from __future__ import annotations

import os
import threading
import timeit
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np

_FANCY_DTYPES = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
                 "float16", "float32", "float64", "complex64", "complex128"]


def _fancy_values(dtype, shape, rng):
    if dtype == "bool":
        return rng.integers(0, 2, size=shape).astype(bool)
    if dtype.startswith(("int", "uint")):
        return rng.integers(0, 50, size=shape).astype(dtype)
    re = np.round(rng.uniform(-4, 4, size=shape) * 8) / 8 + 0.0
    if dtype.startswith("complex"):
        im = np.round(rng.uniform(-4, 4, size=shape) * 8) / 8 + 0.0
        return (re + 1j * im).astype("complex64" if dtype != "complex128" else "complex128")
    return re.astype(dtype)


def _fancy_operands(dtype, n, rng):
    """(name, pycauset matrix) for each class and view offered for `dtype`."""
    a = _fancy_values(dtype, (n, n), rng)
    out = [("dense", pc.matrix(a, dtype=dtype)),
           ("dense.T", pc.matrix(a, dtype=dtype).T),
           ("window", pc.matrix(a, dtype=dtype)[1:n - 1, 2:n]),
           ("window.T", pc.matrix(a, dtype=dtype)[1:n - 1, 2:n].T)]
    if dtype != "bool":
        out.append(("scaled", pc.matrix(a, dtype=dtype) * 3))
        out.append(("scaled.T", (pc.matrix(a, dtype=dtype) * 3).T))
        out.append(("symmetric", pc.symmetric(a + a.T)))
        if not dtype.startswith("uint"):
            out.append(("antisymmetric", pc.antisymmetric(np.triu(a, 1) - np.triu(a, 1).T)))
        out.append(("symmetric.scaled", pc.symmetric(a + a.T) * 3))
        out.append(("diagonal", pc.diag(np.diag(a))))
        out.append(("identity", pc.IdentityMatrix(n, dtype=dtype)))
        t = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True)
        for i in range(n):
            for j in range(i, n):
                t[i, j] = a[i, j].item()
        out += [("triangular", t), ("triangular.T", t.T)]
    if dtype.startswith("complex"):
        out.append(("conj", pc.matrix(a, dtype=dtype).conj()))
        out.append(("H", pc.matrix(a, dtype=dtype).H))
        out.append(("conj_cscale", pc.matrix(a, dtype=dtype).conj() * 2j))
    if dtype == "bool":
        c = pc.causal_matrix(np.triu(a, 1))
        out += [("causal", c), ("causal.T", c.T)]
    if dtype == "float64":
        out.append(("lazy_sum", pc.matrix(a) + pc.matrix(a)))
    return out


def _same(got, want):
    got = to_np(got)
    assert got.shape == want.shape, (got.shape, want.shape)
    if want.dtype.kind == "c":
        np.testing.assert_array_equal(got.astype(np.complex128), want.astype(np.complex128))
    else:
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", _FANCY_DTYPES)
def test_fancy_getitem_matches_numpy_for_every_class_and_view(dtype):
    rng = np.random.default_rng(7)
    for n in (5, 70):  # 70: past a word of bits and a 32 x 32 tile
        for name, m in _fancy_operands(dtype, n, rng):
            ref = to_np(m)
            r, c = ref.shape
            idx = rng.integers(0, r, size=max(2, r // 3))  # unsorted, repeats
            jdx = rng.integers(0, c, size=max(2, c // 3))
            row_mask = rng.integers(0, 2, size=r).astype(bool)
            mask = rng.integers(0, 2, size=(r, c)).astype(bool)
            cases = [
                ("B[idx]", lambda: m[idx], lambda: ref[idx]),
                ("B[-idx-1]", lambda: m[-idx - 1], lambda: ref[-idx - 1]),
                ("B[:, jdx]", lambda: m[:, jdx], lambda: ref[:, jdx]),
                ("B[idx][:, jdx]", lambda: m[idx][:, jdx], lambda: ref[idx][:, jdx]),
                ("B[idx, run]", lambda: m[idx, 1:c - 1], lambda: ref[idx, 1:c - 1]),
                ("B[idx, jdx[0]]", lambda: m[idx, int(jdx[0])], lambda: ref[idx, int(jdx[0])]),
                ("B[idx[0], jdx]", lambda: m[int(idx[0]), jdx], lambda: ref[int(idx[0]), jdx]),
                ("B[idx, jdx] paired", lambda: m[idx[:len(jdx)], jdx[:len(idx)]],
                 lambda: ref[idx[:len(jdx)], jdx[:len(idx)]]),
                ("B[idx[:1], jdx] broadcast", lambda: m[idx[:1], jdx], lambda: ref[idx[:1], jdx]),
                ("B[list]", lambda: m[list(idx)], lambda: ref[list(idx)]),
                ("B[list of np ints]", lambda: m[[np.int64(x) for x in idx]], lambda: ref[idx]),
                ("B[tuple, list]", lambda: m[tuple(int(x) for x in idx[:2]), [0, c - 1]],
                 lambda: ref[tuple(int(x) for x in idx[:2]), [0, c - 1]]),
                ("B[int32 idx]", lambda: m[idx.astype(np.int32)], lambda: ref[idx.astype(np.int32)]),
                ("B[uint16 idx]", lambda: m[idx.astype(np.uint16)], lambda: ref[idx.astype(np.uint16)]),
                ("B[>i4 idx]", lambda: m[idx.astype(">i4")], lambda: ref[idx]),
                ("B[strided idx]", lambda: m[np.repeat(idx, 2)[::2]], lambda: ref[idx]),
                ("B[row mask]", lambda: m[row_mask], lambda: ref[row_mask]),
                ("B[0]", lambda: m[0], lambda: ref[0]),
                ("B[:, 0]", lambda: m[:, 0], lambda: ref[:, 0]),
                ("B[::2, ::3]", lambda: m[::2, ::3], lambda: ref[::2, ::3]),
                ("B[np mask]", lambda: m[mask], lambda: ref[mask]),
                ("B[pc mask]", lambda: m[pc.matrix(mask)], lambda: ref[mask]),
                ("B[pc mask.T]", lambda: m[pc.matrix(np.ascontiguousarray(mask.T)).T], lambda: ref[mask]),
                ("B[causal mask]", lambda: m[pc.causal_matrix(np.triu(mask, 1))], lambda: ref[np.triu(mask, 1)]),
                ("B[F-order mask]", lambda: m[np.asfortranarray(mask)], lambda: ref[mask]),
                ("B[all-False mask]", lambda: m[np.zeros_like(mask)], lambda: ref[np.zeros_like(mask)]),
                ("B[empty idx]", lambda: m[np.array([], dtype=np.int64)], lambda: ref[np.array([], dtype=np.int64)]),
            ]
            if r != c:  # a causal mask is square
                cases = [x for x in cases if x[0] != "B[causal mask]"]
            for label, got, want in cases:
                w = want()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    g = got()
                try:
                    _same(g, w)
                except AssertionError as e:
                    raise AssertionError(f"{dtype} {name} n={n} {label}: {e}") from None


def test_fancy_getitem_keeps_the_dense_view_and_errors():
    a = np.arange(30, dtype=np.int32).reshape(5, 6)
    b = pc.matrix(a) * 3  # an integer view: a vector result folds it (wrapping)
    np.testing.assert_array_equal(to_np(b[[0, 4], [1, 2]]), (a * 3)[[0, 4], [1, 2]])
    np.testing.assert_array_equal(to_np(b[b > 30]), (a * 3)[a * 3 > 30])
    f = pc.matrix(a.astype(np.float64)) * 2.5
    g = f[[0, 3]]
    assert g.scalar == 2.5  # stored values, the factor kept on the copy
    np.testing.assert_array_equal(to_np(g), a[[0, 3]] * 2.5)
    with pytest.raises(IndexError):
        pc.matrix(a)[[0, 7]]
    with pytest.raises(IndexError):
        pc.matrix(a)[:, np.array([-7])]
    with pytest.raises(IndexError):
        pc.matrix(a)[np.array([0.5])]
    with pytest.raises(IndexError, match="does not match"):
        pc.matrix(a)[np.ones((5, 5), dtype=bool)]
    with pytest.raises(IndexError, match="does not match"):
        pc.matrix(a)[pc.matrix(np.ones((5, 5), dtype=bool))]
    with pytest.raises(IndexError, match="boolean"):
        pc.matrix(a)[pc.matrix(a)]
    with pytest.raises(IndexError, match="shape mismatch"):  # NumPy's error
        pc.matrix(a)[[0, 1, 2], [0, 1]]
    with pytest.raises(IndexError):
        pc.matrix(a)[[2**70]]
    with pytest.raises(ValueError):
        pc.matrix(a)[[0, [1]]]  # ragged: NumPy's error
    with pytest.raises(IndexError, match="1-D"):
        pc.matrix(a)[np.zeros((2, 2), dtype=np.int64), 0]


def test_review_point_4_non_native_byte_order_indices():
    """A non-native byte-order index array is swapped within its kind: a big-endian uint64 of 2^63
    or more is out of range (IndexError), as the native one (a cast to int64 wrapped it negative
    and counted it from the end)."""
    a = np.arange(30, dtype=np.float64).reshape(5, 6)
    m = pc.matrix(a)
    for dt in (np.uint64, ">u8", "<u8"):
        big = np.array([2**63 + 1], dtype=dt)
        with pytest.raises(IndexError):
            m[big]
        with pytest.raises(IndexError):
            m[:, big]
        with pytest.raises(IndexError):
            m[big] = 1.0
    with pytest.raises(IndexError):
        m[np.array([2**64 - 1], dtype=">u8")]  # -1 if wrapped: the last row
    for dt in (">i8", ">i4", ">u2", ">i2", "<i8", np.int8):
        idx = np.array([1, 3, 0], dtype=dt)
        np.testing.assert_array_equal(to_np(m[idx]), a[[1, 3, 0]])
        np.testing.assert_array_equal(to_np(m[:, idx]), a[:, [1, 3, 0]])
    neg = np.array([-1, -5], dtype=">i8")
    np.testing.assert_array_equal(to_np(m[neg]), a[[-1, -5]])
    m[np.array([4], dtype=">u8")] = -1.0
    a[4] = -1.0
    np.testing.assert_array_equal(to_np(m), a)


@pytest.mark.parametrize("dtype", _FANCY_DTYPES)
def test_fancy_setitem_matches_numpy(dtype):
    rng = np.random.default_rng(11)
    n = 70
    a = _fancy_values(dtype, (n, n), rng)
    idx = rng.integers(0, n, size=20)
    uidx = np.unique(idx)
    jdx = rng.integers(0, n, size=15)
    uj = np.unique(jdx)
    mask = rng.integers(0, 2, size=(n, n)).astype(bool)
    k = int(mask.sum())
    one = _fancy_values(dtype, (1,), rng)[0]
    fixed = {}

    def vals(shape):
        if shape not in fixed:
            fixed[shape] = _fancy_values(dtype, shape, rng)
        return fixed[shape]

    forms = [
        ("B[idx] = s", lambda x: x.__setitem__(idx, one)),
        ("B[idx] = rows (repeats: the last wins)", lambda x: x.__setitem__(idx, vals((len(idx), n)))),
        ("B[uidx] = rows", lambda x: x.__setitem__(uidx, vals((len(uidx), n)))),
        ("B[uidx] = row", lambda x: x.__setitem__(uidx, vals((n,)))),
        ("B[:, jdx] = s", lambda x: x.__setitem__((slice(None), jdx), one)),
        ("B[:, uj] = block", lambda x: x.__setitem__((slice(None), uj), vals((n, len(uj))))),
        ("B[:, uj] = column", lambda x: x.__setitem__((slice(None), uj), vals((n, 1)))),
        ("B[uidx, 3] = col", lambda x: x.__setitem__((uidx, 3), vals((len(uidx),)))),
        ("B[3, uj] = row", lambda x: x.__setitem__((3, uj), vals((len(uj),)))),
        ("B[r, c] = v paired", lambda x: x.__setitem__((uidx, uidx[::-1]), vals((len(uidx),)))),
        ("B[idx, idx] = v paired repeats", lambda x: x.__setitem__((idx, idx), vals((len(idx),)))),
        ("B[mask] = s", lambda x: x.__setitem__(mask, one)),
        ("B[mask] = v", lambda x: x.__setitem__(mask, vals((k,)))),
        ("B[pc mask] = v", lambda x: x.__setitem__(pc.matrix(mask), vals((k,)))),
        ("B[1:9:2, ::3] = s", lambda x: x.__setitem__((slice(1, 9, 2), slice(None, None, 3)), one)),
        ("B[2:40] = block", lambda x: x.__setitem__(slice(2, 40), vals((38, n)))),
    ]
    for view in ("plain", "T", "window"):
        for label, op in forms:
            ref = a.copy()
            if view == "plain":
                m = pc.matrix(a, dtype=dtype)
                target, rt = m, ref
            elif view == "T":
                m = pc.matrix(np.ascontiguousarray(a.T), dtype=dtype)
                target, rt = m.T, ref
            else:
                m = pc.matrix(np.pad(a, ((1, 0), (0, 2))), dtype=dtype)
                target, rt = m[1:n + 1, 0:n], ref
            op(rt)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                op(target)
            try:
                _same(target, rt)
            except AssertionError as e:
                raise AssertionError(f"{dtype} {view} {label}: {e}") from None


def test_review_point_5_views_never_alias_and_writes_fold_views():
    a = np.arange(36, dtype=np.float64).reshape(6, 6)
    m = pc.matrix(a)
    s = m * 2.0
    s[[0, 2]] = 1.0  # the view is folded first: the write reads back as written
    want = a * 2
    want[[0, 2]] = 1.0
    np.testing.assert_array_equal(to_np(s), want)
    np.testing.assert_array_equal(to_np(m), a)  # the source is not written (copy on write)
    c = pc.matrix(a)
    d = c.T
    d[np.array([1, 4])] = -1.0  # a view is copy-on-write: c keeps its values
    want = a.T.copy()
    want[[1, 4]] = -1.0
    np.testing.assert_array_equal(to_np(d), want)
    np.testing.assert_array_equal(to_np(c), a)
    w = c[1:4, 1:4]  # a window shares c's storage
    c[np.array([2])] = 9.0
    np.testing.assert_array_equal(to_np(w), a[1:4, 1:4])
    w[c[1:4, 1:4] > 0] = 0.0
    np.testing.assert_array_equal(to_np(c)[[0, 1, 3, 4, 5]], a[[0, 1, 3, 4, 5]])
    g = c[[0, 1]]  # a gathered copy does not see later writes
    c[[0, 1]] = 5.0
    np.testing.assert_array_equal(to_np(g), a[[0, 1]])
    with pytest.raises(ValueError):
        c[[0, 1]] = np.ones((3, 6))
    with pytest.raises(ValueError):
        c[a > 10] = np.ones(3)
    # A mask that is the target's own storage: the write does not change the mask under it.
    b = pc.matrix(np.array([[True, False], [True, True]]))
    b[b] = False
    np.testing.assert_array_equal(to_np(b), np.zeros((2, 2), dtype=bool))
    x = pc.matrix(np.arange(4.0).reshape(2, 2))
    x[x > 0] = x[x > 0] * 0 - 1
    np.testing.assert_array_equal(to_np(x), [[0, -1], [-1, -1]])


def test_review_point_5_structured_rules_and_all_or_nothing():
    d = pc.diag(np.array([1.0, 2.0, 3.0]))
    before = to_np(d).copy()
    with pytest.raises(Exception):
        d[np.ones((3, 3), dtype=bool)] = 7.0  # off-diagonal positions: the class refuses
    np.testing.assert_array_equal(to_np(d), before)  # all or nothing
    d[np.eye(3, dtype=bool)] = [4.0, 5.0, 6.0]
    np.testing.assert_array_equal(to_np(d), np.diag([4.0, 5.0, 6.0]))
    s = pc.symmetric(np.array([[1.0, 2.0], [2.0, 3.0]]))
    s[np.array([[False, True], [False, False]])] = 9.0  # the symmetric class writes the mirror
    np.testing.assert_array_equal(to_np(s), [[1.0, 9.0], [9.0, 3.0]])
    i8 = pc.matrix(np.zeros((3, 3), dtype=np.int8))
    with pytest.raises(OverflowError):
        i8[[0, 1]] = [[1, 2, 3], [4, 5, 300]]
    np.testing.assert_array_equal(to_np(i8), np.zeros((3, 3), dtype=np.int8))  # nothing written
    with pytest.raises(TypeError):
        pc.IdentityMatrix(3)[[0, 1]] = 0.0


def test_fancy_indexing_file_backed(force_disk):
    rng = np.random.default_rng(3)
    a = rng.standard_normal((64, 64))
    m = pc.matrix(a)
    idx = rng.integers(0, 64, size=20)
    mask = a > 0
    np.testing.assert_array_equal(to_np(m[idx][:, idx]), a[idx][:, idx])
    np.testing.assert_array_equal(to_np(m.T[idx][:, idx]), a.T[idx][:, idx])
    np.testing.assert_array_equal(to_np(m[pc.matrix(mask)]), a[mask])
    m[mask] = 0.0
    a[mask] = 0.0
    np.testing.assert_array_equal(to_np(m), a)
    m[idx[:3]] = 1.5
    a[idx[:3]] = 1.5
    np.testing.assert_array_equal(to_np(m), a)


def test_review_point_1_parallel_blocks_values():
    """Selections large enough for ParallelBlocks to split (past 2^17 elements, also as few heavy
    items: a transposed gather's tiles, a bit transpose's 64 x 64 tiles) give NumPy's values, with
    one thread and with several, and causal window copies of 2,500-4,096 rows too."""
    rng = np.random.default_rng(5)
    n = 1100
    a = rng.standard_normal((n, n))
    bits = rng.integers(0, 2, size=(n, n)).astype(bool)
    idx = np.sort(rng.choice(n, 700, replace=False))
    mask = a > 0.3
    threads = pc.get_num_threads()
    try:
        for t in (1, 4):
            pc.set_num_threads(t)
            b = pc.matrix(a)
            np.testing.assert_array_equal(to_np(b[idx]), a[idx])
            np.testing.assert_array_equal(to_np(b.T[idx]), a.T[idx])
            np.testing.assert_array_equal(to_np(b.T[idx][:, idx]), a.T[idx][:, idx])
            np.testing.assert_array_equal(to_np(b[b > 0.3]), a[mask])
            np.testing.assert_array_equal(to_np(b[mask]), a[mask])
            np.testing.assert_array_equal(to_np(b[idx, idx]), a[idx, idx])
            bb = pc.matrix(bits)
            np.testing.assert_array_equal(to_np(bb.T[idx]), bits.T[idx])
            np.testing.assert_array_equal(to_np(bb[idx][:, idx[::-1]]), bits[idx][:, idx[::-1]])
            w = a.copy()
            b[idx] = 2.0
            w[idx] = 2.0
            b[mask] = -1.0
            w[mask] = -1.0
            b[:, idx] = np.arange(len(idx), dtype=np.float64)
            w[:, idx] = np.arange(len(idx), dtype=np.float64)
            np.testing.assert_array_equal(to_np(b), w)
            s_np = a + a.T
            s = pc.symmetric(s_np)
            np.testing.assert_array_equal(to_np(s[idx]), s_np[idx])
            np.testing.assert_array_equal(to_np(s[:, idx]), s_np[:, idx])
        for m in (2500, 4096):
            cb = np.triu(rng.integers(0, 2, size=(m, m)).astype(bool), 1)
            c = pc.causal_matrix(cb)
            np.testing.assert_array_equal(to_np(c[np.arange(m)]), cb)
            h = m // 2
            sub = c[h // 2:h // 2 + h, h // 2:h // 2 + h]
            np.testing.assert_array_equal(to_np(sub), cb[h // 2:h // 2 + h, h // 2:h // 2 + h])
    finally:
        pc.set_num_threads(threads)


def test_review_point_2_concurrent_threads_on_one_matrix():
    """Large gathers and scatters release the GIL only around their raw-pointer loops: the write
    gate (ensure_unique, which can replace the storage), the storage pins and the data pointers
    are taken with the GIL held. Another Python thread reading, viewing and writing the same
    matrix meanwhile neither crashes nor changes objects it does not write: a view taken before a
    write keeps its values (copy on write)."""
    n = 1024
    rng = np.random.default_rng(9)
    a = rng.standard_normal((n, n))
    b = pc.matrix(a)
    idx = np.arange(0, n, 2)  # 512 x 1024 = 2^19 elements: past the GIL threshold
    mask = a > 0
    stop = threading.Event()
    errors = []

    def other():
        k = 0
        try:
            while not stop.is_set():
                v = b[3:9, 3:9]
                before = to_np(v).copy()
                b[1, 1] = float(k)
                _ = b[idx[:4]]
                np.testing.assert_array_equal(to_np(v), before)
                k += 1
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    t = threading.Thread(target=other)
    t.start()
    try:
        for r in range(15):
            snap = b[:, :]  # a view of the storage before the write
            snap_vals = to_np(snap).copy()
            b[idx] = float(r)
            _ = b[idx]
            _ = b[:, idx]
            _ = b[mask]
            b[mask] = -float(r)
            np.testing.assert_array_equal(to_np(snap), snap_vals)
    finally:
        stop.set()
        t.join()
    assert not errors, errors
    # The other thread's writes race this thread's by design; the last scatter's own positions
    # hold its value unless the other thread wrote (1, 1).
    got = to_np(b)
    want = np.where(mask, -14.0, np.nan)
    want[1, 1] = got[1, 1]
    np.testing.assert_array_equal(got[mask], want[mask])


def test_review_point_3_plain_masks_and_bit_paths():
    """One definition of 'plain' (is_plain): a plain bit matrix or causal matrix is read in its own
    storage as a mask, any other (transposed) through values::bit_words, never written out; bit
    gathers of contiguous columns go to the word copy (values::bit_words) only for a plain bit matrix."""
    rng = np.random.default_rng(2)
    a = rng.standard_normal((80, 80))
    mb = rng.integers(0, 2, size=(80, 80)).astype(bool)
    m = pc.matrix(a)
    for mask in (pc.matrix(mb), pc.matrix(np.ascontiguousarray(mb.T)).T, pc.causal_matrix(np.triu(mb, 1))):
        want = to_np(mask)
        np.testing.assert_array_equal(to_np(m[mask]), a[want])
        x = pc.matrix(a)
        x[mask] = 0.0
        w = a.copy()
        w[want] = 0.0
        np.testing.assert_array_equal(to_np(x), w)
    bb = pc.matrix(mb)
    pc._native._debug_kernel_log_start()
    got = bb[[3, 1, 7], 2:70]
    log = list(pc._native._debug_kernel_log_stop())
    np.testing.assert_array_equal(to_np(got), mb[[3, 1, 7], 2:70])
    assert "bit_words.rows" in log, log
    pc._native._debug_kernel_log_start()
    got = bb.T[[3, 1, 7], 2:70]
    log = list(pc._native._debug_kernel_log_stop())
    np.testing.assert_array_equal(to_np(got), mb.T[[3, 1, 7], 2:70])
    assert "gather_dense" in log and "bit_words.rows" not in log, log


def test_fancy_indexing_reaches_the_kernels():
    """Index arrays, masks and their assignments of a dense matrix go through math/Gather.cpp,
    not get() / set() per element; integer-tuple keys stay on the single-element path."""
    m = pc.matrix(np.arange(16.0).reshape(4, 4))
    for key, kernel in [((np.array([0, 2]),), "gather_dense"), ((slice(None), [1, 3]), "gather_dense"),
                        ((1, [1, 3]), "gather_dense_points"), ((m > 3,), "index.dense_bits")]:
        pc._native._debug_kernel_log_start()
        _ = m[key if len(key) > 1 else key[0]]
        assert kernel in pc._native._debug_kernel_log_stop(), key
    pc._native._debug_kernel_log_start()
    m[[0, 2]] = 1.0
    m[m > 5] = 0.0
    assert pc._native._debug_kernel_log_stop().count("scatter_dense") == 2
    pc._native._debug_kernel_log_start()
    assert m[1, 2] == 6.0 or m[1, 2] == 0.0
    assert "gather_dense" not in pc._native._debug_kernel_log_stop()


@pytest.mark.timed
@pytest.mark.skipif("ASAN_OPTIONS" in os.environ,
                    reason="a speed ratio against NumPy says nothing in a sanitized build (every call is instrumented)")
def test_fancy_indexing_within_twice_numpy():
    """Selections of 10^4 elements or more within 2x NumPy (on two threads): B[idx], B[:, idx],
    B[idx][:, idx], B[B > 0], B[idx] = 1 of a float64 matrix at n = 200 and 2000 (before the
    gather kernels at n = 200: 145 / 97 / 125 / 825 / 82 us, NumPy 3.0 / 4.9 / 6.6 / 176 / 3.7;
    at n = 2000: 10.4 / 11.6 / 12.8 / 83 / 8.1 ms, NumPy 0.56 / 1.9 / 1.0 / 22 / 0.30). Causal
    window copies of 2,500-4,096 rows (ParallelBlocks) within 1.5x NumPy (0.3-0.9x before). Small
    calls (a few elements: the ~2.5 us fixed cost of a call that makes a new object) are not held
    to it."""
    threads = pc.get_num_threads()
    pc.set_num_threads(2)
    try:
        rng = np.random.default_rng(0)
        slow = []

        def best(f):
            f()
            t = timeit.Timer(f)
            number = max(1, int(0.01 / max(1e-7, min(t.repeat(repeat=3, number=1)))))
            return min(t.repeat(repeat=7, number=number)) / number

        for n in (200, 2000):
            a = rng.standard_normal((n, n))
            b = pc.matrix(a)
            aw, bw = a.copy(), pc.matrix(a)
            idx = np.sort(rng.choice(n, n // 4, replace=False))
            for label, ours, theirs in [("B[idx]", lambda: b[idx], lambda: a[idx]),
                                        ("B[:, idx]", lambda: b[:, idx], lambda: a[:, idx]),
                                        ("B[idx][:, idx]", lambda: b[idx][:, idx], lambda: a[idx][:, idx]),
                                        ("B[B > 0]", lambda: b[b > 0], lambda: a[a > 0]),
                                        ("B[idx] = 1", lambda: bw.__setitem__(idx, 1.0),
                                         lambda: aw.__setitem__(idx, 1.0))]:
                t_pc, t_np = best(ours), best(theirs)
                if t_pc > 2 * t_np:
                    slow.append((n, label, round(t_pc * 1e6, 1), round(t_np * 1e6, 1)))
        for n in (2500, 4096):
            cb = np.triu(rng.integers(0, 2, size=(n, n)).astype(bool), 1)
            c = pc.causal_matrix(cb)
            ar = np.arange(n)
            t_pc, t_np = best(lambda: c[ar]), best(lambda: cb[ar])
            if t_pc > 1.5 * t_np:
                slow.append((n, "C[arange(n)]", round(t_pc * 1e6, 1), round(t_np * 1e6, 1)))
        assert not slow, slow
    finally:
        pc.set_num_threads(threads)


def test_ix_grid_and_principal_submatrix_keeps_the_class():
    # A region of a causal set is not contiguous in natural labelling: iD[idx][:, idx] was a dense
    # complex copy (a slice window kept AntiSymmetricMatrix). NumPy's principal submatrix,
    # M[np.ix_(idx, idx)], is a grid of rows and columns and keeps a mirrored class for any
    # positions (any order, repeats), a triangle or diagonal for increasing ones.
    rng = np.random.default_rng(9)
    n = 40
    g = rng.standard_normal((n, n))
    idx = np.array([3, 17, 5, 30, 17, 0])
    inc = np.array([1, 4, 9, 22, 39])
    cases = [
        (pc.antisymmetric(g - g.T), g - g.T, "AntiSymmetricMatrix"),
        (pc.symmetric(g + g.T), g + g.T, "SymmetricMatrix"),
        (1j * pc.antisymmetric(g - g.T), 1j * (g - g.T), None),
    ]
    for M, m, kind in cases:
        for sel in (idx, inc):
            R = M[np.ix_(sel, sel)]
            np.testing.assert_array_equal(to_np(R), m[np.ix_(sel, sel)])
            assert type(R).__name__ == (kind or type(M).__name__)
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(60, seed=3)
    iD = pc.pauli_jordan(c)
    sub = iD[np.ix_(inc, inc)]
    assert type(sub).__name__ == type(iD[0:5, 0:5]).__name__
    np.testing.assert_array_equal(to_np(sub), to_np(iD)[np.ix_(inc, inc)])
    t = np.triu(g)
    T = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True)
    pc._native._debug_fill(T, t)
    assert type(T[np.ix_(inc, inc)]).__name__ == "TriangularMatrix"
    assert type(T[np.ix_(idx, idx)]).__name__ == "DenseMatrix"  # not increasing: no triangle
    np.testing.assert_array_equal(to_np(T[np.ix_(idx, idx)]), t[np.ix_(idx, idx)])
    # Any rows and columns: the grid, for every class (dense: a copy of the stored values).
    r, cc = np.array([2, 0, 7]), np.array([5, 5, 1, 9])
    for M, m in ((pc.matrix(g), g), (pc.symmetric(g + g.T), g + g.T), (T, t)):
        np.testing.assert_array_equal(to_np(M[np.ix_(r, cc)]), m[np.ix_(r, cc)])
    D = pc.matrix(g.copy())
    D[np.ix_(r, cc)] = 0.0  # and the write, as NumPy's
    w = g.copy()
    w[np.ix_(r, cc)] = 0.0
    np.testing.assert_array_equal(to_np(D), w)
    with pytest.raises(IndexError, match="1-D"):
        pc.matrix(g)[np.array([[1, 2]]), np.array([[1], [2]])]  # other 2-D index arrays: refused


@pytest.mark.parametrize("dtype", ["bool", "int8", "int64", "float16", "float64", "complex64"])
def test_a_vector_reads_every_kind_of_key(dtype):
    """Every kind of key of a vector (a PyCauset mask or positions, a tuple, `...`, a range) reads NumPy's
    elements, the vector's view folded in."""
    rng = np.random.default_rng(3)
    x = (rng.random(300) * 9 - 4).astype(dtype)
    m, p = rng.random(300) < 0.4, rng.integers(-300, 300, 77)
    views = [(pc.vector(x), x)]
    if dtype != "bool":
        views.append((-pc.vector(x), -x))
    if dtype == "complex64":
        views.append((pc.vector(x).conj(), x.conj()))
    for v, w in views:
        for key, k in [(pc.vector(m), m), (pc.vector(p), p), ((pc.vector(p),), p), ((m,), m), (..., ...), ((..., p), p),
                       ((slice(5, None, 7),), slice(5, None, 7)), (range(3, 90, 4), list(range(3, 90, 4))), ((), ...),
                       (pc.vector(m & False), m & False)]:
            got = v[key]
            assert got.shape == w[k].shape and got.dtype == w.dtype
            np.testing.assert_array_equal(np.asarray(got), w[k])
        assert v[(4,)] == w[4]


@pytest.mark.parametrize("dtype", ["bool", "int32", "float64"])
@pytest.mark.parametrize("transposed", [False, True])
def test_slices_reach_the_kernels_without_a_list(dtype, transposed):
    """A slice of an axis is its start and step in the kernels (Positions): every mix of slices, reversed
    ones, integers and index arrays reads and writes NumPy's elements."""
    rng = np.random.default_rng(4)
    x = (rng.random((130, 70)) * 5 - 2).astype(dtype)
    keys = [slice(None), slice(3, 60), slice(None, None, -1), slice(60, 2, -3), slice(1, None, 2), slice(9, 9),
            [5, 0, 5], 7]
    for r in keys:
        for c in keys:
            if isinstance(r, int) and isinstance(c, int):
                continue
            key = np.ix_(r, c) if isinstance(r, list) and isinstance(c, list) else (r, c)
            a, b = x.copy(), pc.matrix(x.T if transposed else x)
            b = b.T if transposed else b
            np.testing.assert_array_equal(np.asarray(b[key]), a[key], err_msg=str(key))
            w = (rng.random(a[key].shape) * 5 - 2).astype(dtype)
            a[key], b[key] = w, w
            np.testing.assert_array_equal(np.asarray(b), a, err_msg=str(key))
            a[key], b[key] = 1, 1
            np.testing.assert_array_equal(np.asarray(b), a, err_msg=str(key))


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("dtype", ["bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
                                   "float16",
                                   "float32", "float64", "complex64", "complex128"])
def test_every_dtype_writes_every_kind_of_grid(dtype, turned):
    """One walk of the storage's lines for both orientations and every selection of an axis (a uint64's values have the
    type of a bool matrix's words, and were once written as bits)."""
    rng = np.random.default_rng(5)
    x = rng.integers(0, 2, (70, 131)).astype(dtype)
    want = (x.T if turned else x).copy()
    m = pc.matrix(x).T if turned else pc.matrix(x)
    axes = [slice(None), slice(3, 66), slice(1, None, 3), slice(None, None, -1), np.array([5, 69, 0, 64, 5]), [7]]
    for rows in axes:
        for cols in axes:
            grid = np.ix_(np.arange(want.shape[0])[rows], np.arange(want.shape[1])[cols])
            key = (rows, cols) if isinstance(rows, slice) or isinstance(cols, slice) else grid
            shape = want[grid].shape
            column = (shape[0], 1)
            for value in (np.ones((), dtype)[()], *(rng.integers(0, 2, s).astype(dtype) for s in (shape, column))):
                m[key] = value
                want[grid] = value
                np.testing.assert_array_equal(np.asarray(m), want, err_msg=f"{rows}, {cols}")
