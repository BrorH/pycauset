"""Editing a sprinkled set through its coordinates (`c.coordinates()` is live; the order follows
the points). The oracle is the region's pair test on the points, written out in NumPy."""
import pickle

import pycauset as pc
from pycauset._internal.context import native
from pycauset.spacetime import MinkowskiDiamond

import numpy as np
import pytest


def _order(X):
    """The causal matrix of time-sorted points X (n x d) in the Minkowski diamond."""
    dt = X[None, :, 0] - X[:, None, 0]
    dx2 = ((X[None, :, 1:] - X[:, None, 1:]) ** 2).sum(axis=2)
    return np.triu((dt > 0) & (dt * dt > dx2), 1)


def _bits(c):
    return pc.to_numpy(c.C).astype(bool)


def _inside_step(X, i, rng, scale=0.05):
    """A new point for element i that keeps it inside the diamond and between its neighbours' times."""
    n, d = X.shape
    lo = X[i - 1, 0] if i > 0 else 0.0
    hi = X[i + 1, 0] if i + 1 < n else 1.0
    for _ in range(1000):
        p = X[i] + rng.normal(scale=scale, size=d)
        p[0] = rng.uniform(lo, hi)
        if np.sqrt((p[1:] ** 2).sum()) < min(p[0], 1 - p[0]):
            return p
    return X[i].copy()


@pytest.mark.parametrize("d", [2, 3, 4])
@pytest.mark.parametrize("built", [False, True])
def test_random_moves_keep_the_order_of_the_points(d, built):
    rng = np.random.default_rng(d)
    c = MinkowskiDiamond(d).sprinkle(150, seed=d)
    if built:
        assert native._build_bits(c.C)
    X = c.coordinates()
    for step in range(30):
        Y = np.array(X)
        if step % 3 == 2:  # several at once
            idx = rng.choice(len(Y), size=5, replace=False)
            new = Y.copy()
            for i in idx:
                new[i] = _inside_step(new, i, rng)
            X[idx] = new[idx]
        else:
            i = int(rng.integers(len(Y)))
            X[i] = _inside_step(Y, i, rng)
        np.testing.assert_array_equal(_bits(c), _order(np.asarray(X)))
    assert c.seed is None
    # The same points, sprinkled fresh as stored points: the same order, the same coordinates.
    np.testing.assert_array_equal(_bits(_fresh(c)), _bits(c))


def test_moves_without_built_bits_build_nothing():
    c = MinkowskiDiamond(2).sprinkle(200, seed=1)
    X = c.coordinates()
    X[50, 1] = X[50, 1] * 0.5
    X[:, 1] *= 0.9
    assert c.C._pending  # still the points' matrix: nothing was built
    np.testing.assert_array_equal(_bits(c), _order(np.asarray(X)))


def test_moves_with_built_bits_rewrite_only_the_moved_rows_and_columns():
    c = MinkowskiDiamond(4).sprinkle(300, seed=2)
    native._build_bits(c.C)
    before = _bits(c)
    old = c.C
    X = c.coordinates()
    X[100] = (X[100, 0], 0.0, 0.0, 0.0)  # to the spatial origin: more relations
    after = _bits(c)
    assert not c.C._pending
    np.testing.assert_array_equal(after, _order(np.asarray(X)))
    diff = before != after
    rows, cols = np.nonzero(diff)
    assert diff.any() and set(rows) | set(cols) <= set(range(300)) and all(
        r == 100 or k == 100 for r, k in zip(rows, cols))
    np.testing.assert_array_equal(pc.to_numpy(old).astype(bool), before)  # an old c.C keeps the old order



def test_a_moved_matrix_writes_each_row_once_through_the_sink():
    """The rewritten matrix of a move (_moved_matrix): each row once, in order, through the result's
    sink (io::Stored), the old rows with the moved columns patched in, explicit past the memory (no
    whole copy through the mapping patched over afterwards), the same bits on both routes."""
    n = 2600
    c = MinkowskiDiamond(3).sprinkle(n, seed=4)
    native._build_bits(c.C)
    X0 = np.array(c.coordinates())
    rng = np.random.default_rng(4)
    idx = np.sort(rng.choice(np.arange(1, n - 1), size=6, replace=False))
    new = X0.copy()
    for i in idx:
        new[i] = _inside_step(new, i, rng)
    threshold, reads = native._set_thread_placement(-1), native._explicit_reads()
    native._set_thread_placement(0)  # every new object file-backed, the sink's route from any size
    native._set_explicit_reads(reads[0], 0)
    try:
        got = []
        for mode in (2, 0):
            d = MinkowskiDiamond(3).sprinkle(n, seed=4)
            native._build_bits(d.C)
            native._set_explicit_writes(mode)
            written = native._explicit_write_bytes()
            native._debug_kernel_log_start()
            X = d.coordinates()
            X[idx] = new[idx]
            bits = _bits(d)
            log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")}
            got.append((bits, log, native._explicit_write_bytes() - written))
    finally:
        native._set_explicit_writes(1)
        native._set_explicit_reads(*reads)
        native._set_thread_placement(threshold)
    (on, log_on, bytes_on), (off, log_off, _) = got
    np.testing.assert_array_equal(on, _order(new))
    np.testing.assert_array_equal(off, on)
    assert "io.write.explicit" in log_on and bytes_on > 0, log_on
    assert "io.write.explicit" not in log_off

def _fresh(c):
    """A new set of c's current points (nothing carried over)."""
    st = c.spacetime
    points = native._EmbeddedPoints(st._native_spacetime(), np.array(c.coordinates()))
    return pc.CausalSet._from_points(st, points, None)


def test_a_move_drops_results_of_the_old_order():
    c = MinkowskiDiamond(2).sprinkle(120, seed=4)
    ev = np.asarray(pc.eigvalsh(c.pauli_jordan()))
    X = c.coordinates()
    X[60, 1] = -X[60, 1] if X[60, 1] else 0.01
    ev2 = np.asarray(pc.eigvalsh(c.pauli_jordan()))
    assert not np.allclose(ev, ev2)
    np.testing.assert_array_equal(ev2, np.asarray(pc.eigvalsh(_fresh(c).pauli_jordan())))


def test_refused_writes_change_nothing():
    c = MinkowskiDiamond(3).sprinkle(80, seed=5)
    X = c.coordinates()
    before, pts = _bits(c), np.array(X)
    with pytest.raises(ValueError, match="not inside"):
        X[10, 1] = 0.9
    with pytest.raises(ValueError, match="finite"):
        X[10, 1] = np.nan
    with pytest.raises(ValueError, match="not inside"):  # a batch is refused as a whole
        X[[3, 4]] = [X[3] * 0.99, (0.5, 0.9, 0.0)]
    with pytest.raises(ValueError, match="copy read from"):
        X[10][1] = 0.0
    np.testing.assert_array_equal(np.asarray(X), pts)
    np.testing.assert_array_equal(_bits(c), before)
    assert c.seed == 5


def test_equal_times_are_allowed():
    c = MinkowskiDiamond(2).sprinkle(40, seed=6)
    X = c.coordinates()
    X[20, 0] = X[19, 0]
    np.testing.assert_array_equal(_bits(c), _order(np.asarray(X)))
    assert not c.C[19, 20]


def test_coordinates_read_like_an_array():
    c = MinkowskiDiamond(2).sprinkle(30, seed=7)
    X = c.coordinates()
    a = np.asarray(X)
    assert a.shape == X.shape == (30, 2) and len(X) == 30 and X.dtype == np.float64 and X.ndim == 2
    assert not a.flags.writeable  # the stored points, not a copy
    with pytest.raises(ValueError):
        a[0, 0] = 0.5
    assert np.array(X).flags.writeable and X.copy().flags.writeable
    np.testing.assert_array_equal(X[3], a[3])
    np.testing.assert_array_equal(X[:, 0], a[:, 0])
    assert X[3, 1] == a[3, 1]
    assert type(X + 1) is np.ndarray and type(np.sin(X)) is np.ndarray
    np.testing.assert_allclose(np.mean(X, axis=0), a.mean(axis=0))
    assert type(X[2] * 2) is np.ndarray
    np.testing.assert_array_equal(np.stack(list(X)), a)
    np.testing.assert_array_equal(c.coordinates([0, -1]), a[[0, -1]])
    assert "Coordinates(" in repr(X) and repr(X[0]).startswith("array(")
    # Live: a write through one handle shows in another.
    Y = c.coordinates()
    X[5, 1] = 0.0
    assert Y[5, 1] == 0.0


def test_in_place_operators_move_points():
    c = MinkowskiDiamond(2).sprinkle(50, seed=8)
    X = c.coordinates()
    p = np.array(X)
    X[:, 1] *= 0.5
    X[7] += (0.0, 0.001)
    X *= 1.0  # the whole array: nothing moves
    p[:, 1] *= 0.5
    p[7, 1] += 0.001
    np.testing.assert_array_equal(np.asarray(X), p)
    np.testing.assert_array_equal(_bits(c), _order(p))


def test_a_set_from_a_matrix_has_no_coordinates():
    c = pc.causet(pc.causal_matrix(np.triu(np.ones((4, 4), bool), 1)))
    with pytest.raises(ValueError, match="no coordinates.*c.C"):
        c.coordinates()
    with pytest.raises(ValueError, match="no coordinates"):
        c.coordinates([0])


def test_moved_sets_pickle_and_save(tmp_path):
    for build in (False, True):
        c = MinkowskiDiamond(3).sprinkle(70, seed=10)
        if build:
            native._build_bits(c.C)
        X = c.coordinates()
        X[35, 1:] *= 0.5
        d = pickle.loads(pickle.dumps(c))
        assert d.seed is None and not d.C.writeable
        np.testing.assert_array_equal(np.asarray(d.coordinates()), np.asarray(X))
        np.testing.assert_array_equal(_bits(d), _bits(c))
        for keep in (False, True):
            p = tmp_path / f"m{build}{keep}.pycauset"
            c.save(p, keep_matrix=keep)
            e = pc.load(p)
            assert e.seed is None
            np.testing.assert_array_equal(np.asarray(e.coordinates()), np.asarray(X))
            np.testing.assert_array_equal(_bits(e), _bits(c))
            e.coordinates()[0, 1] *= 0.5  # a loaded set is edited the same way
            np.testing.assert_array_equal(_bits(e), _order(np.asarray(e.coordinates())))


@pytest.mark.filterwarnings("ignore:this write moved points past others in time")
@pytest.mark.parametrize("d", [2, 4])
@pytest.mark.parametrize("built", [False, True])
def test_moves_past_others_in_time_relabel_and_keep_labels(d, built):
    """A move past another element in time re-sorts the set by time; each element keeps its
    label (c.labels[k]: the label of the element at index k)."""
    rng = np.random.default_rng(100 + d)
    st = MinkowskiDiamond(d)
    c = st.sprinkle(120, seed=d)
    if built:
        native._build_bits(c.C)
    X = c.coordinates()
    where = {k: np.array(X[k]) for k in range(c.n)}  # label -> point
    for _ in range(25):
        k = int(rng.integers(c.n))
        while True:  # anywhere inside the diamond
            p = rng.uniform([0.0] + [-0.5] * (d - 1), [1.0] + [0.5] * (d - 1))
            if np.sqrt((p[1:] ** 2).sum()) < min(p[0], 1 - p[0]):
                break
        where[int(c.labels[k])] = p  # its label, before the write relabels
        X[k] = p
        a = np.asarray(X)
        assert (np.diff(a[:, 0]) >= 0).all()
        np.testing.assert_array_equal(_bits(c), _order(a))
        for i, label in enumerate(c.labels):
            np.testing.assert_array_equal(a[i], where[int(label)])
    assert sorted(c.labels) == list(range(c.n)) and c.seed is None


@pytest.mark.filterwarnings("ignore:this write moved points past others in time")
def test_a_relabelled_set_keeps_its_labels_through_copies_and_files(tmp_path):
    c = MinkowskiDiamond(3).sprinkle(60, seed=11)
    assert c.labels == range(60)
    X = c.coordinates()
    X[3, 0] = X[30, 0] + 1e-9 if X[30, 0] + 1e-9 < X[31, 0] else X[30, 0]
    X[3, 1:] = 0.0
    labels = np.array(c.labels)
    assert labels.dtype == np.int64 and not np.array_equal(labels, np.arange(60))
    with pytest.raises(ValueError):
        c.labels[0] = 5  # read-only
    assert c.C._pending  # a relabel builds nothing
    d = pickle.loads(pickle.dumps(c))
    np.testing.assert_array_equal(d.labels, labels)
    for keep in (False, True):
        p = tmp_path / f"r{keep}.pycauset"
        c.save(p, keep_matrix=keep)
        e = pc.load(p)
        np.testing.assert_array_equal(e.labels, labels)
        np.testing.assert_array_equal(np.asarray(e.coordinates()), np.asarray(X))
        np.testing.assert_array_equal(_bits(e), _bits(c))


def test_equal_times_keep_their_order_when_relabelling():
    c = MinkowskiDiamond(2).sprinkle(30, seed=12)
    X = c.coordinates()
    with pytest.warns(pc.PyCausetWarning, match=r"18 elements changed index \(element 2 is now 19\)"):
        X[2, 0] = X[20, 0]  # passes 3 .. 19 and ties with 20: stays before it
    assert list(c.labels[:3]) == [0, 1, 3] and int(c.labels[19]) == 2 and int(c.labels[20]) == 20


def test_only_a_relabelling_write_warns():
    import warnings

    c = MinkowskiDiamond(2).sprinkle(40, seed=13)
    X = c.coordinates()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        X[:, 1] *= 0.5  # no time changes
        X[10, 0] = (X[9, 0] + X[11, 0]) / 2  # between its neighbours
    with pytest.warns(pc.PyCausetWarning, match="relabelled"):
        X[10, 0] = X[30, 0]
