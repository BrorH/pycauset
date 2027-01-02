"""Explicit writes (core/RangeWriter.hpp; documentation/internals/Out of Core.md "Explicit writes").

Every family writes its result through one sink. Past the memory a fresh result goes to its file in
stripes written straight to the file (Windows: direct, write-through WriteFile; POSIX: pwrite), its
partial first and last pages through the mapping. The values never depend on the route: each test
runs the same calls with explicit writes forced on (every fresh file-backed result) and off, and
requires bitwise-equal results and NumPy's, and checks from the kernel log that each route ran.
"""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import pinned_room, to_np

native = pc._native


class _Explicit:
    """Inside: file-backed storage for every new object, a write handle for every fresh file."""

    def __enter__(self):
        self.threshold = native._set_thread_placement(-1)
        self.explicit = native._explicit_reads()
        native._set_thread_placement(0)
        native._set_explicit_reads(self.explicit[0], 0)
        native._set_derived_cache(False)
        return self

    def __exit__(self, *exc):
        native._set_explicit_writes(1)
        native._set_explicit_reads(*self.explicit)
        native._set_thread_placement(self.threshold)
        native._set_derived_cache(True)
        return False


def _routes(fn):
    """fn() with explicit writes on (mode 2) and off: the values, and the io.write entries of each run's log."""
    out = []
    for mode in (2, 0):
        native._set_explicit_writes(mode)
        written = native._explicit_write_bytes()
        native._debug_kernel_log_start()
        vals = fn()
        log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")}
        out.append((vals, log, native._explicit_write_bytes() - written))
    native._set_explicit_writes(1)
    return out


def _ops(A, B, T):
    """The map family (scalar, copy, mirror tiles, a packed class), the zip family (plain spans,
    the square tiles of a transposed operand, a packed class) and N operands (where)."""
    return [
        A + 1.0,
        A.T.copy(),
        -A,
        A.astype(pc.float32),
        A + B,
        A + A.T,
        A * B.T,
        T * 3.0,
        T + T,
        pc.where(A > 0, A, B),
    ]


@pytest.mark.parametrize("n", [1, 7, 513, 1500, 2100])
def test_explicit_and_mapped_writes_give_the_same_values(n):
    rng = np.random.default_rng(n)
    a, b = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    with _Explicit():
        A, B = pc.matrix(a), pc.matrix(b)
        T = pc.triu(A)
        (on, log_on, bytes_on), (off, log_off, _) = _routes(lambda: [np.asarray(x) for x in _ops(A, B, T)])
        for x, y in zip(on, off, strict=True):
            assert np.array_equal(x, y, equal_nan=True)
        expected = [a + 1, a.T.copy(), -a, a.astype(np.float32), a + b, a + a.T, a * b.T, np.triu(a) * 3,
                    np.triu(a) + np.triu(a), np.where(a > 0, a, b)]
        for x, e in zip(on, expected, strict=True):
            np.testing.assert_array_equal(x, e)
        assert "io.write.explicit" in log_on
        assert bytes_on > 0 or n * n * 8 < 8192  # (a result inside one page goes through the mapping)
        assert "io.write.explicit" not in log_off and "io.write.mapped: explicit writes off" in log_off


def test_a_result_is_written_explicitly_once_and_then_through_its_write_gate():
    """A fresh result's write handle is taken by its one call; writing into it afterwards (in place,
    an element) goes through the mapping, and reads see every write."""
    n = 1100
    a = np.arange(n * n, dtype=np.float64).reshape(n, n)
    with _Explicit():
        native._set_explicit_writes(2)
        A = pc.matrix(a)
        C = A + 1.0
        native._debug_kernel_log_start()
        C += 2.0
        log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")}
        assert "io.write.explicit" not in log
        C[3, 5] = -1.0
        e = a + 3.0
        e[3, 5] = -1.0
        np.testing.assert_array_equal(np.asarray(C), e)
        native._set_explicit_writes(1)


def test_the_automatic_rule_keeps_results_that_fit_on_the_mapping():
    with _Explicit():
        native._set_explicit_writes(1)
        A = pc.matrix(np.ones((600, 600)))
        native._debug_kernel_log_start()
        np.asarray(A + 1.0)
        log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")}
        assert log == {"io.write.mapped: fits in memory"}



@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int8, np.complex64])
def test_a_packed_result_puts_every_byte_so_its_stripes_are_written_as_they_complete(dtype):
    """A packed row is padded to 8 bytes; the padding goes through the sink with the row's last
    piece, so each stripe is written once its rows are, not held to finish() (catalog 595: the
    padding left out kept every stripe open, and `T + T` of a 4.2 GB float32 triangle held the
    whole result in memory until the OOM killer stopped a process)."""
    n = int((48e6 / np.dtype(dtype).itemsize) ** 0.5)  # a 24 MB packed result: 3 stripes
    a = (np.random.default_rng(5).random((n, n)) * 10).astype(dtype)
    with _Explicit():
        T, S = pc.triu(pc.matrix(a)), pc.matrix(a) + pc.matrix(a).T
        for M, m in ((T, np.triu(a)), (S, a + a.T), (pc.triu(pc.matrix(a), 1), np.triu(a, 1))):
            for f in (lambda x: x + x, abs, np.sqrt):  # (the zip and map families)
                native._set_explicit_writes(2)
                unfilled, written = native._explicit_write_unfilled_stripes(), native._explicit_write_bytes()
                C = f(M)
                C[0, 1]  # (a stored element: a strict triangle's (0, 0) is a structural zero, read without computing)
                if f is abs:  # (a sum of a strict triangle with itself is its scaled view: nothing written)
                    assert native._explicit_write_bytes() > written
                assert native._explicit_write_unfilled_stripes() - unfilled <= 1  # (the last: its end past the rows)
                native._set_explicit_writes(1)
                np.testing.assert_array_equal(to_np(C), f(m))  # (past the export guard: a room of its own)


@pytest.mark.parametrize("n", [1, 63, 64, 65, 1500, 2100])
@pytest.mark.parametrize("dtype", ["float64", "int16", "complex128", "bool"])
def test_a_producer_with_no_operand_writes_its_new_storage_whole_through_the_sink(n, dtype):
    """`full`, `ones` and `fill` of a whole storage write each stored byte once through the sink
    (W9; core/Stored.hpp's write_whole): on the explicit route for a fresh file, with the same
    values as the mapped route. A bit matrix's padding words past its last column stay zero (its
    fill read a 10.5 GB file back to clear them, past the memory: catalog 672)."""
    value = True if dtype == "bool" else (2 - 3j if dtype.startswith("complex") else 7)
    want = np.full((n, n), value, dtype={"float64": np.float64, "int16": np.int16, "complex128": np.complex128,
                                         "bool": np.bool_}[dtype])
    with _Explicit():
        (on, log_on, bytes_on), (off, _, _) = _routes(lambda: [
            np.asarray(pc.full((n, n), value, dtype=dtype)),
            np.asarray(pc.ones((n, 3 * n + 1), dtype=dtype)),
            np.asarray(pc.full(n * 9, value, dtype=dtype)),
        ])
        for x, y in zip(on, off, strict=True):
            assert np.array_equal(x, y)
        np.testing.assert_array_equal(on[0], want)
        np.testing.assert_array_equal(on[1], np.ones((n, 3 * n + 1), dtype=want.dtype))
        np.testing.assert_array_equal(on[2], np.full(n * 9, value, dtype=want.dtype))
        if n >= 1500:
            assert "io.write.explicit" in log_on and bytes_on > 0
        if dtype == "bool":  # every padding bit zero: whole-word counts see the columns only
            B = pc.full((n, n), True, dtype="bool")
            assert int(pc.sum(B)) == n * n and int(pc.count_nonzero(B.T)) == n * n
            B.fill(False)
            assert int(pc.sum(B)) == 0


def test_a_fill_takes_the_explicit_route_only_over_a_storage_never_written_through_its_mapping():
    """A fill whose gate parts it from a view (copy on write) gets a new storage, not a copy of the
    old bytes (each is written next): fresh, written explicitly. A copy (`A.copy()`), NumPy's
    import and an unpickled matrix were written through their mappings: their fills are mapped,
    never a direct write over dirty mapped pages (a write-through handle on Windows, whose pages
    written back later would bring the old values back: PR 542's review)."""
    n = 1500
    a = np.random.default_rng(0).standard_normal((n, n))
    with _Explicit():
        native._set_explicit_writes(2)
        A = pc.matrix(a)
        V = A.T
        native._debug_kernel_log_start()
        A.fill(0.5)
        log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")}
        assert "io.write.explicit" in log, log
        np.testing.assert_array_equal(to_np(A), np.full((n, n), 0.5))
        np.testing.assert_array_equal(to_np(V), a.T)  # (the view keeps the old values)
        import pickle
        makers = (lambda: pc.matrix(a).copy(), lambda: pc.matrix(a), lambda: pickle.loads(pickle.dumps(pc.matrix(a))))
        for make in makers:
            B = make()
            native._debug_kernel_log_start()
            B.fill(0.25)
            log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")}
            assert "io.write.explicit" not in log, log
            np.testing.assert_array_equal(to_np(B), np.full((n, n), 0.25))
        Z = pc.zeros((n, n))  # (never written: its fill is explicit)
        native._debug_kernel_log_start()
        Z.fill(0.25)
        log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")}
        assert "io.write.explicit" in log, log
        np.testing.assert_array_equal(to_np(Z), np.full((n, n), 0.25))


def test_the_moved_element_loops_write_through_the_shared_writer():
    """The fill of a transposed matrix, `v[...]`, from_triangular, the copy of a written view over a causal
    matrix's bits and a causal set's points go through the shared writer (they set element by element
    through the mapping)."""
    n = 1500
    rng = np.random.default_rng(6)
    a, bits = rng.standard_normal((n, n)), np.triu(rng.random((n, n)) < 0.5, 1)
    x = rng.standard_normal(n * n)
    points = pc.spacetime.MinkowskiDiamond(4).sprinkle(60_000, seed=1)._points
    with _Explicit():
        T, C, v = pc.triu(pc.matrix(a)), pc.triu(pc.matrix(bits), 1), pc.vector(x)

        def fill():
            Z = pc.zeros((n, n + 1)).T
            Z.fill(0.5)
            return Z

        def written(view):
            view[2, 5] = 7
            return native._materialize_for_save(view)

        closure, cast = 0.5 * (bits.astype(float) - bits.T), 0.5 * bits
        closure[2, 5], closure[5, 2], cast[2, 5] = 7, -7, 7
        for make, want in ((fill, np.full((n + 1, n), 0.5)), (lambda: (v * 2.0)[...], x * 2.0),
                           (lambda: pc.SymmetricMatrix.from_triangular(T), np.triu(a) + np.triu(a, 1).T),
                           (lambda: written((C - C.T) * 0.5), closure), (lambda: written(C * 0.5), cast),
                           (lambda: native._points_matrix(points), None)):
            (on, log_on, bytes_on), (off, _, _) = _routes(lambda make=make: np.asarray(make()))
            assert "io.write.explicit" in log_on and bytes_on > 0
            np.testing.assert_array_equal(on, off)
            if want is not None:
                np.testing.assert_array_equal(on, want)


def test_the_automatic_rule_writes_a_result_past_the_limit_explicitly_as_it_was_mapped():
    """E4 step 2: a new file's write route is decided once, when it is mapped, by its call's plan
    (core::Plan::writes): past the room it keeps its write handle and is written explicitly; the
    map and the write no longer read the budget each on their own."""
    n = 1500  # an 18 MB result
    a = np.random.default_rng(3).standard_normal((n, n))
    with _Explicit():
        native._set_explicit_writes(1)
        A = pc.matrix(a)
        before = pc.set_memory_limit(None)
        pc.set_memory_limit(8 << 20)  # the result does not fit: the plan writes it explicitly
        try:
            native._debug_kernel_log_start()
            C = A + 1.0
            log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")}
        finally:
            pc.set_memory_limit(before)
        assert log == {"io.write.explicit"}
        np.testing.assert_array_equal(np.asarray(C), a + 1.0)


def test_a_destination_no_operand_reads_is_written_explicitly_and_one_it_reads_through_the_mapping(tmp_path):
    """save_npy's payload (a destination nothing reads) takes the sink's explicit route, as a new
    result does (it was written through the mapping: 1.6 times its size past the memory); a
    destination its operand reads (A += 1 of fresh storage) stays on the mapping."""
    n = 1100
    x = np.random.default_rng(4).integers(-60, 60, (n, n), dtype=np.int8)
    x = x + x.T
    with _Explicit():
        native._set_explicit_writes(2)
        S = pc.symmetric(pc.matrix(x))
        native._debug_kernel_log_start()
        pc.save_npy(S, str(tmp_path / "s.npy"))
        log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")}
        assert "io.write.explicit" in log, log
        np.testing.assert_array_equal(np.load(tmp_path / "s.npy"), x)
        Z = pc.zeros((n, n))
        native._debug_kernel_log_start()
        Z += 1.0
        log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")}
        assert "io.write.explicit" not in log, log
        np.testing.assert_array_equal(np.asarray(Z), np.ones((n, n)))
        native._set_explicit_writes(1)


def test_a_calls_mapped_files_together_stay_within_its_plans_room():
    """Plan::writes draws each Mapped file from one remainder of the room the plan read (review
    F6): lu's L and U (19 MB each, 30 MB of room) went Mapped both, 38 MB through the mapping; now
    the first is and the second is past what is left (it goes through the mapping still, as
    scattered pieces: U's rows, written by columns). (The room is 30 MB past the factor's own
    claim: the slab LU's buffers, 55 MB, claimed since catalog 676. The factor's pivots and the row order are files
    here too, written by the shared writer: the two other mapped ones.)"""
    n = 2200
    a = np.random.default_rng(0).standard_normal((n, n))
    with _Explicit():
        native._set_explicit_writes(1)
        A = pc.matrix(a)
        ref = [np.asarray(x) for x in pc.lu(A)]  # (the values never depend on the route)
        # (pinned_room: whatever an earlier test still holds or claims comes on top. The ASan
        # batch once saw both Explicit, 2026-12-23, with nothing to say why: the ledger is in the
        # message.)
        with pinned_room((54 + 30) << 20):
            native._debug_kernel_log_start()
            P, L, U = pc.lu(A)
            log = [k for k in native._debug_kernel_log_stop() if k.startswith("io.write.")]
            ledger = {k: v >> 20 for k, v in native._memory_pressure().items() if k.startswith("held_")}
        want = ["io.write.mapped: fits in memory"] * 3 + ["io.write.mapped: scattered pieces"]
        assert sorted(log) == want, (log, ledger)
        for x, e in zip((P, L, U), ref, strict=True):
            np.testing.assert_array_equal(np.asarray(x), e)


@pytest.mark.parametrize("n", [7, 300, 1100])
def test_the_lapack_kernels_write_their_factors_through_the_sink(n):
    """eigh / eig vectors, QR's Q and R, SVD's U and Vh and lstsq's X are computed in the kernel's
    buffers and written to their outputs in bands of rows (CpuLinalg.cpp, write_rows): the same bits
    on both routes, and the factors reproduce their matrix."""
    rng = np.random.default_rng(n)
    a = rng.standard_normal((n, n))
    s = a + a.T
    b = rng.standard_normal((n, 3))
    with _Explicit():
        A, S, B = pc.matrix(a), pc.matrix(s), pc.matrix(b)

        def factors():
            out = []
            for r in (pc.eigh(S), pc.eig(A), pc.qr(A), pc.qr(A, mode="complete"), pc.svd(A),
                      pc.svd(A, full_matrices=False), (pc.lstsq(A, B),)):
                out.extend(np.asarray(x) for x in r)
            return out

        (on, log_on, bytes_on), (off, log_off, _) = _routes(factors)
        for x, y in zip(on, off, strict=True):
            assert np.array_equal(x, y, equal_nan=True)
        assert "io.write.explicit" in log_on and (bytes_on > 0 or n * n * 8 < 8192)
        w, v, ew, ev, q, r, qc, rc, u, sv, vh, ur, svr, vhr, x = on
        np.testing.assert_allclose((v * w) @ v.T, s, atol=1e-9 * n)
        np.testing.assert_allclose(a @ ev, ev * ew, atol=1e-9 * n)
        np.testing.assert_allclose(q @ r, a, atol=1e-10 * n)
        np.testing.assert_allclose(qc @ rc, a, atol=1e-10 * n)
        assert np.array_equal(r, np.triu(r))
        np.testing.assert_allclose((u * sv) @ vh, a, atol=1e-10 * n)
        np.testing.assert_allclose((ur * svr) @ vhr, a, atol=1e-10 * n)
        np.testing.assert_allclose(x, np.linalg.lstsq(a, b)[0], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("kind", ["symmetric", "triangular", "strict"])
def test_a_packed_principal_window_is_written_through_the_sink(kind):
    """A[a:b, a:b] of a packed matrix (Gather.cpp, packed_principal_window): its rows through
    io::Stored, the same bits on both routes."""
    n = 1700
    a = np.random.default_rng(3).standard_normal((n, n))
    with _Explicit():
        M = {"symmetric": lambda: pc.matrix(a) + pc.matrix(a).T, "triangular": lambda: pc.triu(pc.matrix(a)),
             "strict": lambda: pc.triu(pc.matrix(a), 1)}[kind]()
        ref = np.asarray(M)
        (on, log_on, bytes_on), (off, _, _) = _routes(lambda: np.asarray(M[100:1600, 100:1600].copy()))
        assert np.array_equal(on, off)
        np.testing.assert_array_equal(on, ref[100:1600, 100:1600])
        assert "io.write.explicit" in log_on and bytes_on > 0


@pytest.mark.parametrize("dtype", ["float64", "float32", "int16", "complex64"])
def test_dense_gathers_are_written_through_the_sink(dtype):
    """A[rows][:, cols] of a dense matrix and of its transpose (Gather.cpp, grid_dense) and selected
    rows of a packed class read in order (rows_into's row route): their rows through io::write_rows,
    the same bits on both routes, NumPy's values. A transpose's rows in no order of its stored
    columns (A.T[p]) go out in file order too, in tall bands whose rows are taken by position (a
    band one run of each stored row)."""
    n = 1500
    rng = np.random.default_rng(5)
    a = (rng.standard_normal((n, n)) * 50).astype(dtype)
    rows = rng.permutation(n)[:1300]
    cols = np.sort(rng.permutation(n)[:1100])
    explicit = "io.write.explicit"
    with _Explicit():
        A = pc.matrix(a)
        T = pc.triu(A)
        cases = [(A, a, lambda m: m[rows], explicit), (A, a, lambda m: m[:, cols], explicit),
                 (A.T, a.T, lambda m: m[rows], explicit), (A.T, a.T, lambda m: m[np.repeat(rows[:40], 3)], explicit),
                 (A.T, a.T, lambda m: m[100:1400], explicit), (A.T, a.T, lambda m: m[1400:100:-1], explicit),
                 (A.T, a.T, lambda m: m[::2], explicit), (A.T, a.T, lambda m: m[::-3], explicit),
                 (T, np.triu(a), lambda m: m[50:1450], explicit)]
        for M, m, key, route in cases:
            (on, log_on, bytes_on), (off, _, _) = _routes(lambda: np.asarray(key(M).copy()))
            assert np.array_equal(on, off)
            np.testing.assert_array_equal(on, key(m))
            assert route in log_on and bytes_on > 0, (route, log_on)


@pytest.mark.parametrize("dtype", ["float64", "int32", "complex64"])
def test_vector_and_flat_gathers_are_written_through_the_sink(dtype):
    """Lines (A[i], A[:, j], a step), a mask's points (dense: points_dense; a triangle: points_rows),
    ravel and reshape (rows_into's row route into a vector, and into rows of another width): their
    values through io::write_rows, the same bits on both routes, NumPy's values."""
    rng = np.random.default_rng(9)
    w = (rng.standard_normal((4, 1_200_000)) * 50).astype(dtype)
    a = (rng.standard_normal((1300, 1300)) * 50).astype(dtype)
    mask = rng.random((1300, 1300)) < 0.9
    with _Explicit():
        W, A = pc.matrix(w), pc.matrix(a)
        T = pc.triu(A)
        M = pc.matrix(mask)
        t = np.triu(a)
        cases = [(lambda: W[2], lambda: w[2]), (lambda: W[1, ::-3], lambda: w[1, ::-3]),
                 (lambda: W.T[:, 3], lambda: w.T[:, 3]), (lambda: A[M], lambda: a[mask]),
                 (lambda: T[M], lambda: t[mask]), (lambda: pc.ravel(T), lambda: t.ravel()),
                 (lambda: pc.reshape(T, (1690, 1000)), lambda: t.reshape(1690, 1000)),
                 (lambda: pc.reshape(T, (2600, 650)), lambda: t.reshape(2600, 650))]
        for f, g in cases:
            (on, log_on, bytes_on), (off, _, _) = _routes(lambda: np.asarray(f()))
            assert np.array_equal(on, off)
            np.testing.assert_array_equal(on, g())
            assert "io.write.explicit" in log_on and bytes_on > 0


def test_save_writes_its_payload_through_the_sink(tmp_path):
    """pc.save's payload and sections (persistence.py's _write_payload): through io::Stored on the
    section of the staging file, explicit on the explicit route (the file's payload bytes the same on
    both routes, a payload at the container's offset, so a partial first unit too); loaded back as
    NumPy's values, the checksum load verifies agreeing."""
    rng = np.random.default_rng(5)
    a = rng.standard_normal((1300, 1300))
    with _Explicit():
        cases = [(pc.matrix(a), a), (pc.triu(pc.matrix(a)), np.triu(a)), (pc.matrix(a > 0), a > 0),
                 (pc.vector(a[0].repeat(1000)), a[0].repeat(1000))]
        for k, (obj, ref) in enumerate(cases):
            files = []

            def save(k=k, obj=obj, files=files):
                files.append(tmp_path / f"m{k}_{len(files)}.pycauset")
                pc.save(obj, files[-1])
                return np.asarray(pc.load(files[-1]))

            (on, log_on, bytes_on), (off, log_off, _) = _routes(save)
            np.testing.assert_array_equal(on, ref)
            assert np.array_equal(on, off)
            assert "io.write.explicit" in log_on and bytes_on > 0
            assert "io.write.explicit" not in log_off
            assert native._payload_checksum(pc.load(files[0])) == native._payload_checksum(pc.load(files[1]))


@pytest.mark.parametrize("dtype", ["float64", "float32", "int16", "complex64"])
def test_gathers_by_pieces_are_written_through_the_sink(dtype):
    """Selections read in the access planner's pieces (Gather.cpp: pieces_into, points_pieces) put
    their values in any order: in the shared writer's bytes, a point's through scratch (a symmetric
    file's rows in selection order, repeated, its columns permuted; a transposed matrix's points of
    a mask and in any order): the same bits on both routes, NumPy's values. Rows or points in
    another order are scattered pieces (the mapping); in order, the explicit route."""
    n = 1400
    rng = np.random.default_rng(13)
    a = (rng.standard_normal((n, n)) * 50).astype(dtype)
    s = a + a.T
    p = rng.permutation(n)
    rep = np.repeat(rng.permutation(n)[:300], 3)  # (a row selected three times running)
    srep = np.sort(rep)
    mask = rng.random((n, n)) < 0.5
    pr, pc_ = rng.integers(0, n, 200_000), rng.integers(0, n, 200_000)
    scattered, explicit = "io.write.mapped: scattered pieces", "io.write.explicit"
    with _Explicit():
        A, S = pc.matrix(a), pc.symmetric(pc.matrix(s))
        cases = [(lambda: S[p], lambda: s[p], "gather_rows.pieces", scattered),
                 (lambda: S[:, p], lambda: s[:, p], "gather_rows.pieces", explicit),
                 (lambda: S[rep], lambda: s[rep], "gather_rows.pieces", scattered),
                 (lambda: S[srep], lambda: s[srep], "gather_rows.pieces", explicit),
                 (lambda: S[rep][:, p[:700]], lambda: s[rep][:, p[:700]], "gather_rows.pieces", explicit),
                 (lambda: A.T[pc.matrix(mask)], lambda: a.T[mask], "gather_points.pieces", explicit),
                 (lambda: A.T[pr, pc_], lambda: a.T[pr, pc_], "gather_points.pieces", scattered)]
        for f, g, kernel, route in cases:
            native._debug_kernel_log_start()
            f()
            assert kernel in native._debug_kernel_log_stop()
            (on, log_on, bytes_on), (off, _, _) = _routes(lambda: np.asarray(f()))
            assert np.array_equal(on, off)
            np.testing.assert_array_equal(on, g())
            assert route in log_on and (bytes_on > 0) == (route == explicit), (route, log_on)


def test_byte_copies_into_a_new_storage_go_through_the_sink(tmp_path):
    """A copy of the same class, `load_npy(mmap_mode=None)` and an unpickled payload copy bytes into a
    new storage through the one sink (core::copy_into): explicit past the memory (no zero fill below
    the mapping's writes on Windows: catalog 537), the same bytes on both routes."""
    import pickle

    n = 1300
    a = np.random.default_rng(5).standard_normal((n, n))
    np.save(tmp_path / "a.npy", a)
    with _Explicit():
        A = pc.matrix(a)
        T = pc.triu(A)
        for fn, want in [
            (lambda: np.asarray(A.copy()), a),
            (lambda: np.asarray(T.copy()), np.triu(a)),
            (lambda: np.asarray(pc.load_npy(tmp_path / "a.npy", mmap_mode=None)), a),
            (lambda: np.asarray(pickle.loads(pickle.dumps(A))), a),
        ]:
            (on, log_on, bytes_on), (off, log_off, _) = _routes(fn)
            np.testing.assert_array_equal(on, want)
            np.testing.assert_array_equal(off, want)
            assert "io.write.explicit" in log_on and bytes_on > 0
            assert "io.write.explicit" not in log_off


@pytest.mark.parametrize("n", [5, 70, 1300, 3001])
def test_bool_results_stored_as_bits_go_through_the_sink(n):
    """A comparison or a predicate stored as bits (dense, a triangle) writes its words through the
    result's sink (io::Bits: whole words a piece, a row's padding with its last), explicit past the
    memory like every other result (through the mapping a fresh Windows file was written out of
    order, its gaps zero filled first), every byte put, the same bits on both routes. A mirrored
    result (two symmetric operands: its lower half mirrored in place) stays on the mapping."""
    rng = np.random.default_rng(n)
    a, b = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    a[rng.random((n, n)) < 0.01] = np.nan
    wide = rng.standard_normal((3, 70000))
    with _Explicit():
        A, B, W = pc.matrix(a), pc.matrix(b), pc.matrix(wide)
        T, S = pc.triu(A), A + A.T
        C, D = pc.triu(A) > 0, pc.triu(B) > 0
        cases = [
            (lambda: A > 0, a > 0),
            (lambda: A.T < B, a.T < b),  # (the square route's band pieces)
            (lambda: T > 0, np.triu(a) > 0),
            (lambda: np.isnan(A), np.isnan(a)),
            (lambda: np.isnan(T), np.isnan(np.triu(a))),
            (lambda: np.isnan(A.T), np.isnan(a.T)),  # (the map family's band pieces)
            (lambda: np.isnan(W), np.isnan(wide)),  # (a few long rows: spans of whole words)
            (lambda: W > 0, wide > 0),
            (lambda: C & D, (np.triu(a) > 0) & (np.triu(b) > 0)),  # (two bit operands: whole words)
            (lambda: C | (A > 0), (np.triu(a) > 0) | (a > 0)),
        ]
        for fn, want in cases:
            unfilled = native._explicit_write_unfilled_stripes()
            (on, log_on, bytes_on), (off, _, _) = _routes(lambda: to_np(fn()))
            np.testing.assert_array_equal(on, want)
            np.testing.assert_array_equal(off, want)
            assert native._explicit_write_unfilled_stripes() - unfilled <= 1
            if want.size >= 8 * 8192:  # (bits past one page)
                assert "io.write.explicit" in log_on and bytes_on > 0, log_on
        (on, log_on, _), (off, _, _) = _routes(lambda: to_np(S > 0))
        np.testing.assert_array_equal(on, a + a.T > 0)
        np.testing.assert_array_equal(off, on)


def test_natural_labelling_writes_its_rows_through_the_sink():
    """pc.natural_labelling's relabelled bits: each row once, in order, through io::Bits (no zeroing
    pass over the mapping first), the same bits on both routes."""
    n = 2600
    rng = np.random.default_rng(7)
    M = np.triu(rng.random((n, n)) < 0.002, 1)
    perm = rng.permutation(n)
    M = M[np.ix_(perm, perm)]
    with _Explicit():
        def relabel():
            C, labels = pc.natural_labelling(M)
            return to_np(C).astype(bool), labels

        (on, log_on, bytes_on), (off, _, _) = _routes(relabel)
        np.testing.assert_array_equal(on[0], off[0])
        np.testing.assert_array_equal(on[0], M[np.ix_(on[1], on[1])])
        assert "io.write.explicit" in log_on and bytes_on > 0


@pytest.mark.parametrize("n", [3, 900, 4100])
def test_closures_write_their_rows_through_the_sink_and_read_them_back(n):
    """A closure (and transitive percolation, its draws) writes each row once, from the last up,
    through the result's sink, ORing rows above it read back from the sink (RangeWriter::read: the
    stripe while held, the mapping once written through the cache). Through the mapping its rows
    written backwards made Windows zero fill the file below the first (catalog 744). The same bits
    on both routes, and NumPy's closure."""
    rng = np.random.default_rng(n)
    R = np.triu(rng.random((n, n)) < 3.0 / max(n, 1), 1)
    with _Explicit():
        direct = pc.triu(pc.matrix(R), 1)
        (on, log_on, bytes_on), (off, _, _) = _routes(lambda: to_np(native._closure(direct)).astype(bool))
        np.testing.assert_array_equal(on, off)
        C = R.copy()
        while n <= 1000:  # (NumPy's closure: C | C @ C until it stops growing)
            nxt = C | ((C.astype(np.int32) @ C.astype(np.int32)) > 0)
            if (nxt == C).all():
                break
            C = nxt
        if n <= 1000:
            np.testing.assert_array_equal(on, C)
        (on, log_on2, bytes_on2), (off, _, _) = _routes(lambda: to_np(native._percolation(n, 0.01, 7)).astype(bool))
        np.testing.assert_array_equal(on, off)
        if n * n // 16 >= 8192:
            assert "io.write.explicit" in log_on and bytes_on > 0
            assert "io.write.explicit" in log_on2 and bytes_on2 > 0


@pytest.mark.parametrize("dtype", ["float64", "int8", "bool"])
@pytest.mark.parametrize("shape", [(70_001, 1), (30_000, 3), (1, 70_001), (900, 700)])
def test_a_matrix_written_whole_goes_line_after_line(shape, dtype):
    """Lines that follow one another go to the writer together (a 4,000,000 x 1 matrix went a line at a time), from
    the first or from the last, through the matrix or its transpose."""
    x = np.random.default_rng(1).integers(0, 2, shape).astype(dtype)
    with _Explicit():
        v, w = pc.matrix(x), pc.matrix(x.T.copy())

        def fn():
            out = []
            for turned in (False, True):
                for key in (..., np.s_[::-1], np.s_[:, ::-1]):
                    m = pc.matrix(np.zeros(shape, dtype))
                    held = m.T  # (shared: the whole write goes to a new storage)
                    (held if turned else m)[key] = w if turned else v
                    out.append(to_np(held if turned else m))
            return out

        (on, log, written), (off, _, none) = _routes(fn)
    want = [(x.T if turned else x)[key] for turned in (False, True) for key in (..., np.s_[::-1], np.s_[:, ::-1])]
    for a, b, c in zip(on, off, want, strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, c)
    assert written > 0 and none == 0, log
