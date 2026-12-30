"""Explicit reads (core/ReadRoute.hpp; documentation/internals/Out of Core.md "Explicit reads").

Kernels that scan large file-backed storage front to back (the bit row pass: C @ v, v @ C, row and
column sums, the Pauli-Jordan products; the relation count) read it through a stored-rows cursor. Out of
core (Windows and Linux) it reads the file with explicit reads instead of the mapping. The values never
depend on the route: every test here runs the same calls with explicit reads forced on (for files
of any size) and switched off, and requires bitwise-equal results, and checks from the kernel log
that each route really ran.
"""
from __future__ import annotations

import warnings

import pycauset as pc
from pycauset import _ledger as L

import numpy as np
import pytest

from tests.atlas import atlas as A
from tests.conftest import requires_lazy

native = pc._native



class _Explicit:
    """Inside: file-backed storage for every new object, a read handle for every file, explicit
    reads on for any size (mode 2), no resident part (a small file would lie inside it whole and be
    read through the mapping: no direct read at all), the derived-value cache off (a cached
    relation count would not read the file again) with value ranges still kept, as by default (with
    neither, an integer op's dtype rule scans its operand before the op reads it: two reads that the
    I/O check names, of a setting no user runs)."""

    def __enter__(self):
        self.threshold = pc._native._set_thread_placement(-1)
        self.explicit = native._explicit_reads()
        pc._native._set_thread_placement(0)
        native._set_explicit_reads(2, 0)
        native._set_io_hints(True, True, False)
        native._set_derived_cache(False)
        native._keep_value_ranges(True)
        return self

    def __exit__(self, *exc):
        native._set_explicit_reads(*self.explicit)
        native._set_io_hints(True, True, True)  # (the defaults; no getter)
        pc._native._set_thread_placement(self.threshold)
        native._set_derived_cache(True)  # (on by default; no getter)
        native._keep_value_ranges(False)  # (off by default)
        return False


def _scans(C, v):
    """The converted kernels' calls (the bit row pass needs 32768+ columns; the relation count any).
    (The closure product 0.5 * (C - C.T) @ v: test_the_closure_product..., lazy only: eagerly it is
    a several-GB float64 matrix at these sizes.)"""
    return [np.asarray(C @ v), np.asarray(v @ C), np.asarray(pc.sum(C, axis=1)), np.asarray(pc.sum(C, axis=0)),
            np.array([int(pc.sum(C))])]


def _routes(fn, reads_expected=True):
    """fn() with explicit reads on (mode 2) and off: (on, off, read entries of the kernel log on, off).
    On the explicit run the file must really be read with direct reads (the read counter moves),
    unless it holds nothing to read (a 1-element causal matrix has no bits)."""
    out = []
    for mode in (2, 0):
        native._set_explicit_reads(mode, 0)
        reads = native._explicit_reads_issued()
        native._debug_kernel_log_start()
        vals = fn()
        # The read routes' entries (the write sink logs its own, io.write.*: a result's route).
        entries = native._debug_kernel_log_stop()
        log = sorted({k for k in entries if k.startswith("io.") and not k.startswith("io.write.")})
        if mode == 2 and "io.explicit" in log and reads_expected:
            assert native._explicit_reads_issued() > reads, "the explicit route read nothing from the file"
        out.append((vals, log))
    native._set_explicit_reads(2, 0)
    return out[0][0], out[1][0], out[0][1], out[1][1]


def _stored(n, seed):
    """A causal set of stored bits (a sprinkle's, copied into a matrix): the explicit reads are
    reads of bits, and a sprinkle answers chains, layers and products from its points."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)
        bits = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=seed).C.copy()
    return pc.causet(bits, validate=False)


def _same(a, b):
    return all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("n", [1, 2, 65, 4097, 33001])
def test_explicit_and_mapped_routes_give_the_same_values(n):
    with _Explicit():
        c = _stored(n, seed=n)
        C = c.C
        assert C.backing_file not in ("", ":memory:")
        v = pc.vector(np.random.default_rng(n).standard_normal(n))
        on, off, log_on, log_off = _routes(lambda: _scans(C, v), reads_expected=n > 1)
        assert _same(on, off)
        assert log_on == ["io.explicit"] and log_off == ["io.mapped: explicit reads off"]
        # And NumPy's values (the export reads through the mapping).
        # A block of rows at a time: whole in float64 it is 8.7 GB at n = 33,001, and the other test
        # processes on the machine were refused memory while it lived.
        e, x = np.asarray(C), np.asarray(v)
        ev = np.concatenate([e[i:i + 1024].astype(np.float64) @ x for i in range(0, n, 1024)])
        np.testing.assert_allclose(on[0], ev, rtol=1e-12, atol=1e-9)
        assert int(on[4][0]) == int(np.count_nonzero(e))


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32])
def test_reductions_of_a_dense_file_and_of_pending_results_are_the_same_on_both_routes(dtype):
    # The stored-rows walk's push form on the explicit route (E2): a reduction's flat span read in
    # pieces of whole parts, and a pending element-wise result's operands read piece by piece beside
    # its made rows; the same parts, so the same bits as through the mapping.
    with _Explicit():
        rng = np.random.default_rng(7)
        a = (rng.standard_normal((1100, 900)) * 100).astype(dtype)
        A = pc.matrix(a)
        assert A.backing_file not in ("", ":memory:")
        B = pc.matrix(np.flip(a, 0).copy())

        def calls():
            return [np.array([pc.sum(A)]), np.array([pc.max(A)]), np.array([pc.sum(2 * A)]),
                    np.array([pc.sum(A * B)]), np.array([pc.max(pc.abs(A))]), np.array([pc.sum((A + B) * A)])]

        on, off, log_on, log_off = _routes(calls)
        assert _same(on, off)
        assert "io.explicit" in log_on and "io.explicit" not in log_off
        assert on[0][0] == pytest.approx(a.astype(np.float64).sum(), rel=1e-6)
        assert on[3][0] == pytest.approx((a.astype(np.float64) * np.flip(a, 0)).sum(), rel=1e-5)


@pytest.mark.parametrize("shape,dtype", [((1100, 900), np.float64), ((700, 300), np.int32), ((3100, 3100), np.float64),
                                         ((1400, 300), np.int32)])  # (past 1 MiB: judged by the I/O check on Linux too)
def test_element_wise_results_of_dense_files_are_the_same_on_both_routes(shape, dtype):
    # An element-wise result's flat span (E2): its stored operands walked together by the
    # stored-rows source, read on the explicit route in pieces of whole tasks (3100 x 3100 float64:
    # 77 MB, two pieces), each written as computed; the same bits as through the mapping.
    with _Explicit():
        rng = np.random.default_rng(11)
        a = (rng.standard_normal(shape) * 100).astype(dtype)
        A = pc.matrix(a)
        assert A.backing_file not in ("", ":memory:")
        B = pc.matrix(np.flip(a, 0).copy())

        def calls():
            return [np.asarray(pc.materialize(A + 1)), np.asarray(pc.materialize(A * B)),
                    np.asarray(pc.materialize(B - A)), np.asarray(pc.materialize(pc.maximum(A, B)))]

        on, off, log_on, log_off = _routes(calls)
        assert _same(on, off)
        assert "io.explicit" in log_on and "io.explicit" not in log_off
        assert np.array_equal(on[0], a + 1) and np.array_equal(on[1], a * np.flip(a, 0))


@pytest.mark.parametrize("n", [1, 257, 4097, 33001])
def test_chains_and_layers_are_the_same_on_both_routes(n):
    # The chain-rank walk reads 256-row blocks through a stored-rows cursor on the calling thread, the
    # next block read while the column tasks push the current one.
    with _Explicit():
        c = _stored(n, seed=n + 1)

        def order():
            return [np.asarray(c.longest_chain()), np.array([len(c.layers())]),
                    np.concatenate([np.asarray(x) for x in c.layers()]) if n else np.zeros(0)]

        on, off, log_on, log_off = _routes(order, reads_expected=n > 1)
        assert _same(on, off)
        assert "io.explicit" in log_on and "io.mapped: explicit reads off" in log_off


@requires_lazy
def test_the_closure_product_is_the_same_on_both_routes():
    # 0.5 * (C - C.T) @ v: the Pauli-Jordan product of eigvals_arnoldi, gather and scatter in one
    # pass over C's bits.
    with _Explicit():
        C = _stored(33001, seed=3).C
        v = pc.vector(np.random.default_rng(3).standard_normal(33001))
        D = 0.5 * (C - C.T)
        on, off, log_on, _ = _routes(lambda: [np.asarray(D @ v), np.asarray(v @ D)])
        assert _same(on, off) and log_on == ["io.explicit"]


def test_a_piece_above_64_mb_is_read_in_steps_that_join_exactly():
    # One ReadFile reads at most 64 MB, so a larger piece is read in steps, each placed where the
    # previous one ended. 30 rows of 40M bits (5 MB a row): the pass splits them into two ranges
    # of 15 rows (two ranges at most for rows this long), so the second range's 75 MB piece is
    # read in two steps and starts mid-sector (row 15 at byte 75,000,000). A step placed at the
    # wrong offset gave other values on that route only (150 MB of storage, ~3 s).
    with _Explicit():
        rows, cols = 30, 40_000_000
        rng = np.random.default_rng(5)
        bits = np.unpackbits(np.frombuffer(rng.bytes(rows * cols // 8), np.uint8)).view(bool)
        B = pc.matrix(bits.reshape(rows, cols))
        del bits
        v = pc.vector(rng.standard_normal(rows))
        u = pc.vector(rng.standard_normal(cols))
        on, off, log_on, _ = _routes(lambda: [np.asarray(v @ B), np.asarray(B @ u)])
        assert _same(on, off) and log_on == ["io.explicit"]


def test_a_fresh_result_is_read_explicitly_right_after_it_was_written():
    # The sprinkle writes rows through the mapping (no write gate): the first explicit scan writes
    # the mapping's dirty pages to the file (flush_for_reads) before its direct reads.
    with _Explicit():
        for seed in range(3):
            c = _stored(33001, seed=seed)
            on, off, log_on, _ = _routes(lambda c=c: [np.asarray(pc.sum(c.C, axis=1)), np.array([int(pc.sum(c.C))])])
            assert _same(on, off) and log_on == ["io.explicit"]


def test_element_writes_are_seen_by_the_explicit_route():
    with _Explicit():
        C = pc.causal_matrix(33001, seed=5)
        C[0, 33000] = not C[0, 33000]
        C[16000, 16001] = not C[16000, 16001]
        on, off, log_on, _ = _routes(lambda: [np.asarray(pc.sum(C, axis=1)), np.array([int(pc.sum(C))])])
        assert _same(on, off) and log_on == ["io.explicit"]


def test_a_write_after_an_explicit_scan_is_seen_by_the_next_one():
    # The mapping is flushed once per storage version: a write bumps the version, so the next
    # explicit scan flushes again and reads the written byte from the file.
    with _Explicit():
        C = pc.causal_matrix(33001, seed=6)
        total = int(pc.sum(C))  # the first explicit scan: flushes, then reads
        for k, (i, j) in enumerate([(0, 33000), (20000, 20001), (5, 6)]):
            total += -1 if C[i, j] else 1
            C[i, j] = not C[i, j]
            native._debug_kernel_log_start()
            got = int(pc.sum(C))
            assert "io.explicit" in native._debug_kernel_log_stop()
            assert got == total, k


def test_a_loaded_file_is_read_explicitly_until_it_is_written(tmp_path):
    with _Explicit():
        c = _stored(33001, seed=11)
        path = tmp_path / "c.pycauset"
        pc.save(c.C, path)
        L = pc.load(path)
        v = pc.vector(np.random.default_rng(2).standard_normal(33001))
        on, off, log_on, _ = _routes(lambda: _scans(L, v))
        assert _same(on, off) and log_on == ["io.explicit"]
        before = int(pc.sum(L))
        L[3, 33000] = not L[3, 33000]  # its private pages are not in the file: the mapped route
        on, off, log_on, _ = _routes(lambda: [np.array([int(pc.sum(L))])])
        assert log_on == ["io.mapped: written copy-on-write file"] and _same(on, off)
        assert abs(int(on[0][0]) - before) == 1


def test_a_save_over_a_loaded_file_before_its_first_scan(tmp_path):
    # The read handle is opened when the file is mapped: a later save renaming another file over
    # the path leaves the loaded object reading its own (old) file, explicitly.
    with _Explicit():
        path = tmp_path / "c.pycauset"
        pc.save(pc.causal_matrix(33001, seed=1), path)
        L = pc.load(path)
        want = int(np.asarray(L).sum())
        pc.save(pc.causal_matrix(33001, seed=2), path)  # renamed over the loaded file
        native._debug_kernel_log_start()
        got = int(pc.sum(L))
        assert "io.explicit" in native._debug_kernel_log_stop()
        assert got == want


@pytest.mark.parametrize("view", ["plain", "T"])
def test_every_axis_reduction_of_bits_read_explicitly(tmp_path, view):
    # A causal file read with explicit reads: sums take the bit product kernels (explicit reads),
    # the other reductions read their lines through the mapping; every one of them answers (they
    # raised 'no route' before) with NumPy's values.
    with _Explicit():
        rng = np.random.default_rng(7)
        a = np.triu(rng.random((1500, 1500)) < 0.3, 1)
        path = tmp_path / "c.pycauset"
        pc.save(pc.causal_matrix(a), path)
        L = pc.load(path)
        X, ref = (L, a) if view == "plain" else (L.T, a.T)
        for op in ("max", "min", "argmax", "argmin", "mean", "count_nonzero", "prod", "var", "std", "nanmax"):
            for axis in (0, 1):
                got = np.asarray(getattr(pc, op)(X, axis=axis)).astype(np.float64)
                want = getattr(np, op)(ref, axis=axis).astype(np.float64)
                np.testing.assert_allclose(got, want, err_msg=f"{op} {axis}")


def test_dense_bool_rows_and_the_automatic_rule():
    with _Explicit():
        rng = np.random.default_rng(3)
        B = pc.matrix(rng.random((40, 33001)) < 0.3)  # DenseMatrix of bool: stride rows
        v = pc.vector(rng.standard_normal(40))
        on, off, _, _ = _routes(lambda: [np.asarray(v @ B)])
        assert _same(on, off)
        # Automatic (mode 1): a file that fits in memory (with the reserve) stays on the mapped route.
        native._set_explicit_reads(1, 0)
        C = pc.causal_matrix(33001, seed=4)
        gov = native.MemoryGovernor.instance()
        fits = C.backing_file and 136 * 2**20 + gov.get_safety_margin() < gov.get_available_system_ram()
        native._debug_kernel_log_start()
        pc.sum(C, axis=1)
        log = native._debug_kernel_log_stop()
        assert ("io.mapped: fits in memory" in log) if fits else ("io.explicit" in log)


@pytest.mark.timed
def test_ctrl_c_during_explicit_scans_leaves_the_reader_usable():
    # Ctrl-C stops a scan between chunks; each worker's reader cancels its read in flight and frees
    # its slot (24 in the process): a slot leaked per interrupted range would hang later scans.
    import _thread
    import threading

    with _Explicit():
        C = pc.causal_matrix(50_000, seed=8)  # ~150 MB: each scan reads the file
        want = np.asarray(pc.sum(C, axis=1))
        for _ in range(3):
            timer = threading.Timer(0.15, _thread.interrupt_main)
            timer.start()
            try:
                with pytest.raises(KeyboardInterrupt):
                    for _ in range(10_000):
                        pc.sum(C, axis=1)
            finally:
                timer.cancel()
        reads = native._explicit_reads_issued()
        assert np.array_equal(np.asarray(pc.sum(C, axis=1)), want)
        assert native._explicit_reads_issued() > reads


def test_a_file_that_fit_when_mapped_is_read_explicitly_once_it_does_not(tmp_path):
    # E4 site 28: Linux kept a read descriptor only for a file past the memory when it was mapped,
    # so a file loaded while it fit was read through the mapping once memory was short, where
    # Windows read it explicitly. Every such file now has one on both systems.
    path = tmp_path / "c.pycauset"
    pc.save(pc.causal_matrix(33001, seed=3), path)
    explicit = native._explicit_reads()
    native._set_explicit_reads(1, 0)  # automatic, any size
    native._set_derived_cache(False)
    try:
        L = pc.load(path)  # fits: no descriptor taken now
        want = int(np.asarray(L).sum())
        native._set_available_override(native._get_ram_safety_margin() + (1 << 20))  # now it does not fit
        try:
            native._debug_kernel_log_start()
            got = int(pc.sum(L))
            log = {k for k in native._debug_kernel_log_stop() if k.startswith("io.") and not k.startswith("io.write.")}
        finally:
            native._set_available_override(0)
    finally:
        native._set_explicit_reads(*explicit)
        native._set_derived_cache(True)
    assert got == want
    assert log == {"io.explicit"}, log


@pytest.mark.parametrize("n", [4097, 33001])
def test_the_relation_count_reads_the_bits_once(n):
    # The count read 256 ranges of a few KB each, every one rounded out to whole sectors: the
    # bits twice at n = 4097 (1.98 reads; order::row_ranges now keeps a range at a scan piece).
    from pycauset import _ledger as L
    with _Explicit():
        C = _stored(n, seed=n).C
        want = int(np.asarray(C).sum())
        for fn in (lambda: int(pc.sum(C)), lambda: int(pc.count_nonzero(C))):
            m = L.measure(fn, C=C)
            assert int(m.result) == want
            assert 0.9 <= m.passes("C") <= 1.05, m.passes("C")


def test_a_restriction_reads_only_around_the_chosen_rows():
    # The restriction read its rows through a cursor (the mapping); out of core it now reads ranges
    # of the pass around the chosen rows only (order::ChosenRows).
    from pycauset import _ledger as L
    n = 33001
    with _Explicit():
        C = _stored(n, seed=5).C
        idx = np.array(sorted(set(range(0, n, 997)) | set(range(20000, 20040))), dtype=np.int64)
        m = L.measure(lambda: native._restrict_bits(C, idx), C=C)
        got = np.asarray(m.result)
        e = np.asarray(C)[np.ix_(idx, idx)]
        assert np.array_equal(got, np.triu(e, 1))
        assert 0 < m.of("C").read < 0.1 * m.of("C").bytes, (m.of("C").read, m.of("C").bytes)


@pytest.mark.parametrize("op, dtype", [(pc.maximum, np.float64), (pc.logical_and, np.bool_), (pc.where, np.bool_)])
def test_every_operand_of_a_flat_walk_is_read_through_the_source(op, dtype):
    """Each of the operands, not the first alone (the walk stopped asking for routes at the first file it
    met), and bit operands word by word (they were read through the mapping)."""
    n = 512 if dtype == np.float64 else 4096  # 2 MiB each (smaller ones are not counted)
    rng = np.random.default_rng(4)
    with A.past_memory():
        x = [pc.matrix((rng.random((n, n)) < 0.5).astype(dtype)) for _ in range(3 if op is pc.where else 2)]
        m = L.measure(lambda: pc._native.materialize(op(*x)), **{f"op{q}": v for q, v in enumerate(x)})
    assert all(m.of(f"op{q}").mapped == 0 and m.of(f"op{q}").explicit for q in range(len(x))), str(m)
