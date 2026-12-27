"""Gathers of a bool whose rows read across its storage: a bool symmetric matrix (a byte an
element: the planner's pieces, as every dtype's) and a transposed bit matrix or triangle (64 x 64
bit blocks, either way along runs). flatten / ravel / reshape / flip / a mask read a stored column
of every row through the int64 row reader, their storage 10-16+ times through the read gate. Every
bit result (a matrix, a vector, a reshape) is written through one sink. NumPy's values, each page
read about once."""
import pycauset as pc

import numpy as np
import pytest

nat = pc._native
pytestmark = pytest.mark.usefixtures("roomy")  # (the read gate takes RAM storage only)


def _operands(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.random((n, n)) > 0.5
    u = np.triu(a)
    s = u | u.T
    out = {
        "symmetric": (pc.symmetric(s), s),
        "symmetric.T": (pc.symmetric(s).T, s.T),
        "dense.T": (pc.matrix(a).T, a.T),
        "triangular.T": (pc.triu(pc.matrix(a)).T, u.T),
        "causal.T": (pc.causal_matrix(np.triu(a, 1)).T, np.triu(a, 1).T),
    }
    return out


def _cases(x, ref, n):
    q = 37 if (n * n) % 37 == 0 else n  # (a reshape whose rows end inside a word)
    p = np.random.default_rng(5).permutation(n)
    yield "flatten", lambda: x.flatten(), ref.flatten()
    yield "ravel", lambda: pc.ravel(x), np.ravel(ref)
    yield "reshape", lambda: x.reshape(n * n // q, q), ref.reshape(n * n // q, q)
    yield "flip", lambda: pc.flip(x), np.flip(ref)
    yield "fliplr", lambda: pc.fliplr(x), np.fliplr(ref)
    yield "flipud", lambda: pc.flipud(x), np.flipud(ref)
    yield "rows", lambda: x[p], ref[p]
    yield "rows_cols", lambda: x[p][:, p[: n // 2]], ref[p][:, p[: n // 2]]
    yield "slice", lambda: x[n - 2:3:-1, 1:n - 5], ref[n - 2:3:-1, 1:n - 5]
    yield "mask", lambda: x[x], ref[ref]


@pytest.mark.parametrize("n", [5, 64, 203, 1110])
def test_bool_gathers_match_numpy(n):
    for name, (x, ref) in _operands(n, n).items():
        for case, got, want in _cases(x, ref, n):
            g = np.asarray(got())
            assert g.dtype == np.bool_, (name, case)
            np.testing.assert_array_equal(g, want, err_msg=f"{name} {case}")


@pytest.mark.skipif(not nat._debug_read_gate_supported(), reason="Linux and Windows only")
@pytest.mark.parametrize("name", ["symmetric", "dense.T", "causal.T"])
def test_bool_gathers_read_the_storage_about_once(name):
    n = 4096 + 37  # (every line across the stored order touches more pages than the window; rows not whole words)
    x, ref = _operands(n, 7)[name]
    threads = pc.get_num_threads()
    pc.set_num_threads(1)  # (the gate's counts are one thread's: tests/atlas/reads.py)
    try:
        _gated(x, ref, n, name)
    finally:
        pc.set_num_threads(threads)


def _gated(x, ref, n, name):
    for case, got, want in _cases(x, ref, n):
        if case in ("rows", "rows_cols", "mask"):  # (C.T[p]: the whole transposed copy, then its rows;
            continue  # x[x] of a RAM operand: the point reader, its pieces a file's: test_a_files_bool_mask_...)
        nat._debug_read_gate_start([x], 1 / 8, 16)
        try:
            r = got()
            nat.materialize(r)
        finally:
            g = nat._debug_read_gate_stop()
        np.testing.assert_array_equal(np.asarray(r), want, err_msg=case)
        reads = g["faults"] / g["stored_pages"]
        assert reads < 1.5, (name, case, reads)


@pytest.mark.parametrize("name", ["symmetric", "dense.T", "causal.T"])
def test_a_streamed_bool_mask_is_read_by_pieces_and_a_resident_ones_by_points(name, tmp_path):
    """x[x] of a bool reading across its storage: in the planner's pieces, a band of rows at a time,
    when the plan streams it (one pass of its pages past the memory: gather_past_ram.py); resident,
    the point reader, the pieces' bands up to 1.6x slower there (C.T at n = 1024: 1.42 ms against 0.88)."""
    n = 203
    x, ref = _operands(n, 3)[name]
    pc.save(x, tmp_path / "x.pycauset")
    f = pc.load(tmp_path / "x.pycauset")
    for streamed in (False, True):
        old = pc.get_memory_limit()
        if streamed:
            pc.set_memory_limit(1 << 12)  # (the file past the room: the plan streams it)
        try:
            nat._debug_kernel_log_start()
            np.testing.assert_array_equal(np.asarray(f[f]), ref[ref])
            assert ("gather_points.pieces" in nat._debug_kernel_log_stop()) == streamed
        finally:
            pc.set_memory_limit(old)
