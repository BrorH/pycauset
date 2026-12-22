"""Operations with no RAM left: every result is file-backed and every kernel runs on mapped
storage (out of core is the mapping; the OS pages). Values against NumPy.

A huge safety margin makes the memory governor see no free RAM, so every new object goes to
a file. (The tiled StreamingManager that ran in this case is gone: it was slower than paging
and over-allocated, review 3.5; broadcasting raised there, C-3.)
"""
from __future__ import annotations

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import to_np

native = pc._native


class _NoRam:
    """Context manager: inside it, nothing fits in RAM. The threshold too: an object below 1 MiB
    stays in RAM whatever the reserve."""

    def __enter__(self):
        self.previous = native._get_ram_safety_margin()
        native._set_ram_safety_margin(1 << 62)
        self.threshold = pc._native._set_thread_placement(0)
        return self

    def __exit__(self, *exc):
        native._set_ram_safety_margin(self.previous)
        pc._native._set_thread_placement(self.threshold)
        return False


@pytest.fixture
def no_ram():
    return _NoRam()


def _file_backed(m) -> bool:
    return m.backing_file not in ("", ":memory:")


@pytest.mark.parametrize("dtype", ["float64", "float32", "int32", "int64"])
@pytest.mark.parametrize("shape", [(64, 64), (97, 53)])
@pytest.mark.parametrize("op", ["+", "-", "*", "/"])
def test_elementwise_out_of_core_matches_numpy(op, shape, dtype, no_ram, rng):
    a = (rng.integers(1, 9, size=shape)).astype(dtype)
    b = (rng.integers(1, 9, size=shape)).astype(dtype)
    fn = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.true_divide}[op]
    x, y = pc.matrix(a), pc.matrix(b)  # operands are created with the normal budget
    with no_ram:
        result = eval(f"x {op} y", {}, {"x": x, "y": y})
    assert _file_backed(result)
    got = to_np(result)
    expected = fn(a.astype(np.complex128), b.astype(np.complex128))
    np.testing.assert_allclose(got.astype(np.complex128), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("b", [np.arange(1.0, 31), np.arange(1.0, 41)[:, None], np.arange(1.0, 31)[None, :]],
                         ids=["vector", "column", "row"])
@pytest.mark.parametrize("op", ["-", "*"])
def test_broadcasting_out_of_core(op, b, no_ram, rng):
    """3.5 C-3: `M - row` / `M * col` raised under the streamed path."""
    a = rng.standard_normal((40, 30))
    x = pc.matrix(a)
    y = pc.vector(b) if b.ndim == 1 else pc.matrix(b)
    with no_ram:
        result = x - y if op == "-" else x * y
    np.testing.assert_allclose(to_np(result), a - b if op == "-" else a * b)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("m,k,n", [(64, 64, 64), (130, 70, 90), (1, 200, 1), (300, 5, 300)])
def test_matmul_out_of_core_matches_numpy(m, k, n, dtype, no_ram, rng):
    a = rng.standard_normal((m, k)).astype(dtype)
    b = rng.standard_normal((k, n)).astype(dtype)
    x, y = pc.matrix(a), pc.matrix(b)
    with no_ram:
        result = x @ y
    got = to_np(result)
    tol = 1e-4 if dtype == "float32" else 1e-10
    np.testing.assert_allclose(got, a.astype(np.float64) @ b.astype(np.float64), rtol=tol, atol=tol * k)


VIEW_CASES = {
    "A.T @ B": (lambda x, y: x.T @ y, lambda a, b: a.T @ b),
    "(A*2.5) @ B": (lambda x, y: (x * 2.5) @ y, lambda a, b: (a * 2.5) @ b),
    "A @ (B*-1.5)": (lambda x, y: x @ (y * -1.5), lambda a, b: a @ (b * -1.5)),
    "A.T + B": (lambda x, y: x.T + y, lambda a, b: a.T + b),
    "(A*2.5) - B": (lambda x, y: (x * 2.5) - y, lambda a, b: (a * 2.5) - b),
}


@pytest.mark.parametrize("case", list(VIEW_CASES))
def test_views_out_of_core(case, no_ram, rng):
    pc_fn, np_fn = VIEW_CASES[case]
    a = rng.standard_normal((70, 70))
    b = rng.standard_normal((70, 70))
    x, y = pc.matrix(a), pc.matrix(b)
    with no_ram:
        result = pc_fn(x, y)
    np.testing.assert_allclose(to_np(result), np_fn(a, b), rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("dtypes", [("complex128", "complex128"), ("float64", "int32"), ("float32", "float64")])
@pytest.mark.parametrize("op", ["+", "*", "@"])
def test_mixed_dtypes_out_of_core(op, dtypes, no_ram, rng):
    a = rng.integers(1, 5, size=(40, 40)).astype(dtypes[0])
    b = rng.integers(1, 5, size=(40, 40)).astype(dtypes[1])
    x, y = pc.matrix(a), pc.matrix(b)
    with no_ram:
        result = eval(f"x {op} y", {}, {"x": x, "y": y})
    expected = eval(f"a {op} b", {}, {"a": a.astype(np.complex128), "b": b.astype(np.complex128)})
    np.testing.assert_allclose(to_np(result).astype(np.complex128), expected, rtol=1e-5, atol=1e-5)


def test_memory_reserve_is_the_placement_margin_and_restores():
    """pc.set_memory_reserve sets the RAM left for the rest of the machine (the placement margin
    and the write-behind limit); None restores the default (10% of RAM, at most 2 GiB)."""
    default = pc.get_memory_reserve()
    assert 0 < default <= 2 * 1024**3
    try:
        assert pc.set_memory_reserve(3 * 1024**3) == 3 * 1024**3
        assert native._get_ram_safety_margin() == 3 * 1024**3
        assert pc.set_memory_reserve(0) == 0
    finally:
        assert pc.set_memory_reserve(None) == default
    with pytest.raises(ValueError):
        pc.set_memory_reserve(-1)
    with pytest.raises(TypeError):
        pc.set_memory_reserve(1.5)


def test_write_behind_keeps_file_backed_values(no_ram, rng):
    """A write-behind pass writes a file-backed result's pages to disk and releases them from the
    process (core/WriteBehind.hpp): the values read back unchanged, before and after more writes."""
    a = rng.standard_normal((300, 200))
    with no_ram:
        m = pc.matrix(a) * 2.0
        r = m + 1.0
    assert _file_backed(r)
    before = native._write_behind_passes()
    native._write_behind_flush_now()
    assert native._write_behind_passes() > before
    np.testing.assert_array_equal(to_np(r), a * 2.0 + 1.0)
    r[3, 4] = 7.5
    native._write_behind_flush_now()
    assert to_np(r)[3, 4] == 7.5


@pytest.mark.parametrize("dtype", ["float64", "complex64"])
@pytest.mark.parametrize("view", ["A", "A.T", "2 * A.conj().T", "A.conj()"])
def test_matvec_of_a_file_takes_row_panels(dtype, view, no_ram, rng):
    # A mapped file past 64 MB is multiplied in panels of stored rows (CpuSolverMatvec.cpp
    # gemv_t): untransposed a panel is a range of outputs, transposed its sum adds into y.
    a = rng.standard_normal((20_000, 500))
    if dtype == "complex64":
        a = a + 1j * rng.standard_normal(a.shape)
    a = a.astype(dtype)
    with no_ram:
        A = pc.matrix(a)
    assert _file_backed(A)
    M = eval(view, {}, {"A": A})
    ref = eval(view, {}, {"A": a})
    x = rng.standard_normal(ref.shape[1]).astype(dtype)
    want = ref.astype(np.complex128) @ x.astype(np.complex128)
    got = to_np(M @ pc.vector(x))
    tol = 1e-12 if dtype == "float64" else 1e-5
    assert np.max(np.abs(got - want)) <= tol * np.max(np.abs(want))


@pytest.mark.parametrize("n", [64, 1030])
def test_an_opened_file_written_past_the_memory_keeps_the_saved_file(n, tmp_path, rng):
    # A loaded file is mapped copy-on-write: its writes go to private pages, never to the saved
    # file, also past the memory and across the write-behind's passes. (Mapped shared there, the
    # writes reached the saved file and no other test saw it: mutation M11, slot 7's campaign.)
    from tests.atlas import atlas as A

    a = rng.random((n, n))
    path = tmp_path / "m.pycauset"
    pc.save(pc.matrix(a), path)
    want = a.copy()
    with A.past_memory():
        m = pc.load(path)
        for k in range(3):
            m[k * 7: k * 7 + n // 4, :] = 5.0 + k
            want[k * 7: k * 7 + n // 4, :] = 5.0 + k
            native._write_behind_flush_now()
        m += 1.0
        want += 1.0
        native._write_behind_flush_now()
        np.testing.assert_array_equal(to_np(m), want)
    np.testing.assert_array_equal(to_np(pc.load(path)), a)


@pytest.mark.parametrize("structure", ["dense", "triangular", "symmetric", "diagonal", "identity", "causal"])
def test_in_place_operations_past_the_memory(structure, monkeypatch):
    # The in-place tests (tests/engine/test_inplace.py) with every object in a file past the
    # memory, at the column's 64 x 64 (whole 4 KiB units: the explicit writes run), on the
    # column's subset of dtypes and three views (the whole of them: 92 s on Linux).
    from tests.atlas import atlas as A
    from tests.atlas import past_memory as P
    from tests.engine import test_inplace as T
    monkeypatch.setattr(A, "DTYPES", list(P.SUBSET_DTYPES))
    monkeypatch.setattr(T, "VIEWS", ["plain", "T", "window0"])
    with P.sized(64), A.past_memory():
        T.test_inplace_is_the_operator_written_into_the_matrix(structure)
        if structure in ("dense", "triangular", "symmetric", "diagonal"):
            for d in ["float64", "int16", "complex_float64"]:
                T.test_inplace_writes_into_the_matrix_storage(d, structure)


@pytest.mark.parametrize("n", [1, 5, 7, 8, 9, 15, 16, 65])
@pytest.mark.parametrize("causal", [False, True])
def test_line_extremes_of_a_short_bit_matrix_in_a_file(n, causal, rng):
    # Catalog 646: a bit row of fewer than 8 columns was 0 bytes in each_column's file split (SIGFPE).
    from tests.atlas.atlas import past_memory

    X = rng.random((n, n)) < 0.4
    if causal:
        X = np.triu(X, 1)
    with past_memory():
        M = pc.causal_matrix(X) if causal else pc.matrix(X)
        assert _file_backed(M)
        for ax in (0, 1):
            for f, g in ((pc.max, np.max), (pc.min, np.min), (pc.argmax, np.argmax), (pc.argmin, np.argmin)):
                assert np.array_equal(np.asarray(f(M, axis=ax)).astype(np.int64), g(X, axis=ax).astype(np.int64))
