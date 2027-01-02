"""A BLAS or LAPACK routine works in memory: what it reads is there or was read once into the call's memory, and what it
writes into a file goes through the shared writer (MEMORY_PLAN.md §3.9; the C++ half: tests/test_in_memory.cpp).

The I/O check of every test (tests/conftest.py) names a byte of a file written past the writer."""
import pycauset as pc

import numpy as np
import pytest

from tests.conftest import eager, pinned_room, to_np

nat = pc._native
N = 1300  # a float64 result is 13 MB: a file under a limit of 1 MiB


@pytest.fixture
def checked():
    checking = nat._io_ledger_checking()
    nat._io_ledger_set_checking(True)
    nat._io_ledger_breaches()
    yield
    got = nat._io_ledger_breaches()
    nat._io_ledger_set_checking(checking)
    assert not got, got


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("call", ["power", "square", "mixed", "column", "gram"])
def test_a_product_into_a_file_reports_what_it_writes(checked, call, lazy):
    """BLAS writes the result's file mapping, and the writer's budget and the check knew nothing of it (found with piece
    F2b, 31 December 2026)."""
    a = np.random.default_rng(1).standard_normal((N, N))
    D, E = pc.matrix(a), pc.matrix(a.astype(np.float32))
    f = {
        "power": (lambda: pc.matrix_power(D, 3), lambda: a @ a @ a),
        "square": (lambda: D @ D, lambda: a @ a),
        "mixed": (lambda: E @ D, lambda: a.astype(np.float32) @ a),
        "column": (lambda: D[:, :1] @ D[:1, :], lambda: a[:, :1] @ a[:1, :]),
        "gram": (lambda: D.T @ D, lambda: a.T @ a),
    }[call]
    limit = pc.get_memory_limit()
    pc.set_memory_limit(1 << 20)
    try:
        if lazy:
            r = pc.materialize(f[0]())
        else:
            with eager():
                r = f[0]()
        file = r.backing_file != ":memory:"
    finally:
        pc.set_memory_limit(limit)
    assert file
    np.testing.assert_allclose(to_np(r), f[1](), rtol=1e-9, atol=1e-3 if r.dtype == "float32" else 1e-6)


CALLS = {
    "eigh": lambda m, b: pc.eigh(pc.symmetric(m + m.T)),
    "eigvalsh": lambda m, b: pc.eigvalsh(pc.symmetric(m + m.T)),
    "eig": lambda m, b: pc.eig(m),
    "eigvals": lambda m, b: pc.eigvals(m),
    "svd": lambda m, b: pc.svd(m),
    "qr": lambda m, b: pc.qr(m),
    "lu": lambda m, b: pc.lu(m),
    "inv": lambda m, b: pc.inv(m),
    "inv of a triangle": lambda m, b: pc.inv(pc.triu(m)),
    "inv of a symmetric matrix": lambda m, b: pc.inv(pc.symmetric(m + m.T)),
    "pinv": lambda m, b: pc.pinv(m),
    "solve": lambda m, b: pc.solve(m, b),
    "lstsq": lambda m, b: pc.lstsq(m, b),
    "cholesky": lambda m, b: pc.cholesky(m @ m.conj().T),
    "cho_solve": lambda m, b: pc.cho_solve((pc.cholesky(m @ m.conj().T), True), b),
    "expm": lambda m, b: pc.expm(m),
    "logm": lambda m, b: pc.logm(m @ m.T),
    "sqrtm": lambda m, b: pc.sqrtm(m @ m.T),
}


def _flat(r):
    return [to_np(x) for x in r if x is not None and not np.isscalar(x)] if isinstance(r, tuple) else [to_np(r)]


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128", "int32"])
@pytest.mark.parametrize("call", CALLS)
def test_files_and_memory_give_the_same_bits(checked, call, dtype):
    """Operands and results in files against the same in memory: one routine on the same values."""
    rng = np.random.default_rng(2)
    a = rng.integers(-9, 9, (40, 40)) + 20 * np.eye(40)
    a = (a + 1j * rng.integers(-3, 3, (40, 40)) if dtype == "complex128" else a).astype(dtype)
    b = rng.integers(-9, 9, (40, 3)).astype(dtype)
    want = _flat(CALLS[call](pc.matrix(a), pc.matrix(b)))
    placed = nat._set_thread_placement(1024)
    try:
        got = _flat(CALLS[call](pc.matrix(a), pc.matrix(b)))
    finally:
        nat._set_thread_placement(placed)
    for x, y in zip(got, want, strict=True):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex128", "int32"])
@pytest.mark.parametrize("width", [1, 64, 65, 200])
@pytest.mark.parametrize("lower", [True, False])
def test_a_triangle_solves_a_right_hand_side_of_any_width(dtype, width, lower):
    """Past 64 columns the right-hand side is solved where it was written out, and the triangle is loaded (a plan that
    took a triangle for dense storage handed it on as one)."""
    rng = np.random.default_rng(3)
    a = rng.integers(-3, 3, (90, 90)) + 30 * np.eye(90)
    a = (np.tril(a) if lower else np.triu(a)).astype(dtype)
    b = rng.integers(-9, 9, (90, width)).astype(dtype)
    T = pc.tril(pc.matrix(a)) if lower else pc.triu(pc.matrix(a))
    x = to_np(pc.solve(T, pc.matrix(b)))
    want = np.linalg.solve(a, b)
    assert x.dtype == want.dtype
    rtol, atol = (1e-4, 1e-6) if dtype == "float32" else (1e-11, 1e-12)
    np.testing.assert_allclose(x, want, rtol=rtol, atol=atol)


def test_the_row_order_of_a_tall_matrix_has_no_bound():
    """One int64 per row of A, 272 MB here: more than a line in memory may hold (core::Line), and not one of those. lu
    raised a RuntimeError after its factorization (the fresh reading of PR 1203)."""
    m = 34_000_000
    a = np.zeros((m, 1), np.float32)
    a[m - 3] = 2
    a[5] = 1
    p, l, u = pc.lu(pc.matrix(a))
    order = to_np(p)
    assert order.shape == (m,) and order[m - 3] == 0 and order[0] == m - 3
    assert np.array_equal(np.delete(order, [0, m - 3]), np.delete(np.arange(m), [0, m - 3]))
    low = to_np(l)
    assert to_np(u)[0, 0] == 2 and low[0, 0] == 1 and low[5, 0] == 0.5 and np.count_nonzero(low) == 2


@pytest.mark.parametrize("shape", [(900, 900), (1500, 40), (40, 1500)])
def test_the_row_order_is_the_factors_interchanges_undone(shape):
    a = np.random.default_rng(3).standard_normal(shape)
    p, l, u = (to_np(x) for x in pc.lu(pc.matrix(a)))
    np.testing.assert_allclose(l[p] @ u, a, atol=1e-10)


def test_the_row_order_in_a_file_is_in_the_plan():
    """It was held beside the plan where its vector is a file."""
    m = 4_000_000
    a = pc.matrix(np.random.default_rng(4).random((m, 1), np.float32))
    with pinned_room(40 << 20):
        nat._plan_scratch(True)
        p, _, _ = pc.lu(a)
        plan = nat._plan_scratch(False)
        file = p.backing_file != ":memory:"
    assert file
    assert plan["over"] == 0 and plan["peak"] >= 8 * m, plan
    assert np.array_equal(np.sort(to_np(p)), np.arange(m))


@pytest.mark.parametrize("f", ["expm", "sqrtm", "logm"])
@pytest.mark.parametrize("make", [lambda m: m, lambda m: m.T, pc.triu], ids=["plain", "transposed", "triangle"])
@pytest.mark.parametrize("dtype", ["int32", "float64"])
def test_a_matrix_function_reads_its_operand_into_one_copy(f, make, dtype):
    """It was written out dense in the LAPACK dtype first, and that matrix copied: a square more than its plan claimed
    (805 MB held for an expm of 3,000; found on the PC with PR 1203)."""
    a = make(pc.matrix((np.eye(60) * 9 + np.arange(3600).reshape(60, 60) % 2).astype(dtype)))
    nat._debug_kernel_log_start()
    getattr(pc, f)(a)
    log = nat._debug_kernel_log_stop()
    assert any(k.startswith(f"cpu.{f}") for k in log) and "convert.map" not in log


def _in_files(f):
    """f() with every object it makes in a file."""
    nat._set_thread_placement(0)
    try:
        return f()
    finally:
        nat._set_thread_placement(-1)


def _values(dtype, *shape):
    x = np.random.default_rng(5).integers(-4, 5, shape)
    if dtype == "bool":
        return x > 0
    if np.dtype(dtype).kind in "fc":
        x = x / 8 + (1j * x[::-1] if dtype.startswith("complex") else 0)
    return x.astype(dtype)


@pytest.mark.parametrize("name", ["sum", "mean", "nanmean"])
@pytest.mark.parametrize("axis", [0, 1])
def test_the_bit_kernels_sums_go_through_the_writer(checked, name, axis):
    """The sums down the stored rows of a bool matrix are the bit kernel's, whose result was written through its file's
    mapping (found by a reader, 1 January 2027). The result is 2.3 MB: below 1 MiB the check does not look."""
    a = _values("bool", 65, 300_000)
    if axis:
        a = a.T
    A = _in_files(lambda: pc.matrix(a.T).T if axis else pc.matrix(a))
    got = _in_files(lambda: pc.materialize(getattr(pc, name)(A, axis=axis)))
    assert got.backing_file != ":memory:"
    np.testing.assert_array_equal(to_np(got), getattr(np, name)(a, axis=axis))


def _matrices(dtype):
    a = _values(dtype, 300, 300)
    yield "dense", lambda: pc.matrix(a)
    yield "transposed", lambda: pc.matrix(a).T
    yield "window", lambda: pc.matrix(a)[7:-20, 3:]
    yield "tall", lambda: pc.matrix(_values(dtype, 2000, 9))
    yield "wide", lambda: pc.matrix(_values(dtype, 9, 2000))
    yield "triangle", lambda: pc.triu(pc.matrix(a))
    yield "symmetric", lambda: pc.symmetric(a | a.T if dtype == "bool" else a + a.T)
    if dtype != "bool":
        yield "diagonal", lambda: pc.diag(pc.vector(a[0]))
    else:
        yield "closure", lambda: pc.triu(pc.matrix(a), 1) - pc.triu(pc.matrix(a), 1).T


@pytest.mark.parametrize("vector", ["bool", "int8", "float32", "float64", "complex128"])
@pytest.mark.parametrize("dtype", ["bool", "int32", "int64", "float16", "float32", "float64", "complex128"])
def test_a_matrix_times_a_vector_is_the_same_from_files(checked, dtype, vector):
    """The vectors are read and written by parts (math/Load.hpp); the I/O check names a part that went
    around the writer."""
    for name, make in _matrices(dtype):
        want, got = (place(lambda: (lambda A: pc.materialize(A @ pc.vector(_values(vector, A.shape[1]))))(make()))
                     for place in (lambda f: f(), _in_files))
        assert got.backing_file != ":memory:", name
        want, got = np.asarray(want), np.asarray(got)
        assert want.dtype == got.dtype, name
        np.testing.assert_array_equal(got, want, err_msg=name)


@pytest.mark.parametrize("thread", ["float64", "float32"])
def test_a_sum_that_is_not_finite_is_read_again_as_complex(checked, thread):
    """A real matrix takes a complex vector as two real ones, and the result's file is written again when a sum is
    not finite: NumPy's nan of inf * 0j."""
    a = np.random.default_rng(6).standard_normal((400, 400)).astype(thread)
    v = np.ones(400, dtype=complex)
    a[399, 17] = np.inf
    for view in (lambda m: m, lambda m: m.T):
        with np.errstate(invalid="ignore"):
            want = view(a) @ v
        got = _in_files(lambda: pc.materialize(view(pc.matrix(a)) @ pc.vector(v)))
        np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("transposed", [False, True])
def test_the_vector_along_the_long_side_is_held_by_parts(transposed):
    """A matrix of 24 million rows and one column, 192 MB, and a vector as long: under 64 MB the vector, which nothing
    bounds (catalog 875), is read or written a piece at a time."""
    n = 24_000_000
    a = (np.arange(n) % 7).astype(np.float64)
    A, x = _in_files(lambda: (pc.matrix(a[:, None]), pc.vector(a) if transposed else pc.vector([3.0])))
    with pinned_room(64 << 20):
        nat._plan_scratch(True)
        r = pc.materialize((A.T if transposed else A) @ x)
        held = nat._plan_scratch(False)
    assert held["peak"] < 96 << 20 and not held["over"] and not held["unplanned"], held
    if transposed:
        assert float(r[0]) == float((a * a).sum())
    else:
        assert r.backing_file != ":memory:"
        assert float(pc.sum(r)) == 3 * a.sum()


def test_a_stored_row_past_the_bound_of_a_line_is_taken_in_windows():
    """One row of 272 MB (MEMORY_PLAN.md §3.9)."""
    n = 34_000_000
    a = (np.arange(n) % 5).astype(np.float64)
    A = pc.matrix(a[None, :])
    assert float((A @ pc.vector(a))[0]) == float((a * a).sum())
    y = A.T @ pc.vector([2.0])
    assert y.shape == (n,) and float(y[3]) == 6.0 and float(pc.sum(y)) == 2 * a.sum()


@pytest.mark.parametrize("dtype", ["bool", "int8", "uint64", "float16", "float32", "complex128"])
def test_an_export_is_a_copy_in_memory_for_every_class(dtype):
    """Also where the plan puts every new storage on a file: no array lies on a temporary file (decided
    1 January 2027)."""
    for name, make in _matrices(dtype):
        for view in (lambda m: m, lambda m: m.T, lambda m: m[1:5, 2:], lambda m: m.conj()):
            A = view(make())
            want = np.array([[A[i, j] for j in range(3)] for i in range(3)])
            np.asarray(A)  # (a pending A gets its own storage here, not below)
            files = nat._live_temp_files()
            got = _in_files(lambda: np.asarray(A))
            assert nat._live_temp_files() == files, name
            np.testing.assert_array_equal(got, np.asarray(A), err_msg=name)
            np.testing.assert_array_equal(got[:3, :3], want, err_msg=name)


@pytest.mark.parametrize("name", ["dense", "transposed", "window", "triangle", "symmetric", "diagonal", "vector",
                                  "blocks"])
def test_an_export_that_does_not_fit_is_refused(name):
    """Every class, by the same rule and before any work: the text points to a file NumPy can open itself."""
    n = 1800  # 26 MB of float64
    a = np.ones((n, n))
    A = {
        "dense": lambda: pc.matrix(a),
        "transposed": lambda: pc.matrix(a).T,
        "window": lambda: pc.matrix(a)[1:, 1:],
        "triangle": lambda: pc.triu(pc.matrix(a)),
        "symmetric": lambda: pc.symmetric(a),
        "diagonal": lambda: pc.diag(pc.vector(a[0])),
        "vector": lambda: pc.vector(np.ones(n * n)),
        "blocks": lambda: pc.block([[pc.matrix(a[:900]), ], [pc.matrix(a[900:])]]),
    }[name]()
    want = np.asarray(A)
    margin = nat._get_ram_safety_margin()
    try:
        nat._set_pressure_override(0)
        nat._set_available_override(8 << 20)  # (the machine's: less than the array)
        for export in (lambda: np.asarray(A), lambda: pc.to_numpy(A), lambda: pc.to_numpy(A, allow_huge=True)):
            with pytest.raises(MemoryError, match="(?i)export to numpy.*convert_file"):
                export()
        nat._set_available_override((8 << 20) + nat._memory_budget()[1] + want.nbytes)  # (past the margin only)
        if margin > 32 << 20:
            with pytest.raises(MemoryError, match="allow_huge=True.*convert_file"):
                np.asarray(A)
        files = nat._live_temp_files()
        got = pc.to_numpy(A, allow_huge=True)
        assert nat._live_temp_files() == files
    finally:
        nat._set_available_override(0)
        nat._set_pressure_override(-1)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("name, dtype", [("bool", None), ("float64", "float32"), ("float64", None),
                                         ("transposed", None), ("triangle", "float32"), ("vector", "float32")])
def test_a_npy_file_is_written_with_little_memory_free(name, dtype, tmp_path):
    """Its panels are PyCauset's own work, not an array the user asked for: the export's check of the
    free memory refused them, with the advice to write a .npy file."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal({"vector": 3_000_000, "transposed": (1500, 6000)}.get(name, (3000, 3000)))
    if name == "bool":
        a = np.tile(a > 0, (1, 9))
    if name == "triangle":
        a = np.triu(a)
    M = pc.vector(a) if name == "vector" else pc.matrix(a)
    if name == "triangle":
        M = pc.triu(M)
    if name == "transposed":
        M, a = M.T, a.T
    want = a if dtype is None else a.astype(dtype)
    pc.save(M, tmp_path / "m.pycauset")
    # (A bool panel's bits, 8 MiB, are made first: room for them and not for the panel's 64 MiB of bytes.)
    reserve = pc.get_memory_reserve()
    pc.set_memory_reserve(0)
    pc._native._set_available_override((32 if name == "bool" else 2) << 20)
    try:
        with pytest.raises(MemoryError, match="convert_file"):
            pc.to_numpy(M, allow_huge=True)
        pc.save_npy(M, tmp_path / "a.npy", dtype=dtype)
        pc.convert_file(tmp_path / "m.pycauset", tmp_path / "b.npy")
    finally:
        pc._native._set_available_override(0)
        pc.set_memory_reserve(reserve)
    assert np.array_equal(np.load(tmp_path / "a.npy"), want)
    assert np.array_equal(np.load(tmp_path / "b.npy"), a)


def test_a_labelled_causal_set_loads_with_little_memory_free(tmp_path):
    """Its points and labels are the load's own reads (own_values), not an export."""
    n = 400_000
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1)
    c._labels = np.arange(n, dtype=np.int64)[::-1]
    pc.save(c, tmp_path / "c.pycauset")
    pc._native._set_available_override(2 << 20)
    try:
        d = pc.load(tmp_path / "c.pycauset")
    finally:
        pc._native._set_available_override(0)
    np.testing.assert_array_equal(d._labels, c._labels)
