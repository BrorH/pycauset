"""The panel product (documentation/dev/design/MEMORY_PLAN.md §3.3-3.4.3, memory plan step 4).

A product M @ X with X of w columns reads a file that does not stay in memory once by panels of
stored rows (about 64 MB each; past what can stay, each let go after use), and the values never
depend on where M lives or how it is read (bits, not tolerances); the top-k eigensolvers
multiply four vectors a read for every stored float64 class (528); a dense window is read with
the base's stride, not copied (500); the block solver's basis is planned (472).
"""
from __future__ import annotations

import pycauset as pc  # before NumPy

import numpy as np
import pytest

from tests.conftest import pinned_room

native = pc._native

# Past one 64 MB panel: a dense float64 3000 x 3000 is 72 MB (two panels), a packed symmetric
# 4200 x 4200 70 MB.
N_DENSE, N_PACKED = 3000, 4200


def _file_backed(m) -> bool:
    return m.backing_file not in ("", ":memory:")


def _placed(make, request):
    previous = native._set_thread_placement(request)
    try:
        return make()
    finally:
        native._set_thread_placement(previous)


def _in_ram(make):
    return _placed(make, -2)  # in RAM whatever the room (other processes' memory moves the room)


def _in_file(make):
    return _placed(make, 1)  # every new matrix is file-backed


def _kernels(op="matmul"):
    trace = pc.last_io_trace(op)
    return trace["kernels"] if trace else []


@pytest.fixture(scope="module")
def operands():
    rng = np.random.default_rng(7)
    a = rng.standard_normal((N_DENSE, N_DENSE))
    s = rng.standard_normal((N_PACKED, N_PACKED))
    s = s + s.T
    makers = {
        "dense": lambda: pc.matrix(a),
        "symmetric": lambda: pc.symmetric(s),
    }
    return {k: (_in_ram(make), _in_file(make)) for k, make in makers.items()}, a, s


@pytest.mark.parametrize(
    "name,view",
    [
        ("dense", lambda m: m),
        ("dense", lambda m: m.T),
        ("dense", lambda m: 2.5 * m),
        ("symmetric", lambda m: m),
        ("symmetric", lambda m: -0.5 * m),
    ],
    ids=["dense", "dense.T", "2.5 dense", "symmetric", "-0.5 symmetric"],
)
@pytest.mark.parametrize("w", [1, 4])
def test_a_product_has_the_same_bits_in_ram_and_in_a_file(operands, name, view, w):
    mats, _, _ = operands
    ram, file = mats[name]
    assert not _file_backed(ram) and _file_backed(file)
    n = ram.rows()
    x = np.random.default_rng(w).standard_normal((n, w))

    def product(m):
        if w == 1:
            return view(m) @ pc.vector(x[:, 0])
        return native._matrix_block_multiply(view(m), x)

    y_ram = np.asarray(product(ram))
    assert np.array_equal(y_ram, np.asarray(product(file)))  # the file stays in memory: one panel
    # No room on the machine (the available figure's override: a memory limit does not cap the
    # file's clean pages): the file is read by panels, each let go after use.
    native._set_available_override(1)
    try:
        y_panels = product(file)
    finally:
        native._set_available_override(0)
    assert np.array_equal(y_ram, np.asarray(y_panels))


def test_the_block_product_is_one_read_for_four_vectors(operands):
    mats, a, s = operands
    x = np.random.default_rng(3).standard_normal((N_DENSE, 4))
    before = pc.set_io_trace(True)
    try:
        native._debug_kernel_log_start()
        y = np.asarray(native._matrix_block_multiply(mats["dense"][1], x))
        log = list(native._debug_kernel_log_stop())
        assert "cpu.block.gemm" in log and "cpu.matvec.gemv" not in log
        assert np.allclose(y, a @ x, rtol=1e-12, atol=1e-9)
        xs = np.random.default_rng(4).standard_normal((N_PACKED, 4))
        native._debug_kernel_log_start()
        y = np.asarray(native._matrix_block_multiply(mats["symmetric"][1], xs))
        log = list(native._debug_kernel_log_stop())
        assert "cpu.block.packed" in log
        assert np.allclose(y, s @ xs, rtol=1e-12, atol=1e-9)
    finally:
        pc.set_io_trace(before)


@pytest.mark.parametrize("structure", ["dense", "symmetric", "antisymmetric", "triangular", "int8", "int8.T"])
@pytest.mark.parametrize("w", [4, 8, 16])
def test_the_block_product_of_every_stored_class(structure, w):
    rng = np.random.default_rng(11)
    n = 203  # (not a multiple of four: the packed kernel's last row group is short)
    a = rng.standard_normal((n, n))
    ref = {
        "dense": a,
        "symmetric": a + a.T,
        "antisymmetric": a - a.T,
        "triangular": np.triu(a),
        "int8": np.round(10 * a).astype(np.int8),
        "int8.T": np.round(10 * a).astype(np.int8).T,
    }[structure]
    m = {
        "dense": lambda: pc.matrix(ref),
        "symmetric": lambda: pc.symmetric(ref),
        "antisymmetric": lambda: pc.antisymmetric(ref),
        "triangular": lambda: pc.triu(pc.matrix(ref)),
        "int8": lambda: pc.matrix(ref),
        "int8.T": lambda: pc.matrix(ref.T).T,
    }[structure]()
    x = rng.standard_normal((n, w))
    y = np.asarray(native._matrix_block_multiply(m, x))
    assert np.allclose(y, ref.astype(np.float64) @ x, rtol=1e-12, atol=1e-10)


def test_top_k_eigenvalues_of_a_dense_or_packed_file_take_blocks(operands):
    mats, a, s = operands
    want = np.linalg.eigvalsh(s)
    want = want[np.argsort(-np.abs(want))][:4]
    native._debug_kernel_log_start()
    got = np.asarray(pc.eigvalsh(mats["symmetric"][1], k=4))
    log = list(native._debug_kernel_log_stop())
    assert "cpu.block.packed" in log and "cpu.matvec.packed_f64" not in log
    assert np.allclose(got, want, rtol=1e-10)


def test_a_dense_window_times_a_vector_reads_the_base(operands):
    mats, a, _ = operands
    ram, file = mats["dense"]
    v = np.random.default_rng(5).standard_normal(N_DENSE // 2)
    files = native._files_created_bytes()
    native._debug_kernel_log_start()
    y = np.asarray(file[: N_DENSE // 2, 100 : 100 + N_DENSE // 2] @ pc.vector(v))
    log = list(native._debug_kernel_log_stop())
    assert "cpu.matvec.gemv" in log
    assert native._files_created_bytes() - files < 1 << 20  # no copy of the window
    assert np.allclose(y, a[: N_DENSE // 2, 100 : 100 + N_DENSE // 2] @ v, rtol=1e-12, atol=1e-9)
    assert np.array_equal(y, np.asarray(ram[: N_DENSE // 2, 100 : 100 + N_DENSE // 2] @ pc.vector(v)))


def test_the_matvec_plan_names_the_out_of_core_route(operands):
    mats, _, _ = operands
    v = pc.vector(np.ones(N_DENSE))
    before, old = pc.set_io_trace(True), pc.get_memory_limit()
    try:
        pc.matmul(mats["dense"][1], v)
        assert pc.last_io_trace("matmul")["plan"]["route"] == "ram.matvec"
        pc.set_memory_limit(1)  # no room: the file is read by panels
        pc.matmul(mats["dense"][1], v)
        assert pc.last_io_trace("matmul")["plan"]["route"] == "ooc.panel_product"
    finally:
        pc.set_memory_limit(old)
        pc.set_io_trace(before)


def _where(line, name):
    """Where a plan's trace line put the storage `name`: "kept" or "streamed"."""
    return line.split(name, 1)[1].split(";", 1)[0].split()[-1] if name in line else None


def test_the_block_krylov_basis_is_planned():
    # 472: V and W (n m doubles each), the call's declared temporaries, are kept while they fit
    # and planned for files past the room; a projected problem past the route's minimum is refused
    # with the numbers, nothing allocated.
    # (A basis below 1 MiB stays in RAM whatever the room, as a small object: n = 1100, 64
    # columns, 1.1 MB.)
    rng = np.random.default_rng(2)
    n = 1100
    a = rng.standard_normal((n, n))
    s = pc.matrix(a + a.T)
    want = np.linalg.eigvalsh(a + a.T)
    want = want[np.argsort(-np.abs(want))][:3]
    old = pc.get_memory_limit()
    with pinned_room(256 << 20):  # (the basis fits whatever the machine holds: ASan's shards)
        native._debug_kernel_log_start()
        try:
            got = pc.eigvalsh(s, k=3)
        finally:
            log = list(native._debug_kernel_log_stop())
    assert any(k.startswith("plan: eigenvalues; route block_krylov") and _where(k, "krylov V") == "kept" and
               _where(k, "krylov W") == "kept" for k in log), log[:5]
    assert np.allclose(np.asarray(got), want, rtol=1e-10)
    pc.set_memory_limit(1)  # no room: W planned for a file (made in RAM all the same: below 1 MiB, a small object)
    s = pc.matrix(a + a.T)  # (a new storage: the first answer is kept in the old one's derived-value cache)
    native._debug_kernel_log_start()
    try:
        got = pc.eigvalsh(s, k=3)
    finally:
        log = list(native._debug_kernel_log_stop())
        pc.set_memory_limit(old)
    assert any(k.startswith("plan: eigenvalues; route block_krylov") and _where(k, "krylov W") == "streamed"
               for k in log), log[:5]
    assert np.allclose(np.asarray(got), want, rtol=1e-10)


def _skew_topk_route(k):
    # (a new operator each time: a top-k answer is kept in its storage's derived-value cache)
    P = pc.spacetime.MinkowskiDiamond(2).sprinkle(20000, seed=1).pauli_jordan()
    native._debug_kernel_log_start()
    try:
        got = np.asarray(pc.eigvals_skew(P, k))
    finally:
        log = list(native._debug_kernel_log_stop())
    # (the solver's plan: a stored P, PYCAUSET_LAZY=0, is read by the structure check's plan first)
    return got, next(e for e in log if e.startswith("plan: eigenvalues (skew); route block_krylov"))


def test_the_block_krylov_basis_keeps_v_in_ram_past_the_room_for_both():
    # V and W are 10 MB each here (n = 20,000, 64 columns), the plan's temporaries: with room for
    # V alone, W is the file (V is read every pass, W written a block an expansion and read back
    # once), with none both are; the same values.
    want, route = _skew_topk_route(6)
    assert _where(route, "krylov V") == "kept" and _where(route, "krylov W") == "kept", route
    with pinned_room(15 << 20):
        got, route = _skew_topk_route(6)
    assert _where(route, "krylov V") == "kept" and _where(route, "krylov W") == "streamed", route
    np.testing.assert_allclose(got, want, rtol=1e-12)
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)
    try:
        got, route = _skew_topk_route(6)
    finally:
        pc.set_memory_limit(old)
    assert _where(route, "krylov V") == "streamed" and _where(route, "krylov W") == "streamed", route
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_a_block_krylov_problem_past_the_memory_is_refused_with_the_numbers():
    # 472: the top 1500 of the Pauli-Jordan operator of 20,000 elements keep a basis of 3001
    # columns; its projected problem (4 m^2 doubles, 290 MB) and restart block do not fit in no
    # room: MemoryError before any allocation (it was std::bad_alloc or an OOM kill at n = 10^5,
    # k = 20,000).
    iD = pc.spacetime.MinkowskiDiamond(2).sprinkle(20000, seed=1).pauli_jordan()
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)
    try:
        with pytest.raises(MemoryError, match="block Krylov basis"):
            pc.eigvalsh(iD, k=1500)
    finally:
        pc.set_memory_limit(old)


@pytest.mark.parametrize("k", [2.0, -0.5, 1e300, 1e-310, 0.0])
@pytest.mark.parametrize("dt", ["float64", "complex128"])
def test_a_scaled_matrix_times_a_vector_measures_its_range_on_the_same_read(k, dt):
    # (2 * A) @ v of a file read it twice: the range test's scan, then the product (bug catalog
    # 501). The magnitudes are measured on the product's own read; a factor that takes a value
    # out of range still gives NumPy's product of the scaled values (computed again, written out).
    rng = np.random.default_rng(11)
    a = rng.standard_normal((257, 190)) * 1e10
    a[3, 4] = 0.0
    if dt.startswith("complex"):
        a = a + 1j * rng.standard_normal(a.shape)
    x = rng.standard_normal(190)
    A, v = pc.matrix(a, dtype=dt), pc.vector(x, dtype=dt)
    with np.errstate(all="ignore"):
        want = (k * a) @ x
    for _ in range(2):  # the second call reads the kept magnitudes
        got = np.asarray((k * A) @ v)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=0, equal_nan=True)


@pytest.mark.parametrize("dt", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32])
@pytest.mark.parametrize("n", [1, 5, 130, 1001])
def test_integer_packed_matvec_reads_the_stored_rows(dt, n):
    # Catalog 581: an integer packed matrix times a vector went through the row reader, full rows
    # (the lower half from the stored columns: a 4.2 GB int32 file past the memory read 298 GB in
    # 300 s); now the packed kernel, its rows read in double (exact: the product rule's bound).
    rng = np.random.default_rng(n)
    b = rng.integers(0, 5, (n, n)).astype(dt)
    kinds = [(pc.symmetric, b + b.T)]
    if np.issubdtype(dt, np.signedinteger):
        kinds.append((pc.antisymmetric, (b.astype(np.int64) - b.T).astype(dt)))
    x = rng.integers(0, 4, n).astype(np.int32)
    for make, a in kinds:
        s, v, ref = make(a), pc.vector(x), a.astype(np.int64)
        for got, want in [(s @ v, ref @ x), (s.T @ v, ref.T @ x), (v @ s, x @ ref), ((s * 3) @ v, 3 * ref @ x)]:
            np.testing.assert_array_equal(np.asarray(got), want)



@pytest.mark.parametrize("vt", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("n", [1, 5, 130, 1001])
def test_half_packed_matvec_reads_the_stored_rows(vt, n):
    # Catalog 588: a float16 packed matrix times a vector went through the half rows'
    # reader, a stored row and its column at a time (a 4.2 GB float16 symmetric file at 1.2x the
    # memory read 298 GB in 300 s); now the packed kernel, its rows converted as they are read.
    rng = np.random.default_rng(n)
    b = (rng.random((n, n)) - 0.5).astype(np.float16)
    x = (rng.random(n) - 0.5).astype(vt)
    kinds = [(pc.symmetric, b + b.T), (pc.antisymmetric, b - b.T), (lambda a: pc.triu(pc.matrix(a)), np.triu(b))]
    for make, a in kinds:
        s, v, ref, xr = make(a), pc.vector(x), a.astype(np.float64), x.astype(np.float64)
        # (A float16 result is the float64 product rounded once; `s * 3` of float16 a rounded view.)
        tol = {np.float16: 1e-3, np.float32: 1e-5}.get(vt, 1e-12)
        for got, want in [(s @ v, ref @ xr), (s.T @ v, ref.T @ xr), (v @ s, xr @ ref)]:
            np.testing.assert_allclose(np.asarray(got), want, rtol=tol, atol=tol * np.abs(want).max(initial=1))
        assert _route(lambda: s @ v) == "cpu.matvec.packed_half"


@pytest.mark.parametrize("vt", [np.float32, np.float64])
@pytest.mark.parametrize("n", [1, 5, 130, 1001])
def test_bool_symmetric_matvec_reads_the_stored_bytes(vt, n):
    # Catalog 592: a bool symmetric matrix (C | C.T) times a float vector was written out as dense
    # bits first (a 4.2 GB file at 1.2x the memory: 9.7 s, 2.2 GB written); now the packed kernel
    # over its stored bytes, one pass.
    rng = np.random.default_rng(n)
    c = rng.random((n, n)) < 0.3
    B = pc.symmetric(pc.matrix(c | c.T))
    ref, x = (c | c.T).astype(np.float64), (rng.random(n) - 0.5).astype(vt)
    v, tol = pc.vector(x), 1e-5 if vt == np.float32 else 1e-12
    for got, want in [(B @ v, ref @ x), (v @ B, x @ ref), (B.T @ v, ref @ x)]:
        assert np.asarray(got).dtype == vt
        np.testing.assert_allclose(np.asarray(got), want, rtol=tol, atol=tol * np.abs(want).max(initial=1))
    assert _route(lambda: B @ v) == "cpu.matvec.packed_bool"


@pytest.mark.parametrize("shape", [(5, 7), (130, 64), (5000, 4096)])
def test_a_transposed_or_scaled_half_matrix_times_a_vector_reads_its_storage(shape, tmp_path):
    # Catalog 583: v @ H / H.T @ v of a float16 file took column blocks over the whole storage, a
    # walk over every stored row per block (a 4.2 GB file at 1.2x the memory read 32 GB, 45 s); now
    # a panel of stored rows at a time (5000 x 4096: three panels). Catalog 584: (H * k) @ v wrote
    # the rounded view out whole first; now read by its values, each rounded once, the same bits.
    rng = np.random.default_rng(shape[0])
    a = ((rng.random(shape) - 0.5) * 300).astype(np.float16)
    pc.save(pc.matrix(a), str(tmp_path / "h.pycauset"))
    for H in (pc.matrix(a), pc.load(str(tmp_path / "h.pycauset"))):
        u, v = (pc.vector(((rng.random(k) - 0.5) * 3).astype(np.float16)) for k in shape)
        ref, u64 = a.astype(np.float64), np.asarray(u).astype(np.float64)
        for got in (u @ H, H.T @ u):
            want = u64 @ ref
            got = np.asarray(got).astype(np.float64)
            np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-3 * np.abs(want).max())
        for k in (2, 0.1, 2.7182818, 400.0):  # (400 * 300 is past float16: inf)
            for got in (lambda: (H * k) @ v, lambda: (H * k).T @ u):
                assert "write_out" not in _log(got)
            # The written-out view's product, bit for bit (by rows); transposed, its columns summed
            # in another order.
            assert np.array_equal(np.asarray((H * k) @ v), np.asarray((H * k).copy() @ v), equal_nan=True)
            want = u64 @ (np.asarray((H * k).copy()).astype(np.float64))
            got = np.asarray((H * k).T @ u).astype(np.float64)
            inside = np.abs(want) < 6e4  # (a float16 result past 65504 is inf)
            scale = np.abs(want[inside]).max(initial=1)
            np.testing.assert_allclose(got[inside], want[inside], rtol=2e-3, atol=2e-3 * scale)


def _log(product) -> list:
    native._debug_kernel_log_start()
    try:
        product()
    finally:
        log = list(native._debug_kernel_log_stop())
    return log


def _route(product) -> str:
    """The matrix-vector kernel a product ran (cpu.matvec.*; a half result's rounding is logged after it)."""
    native._debug_kernel_log_start()
    try:
        product()
    finally:
        log = list(native._debug_kernel_log_stop())
    return next(k for k in log if k.startswith("cpu.matvec.") and k != "cpu.matvec.rows_half")


@pytest.mark.parametrize("dt", [np.float64, np.float32, np.int8, np.uint16])
@pytest.mark.parametrize("n", [5, 130])
def test_a_thin_product_of_packed_storage_reads_the_stored_rows(dt, n):
    # Catalog 573: S @ X4 of a packed file read full logical rows a block at a time (the lower half
    # from the stored columns: 4.6 passes past the memory); now the packed kernel over the stored
    # rows, up to 16 columns a pass, the columns in groups of 16, 8, 4 and 1.
    rng = np.random.default_rng(n)
    b = (rng.integers(-9, 9, (n, n)) if np.issubdtype(dt, np.signedinteger)
         else rng.integers(0, 9, (n, n)) if np.issubdtype(dt, np.integer) else rng.random((n, n)) - 0.5).astype(dt)
    kinds = [(pc.symmetric, np.triu(b) + np.triu(b, 1).T), (lambda a: pc.triu(pc.matrix(a)), np.triu(b))]
    if not np.issubdtype(dt, np.unsignedinteger):
        kinds.append((pc.antisymmetric, np.triu(b, 1) - np.triu(b, 1).T))
    xt = np.float32 if dt == np.float32 else np.float64
    tol = 1e-5 if dt == np.float32 else 1e-12
    for make, a in kinds:
        s = make(pc.matrix(a)) if make is not kinds[1][0] else make(a)
        ref = a.astype(np.float64)
        for w in (1, 3, 4, 13, 21):
            x = (rng.random((n, w)) - 0.5).astype(xt)
            X = pc.matrix(x)
            for got, want in [(s @ X, ref @ x), (s.T @ X, ref.T @ x), ((s * 3) @ X, 3 * ref @ x)]:
                np.testing.assert_allclose(np.asarray(got), want, rtol=tol, atol=tol * np.abs(want).max(initial=1))
        assert _route_any(lambda: s @ pc.matrix(rng.random((n, 4)).astype(xt))) == "cpu.matmul.packed_columns"


def _route_any(product) -> str:
    native._debug_kernel_log_start()
    try:
        product()
    finally:
        log = list(native._debug_kernel_log_stop())
    return next(k for k in log if k.startswith("cpu.matmul."))


@pytest.mark.parametrize("dt", ["int8", "int32", "int64"])
@pytest.mark.parametrize("shape", [(0, 5), (0, 1)])
def test_a_transposed_matrix_of_no_columns_times_an_empty_vector(dt, shape):
    # The stored panels of A.T @ x with no stored row: no panel at all (PR 401 read past an empty
    # list of panel starts and crashed; NumPy gives zeros).
    A = pc.matrix(np.zeros(shape, dtype=dt))
    y = np.asarray(A.T @ pc.vector(np.zeros(0)))
    np.testing.assert_array_equal(y, np.zeros(shape[1]))


def test_an_integer_product_with_no_room_holds_its_least_band():
    # Review of #476: the band of result rows the product adds into is asked of the writer
    # (io::Stored::held_rows); asked as a minimum, it was refused with no room left (the sink's
    # own claims taking it: int8 12,000^2 @ itself under set_memory_limit(768 MB) raised
    # MemoryError "io.stored: held rows"). Its least band is held whatever the grant.
    rng = np.random.default_rng(4)
    n = 2000
    a = rng.integers(-100, 100, (n, n)).astype(np.int8)
    b = rng.integers(-100, 100, (n, n)).astype(np.int8)
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)  # no room
    try:
        got = pc.matrix(a) @ pc.matrix(b)
    finally:
        pc.set_memory_limit(old)
    assert np.array_equal(pc.to_numpy(got).astype(np.int64), a.astype(np.int64) @ b.astype(np.int64))


def test_a_thin_product_with_no_room_gives_the_same_bits():
    # Catalog 695: the panel products' buffers are their plan's working memory, shorter with less
    # room. A float product's k-panels are its sums' order and never depend on the room (only its
    # row blocks do): the same bits with no room as with the default limit.
    rng = np.random.default_rng(7)
    a = pc.matrix(rng.integers(-1000, 1000, (3000, 2500)).astype(np.int32))
    x = pc.matrix(rng.standard_normal((2500, 3)))
    want = pc.to_numpy(a @ x)
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)  # no room
    try:
        got = pc.to_numpy(a @ x)
    finally:
        pc.set_memory_limit(old)
    assert np.array_equal(got, want)


def test_an_int64_product_past_the_exact_panels_runs_under_a_memory_limit():
    # Catalog 696: values past the exact float64 panels take the dense kernel's digit split
    # (float64 digits of A and B, a 128-bit accumulator), storage undeclared in matmul_cost's plan:
    # refused under any limit ("more than its plan declared ... please report the call").
    rng = np.random.default_rng(696)
    n = 1500
    a = rng.integers(-10**8, 10**8, (n, n)).astype(np.int64)
    b = rng.integers(-10**8, 10**8, (n, n)).astype(np.int64)
    A, B = pc.matrix(a), pc.matrix(b)
    old = pc.get_memory_limit()
    pc.set_memory_limit(300 << 20)
    try:
        C = pc.materialize(A @ B)
    finally:
        pc.set_memory_limit(old)
    assert pc._native._debug_last_kernel_trace() == "cpu.matmul.int_split_dgemm"
    got = np.asarray(pc.to_numpy(C[:4, :]), dtype=object)
    assert np.array_equal(got, a[:4].astype(object) @ b.astype(object))
