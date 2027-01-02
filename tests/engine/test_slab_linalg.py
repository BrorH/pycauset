"""The slab LU and Cholesky (src/compute/ooc/SlabLu.cpp): factorizations and solves of matrices
of more than one column slab, the same bits in memory and past it, NumPy's values to rounding.

The slab size is set small (pc._native._set_slab_bytes) so that matrices of a few hundred rows
have several slabs; the out-of-core route is forced by the placement request of storage="disk"
(every result a file; the routes past the memory claim their buffers from the machine's room)."""

import pycauset as pc
from pycauset import _native as native

import numpy as np
import pytest

SLAB = 96 * 1024  # bytes: at n = 300 float64, 64 columns a slab (5 slabs)


class _NoRam:
    """Every new storage a file (the placement request of storage="disk"); the room is the
    machine's, so the routes that factor past the memory claim their buffers from it."""

    def __enter__(self):
        self.threshold = pc._native._set_thread_placement(0)
        return self

    def __exit__(self, *exc):
        pc._native._set_thread_placement(self.threshold)
        return False


# 96 KB: at n = 300 float64 slabs of 64 columns, read whole; 300 KB: slabs of 128 columns (float64),
# the earlier ones read and applied in chunks of 64 columns.
@pytest.fixture(autouse=True, params=[SLAB, 300 * 1024], ids=["slabs", "chunks"])
def small_slabs(request):
    previous = native._set_slab_bytes(request.param)
    yield request.param
    native._set_slab_bytes(previous)


def _file_backed(m) -> bool:
    return m.backing_file not in ("", ":memory:")


def _rand(rng, shape, dtype):
    a = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal(shape)
    if np.dtype(dtype).kind in "iu":
        a = rng.integers(-9, 10, size=shape)
    return a.astype(dtype)


def _tol(dtype):
    return 2e-3 if np.dtype(dtype) in (np.float32, np.complex64) else 1e-9


def _both(fn, make):
    """fn on a fresh matrix in RAM and on a fresh one past the RAM: (ram result, disk result)."""
    ram = fn(make())
    with _NoRam():
        disk = fn(make())
    return ram, disk


def _np(x):
    return np.asarray(x)


def _same_bits(a, b):
    a, b = _np(a), _np(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), np.max(np.abs(a - b))


DTYPES = ["float64", "float32", "complex128", "complex64"]


@pytest.mark.parametrize("dtype", DTYPES + ["int32"])
@pytest.mark.parametrize("shape", [(300, 300), (340, 230), (230, 340)])
def test_lu_factor_by_slabs_same_bits_in_ram_and_on_disk(shape, dtype, rng):
    a = _rand(rng, shape, dtype)
    ram, disk = _both(lambda m: pc.lu_factor(m), lambda: pc.matrix(a))
    _same_bits(ram[0], disk[0])
    _same_bits(ram[1], disk[1])
    # SciPy's lu_factor's meaning: A = P L U with the interchanges in order.
    lu, piv = _np(ram[0]), _np(ram[1])
    m, n = shape
    k = min(m, n)
    l = np.tril(lu[:, :k], -1) + np.eye(m, k)
    u = np.triu(lu[:k, :])
    perm = np.arange(m)
    for i, p in enumerate(piv):
        perm[[i, p]] = perm[[p, i]]
    ref = a.astype(lu.dtype)[perm]
    assert np.allclose(l @ u, ref, atol=_tol(dtype) * np.abs(a).max() * 10)


@pytest.mark.parametrize("dtype", DTYPES)
def test_solve_det_slogdet_inv_by_slabs(dtype, rng):
    n = 300
    a = _rand(rng, (n, n), dtype) + 4 * np.eye(n, dtype=dtype)
    b = _rand(rng, (n, 3), dtype)
    tol = _tol(dtype)
    x_ram, x_disk = _both(lambda m: pc.solve(m, pc.matrix(b)), lambda: pc.matrix(a))
    _same_bits(x_ram, x_disk)
    assert np.allclose(_np(x_ram), np.linalg.solve(a, b), rtol=tol, atol=tol)
    d_ram, d_disk = _both(pc.det, lambda: pc.matrix(a))
    assert d_ram == d_disk
    s_ref, l_ref = np.linalg.slogdet(a)
    s, logabs = pc.slogdet(pc.matrix(a))
    assert np.isclose(logabs, l_ref, rtol=tol) and np.isclose(s, s_ref, rtol=tol, atol=tol)
    i_ram, i_disk = _both(pc.inv, lambda: pc.matrix(a))
    _same_bits(i_ram, i_disk)
    assert np.allclose(_np(i_ram), np.linalg.inv(a), rtol=tol * 10, atol=tol * 10)


@pytest.mark.parametrize("group", [0, 2, 3])
@pytest.mark.parametrize("shape", [(320, 1), (320, 70), (257, 3), (300, 200)])
def test_solve_folds_its_forward_pass_into_the_factor(shape, group, rng, request):
    """Past one slab, solve is the LU of [A | B] (B's columns L^-1 P B while the factor's slabs are in
    memory), then U backwards: the same bits in memory and past it for every group size (B's columns
    share a slab with A's last ones, or start one, or span several), and close to lu_solve's two
    passes (the same bits when B starts a slab: n = 320 is 5 slabs of 64)."""
    n, nrhs = shape
    a = rng.standard_normal((n, n)) + 4 * np.eye(n)
    b = rng.standard_normal((n, nrhs))
    previous = native._set_slab_group(group)
    try:
        ram, disk = _both(lambda m: pc.solve(m, pc.matrix(b)), lambda: pc.matrix(a))
    finally:
        native._set_slab_group(previous)
    _same_bits(ram, disk)
    two_pass = pc.lu_solve(pc.lu_factor(pc.matrix(a)), pc.matrix(b))
    if n == 320 and request.node.callspec.params["small_slabs"] == SLAB:
        _same_bits(ram, two_pass)
    assert np.allclose(_np(ram), np.linalg.solve(a, b), rtol=1e-10, atol=1e-10)


def test_det_without_the_fix_up_of_l_is_lu_factors_u(rng):
    """det and slogdet past one slab factor without putting L's rows in LAPACK's order (their U and
    interchanges are lu_factor's): lu_factor's diagonal's, the same on every route."""
    n = 300
    a = rng.standard_normal((n, n)) + 4 * np.eye(n)
    native._set_derived_cache(False)
    try:
        lu, piv = pc.lu_factor(pc.matrix(a))
        d = np.diag(_np(lu))
        sign = (-1) ** int(np.sum(_np(piv) != np.arange(n))) * np.prod(np.sign(d))
        s_ram, l_ram = pc.slogdet(pc.matrix(a))
        with _NoRam():
            assert pc.slogdet(pc.matrix(a)) == (s_ram, l_ram)
        assert s_ram == sign and np.isclose(l_ram, np.sum(np.log(np.abs(d))), rtol=1e-14, atol=0)
    finally:
        native._set_derived_cache(True)


def test_solve_by_slabs_complex_b_real_a_and_singular(rng):
    """A complex B with a real A: A read as complex through the value reader (no converted copy),
    NumPy's values; an exact zero pivot raises LinAlgError."""
    n = 300
    a = rng.standard_normal((n, n)) + 4 * np.eye(n)
    b = _rand(rng, (n, 2), "complex128")
    assert np.allclose(_np(pc.solve(pc.matrix(a), pc.matrix(b))), np.linalg.solve(a, b), atol=1e-10)
    a[:, 7] = 0
    with pytest.raises(np.linalg.LinAlgError):
        pc.solve(pc.matrix(a), pc.matrix(b))


def test_disk_route_is_the_slab_route_and_writes_files(rng):
    n = 300
    a = rng.standard_normal((n, n)) + 4 * np.eye(n)
    with _NoRam():
        m = pc.matrix(a)
        lu, piv = pc.lu_factor(m)
        assert _file_backed(lu)
        x = pc.solve(m, pc.matrix(np.ones((n, 2))))
        assert _file_backed(x)
    assert np.allclose(_np(x), np.linalg.solve(a, np.ones((n, 2))))


@pytest.mark.parametrize("trans", [0, 1, 2])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_lu_solve_trans_by_slabs(trans, dtype, rng):
    n = 300
    a = _rand(rng, (n, n), dtype) + 4 * np.eye(n, dtype=dtype)
    b = _rand(rng, (n, 4), dtype)
    op = {0: a, 1: a.T, 2: a.conj().T}[trans]
    ram, disk = _both(lambda m: pc.lu_solve(pc.lu_factor(m), pc.matrix(b), trans=trans), lambda: pc.matrix(a))
    _same_bits(ram, disk)
    assert np.allclose(_np(ram), np.linalg.solve(op, b), atol=1e-9)


@pytest.mark.parametrize("fa, fb, trans", [(np.float32, np.float64, 0), (np.complex64, np.float64, 2)])
def test_lu_solve_with_a_factor_in_another_dtype_by_slabs(fa, fb, trans, rng):
    # The factor is written out in the solve's dtype: the plan counts it (review of PR 390,
    # "would create more storage than its plan declared" past the memory).
    n = 300
    a = (_rand(rng, (n, n), fa) + 4 * np.eye(n)).astype(fa)
    b = _rand(rng, (n, 4), fb)
    op = {0: a, 2: a.conj().T}[trans].astype(np.complex128 if np.iscomplexobj(a) else np.float64)
    ram, disk = _both(lambda m: pc.lu_solve(pc.lu_factor(m), pc.matrix(b), trans=trans), lambda: pc.matrix(a))
    _same_bits(ram, disk)
    # (The factor is in the single precision: this file's single-precision tolerance. 1e-4 failed
    # on an MSVC build at about 5e-5 plus NumPy's default rtol.)
    assert np.allclose(_np(ram), np.linalg.solve(op, b), atol=_tol(fa))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(300, 300), (340, 230), (230, 340)])
def test_lu_by_slabs(shape, dtype, rng):
    a = _rand(rng, shape, dtype)
    ram, disk = _both(pc.lu, lambda: pc.matrix(a))
    for r, d in zip(ram, disk):
        _same_bits(r, d)
    p, l, u = (_np(x) for x in ram)
    # SciPy's p_indices: A = L[p] @ U.
    assert np.allclose(l[p] @ u, a, atol=_tol(dtype) * 10)


@pytest.mark.parametrize("dtype", DTYPES)
def test_cholesky_by_slabs(dtype, rng):
    n = 300
    g = _rand(rng, (n, n), dtype)
    a = g @ g.conj().T + n * np.eye(n, dtype=dtype)
    ram, disk = _both(pc.cholesky, lambda: pc.matrix(a))
    _same_bits(ram, disk)
    tol = _tol(dtype)
    assert np.allclose(_np(ram), np.linalg.cholesky(a), rtol=tol, atol=tol * np.sqrt(n))


@pytest.mark.parametrize("group", [2, 3, 64])
@pytest.mark.parametrize("dtype", DTYPES)
def test_groups_of_slabs_same_bits(group, dtype, rng):
    """Past the memory the slabs go a group at a time (SlabLu.hpp; the group from the plan's claim,
    fixed here): the factor's bits are the RAM route's, a slab at a time, for every group size."""
    previous = native._set_slab_group(group)
    try:
        for shape in [(300, 300), (340, 230), (230, 340)]:
            ram, disk = _both(pc.lu_factor, lambda: pc.matrix(_rand(np.random.default_rng(7), shape, dtype)))
            _same_bits(ram[0], disk[0])
            _same_bits(ram[1], disk[1])
        g = _rand(rng, (300, 300), dtype)
        a = g @ g.conj().T + 300 * np.eye(300, dtype=dtype)
        ram, disk = _both(pc.cholesky, lambda: pc.matrix(a))
        _same_bits(ram, disk)
    finally:
        native._set_slab_group(previous)


@pytest.mark.parametrize("group", [2, 3, 64])
@pytest.mark.parametrize("dtype", DTYPES)
def test_solves_by_groups_of_blocks_same_bits(group, dtype, rng):
    """inv, lu_solve (every trans), cho_solve and solve's backward pass go by blocks of X's columns,
    a group of them for each pass over the factor (ooc::solve_group: from the plan's working memory
    when the factor is read past the memory; fixed here): one block at a time's bits for every group
    size, in memory and past it (an inverse at n = 54,000 read its 23 GB factor about 95 times, a
    block at a time: catalog 852)."""
    n = 300
    a = _rand(rng, (n, n), dtype) + 4 * np.eye(n, dtype=dtype)
    b = _rand(rng, (n, 200), dtype)
    g = _rand(rng, (n, n), dtype)
    h = g @ g.conj().T + n * np.eye(n, dtype=dtype)
    calls = {
        "inv": (pc.inv, a),
        "solve": (lambda m: pc.solve(m, pc.matrix(b)), a),
        "cho_solve": (lambda m: pc.cho_solve(pc.cho_factor(m, lower=True), pc.matrix(b)), h),
    }
    for trans in (0, 1, 2):
        calls[f"lu_solve{trans}"] = (lambda m, t=trans: pc.lu_solve(pc.lu_factor(m), pc.matrix(b), trans=t), a)
    one = {name: fn(pc.matrix(x)) for name, (fn, x) in calls.items()}  # a block at a time (in memory)
    previous = native._set_slab_group(group)
    try:
        for name, (fn, x) in calls.items():
            ram, disk = _both(fn, lambda x=x: pc.matrix(x))
            _same_bits(one[name], ram)
            _same_bits(one[name], disk)
    finally:
        native._set_slab_group(previous)


@pytest.mark.parametrize("group", [2, 3])
def test_groups_whose_chunks_cross_a_group_boundary_same_bits(group, rng):
    """Slabs of 576 columns, chunks of 128: groups of 3 start at column 1728, inside a chunk (the
    Cholesky's chunk across the group's first column), and chunks cross the slabs' boundaries."""
    n = 2000
    native._set_slab_bytes(576 * n * 8)  # (the fixture restores it)
    previous = native._set_slab_group(group)
    g = rng.standard_normal((n, n))
    a = g @ g.T / n + np.eye(n)

    def on_disk(fn, x):  # every new storage a file (the working memory of 23 MB is no small one)
        threshold = native._set_thread_placement(0)
        try:
            r = fn(pc.matrix(x))
        finally:
            native._set_thread_placement(threshold)
        assert _file_backed(r if not isinstance(r, tuple) else r[0])
        return r

    try:
        _same_bits(pc.cholesky(pc.matrix(a)), on_disk(pc.cholesky, a))
        _same_bits(pc.lu_factor(pc.matrix(g))[0], on_disk(pc.lu_factor, g)[0])
    finally:
        native._set_slab_group(previous)


@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
def test_cho_solve_by_slabs(lower, dtype, rng):
    """H18-4: cho_solve of a factor past one slab goes by its chunks as the LU's solves (it had only
    the whole-matrix route, refused past the memory where cholesky ran): the same bits in memory and
    past it; only c's triangle is read."""
    n = 300
    g = _rand(rng, (n, n), dtype)
    a = g @ g.conj().T + n * np.eye(n, dtype=dtype)
    b = _rand(rng, (n, 3), dtype)

    def run(m):
        c, low = pc.cho_factor(m, lower=lower)
        native._debug_clear_kernel_trace()
        x = pc.cho_solve((c, low), pc.matrix(b))
        assert "slab_solve" in native._debug_last_kernel_trace()
        return x

    ram, disk = _both(run, lambda: pc.matrix(a))
    _same_bits(ram, disk)
    tol = _tol(dtype)
    assert np.allclose(_np(ram), np.linalg.solve(a, b), rtol=tol * 10, atol=tol * 10)
    # Only the factor's triangle is read: junk in the other half changes nothing.
    c = np.linalg.cholesky(a) if lower else np.linalg.cholesky(a).conj().T
    junk = c + (np.triu(_rand(rng, (n, n), dtype), 1) if lower else np.tril(_rand(rng, (n, n), dtype), -1))
    _same_bits(pc.cho_solve((pc.matrix(junk), lower), pc.matrix(b)), pc.cho_solve((pc.matrix(c), lower), pc.matrix(b)))


def test_cholesky_by_slabs_not_positive_definite(rng):
    a = rng.standard_normal((300, 300))
    a = a + a.T
    with pytest.raises(np.linalg.LinAlgError):
        pc.cholesky(pc.matrix(a))


def test_singular_by_slabs_raises_as_numpy():
    a = np.ones((300, 300))
    with pytest.raises(np.linalg.LinAlgError):
        pc.solve(pc.matrix(a), pc.matrix(np.ones((300, 1))))
    assert pc.det(pc.matrix(a)) == 0.0


def test_one_slab_is_the_kernels_call(rng):
    """A matrix of one slab (80 KB here) is the LU kernel's whole call: the bits of the default slab size."""
    a = rng.standard_normal((100, 100))
    small = pc.lu_factor(pc.matrix(a))
    previous = native._set_slab_bytes(0)
    try:
        default = pc.lu_factor(pc.matrix(a))
    finally:
        native._set_slab_bytes(previous)
    _same_bits(small[0], default[0])


def _plan_line(fn):
    native._debug_kernel_log_start()
    try:
        fn()
    finally:
        log = native._debug_kernel_log_stop()
    return next(line for line in log if line.startswith("plan: "))


@pytest.mark.parametrize("n", [100, 300])  # one slab (the kernel's call), several slabs
def test_a_factor_in_a_file_claims_the_slab_buffers(n, small_slabs, rng):
    """Catalog 658: with the factor in a file the in-place route (F's own storage, the reader's block
    claimed) is no candidate: the route past the memory claims the slab buffers it uses (lu_factor
    and slogdet were OOM-killed under a 1-1.5 GB cgroup, a whole slab held beside a 67 MB claim)."""
    a = rng.standard_normal((n, n)) + 4 * np.eye(n)
    with _NoRam():
        m = pc.matrix(a)
        line = _plan_line(lambda: pc.lu_factor(m))
    assert "route ooc.slab_lu;" in line, line
    claim = int(line.split("claim ")[1].split(";")[0])
    slab = n * n * 8 if n * n * 8 <= small_slabs else small_slabs // (n * 8) // 64 * 64 * n * 8
    assert claim >= slab, line
    # In memory the in-place route, the factor beside it in the claim (past 1 MiB: a small call weighs no plan).
    large = pc.matrix(np.eye(400))
    line = _plan_line(lambda: pc.lu_factor(large))
    assert "route ram.slab_lu;" in line, line


def test_a_factor_a_little_over_one_slab_is_two_even_slabs(rng):
    """Stress finding S1: the slabs share the columns evenly (SlabLu.hpp), so a factor a little over
    one slab is two halves, and past the memory it needs less than itself. With a whole slab and a
    sliver (the rule before) it needed the slab, two quarter-slab chunks and the reader's block: 47 MB
    for this 32 MB factor."""
    n = 2000
    native._set_slab_bytes(30 << 20)  # (the fixture restores it)
    m = pc.matrix(rng.standard_normal((n, n)) + 4 * np.eye(n), storage="disk")
    old = pc.get_memory_limit()
    pc.set_memory_limit(1)
    try:
        with pytest.raises(MemoryError, match=r"^LU decomposition: needs about (\d+) MB") as info:
            pc.lu_factor(m)
    finally:
        pc.set_memory_limit(old)
    need = int(str(info.value).split("needs about ")[1].split(" MB")[0]) * 10**6
    assert need < n * n * 8, str(info.value)


@pytest.mark.parametrize("group", [0, 2, 3])
def test_inverse_skips_the_identitys_zeros_same_bits(group, rng):
    """inv past one slab solves A^T Y = I from each block's first row (the identity's zeros above it
    stay zero under U^-T) and writes Y's columns as X's rows, with L in its slabs' order (the
    interchanges in reverse as the backward pass leaves each slab). Slabs of 576 columns and chunks
    of 128 (chunks cross the slabs' edges, and the groups' first columns fall inside chunks): the
    same bits in memory, past it and for every group, NumPy's values."""
    n = 1300
    native._set_slab_bytes(576 * n * 8)  # (the fixture restores it)
    a = rng.standard_normal((n, n)) + 2 * np.eye(n)
    one = pc.inv(pc.matrix(a))
    previous = native._set_slab_group(group)
    try:
        ram, disk = _both(pc.inv, lambda: pc.matrix(a))
    finally:
        native._set_slab_group(previous)
    _same_bits(one, ram)
    _same_bits(one, disk)
    ref = np.linalg.inv(a)
    assert np.allclose(_np(one), ref, rtol=1e-9, atol=1e-9 * np.abs(ref).max())


def test_inverse_by_slabs_counts_n_cubed(rng):
    """The inverse's arithmetic past one slab: the LU's n^3 / 3, the backward pass's n^3 / 2 and the
    forward pass's n^3 / 6 (a block from column c0 on rows [c0, n) only): n^3 in all, where the
    identity solved as a full right-hand side took 4 n^3 / 3."""
    n = 600
    a = pc.matrix(rng.standard_normal((n, n)) + 4 * np.eye(n))
    before = native._work_counted("")
    np.asarray(pc.inv(a))
    w = native._work_counted("") - before
    assert 0.95 * n**3 <= w <= 1.1 * n**3, w / n**3
