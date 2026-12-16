"""Regression tests for fixed bugs, grouped by subject. Where a bug has an F-id, it is in the test name."""
from __future__ import annotations

import operator
import os
import re
import sys
import time
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests import value_bounds
from tests.conftest import requires_lazy, to_np

# np.longdouble is float64 where the C long double is 64-bit (MSVC: Windows), a stored dtype there.
_LONGDOUBLE_IS_WIDER = np.dtype(np.longdouble).itemsize > np.dtype(np.float64).itemsize
_UNSTORED_LONG = [np.longdouble, np.clongdouble] if _LONGDOUBLE_IS_WIDER else []

_BIN = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv, "@": operator.matmul}

native = pc._native

# ---------------------------------------------------------------- F-001
@pytest.mark.parametrize("scalar", [3, 3.0, 0, -1])
def test_F001_int32_scalar_multiply_is_applied(scalar):
    a = np.array([[1, 2], [3, 4]], dtype=np.int32)
    r = pc.matrix(a) * scalar
    assert r[0, 1] == 2 * scalar
    np.testing.assert_array_equal(to_np(r), a * scalar)


# ---------------------------------------------------------------- F-002
def test_F002_unary_minus():
    a = np.array([[1.0, -2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(to_np(-pc.matrix(a)), -a)


@pytest.mark.parametrize("dtype", ["int32", "float64"])
def test_F002_int_scalar_on_the_left(dtype):
    a = np.array([[1, 2], [3, 4]], dtype=dtype)
    np.testing.assert_array_equal(to_np(3 * pc.matrix(a)), 3 * a)


def test_F002_int32_minus_int():
    a = np.array([[1, 2], [3, 4]], dtype=np.int32)
    np.testing.assert_array_equal(to_np(pc.matrix(a) - 1), a - 1)


# ---------------------------------------------------------------- F-003
def test_F003_cond_default_matches_numpy():
    a = np.array([[4.0, 1.0], [2.0, 3.0]])
    assert pc.cond(pc.matrix(a)) == pytest.approx(np.linalg.cond(a))


@pytest.mark.parametrize("p", [None, 2, -2, 1, -1, np.inf, -np.inf, "fro"])
def test_F003_cond_all_norms_match_numpy(p, rng):
    a = rng.standard_normal((6, 6)) + 3 * np.eye(6)
    assert pc.cond(pc.matrix(a), p) == pytest.approx(np.linalg.cond(a, p), rel=1e-10)


def test_F003_cond_singular_is_inf():
    a = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert np.isinf(pc.cond(pc.matrix(a), 1)) and np.isinf(np.linalg.cond(a, 1))


# ---------------------------------------------------------------- F-024
@pytest.mark.parametrize("disk", [False, True])
def test_F024_eig_results_are_independent(disk, force_disk, rng):
    if not disk:
        pc.set_memory_threshold(8 * 1024**3)
    a, b = rng.standard_normal((6, 6)), rng.standard_normal((6, 6))
    w1, _ = pc.eig(pc.matrix(a))
    first = to_np(w1).copy()
    w2, _ = pc.eig(pc.matrix(b))
    np.testing.assert_array_equal(to_np(w1), first)
    assert w1.backing_file != w2.backing_file or w1.backing_file == ":memory:"
    np.testing.assert_allclose(np.sort_complex(first), np.sort_complex(np.linalg.eigvals(a)), atol=1e-10)


def test_F024_eig_writes_nothing_into_cwd(_isolated_cwd, rng):
    pc.eig(pc.matrix(rng.standard_normal((4, 4))))
    assert not list(_isolated_cwd.iterdir())


# ---------------------------------------------------------------- F-028
# Policy: guesses may inform (warnings), never decide (results). The sampled int32
# matmul preflight was advisory (now removed: the value bounds decide exactly).
@pytest.mark.parametrize("big_at", [(0, 0), (57, 113)])  # sampled corner vs. unsampled spot
def test_F028_int32_matmul_past_int32_is_exact(big_at):
    # Value bounds (PLAN F1.4c): an entry past int32 makes the product int64 (it raised).
    a = np.zeros((200, 200), dtype=np.int32)
    a[big_at] = 50_000
    b = pc.matrix(np.full((200, 200), 50_000, dtype=np.int32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pc.matrix(a) @ b
    assert r.dtype == "int64"
    np.testing.assert_array_equal(to_np(r), a.astype(np.int64) @ np.full((200, 200), 50_000, np.int64))


def test_F028_advisory_warning_never_changes_the_result():
    rng = np.random.default_rng(0)
    a = rng.integers(-3, 4, size=(200, 200)).astype(np.int32)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        got = to_np(pc.matrix(a) @ pc.matrix(a))
    np.testing.assert_array_equal(got, a.astype(np.int64) @ a.astype(np.int64))


# ---------------------------------------------------------------- F-006
# Integer elementwise + - * wrap (two's complement, like NumPy) without relying on
# signed-overflow UB. Values are checked here; UB-freedom is checked by the UBSan job.
@pytest.mark.parametrize(
    "dtype, a, b, op",
    [
        ("int32", 2**31 - 1, 1, "add"),
        ("int32", -(2**31), 1, "sub"),
        ("int32", 46341, 46341, "mul"),
        ("int64", 2**63 - 1, 1, "add"),
        ("int16", 32767, 1, "add"),
        ("int8", 127, 1, "add"),
        ("uint16", 65535, 65535, "mul"),   # promoted-to-int multiply: classic UB trap
        ("uint8", 255, 1, "add"),
    ],
)
def test_F006_integer_elementwise_does_not_wrap(dtype, a, b, op):
    # The boundary cases NumPy wraps (and the old kernels hit signed-overflow UB with): since the
    # value bounds (PLAN F1.4a, maintainer decision) the result is exact in a wider dtype, or
    # OverflowError past 64 bits.
    x = np.full((3, 3), a, dtype=dtype)
    y = np.full((3, 3), b, dtype=dtype)
    px, py_ = pc.matrix(x), pc.matrix(y)
    resolver = {"add": "add", "sub": "subtract", "mul": "elementwise_multiply"}[op]
    promised = pc._debug_resolve_promotion(resolver, dtype, dtype)["result_dtype"]
    want_dt, exact = value_bounds.expected(op, promised, x, y, dtype, dtype)
    run = {"add": lambda: px + py_, "sub": lambda: px - py_, "mul": lambda: px * py_}[op]
    if exact is None:
        with pytest.raises(OverflowError):
            run()
        return
    got = run()
    assert got.dtype == want_dt and want_dt != dtype
    np.testing.assert_array_equal(to_np(got).astype(object), exact)


# ---------------------------------------------------------------- F-025
def test_F025_save_and_load_empty_matrix(tmp_path):
    m = pc.zeros((0, 0), dtype="float64")
    path = tmp_path / "empty.pycauset"
    pc.save(m, path)
    loaded = pc.load(path)
    assert to_np(loaded).shape == (0, 0)


# ---------------------------------------------------------------- F-034
def test_F034_int_plus_float16_does_not_overflow_to_inf():
    a = pc.matrix(np.full((2, 2), 100_000, dtype=np.int32))
    b = pc.matrix(np.zeros((2, 2), dtype=np.float16))
    out = to_np(a + b)
    assert np.isfinite(out).all() and out[0, 0] == 100_000


def test_F034_int32_division_keeps_precision():
    a = np.full((2, 2), 16_777_217, dtype=np.int32)  # 2**24 + 1: not representable in float32
    out = to_np(pc.matrix(a) / pc.matrix(np.ones((2, 2), dtype=np.int32)))
    assert out[0, 0] == 16_777_217


# ---------------------------------------------------------------- F-037
@pytest.mark.parametrize("dtype", ["float64", "int32", "bool", "complex128"])
def test_F037_save_load_keeps_transposed_views(dtype, tmp_path):
    a = np.arange(12).reshape(3, 4).astype(dtype)
    m = pc.matrix(a).T  # 4x3 view of 3x4 storage
    pc.save(m, tmp_path / "t.pycauset")
    loaded = pc.load(tmp_path / "t.pycauset")
    np.testing.assert_array_equal(to_np(loaded), a.T)


# ---------------------------------------------------------------- F-038 / F-039
def test_F038_float_arithmetic_returns_real_matrices():
    a = pc.matrix(np.ones((3, 3)))
    for r in (a + a, a - a, a / 2.0, a * 2.5, 2.0 * a, (a + a) * 2.0 - a):
        assert type(r).__name__ != "LazyMatrix"
        pc.sum(r), r.T  # full matrix API available


@pytest.mark.parametrize("expr", ["C+C.T", "C-C.T", "C*C.T", "C+C", "C*C", "C.T+C.T"])
def test_F039_triangular_orientation_is_respected(expr):
    c = pc.causal_matrix(12, populate=True, seed=5)
    cn = to_np(c).astype(np.int64)
    env_pc, env_np = {"C": c}, {"C": cn}
    got = to_np(eval(expr, {}, env_pc)).astype(np.int64)
    np.testing.assert_array_equal(got, eval(expr, {}, env_np))


@pytest.mark.parametrize("op", ["+", "-", "*"])
def test_F039_float_upper_with_lower_triangle(op, rng):
    u = np.triu(rng.standard_normal((6, 6)), 1)
    tu = pc.matrix(u)
    got = to_np(eval(f"tu {op} tu.T", {}, {"tu": tu}))
    np.testing.assert_allclose(got, eval(f"u {op} u.T", {}, {"u": u}))


# ---------------------------------------------------------------- F-041 (TriangularMatrix)
def test_triangular_matrix_is_the_native_structure_class():
    # F-041a, superseded by the structure classes (RESTRUCTURE 3.1 item 4): pc.TriangularMatrix
    # is the real native class for every dtype; a causal matrix is one of dtype "bool".
    c = pc.causal_matrix(5, populate=True)
    assert type(c) is pc.TriangularMatrix and c.dtype == "bool"
    t = pc.TriangularMatrix(4, dtype="int16")
    t[0, 3] = -7
    assert type(t) is pc.TriangularMatrix and t.dtype == "int16" and t[0, 3] == -7 and t[3, 0] == 0


# Structured results for every dtype the structure supports (F-032 follow-up, PLAN 4.1d).
@pytest.mark.parametrize("kind,dtype", [
    ("TriangularMatrix", "int16"), ("TriangularMatrix", "float32"), ("TriangularMatrix", "uint8"),
    ("SymmetricMatrix", "int8"), ("SymmetricMatrix", "float32"), ("AntiSymmetricMatrix", "int64"),
    ("DiagonalMatrix", "uint8"), ("DiagonalMatrix", "int64"),
])
def test_structured_results_keep_structure_for_every_dtype(kind, dtype):
    cls = getattr(pc, kind)
    a, b = cls(5, dtype=dtype), cls(5, dtype=dtype)
    a[0, 0 if kind == "DiagonalMatrix" else 3] = 2
    b[1, 1 if kind == "DiagonalMatrix" else 4] = 3
    for res, op in [(a + b, "+"), (a - b, "-")]:
        # The dtype by the value bounds (uint8 a - b needs a sign: int16; PLAN F1.4a).
        want_dt, exact = value_bounds.expected(op, dtype, to_np(a), to_np(b), dtype, dtype)
        assert type(res) is cls and res.dtype == want_dt
        np.testing.assert_array_equal(to_np(res).astype(object), exact)
    if kind == "TriangularMatrix":
        assert type(a * 3) is cls  # scaling keeps the structure
        if not dtype.startswith("float"):
            assert type(a + 0) is cls  # exact integer kernel: zero-preserving ops keep it too


# L2a: A ± A^T is stored packed (exactly symmetric / antisymmetric), values unchanged.
@pytest.mark.parametrize("src", ["causal", "float", "int16"])
def test_transpose_pair_sums_are_packed(src, rng):
    if src == "causal":
        m = pc.causal_matrix(12, seed=4)
        a = to_np(m).astype(np.int32)
    elif src == "float":
        a = rng.standard_normal((12, 12))
        m = pc.matrix(a)
    else:
        a = rng.integers(-50, 50, (12, 12)).astype(np.int16)
        m = pc.matrix(a)
    s, d, e = m + m.T, m - m.T, m.T - m
    assert type(s) is pc.SymmetricMatrix and type(d) is pc.AntiSymmetricMatrix and type(e) is pc.AntiSymmetricMatrix
    np.testing.assert_array_equal(to_np(s), a + a.T)
    np.testing.assert_array_equal(to_np(d), a - a.T)
    np.testing.assert_array_equal(to_np(e), a.T - a)


def test_transpose_pair_with_nonfinite_diagonal_stays_dense():
    a = np.eye(4)
    a[2, 2] = np.inf
    m = pc.matrix(a)
    d = m - m.T
    assert type(d) is pc.DenseMatrix  # inf - inf = nan on the diagonal
    np.testing.assert_array_equal(to_np(d), a - a.T)


def test_pauli_jordan_like_spectrum_from_packed_result():
    c = pc.causal_matrix(60, seed=7)
    a = to_np(c).astype(np.float64)
    d = c - c.T
    w = np.sort(np.abs(to_np(pc.eigvals_skew(d, 6))))
    ref = np.sort(np.abs(np.linalg.eigvals(a - a.T)))[-6:]
    np.testing.assert_allclose(np.sort(w), np.sort(ref), rtol=1e-8)


# F-053: links used a NumPy uint8 product; path counts of 256 wrapped to 0 -> false links.
# The link matrix is now an engine bit kernel (math/CausalMatrix.cpp).
def _closure(c: np.ndarray) -> np.ndarray:
    """Transitive closure of a strictly upper boolean matrix (NumPy reference)."""
    r = c.copy()
    while True:
        nxt = r | ((r.astype(np.int64) @ r.astype(np.int64)) > 0)
        if np.array_equal(nxt, r):
            return r
        r = nxt


def test_F053_links_of_a_long_chain():
    chain = np.triu(np.ones((300, 300), dtype=bool), 1)
    links = np.asarray(native._transitive_reduction(pc.causal_matrix(chain))).astype(bool)
    assert int(links.sum()) == 299 and not links[0, 257]


@pytest.mark.parametrize("n,seed", [(150, 1), (400, 7)])
def test_links_match_the_definition(n, seed):
    rng = np.random.default_rng(seed)
    c = _closure(np.triu(rng.random((n, n)) < 3.0 / n, 1))
    ci = c.astype(np.int64)
    got = np.asarray(native._transitive_reduction(pc.causal_matrix(c))).astype(bool)
    np.testing.assert_array_equal(got, c & ~((ci @ ci) > 0))


def test_transitive_reduction_rejects_views():
    c = pc.causal_matrix(np.triu(np.ones((4, 4), dtype=bool), 1))
    with pytest.raises(TypeError):
        native._transitive_reduction(c.T)


# F-055: integer matmul runs exactly through float64 BLAS when the measured bound
# k * max|A| * max|B| < 2**53 holds; otherwise the exact integer kernels.
@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint16", "uint64"])
def test_F055_int_matmul_via_blas_is_exact(dtype, rng):
    a = rng.integers(0, 3, (37, 23)).astype(dtype)
    b = rng.integers(0, 3, (23, 19)).astype(dtype)
    native._debug_clear_kernel_trace()
    c = pc.matrix(a) @ pc.matrix(b)
    assert native._debug_last_kernel_trace() == "cpu.matmul.int_via_dgemm"
    np.testing.assert_array_equal(to_np(c), (a.astype(np.int64) @ b.astype(np.int64)).astype(dtype))


def test_F055_beyond_the_exact_bound_uses_integer_kernel():
    a = np.full((3, 3), 2**40, dtype=np.int64)
    b = np.full((3, 3), 2**20, dtype=np.int64)
    native._debug_clear_kernel_trace()
    c = pc.matrix(a) @ pc.matrix(b)
    assert native._debug_last_kernel_trace() != "cpu.matmul.int_via_dgemm"
    np.testing.assert_array_equal(to_np(c), a @ b)


def test_F055_integer_products_never_wrap():
    # F-055 raised where NumPy wraps; with value bounds (PLAN F1.4c) the product widens, and only
    # a value past 64 bits raises.
    x = pc.matrix(np.full((2, 2), 200, np.int16))
    r = x @ x
    assert r.dtype == "int32" and to_np(r).tolist() == [[80000, 80000], [80000, 80000]]
    y = pc.matrix(np.full((2, 2), 2**40, np.int64))
    with pytest.raises(OverflowError):
        y @ y


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint8", "uint64", "bool"])
def test_F051_integer_dot_is_an_exact_int(dtype, rng):
    a = rng.integers(0, 2 if dtype == "bool" else 100, 50).astype(dtype)
    b = rng.integers(0, 2 if dtype == "bool" else 100, 50).astype(dtype)
    exact = int(np.dot(a.astype(object), b.astype(object)))
    # dot is the 1-D case of matmul (review 3.6 C-9), computed exactly in the value-bounds dtype
    # (PLAN F1.4c: it raised when NumPy's dtype could not hold the value; it never wraps).
    for f in (lambda: pc.dot(pc.vector(a), pc.vector(b)), lambda: pc.vector(a) @ pc.vector(b)):
        got = f()
        assert type(got) is int and got == exact


def test_F051_integer_dot_applies_the_view_factor_and_is_exact_beyond_2_53():
    v = pc.vector(np.arange(1, 6, dtype=np.int32))
    w = pc.vector(np.arange(1, 6, dtype=np.int32))
    w = w * 3  # an integer scale view: logical elements 3, 6, ...
    assert pc.dot(w, v) == v @ w == 165
    big = pc.vector(np.array([2**61, 3], dtype=np.int64))  # exact past 2**53, inside int64
    assert pc.dot(big, pc.vector(np.array([3, -1], dtype=np.int64))) == 3 * 2**61 - 3
    with pytest.raises(OverflowError):  # past int64: matmul's rule (3.6 C-9)
        pc.dot(pc.vector(np.array([2**62, 3], dtype=np.int64)), pc.vector(np.array([3, -1], dtype=np.int64)))
    with pytest.raises(OverflowError):
        huge = pc.vector(np.full(8, 2**64 - 1, dtype=np.uint64))
        pc.dot(huge, huge)


@pytest.mark.parametrize("dtype", ["int8", "int16", "int64", "uint64", "bool", "float32", "float64", "complex128"])
def test_F051_sum_has_numpy_result_kind_and_is_exact(dtype, rng):
    a = rng.integers(0, 2 if dtype == "bool" else 90, (7, 5)).astype(dtype)
    expected_type = int if dtype.startswith(("int", "uint", "bool")) else complex if "complex" in dtype else float
    for obj, ref in ((pc.matrix(a), a), (pc.vector(a.ravel()), a.ravel())):
        got = pc.sum(obj)
        assert type(got) is expected_type
        assert got == (int(ref.astype(object).sum()) if expected_type is int else ref.sum())


def test_F051_integer_sums_beyond_2_53_and_of_views():
    big = pc.matrix(np.full((3, 3), 2**62 + 1, dtype=np.int64))
    assert pc.sum(big) == 9 * (2**62 + 1)
    v = pc.matrix(np.arange(4, dtype=np.int8).reshape(2, 2)) * 100  # int16: no wrap (value bounds)
    assert v.dtype == "int16" and pc.sum(v) == 600
    w = pc.matrix(np.arange(4, dtype=np.int8).reshape(2, 2)) * 40  # fits int8: the factor view
    assert w.dtype == "int8" and pc.sum(w) == 240


@pytest.mark.parametrize("n", [1, 64, 65, 300])
def test_F051_causal_sums_count_relations(n):
    c = pc.causal_matrix(n, seed=3)
    rel = int(to_np(c).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert pc.sum(c) == pc.sum(c.T) == rel
        assert pc.sum(c + c.T) == 2 * rel and pc.sum(c - c.T) == 0
        assert pc.sum(3 * (c + c.T)) == 6 * rel


# ---------------------------------------------------------------- F-081
_F081_OPS = {
    "sum": lambda m: pc.sum(m),
    "trace": lambda m: m.trace(),
    "det": lambda m: pc.determinant(m),
    "norm": lambda m: pc.norm(m),
    "inv": lambda m: to_np(pc.inv(m)),
    "eigvalsh": lambda m: np.sort(to_np(pc.eigvalsh(m))),
}


@pytest.mark.parametrize("op", sorted(_F081_OPS))
def test_F081_results_follow_mutation(op):
    a = np.array([[4.0, 1.0, 0.0], [1.0, 5.0, 2.0], [0.0, 2.0, 6.0]])
    m = pc.matrix(a)
    f = _F081_OPS[op]
    f(m)  # a first call must not pin the answer
    m[1, 1] = 9.0
    a[1, 1] = 9.0
    ref = {"sum": a.sum(), "trace": np.trace(a), "det": np.linalg.det(a), "norm": np.linalg.norm(a),
           "inv": np.linalg.inv(a), "eigvalsh": np.linalg.eigvalsh(a)}[op]
    np.testing.assert_allclose(f(m), ref, rtol=1e-12)


def test_F093_loaded_file_is_a_snapshot(tmp_path):
    """Writing to a loaded matrix must not change the saved file (copy-on-write mapping)."""
    import subprocess
    import sys

    p = tmp_path / "snap.pycauset"
    pc.save(pc.matrix(np.arange(9.0).reshape(3, 3)), p)
    w = pc.load(p)
    w[0, 0] = 99.0
    assert w[0, 0] == 99.0  # the object sees its write
    assert pc.to_numpy(pc.load(p), allow_huge=True)[0, 0] == 0.0  # the file does not
    import os
    from pathlib import Path

    code = f"import pycauset as pc; print(pc.to_numpy(pc.load({str(p)!r}), allow_huge=True)[0, 0])"
    env = dict(os.environ, PYTHONPATH=str(Path(pc.__file__).resolve().parents[1]))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "0.0"  # nor from another process
    pc.save(w, p)  # saving over the file it was loaded from (atomic replace)
    assert pc.to_numpy(pc.load(p), allow_huge=True)[0, 0] == 99.0
    assert w[1, 1] == 4.0  # the live object still reads its mapping


@pytest.mark.parametrize("structure", ["dense", "triangular", "symmetric", "diagonal", "identity"])
def test_det_structure_rules_match_numpy(structure):
    rng = np.random.default_rng(3)
    a = rng.standard_normal((5, 5)) + 3 * np.eye(5)
    if structure == "triangular":
        a, m = np.triu(a), None
        m = pc.TriangularMatrix(5, dtype="float64", has_diagonal=True)
        pc._native._debug_fill(m, a)
    elif structure == "symmetric":
        a = a + a.T
        m = pc.symmetric(a)
    elif structure == "diagonal":
        a = np.diag(np.diag(a))
        m = pc.diag(np.diag(a))
    elif structure == "identity":
        a, m = np.eye(5), pc.IdentityMatrix(5)
    else:
        m = pc.matrix(a)
    for view, ref in ((m, a), (m.T * 2.5, a.T * 2.5)):
        assert pc.determinant(view) == pytest.approx(np.linalg.det(ref), rel=1e-10)
        s, ld = pc.slogdet(view)
        rs, rld = np.linalg.slogdet(ref)
        assert s == pytest.approx(rs) and ld == pytest.approx(rld, rel=1e-12)


def test_det_single_precision_like_numpy():
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    assert pc.determinant(pc.matrix(a)) == pytest.approx(float(np.linalg.det(a)), rel=1e-6)


@pytest.mark.parametrize("dtype", [np.float64, np.int32, np.complex128, bool])
def test_F097_views_of_non_square_and_windowed_matrices(dtype):
    """Scaled views of transposed non-square matrices and transposed windows kept the wrong
    shape / offsets (hand-built view copies, F-097)."""
    a = (np.arange(1, 37).reshape(6, 6) % 5).astype(dtype)
    m = pc.matrix(a)
    np.testing.assert_array_equal(to_np(m[1:4, 2:6].T), a[1:4, 2:6].T)
    if dtype is not bool:
        b = a[:2, :3]
        r = pc.matrix(b.copy())
        np.testing.assert_array_equal(to_np(r.T * 2), b.T * 2)
        np.testing.assert_array_equal(to_np(m[1:4, 2:6].T * 3), a[1:4, 2:6].T * 3)
    v = pc.vector(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(to_np(pc.IdentityMatrix(3) @ v), [1.0, 2.0, 3.0])


@pytest.mark.parametrize("dtype", ["int16", "float32", "complex128", "bool", "uint8"])
def test_F101_matrix_power_zero_keeps_dtype(dtype):
    """a ** 0 is the identity in a's dtype, as NumPy's matrix_power (it was float64)."""
    x = np.eye(3, dtype=dtype)
    got = pc.matrix_power(pc.matrix(x), 0)
    assert np.asarray(got).dtype == np.linalg.matrix_power(x, 0).dtype
    np.testing.assert_array_equal(np.asarray(got), np.eye(3))


_ID_DTYPES = ["int8", "int16", "int32", "int64", "uint8", "uint32", "float16", "float32", "float64",
              "complex64", "complex128"]


@pytest.mark.parametrize("dtype", _ID_DTYPES)
@pytest.mark.parametrize("op", ["+", "-", "*"])
def test_F099_identity_pair_every_dtype(dtype, op):
    """identity (+ - *) identity is a scaled identity for every dtype (it was float64 and int32
    only; the others went element by element)."""
    pc_dtype = {"complex64": "complex_float32", "complex128": "complex_float64"}.get(dtype, dtype)
    eye = pc.IdentityMatrix(4, dtype=pc_dtype)
    a, b = eye, eye
    na = nb = np.eye(4, dtype=dtype)
    if dtype.startswith(("float", "complex")):  # integer scaling writes out a dense matrix
        a, b = eye * 3, eye * 2
        na, nb = na * 3, nb * 2
    got = _BIN[op](a, b)
    want = _BIN[op](na, nb)
    assert type(got).__name__ == "IdentityMatrix"
    np.testing.assert_array_equal(to_np(got), want)


def test_F099_identity_pair_honours_conjugation():
    eye = pc.IdentityMatrix(3, dtype="complex_float64")
    a = (eye * (1 + 2j)).conj()
    b = eye * (3 - 1j)
    na, nb = np.conj(np.eye(3) * (1 + 2j)), np.eye(3) * (3 - 1j)
    for op in ("+", "-", "*"):
        np.testing.assert_array_equal(to_np(_BIN[op](a, b)), _BIN[op](na, nb))


def test_F099_identity_pair_integer_does_not_wrap():
    # NumPy's uint8 2^9 = 512 wraps to 0; PyCauset widens (PLAN F1.4a).
    eye = pc.IdentityMatrix(2, dtype="uint8")
    x = eye
    for _ in range(9):
        x = x + x
    assert x.dtype == "uint16"
    np.testing.assert_array_equal(to_np(x), np.eye(2) * 512)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", "int16", "int64", "complex64"])
@pytest.mark.parametrize("step", [1, -1, 2, -2])
def test_vector_arith_with_numpy_operand(dtype, step):
    """`v + array` imports the array through the one shared importer (numpy_import.hpp,
    review 4.2: bind_vector had a diverging copy with an unsigned stride and a float32 ->
    float64 branch)."""
    base = np.arange(8).astype(dtype)
    x = base[::step]
    v = pc.vector(np.ones(len(x), dtype=dtype))
    got = v + x
    want = np.ones(len(x), dtype=dtype) + x
    assert np.asarray(got).dtype == want.dtype
    np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.parametrize("make", [lambda: pc.vector([1, 2]), lambda: pc.matrix([[1, 2], [3, 4]]),
                                  lambda: pc.vector(np.array([1.0, 2.0]), dtype=int),
                                  lambda: pc.zeros((2, 2), dtype="int")])
def test_F103_python_integers_default_to_int32(make):
    """Deliberate difference from NumPy (DType System §3.2)."""
    assert make().dtype == "int32"


def test_F103_typed_input_keeps_its_dtype():
    assert pc.vector(np.array([1, 2], dtype=np.int64)).dtype == "int64"
    assert pc.matrix(np.array([[1]], dtype=np.int8)).dtype == "int8"


def _tri(n, dtype, diag, seed):
    rng = np.random.default_rng(seed)
    ref = np.triu(rng.integers(1, 5, (n, n)), 0 if diag else 1).astype(dtype)
    m = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=diag)
    for i in range(n):
        for j in range(i if diag else i + 1, n):
            m[i, j] = ref[i, j].item()
    return m, ref


@pytest.mark.parametrize("dtype", ["float64", "float32", "int32", "int16"])
@pytest.mark.parametrize("da,db,op,want_diag", [
    (True, True, "+", True), (False, True, "+", True), (False, False, "+", False),
    (True, True, "-", True), (True, True, "*", True), (False, True, "*", False),
])
def test_F099_triangular_results_keep_or_drop_the_diagonal(dtype, da, db, op, want_diag):
    """tri (+ - *) tri is a TriangularMatrix; the diagonal is kept exactly when the result
    can be non-zero there (it was a dense result whenever a diagonal was involved)."""
    a, ra = _tri(6, dtype, da, 1)
    b, rb = _tri(6, dtype, db, 2)
    got = _BIN[op](a, b)
    assert type(got).__name__ == "TriangularMatrix" and got.has_diagonal == want_diag
    np.testing.assert_array_equal(to_np(got), _BIN[op](ra, rb))


def test_F099_upper_plus_diagonal_and_upper_times_dense():
    a, ra = _tri(5, "float64", False, 3)
    d = pc.diag(np.arange(1.0, 6.0))
    s = a + d
    assert type(s).__name__ == "TriangularMatrix" and s.has_diagonal
    np.testing.assert_array_equal(to_np(s), ra + np.diag(np.arange(1.0, 6.0)))
    full = np.arange(25.0).reshape(5, 5)
    p = a * pc.matrix(full)
    assert type(p).__name__ == "TriangularMatrix" and not p.has_diagonal  # strict * dense
    np.testing.assert_array_equal(to_np(p), ra * full)
    t, rt = _tri(5, "float64", True, 4)
    q = t * pc.matrix(full)
    assert q.has_diagonal
    np.testing.assert_array_equal(to_np(q), rt * full)
    np.testing.assert_array_equal(to_np(t + t.T), rt + rt.T)  # upper + lower: dense


@pytest.mark.parametrize("dtype", ["float64", "int32", "bool", "complex_float64"])
def test_F112_integer_index_drops_the_axis_as_in_numpy(dtype):
    """`M[0, :]`, `M[:, 0]`, mixed integer / array and paired index arrays are 1-D in NumPy;
    PyCauset returned 1 x n / n x 1 matrices."""
    a = (np.arange(12).reshape(3, 4) % 3).astype({"complex_float64": "complex128"}.get(dtype, dtype))
    m = pc.matrix(a)
    keys = [(0, slice(None)), (slice(None), 2), (-1, slice(None, None, -2)), (np.array([0, 2]), 1),
            (1, np.array([3, 0])), (np.array([0, 1, 2]), np.array([3, 2, 1])), (slice(0, 1), slice(None))]
    for key in keys:
        got = m[key]
        assert got.shape == a[key].shape, key
        np.testing.assert_array_equal(np.asarray(got), a[key])


def test_F113_complex_infinities_survive_views_and_export():
    """Writing out a view multiplied every element by 1 + 0j, and (inf + 0j)(1 + 0j) is
    inf + nan j: a transposed complex matrix exported inf as inf + nan j, a scaled one twice
    multiplied (nan + nan j where NumPy gives inf + nan j)."""
    a = np.array([[np.inf, 1j], [-np.inf + 2j, 3]], dtype=complex)
    m = pc.matrix(a)
    np.testing.assert_array_equal(np.asarray(m.T), a.T)
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(np.asarray(m * 2), a * 2)
        b = np.array([[3 + 4j, 1], [1, 1]], dtype=complex)
        np.testing.assert_array_equal(np.asarray(m.T / pc.matrix(b).T), a.T / b.T)


def test_bulk_reader_windows_and_transposes_match_numpy():
    """Structured and transposed operands are written out through the bulk stored-value
    reader (math/RawRows.hpp): dense windows, transposed windows and transposes read the
    same elements as the per-element accessor did."""
    rng = np.random.default_rng(1)
    a = rng.integers(-50, 50, (40, 30)).astype(np.int32)
    m = pc.matrix(a)
    for got, want in [(m[3:20, 2:25], a[3:20, 2:25]), (m[3:20, 2:25].T, a[3:20, 2:25].T), (m.T, a.T)]:
        np.testing.assert_array_equal(np.asarray(~got), ~want)
        np.testing.assert_array_equal(np.asarray(got & got), want & want)
        np.testing.assert_array_equal(np.asarray(got * 3), want * 3)
        np.testing.assert_allclose(np.asarray(got / (got + 100)), want / (want + 100))
        np.testing.assert_allclose(np.asarray(got + 0.5), want + 0.5)


def test_unit_vector_dot_is_exact_and_keeps_numpy_nan_rules():
    """dot with a unit vector reads u_k y_k plus the 0 * y_i terms only for inf / NaN (it read
    every element of both through the virtual accessor, 0.05x NumPy). Integer dtypes give an
    exact int, as every other integer dot (they returned a float)."""
    n = 1000
    y = np.arange(n, dtype=np.int64) * 3 - 7
    u = pc.UnitVector(n, 5, dtype="int64")
    got = u.dot(pc.vector(y))
    assert type(got) is int and got == int(y[5])
    assert (u * 3).dot(pc.vector(y)) == 3 * int(y[5])
    for i, v in [(5, np.inf), (7, np.inf), (7, np.nan), (5, -np.inf)]:
        yf = np.ones(n)
        yf[i] = v
        with np.errstate(all="ignore"):
            want = np.dot(np.asarray(pc.UnitVector(n, 5)), yf)
        got = pc.UnitVector(n, 5).dot(pc.vector(yf))
        assert (np.isnan(got) and np.isnan(want)) or got == want, (i, v, got, want)


def test_bit_bulk_reader_matches_numpy():
    """Bit matrices (dense, causal, their transposes) are unpacked in bulk for whole-matrix
    kernels (math/RawRows.hpp): scalar ops, mixed-type element-wise ops and the norm read
    the same bits as the per-element accessor did."""
    rng = np.random.default_rng(3)
    ref = rng.random((37, 37)) < 0.4
    dense, causal = pc.matrix(ref), pc.causal_matrix(np.triu(ref, 1))
    for m in (dense, dense.T, causal, causal.T):
        a = np.asarray(m)
        np.testing.assert_array_equal(np.asarray(m + 3), a + 3)
        np.testing.assert_array_equal(np.asarray(m * 2.5), a * 2.5)
        np.testing.assert_allclose(np.asarray(m / (m + 1)), a / (a + 1.0))
        assert pc.norm(m) == pytest.approx(np.linalg.norm(a))


def test_antisymmetric_diagonal_reads_plus_zero_in_bulk_reads():
    """A materialized `anti * -1.0` stores 0 * -1 = -0.0 on the diagonal; the logical diagonal
    is +0.0 (F-078), so 1 / A is +inf there. The bulk reader must not pass the stored sign."""
    x = np.array([[0, 1.0, 2], [-1, 0, 3], [-2, -3, 0]])
    a = pc.antisymmetric(x) * -1.0
    d = pc.matrix(np.ones((3, 3)))
    with np.errstate(divide="ignore"):
        got = np.asarray(d / a)
    assert np.all(np.diag(got) == np.inf)
    assert np.all(np.diag(np.asarray(1.0 / a)) == np.inf)


def test_unit_vector_pairs_dot_exactly():
    """Two unit vectors: one product or none, in the right type (int for integers)."""
    n = 1000
    for dt in ("float64", "int16", "complex_float64"):
        u, v, w = pc.UnitVector(n, 5, dtype=dt), pc.UnitVector(n, 5, dtype=dt), pc.UnitVector(n, 7, dtype=dt)
        assert u.dot(v) == np.dot(np.asarray(u), np.asarray(v))
        assert u.dot(w) == 0
    assert type(pc.UnitVector(n, 1, dtype="int32").dot(pc.UnitVector(n, 1, dtype="int32"))) is int
    assert (pc.UnitVector(n, 1, dtype="int32") * 3).dot(pc.UnitVector(n, 1, dtype="int32") * -2) == -6


def test_float_and_complex_vector_views_stay_views(tmp_path):
    """-v, 2.5 * v and v.conj() of float / complex vectors are O(1) views (they were written
    out: complex -v took 12 ms for 1M elements); reads, writes, save / load see the view."""
    z = np.array([1 + 2j, -0.0 + 0j, 3 - 1j])
    v = pc.vector(z)
    neg = -v
    np.testing.assert_array_equal(np.asarray(neg), -z)
    np.testing.assert_array_equal(np.asarray(v * 2.5), z * 2.5)
    np.testing.assert_array_equal(np.asarray(v.conj()), z.conj())
    assert neg.dot(v) == pytest.approx(np.dot(-z, z))
    pc.save(neg, tmp_path / "n.pycauset")
    np.testing.assert_array_equal(np.asarray(pc.load(tmp_path / "n.pycauset")), -z)
    neg[0] = 5.0  # a write folds the view into the writer's own copy
    np.testing.assert_array_equal(np.asarray(neg), np.array([5.0, *(-z[1:])]))
    np.testing.assert_array_equal(np.asarray(v), z)
    f = pc.vector(np.array([0.0, -0.0, 1.5]))
    np.testing.assert_array_equal(np.signbit(np.asarray(-f)), np.signbit(-np.array([0.0, -0.0, 1.5])))


def test_complex32_bulk_reads_match_numpy():
    """complex_float16 matrices (two float16 planes) are read in bulk by whole-matrix kernels;
    values match NumPy's complex64 on data exact in float16."""
    a = ((np.arange(36).reshape(6, 6) % 7) / 4 + 1j * ((np.arange(36).reshape(6, 6) % 5) / 8)).astype(np.complex64)
    m = pc.matrix(a, dtype="complex_float16")
    for got, want in [(m, a), (m.T, a.T)]:
        np.testing.assert_allclose(np.asarray(got + (1 + 1j)), want + (1 + 1j), rtol=1e-3)
        np.testing.assert_allclose(np.asarray(got * 2), want * 2, rtol=1e-3)
        assert complex(pc.sum(got)) == pytest.approx(complex(want.sum()), rel=1e-3)
        np.testing.assert_allclose(np.asarray(got + got), want + want, rtol=1e-3)


def test_F117_written_closure_is_not_answered_from_shared_cache():
    """A write to C + C.T materializes the closure, but its storage is still C's bits (shared
    by C's other closures): the derived-value cache must not answer for it (it returned the
    pre-write sum, and another closure of C then got the written one's)."""
    c = np.triu(np.ones((4, 4), dtype=bool), 1)
    cm = pc.causal_matrix(c)
    s = cm + cm.T
    assert pc.sum(s) == 12
    s[0, 1] = 7
    assert pc.sum(s) == int(np.asarray(s).sum()) == 24
    assert pc.sum(cm + cm.T) == 12


def test_F118_bool_vector_write_copies_on_write():
    v = pc.vector(np.array([True, True, False]))
    assert pc.sum(v) == 2
    w = v.T
    w[0, 0] = False  # w is the (1, 3) row: w[0] would be the whole row, as NumPy's
    np.testing.assert_array_equal(np.asarray(v), [True, True, False])
    assert pc.sum(v) == 2 and pc.sum(w) == 1


@pytest.mark.parametrize("view", ["scaled", "T", "int_scaled", "conj", "H_scaled"])
def test_F119_indexing_copies_keep_the_view(view):
    """Step slices, index arrays and the 1-D rows / columns of F-112 copied stored values and
    dropped the factor and conjugation (B = A * 2: B[0, :] was A[0, :])."""
    a = np.arange(16.0).reshape(4, 4)
    z = a + 1j * a.T
    m, r = {
        "scaled": (pc.matrix(a) * 2.0, a * 2),
        "T": (pc.matrix(a).T, a.T),
        "int_scaled": (pc.matrix((a * 2).astype(np.int8)) * 3, (a * 2).astype(np.int8) * np.int8(3)),  # fits
        "conj": (pc.matrix(z).conj(), z.conj()),
        "H_scaled": (pc.matrix(z).conj().T * 2.0, z.conj().T * 2),
    }[view]
    for key in [(0, slice(None)), (slice(None), 1), ([0, 1], [2, 3]), (slice(None, None, 2), slice(None, None, 2)),
                ([0, 2], slice(None))]:
        np.testing.assert_array_equal(np.asarray(m[key]), r[key])


# --- area 3.2 review, medium and low items (F-126) -----------------------------------------

_H = np.array([[1.0, 2 + 3j], [2 - 3j, 4.0]])


@pytest.mark.parametrize("c", [1j, 2 + 1j, -0.5j])
def test_F126_hermitian_times_non_real_drops_the_class(c):
    """C-4: H * 1j kept the Hermitian class with non-Hermitian values."""
    r = pc.hermitian(_H) * c
    assert not isinstance(r, (pc.HermitianMatrix, pc.SkewHermitianMatrix))
    np.testing.assert_allclose(to_np(r), _H * c)
    assert isinstance(pc.hermitian(_H) * 2.0, pc.HermitianMatrix)  # real factors keep it
    np.testing.assert_allclose(to_np(pc.hermitian(_H) / 1j), _H / 1j)


@pytest.mark.parametrize("make, value", [
    (lambda: pc.matrix(np.arange(4.0).reshape(2, 2)) * 2.0, 1.0),
    (lambda: pc.matrix(np.arange(4, dtype=np.int16).reshape(2, 2)) * 3, 5),
    (lambda: pc.matrix(np.ones((2, 2)) * (1 + 2j)).conj(), 1j),
    (lambda: pc.matrix(np.arange(9.0).reshape(3, 3))[0:2, 1:3] * 2.0, 7.0),
])
def test_F126_fill_sets_every_visible_element(make, value):
    """C-5: fill wrote raw values under the view, so (A * 2).fill(1) read 2."""
    m = make()
    m.fill(value)
    np.testing.assert_array_equal(to_np(m), np.full(m.shape, value))


def test_F126_set_identity_of_a_window():
    a = pc.zeros((4, 4))
    w = a[0:2, 1:3]
    w.set_identity()
    np.testing.assert_array_equal(to_np(w), np.eye(2))
    with pytest.raises(ValueError):
        a[0:2, 0:3].set_identity()


def _upper3(dtype="float64"):
    t = pc.TriangularMatrix(3, dtype=dtype, has_diagonal=True)
    t[0, 0], t[0, 1], t[1, 2], t[2, 2] = 1, 2, 3, 4
    return t


@pytest.mark.parametrize("cls, f", [(pc.SymmetricMatrix, lambda u: u + np.triu(u, 1).T),
                                    (pc.AntiSymmetricMatrix, lambda u: np.triu(u, 1) - np.triu(u, 1).T)])
def test_F126_from_triangular_reads_the_view(cls, f):
    """C-6: from_triangular copied the stored triangle, ignoring T * 2 and T.conj()."""
    t = _upper3()
    if cls is pc.AntiSymmetricMatrix:  # a non-zero diagonal is refused (VERIFY 146)
        t[0, 0], t[2, 2] = 0, 0
    np.testing.assert_array_equal(to_np(cls.from_triangular(t * 2.0)), f(to_np(t) * 2.0))
    with pytest.raises(ValueError, match="upper"):
        cls.from_triangular(t.T)


def test_F126_hermitian_from_a_conjugated_triangle():
    t = pc.TriangularMatrix(2, dtype="complex_float64", has_diagonal=True)
    t[0, 0], t[0, 1], t[1, 1] = 1, 2 + 3j, 4
    u = np.conj(to_np(t))
    np.testing.assert_array_equal(
        to_np(pc.HermitianMatrix.from_triangular(t.conj())), np.triu(u) + np.triu(u, 1).conj().T
    )


@pytest.mark.parametrize("view", [lambda h: h * 2.0, lambda h: h.T, lambda h: h.conj()])
def test_F126_writes_into_hermitian_views_keep_the_view(view):
    """C-7: the write fold had no Hermitian case: the factor or transpose was dropped."""
    r = view(pc.hermitian(_H))
    expected = to_np(r).copy()
    r[0, 1] = 1 + 1j
    expected[0, 1], expected[1, 0] = 1 + 1j, 1 - 1j
    np.testing.assert_allclose(to_np(r), expected)


@pytest.mark.parametrize("make", [
    lambda: pc.symmetric(np.array([[1, 2j], [2j, 3]])) * 2.0,
    lambda: pc.diag(np.array([1 + 1j, 2])) * 2.0,
])
def test_F126_writes_into_complex_structured_views(make):
    r = make()
    expected = to_np(r).copy()
    r[1, 1] = 5j
    expected[1, 1] = 5j
    np.testing.assert_allclose(to_np(r), expected)


def test_F126_structured_reads_out_of_range_raise():
    """C-8: triangular get returned 0 for an out-of-range row."""
    for t in (pc.TriangularMatrix(4), pc.TriangularMatrix(4, dtype="bool")):
        with pytest.raises(IndexError):
            t[100, 0]


def test_F126_element_accessors_use_the_view_rule():
    """C-9: a complex multiply in DenseMatrix's own rule gave inf + nan j."""
    m = pc.matrix(np.array([[np.inf, -0.0], [1.0, 2.0]])) * 2.0
    assert m[0, 0] == np.inf and to_np(m)[0, 0] == complex(np.inf, 0.0)
    b = pc.matrix(np.array([[True, False]])) * -1.0
    assert np.signbit(b[0, 1])


def test_F126_random_bit_matrices_check_p_and_keep_the_seed():
    """C-11."""
    for cls in (pc.TriangularMatrix, pc.DenseMatrix):
        for p in (1.5, -0.1, float("nan")):
            with pytest.raises(ValueError):
                cls.random(5, p=p)
    assert pc.TriangularMatrix.random(5, seed=3).seed == 3
    a = to_np(pc.TriangularMatrix.random(300, p=0.5, seed=2))
    b = to_np(pc.TriangularMatrix.random(300, p=0.50005, seed=2))
    assert not np.array_equal(a, b)


def test_F126_zero_outside_the_triangle_is_accepted():
    """C-12: T[1, 0] = 0.0 raised for float triangles (bit and diagonal accepted it)."""
    t = _upper3()
    t[1, 0] = 0.0
    t[:, :] = 0.0
    np.testing.assert_array_equal(to_np(t), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        t[1, 0] = 1.0


@pytest.mark.parametrize("make", [
    lambda: pc.vector(np.array([1, 2], np.int32)).conj(),
    lambda: pc.vector(np.array([True, False])).conj(),
    lambda: pc.matrix(np.array([[True, False], [False, True]])).conj(),
])
def test_F126_write_to_conj_of_real_values(make):
    """C-13: writing to conj() of an int / bool object raised ("carries a scale factor")."""
    m = make()
    idx = 1 if len(m.shape) == 1 else (0, 1)
    m[idx] = 1
    assert to_np(m)[idx] == 1


# --- area 3.3 review (F-130) ---------------------------------------------------------------

@pytest.mark.parametrize("values", [
    [np.complex64(1j), 2], [np.int64(2**53 + 1)], [np.int8(1)], [np.uint64(2**64 - 1)],
    [np.float16(0.5), np.float16(1)], [np.bool_(True), np.bool_(False)], [np.float32(1), 2.5],
])
def test_F130_lists_with_numpy_scalars_infer_like_numpy(values):
    """C-5: list input tested only for Python types: np.complex64(1j) lost its imaginary part,
    np.int64 values were rounded through float64."""
    want = np.array(values)
    v = pc.vector(values)
    assert np.asarray(v).dtype == want.dtype
    np.testing.assert_array_equal(np.asarray(v), want)
    m = pc.matrix([values])
    assert np.asarray(m).dtype == want.dtype
    np.testing.assert_array_equal(np.asarray(m)[0], want)


def test_F130_empty_vector_is_float64():
    assert pc.vector([]).dtype == "float64"


@pytest.mark.parametrize("token, want", [("i8", "int64"), ("u8", "uint64"), ("f4", "float32"), ("f", "float32"),
                                         ("<f8", "float64"), ("F", "complex_float32"), ("int", "int32"),
                                         ("bit", "bool"), ("single", "float32"), ("INT16", "int16")])
def test_F133_dtype_tokens_mean_what_numpy_says(token, want):
    """3.3 C-9: "i8" gave int8 (NumPy: int64), "u8" uint8; NumPy codes like "f4" raised."""
    assert pc.zeros((1, 1), dtype=token).dtype == want


@pytest.mark.parametrize("token", _UNSTORED_LONG + ["f16", "float_"])
def test_F133_unstored_dtypes_raise(token):
    with pytest.raises((TypeError, ValueError)):
        pc.zeros((1, 1), dtype=token)


@pytest.mark.parametrize("make_a, make_b", [
    (lambda: pc.diag(np.array([1.0, 2.0, 3.0])), lambda: pc.diag(np.array([5.0]))),
    (lambda: pc.diag(np.array([1.0, 2.0, 3.0])), lambda: pc.matrix(np.array([[5.0]]))),
    (lambda: pc.symmetric(np.array([[1.0, 2.0], [2.0, 3.0]])), lambda: pc.diag(np.array([4.0]))),
    (lambda: pc.hermitian(np.array([[1.0, 2j], [-2j, 3.0]])), lambda: pc.hermitian(np.array([[4.0]]))),
    (lambda: pc.identity(3), lambda: pc.identity(1)),
])
@pytest.mark.parametrize("op", ["+", "-", "*"])
def test_F130_structured_operands_broadcast_like_numpy(make_a, make_b, op):
    """C-1: a 1 x 1 operand is square too: Diagonal(3) + Diagonal(1) came back diagonal without
    the off-diagonal values; Identity(3) + Identity(1) raised."""
    a, b = make_a(), make_b()
    for x, y in ((a, b), (b, a)):
        np.testing.assert_allclose(to_np(_BIN[op](x, y)), _BIN[op](to_np(x), to_np(y)))


@pytest.mark.parametrize("dtype, big", [("int64", 2**60 + 1), ("uint64", 2**63 - 1)])
def test_F130_identity_matmul_is_exact_for_wide_integers(dtype, big):
    """C-2: I @ X multiplied by the Python float 1.0, through float64."""
    x = pc.matrix(np.array([[big, 1], [2, 3]], dtype=dtype))
    i = pc.IdentityMatrix(2, dtype=dtype)
    for r in (i @ x, x @ i):
        assert str(r.dtype) == dtype
        assert int(to_np(r)[0, 0]) == big


def test_uint64_from_2_63_stays_exact_through_the_storage_tier():
    """The storage tier (documentation/dev/design/TIERS.md): uint64 computes in int64 below 2^63; values or
    results from 2^63 take the exact 64-bit loops, a result no 64-bit type holds raises."""
    big = 2**64 - 1
    x = pc.matrix(np.array([[big, 1], [2, 3]], dtype=np.uint64))
    xi = [[big, 1], [2, 3]]
    i = pc.IdentityMatrix(2, dtype="uint64")
    for r in (i @ x, x @ i, x * 1, x - 0):
        assert [[int(v) for v in row] for row in to_np(r).tolist()] == xi
    assert [[int(v) for v in row] for row in to_np(x - x).tolist()] == [[0, 0], [0, 0]]
    for f in (lambda: x + 1, lambda: x * 2, lambda: -x, lambda: x + x):
        with pytest.raises(OverflowError):
            f()
    assert int(to_np(x)[0, 0]) == big
    assert float(to_np(x * 0.5)[0, 0]) == float(np.uint64(big)) * 0.5
    np.testing.assert_array_equal(to_np(x == big), np.array([[True, False], [False, False]]))


def test_F130_numpy_float64_scalars_are_numpy_scalars():
    """C-4: np.float64 / np.complex128 are subclasses of Python float / complex and were taken
    as weak Python scalars."""
    m = pc.matrix(np.ones((2, 2), dtype=np.float32))
    i = pc.matrix(np.ones((2, 2), dtype=np.int8))
    # A NumPy scalar is an operand of its dtype (DType System §9): under the matrix rules a
    # scalar never widens a float matrix, and np.float64 with int8 is float64.
    assert str((m + np.float64(1)).dtype) == "float32"
    assert str((m * np.complex128(1j)).dtype) == "complex_float32"
    assert str((i + np.float64(1)).dtype) == "float64"
    assert str((i + np.float32(1)).dtype) == "float32"


def test_F130_signed_uint64_error_names_the_dtypes():
    # Element-wise these compute exactly now (F-035b, value bounds); a product with uint64 values
    # past int64 and a signed operand raises R1's uint64 OverflowError (VERIFY 267).
    neg = pc.matrix(np.full((2, 2), -1, np.int8))
    big = pc.matrix(np.full((2, 2), 2**63 + 5, np.uint64))
    with pytest.raises(OverflowError, match="uint64 operand with values of 2"):
        neg @ big


def test_size_is_an_attribute_as_in_numpy():
    assert pc.zeros((2, 3)).size == 6
    assert pc.vector(np.arange(4.0)).size == 4


def test_F129_thunk_blocks_notice_writes_to_native_leaves():
    """3.9 C-4: ThunkBlock read a `version` attribute native matrices do not have, so a block
    product kept (and saved) its old value after a leaf was written."""
    from pycauset._internal.thunks import StaleThunkError, ThunkBlock

    a = pc.matrix(np.ones((2, 2)))
    t = ThunkBlock(rows=2, cols=2, compute=lambda: a @ a, sources_for_staleness=[a])
    assert float(to_np(t.materialize())[0, 0]) == 2.0
    a[0, 0] = 7.0
    with pytest.raises(StaleThunkError):
        t.materialize()
    v = a.T  # a view shares the storage; a write copies it first, with a fresh version
    t2 = ThunkBlock(rows=2, cols=2, compute=lambda: v @ v, sources_for_staleness=[v])
    t2.materialize()
    v[0, 1] = 3.0
    with pytest.raises(StaleThunkError):
        t2.materialize()


@pytest.mark.parametrize("cls, args", [(pc.DenseMatrix, (2,)), (pc.TriangularMatrix, (3,)), (pc.DiagonalMatrix, (2,)),
                                       (pc.SymmetricMatrix, (2,)), (pc.IdentityMatrix, (2,)), (pc.DenseVector, (3,))])
@pytest.mark.parametrize("token, want", [("bit", "bool"), (np.float32, "float32"), ("i8", "int64"),
                                         (np.dtype("int16"), "int16"), ("single", "float32"), (int, "int32")])
def test_F133_class_constructors_take_every_dtype_token(cls, args, token, want):
    """3.3 C-9: the native constructors parsed dtype names with their own table:
    pc.DenseMatrix(2, dtype="bit") raised while pc.zeros accepted it."""
    assert str(cls(*args, dtype=token).dtype) == want


@pytest.mark.skipif(not _LONGDOUBLE_IS_WIDER, reason="np.longdouble is float64 here")
def test_F133_class_constructors_reject_unstored_dtypes():
    with pytest.raises(TypeError, match="unsupported dtype"):
        pc.DenseMatrix(2, dtype=np.longdouble)


@pytest.mark.parametrize("dtype", ["bool", "int8", "uint64", "float16", "float64", "complex_float16", "complex128"])
@pytest.mark.parametrize("storage", ["ram", "file"])
def test_zeros_needs_no_fill(dtype, storage):
    """pc.zeros relies on new storage being zero (it filled every byte again: 18 ms for
    4000 x 4000, NumPy 0). RAM is calloc'd; a new file is sized, not written."""
    previous = pc.get_memory_threshold()
    if storage == "file":
        pc.set_memory_threshold(1)
    try:
        for shape in ((70, 3), (5,)):
            z = pc.zeros(shape, dtype=dtype)
            assert not np.any(to_np(z))
    finally:
        pc.set_memory_threshold(previous)


# --- area 3.6 review (F-136) ---------------------------------------------------------------

@pytest.mark.parametrize("a, b, dtype", [([[2**31]], [[2**32]], "int64"), ([[2**62]], [[2]], "int64"),
                                         ([[-(2**62)]], [[2]], "int64")])
def test_F136_integer_matmul_overflow_raises(a, b, dtype):
    """C-1: products multiplied in unchecked int64 wrapped (2**31 * 2**32 gave -2**63)."""
    x, y = pc.matrix(np.array(a, dtype=dtype)), pc.matrix(np.array(b, dtype=dtype))
    # Past int64 a non-negative product of non-negative operands is uint64 (VERIFY 58).
    exact = int(a[0][0]) * int(b[0][0])
    if -(2**63) <= exact < 2**64:
        assert int(to_np(x @ y)[0, 0]) == exact
    else:
        with pytest.raises(OverflowError):
            x @ y
    d = pc.diag(np.array([a[0][0], 1], dtype=dtype))
    e = pc.diag(np.array([b[0][0], 1], dtype=dtype))
    if -(2**63) <= exact < 2**64:
        assert int(to_np(d @ e)[0, 0]) == exact
    else:
        with pytest.raises(OverflowError):
            d @ e


def test_F136_uint64_matmul_above_2_63_is_exact():
    """C-1: uint64 values >= 2**63 were read as negative and raised although the result fits."""
    x = pc.matrix(np.array([[2**63, 0], [0, 1]], dtype=np.uint64))
    y = pc.matrix(np.array([[1, 0], [0, 1]], dtype=np.uint64))
    assert int(to_np(x @ y)[0, 0]) == 2**63
    t = pc.TriangularMatrix(2, dtype="uint64", has_diagonal=True)
    t[0, 0], t[1, 1] = 2**63, 1
    u = pc.TriangularMatrix(2, dtype="uint64", has_diagonal=True)
    u[0, 0], u[1, 1] = 1, 1
    assert int(to_np(t @ u)[0, 0]) == 2**63


@pytest.mark.parametrize("op", ["det", "slogdet", "inv", "solve", "qr", "svd", "eigvalsh", "pinv"])
def test_F136_nan_input_gives_numpy_results_not_errors(op):
    """C-2: LAPACKE's NaN check rejected every factorisation of NaN input ("illegal argument")."""
    a = np.array([[1.0, np.nan], [np.nan, 2.0]])
    m = pc.matrix(a)
    fns = {"det": (pc.determinant, np.linalg.det), "slogdet": (pc.slogdet, np.linalg.slogdet),
           "inv": (pc.inv, np.linalg.inv), "solve": (lambda x: pc.solve(x, pc.matrix(np.eye(2))),
                                                        lambda x: np.linalg.solve(x, np.eye(2))),
           "qr": (lambda x: pc.qr(x)[1], lambda x: np.linalg.qr(x)[1]),
           "svd": (pc.svdvals if hasattr(pc, "svdvals") else (lambda x: pc.svd(x, compute_uv=False)),
                   lambda x: np.linalg.svd(x, compute_uv=False)),
           "eigvalsh": (pc.eigvalsh, np.linalg.eigvalsh), "pinv": (pc.pinv, np.linalg.pinv)}
    ours, theirs = fns[op]
    try:
        want = theirs(a)
    except np.linalg.LinAlgError:
        with pytest.raises((RuntimeError, ValueError)):
            ours(m)
        return
    got = ours(m)
    def arr(v):
        if isinstance(v, tuple):
            return np.concatenate([np.ravel(np.asarray(x, dtype=complex)) for x in v])
        return np.ravel(
            np.asarray(v if not hasattr(v, "shape") or isinstance(v, np.ndarray) else to_np(v), dtype=complex)
        )

    assert np.array_equal(np.isnan(arr(got)), np.isnan(arr(want)))


@pytest.mark.parametrize("op", ["cholesky", "eigh", "eigvalsh", "svd", "pinv"])
def test_F136_empty_matrices(op):
    """C-2: 0 x 0 input passed lda = 0, which LAPACK rejects."""
    f = getattr(pc, op)
    f(pc.matrix(np.zeros((0, 0))))  # must not raise


def test_F136_rectangular_identity_product():
    """C-3: IdentityMatrix(3, 2) @ IdentityMatrix(2, 3) returned the full 3 x 3 identity."""
    r = pc.IdentityMatrix(3, 2) @ pc.IdentityMatrix(2, 3)
    np.testing.assert_array_equal(to_np(r), np.eye(3, 2) @ np.eye(2, 3))
    np.testing.assert_array_equal(to_np(pc.IdentityMatrix(2, 3) @ pc.IdentityMatrix(3, 2)), np.eye(2))


def test_F136_real_factors_stay_real():
    """C-4: (1 + 0j) * (inf + 0j) is inf + nan j: `A * inf` of a real matrix got a complex
    factor; sum returned a complex number and det raised."""
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    m = pc.matrix(a) * np.inf
    assert m.dtype == "float64" and not isinstance(pc.sum(m), complex)
    np.testing.assert_array_equal(to_np(m), a * np.inf)
    s = pc.matrix(a) * 2.0 * np.inf
    assert complex(s.scalar).imag == 0.0


def test_F136_division_by_a_subnormal():
    """C-4: A / s was A * (1/s); 1/1e-310 overflows: [1e-10, 0] / 1e-310 gave [inf, nan]."""
    a = np.array([[1e-10, 0.0]])
    with np.errstate(over="ignore"):
        np.testing.assert_array_equal(to_np(pc.matrix(a) / 1e-310), a / 1e-310)
    np.testing.assert_array_equal(to_np(pc.matrix(a) / 4.0), a / 4.0)  # still an O(1) view


def test_F136_sum_of_a_scaled_view_scales_each_element():
    """C-5: the factor was applied after summing: sum([1e308, -1e308] * 10) gave 0, NumPy nan."""
    a = np.array([[1e308, -1e308]])
    with np.errstate(over="ignore", invalid="ignore"):
        want = np.sum(a * 10)
    got = pc.sum(pc.matrix(a) * 10.0)
    assert np.isnan(got) and np.isnan(want)
    b = np.arange(12.0).reshape(3, 4)
    assert pc.sum(pc.matrix(b) * 0.5) == pytest.approx(np.sum(b * 0.5))


def test_3_6_C6_integer_conj_sums_exactly():
    """Review 3.6 C-6: integer .conj() / .H views summed and traced in float."""
    a = np.array([[2**60 + 1, 1], [3, 2**60 + 1]], np.int64)
    A = pc.matrix(a)
    for v in (A.conj(), A.H):
        assert pc.sum(v) == int(a.sum()) and isinstance(pc.sum(v), int)
        assert pc.trace(v) == int(np.trace(a))


def test_3_6_C10_skew_eigen_entries_check_their_input():
    """Review 3.6 C-10: eigvals_skew read one triangle of any input (a symmetric matrix gave
    imaginary eigenvalues), complex input was dropped or failed inside, 0 x 0 raised."""
    rng = np.random.default_rng(0)
    s = rng.standard_normal((6, 6))
    sym = pc.matrix(s + s.T)
    with pytest.raises(ValueError, match="skew-symmetric"):
        pc.eigvals_skew(sym, 3)
    with pytest.raises(ValueError, match="skew-symmetric"):
        pc.eig_skew(sym, 2)
    k = s - s.T
    with pytest.raises(TypeError, match="real matrices only"):
        pc.eigvals_skew(pc.matrix(1j * k), 3)
    with pytest.raises(TypeError, match="real matrices only"):
        pc.eigvals_arnoldi(pc.matrix(1j * k), 2, 4)
    w = np.asarray(pc.eigvals_skew(pc.matrix(k), 6))
    want = np.linalg.eigvals(k)
    assert np.allclose(np.sort(np.abs(w.imag)), np.sort(np.abs(want.imag)))
    assert np.asarray(pc.eigvals_skew(pc.matrix(np.zeros((0, 0))), 1)).shape == (0,)
    w0, v0 = pc.eig_skew(pc.matrix(np.zeros((0, 0))), 1)
    assert np.asarray(w0).shape == (0,) and np.asarray(v0).shape == (0, 0)


def test_3_6_C11_materialize_keeps_signed_zeros():
    """Review 3.6 C-11: materialize added 0, and -0.0 + 0 is +0.0."""
    a = np.array([[-0.0, 1.0], [0.0, -2.0]])
    got = np.asarray(pc.materialize(-pc.matrix(a)))
    assert np.array_equal(np.signbit(got), np.signbit(-a))


def test_3_6_C13_bool_scalar_is_a_bool_operand():
    """Review 3.6 C-13: a Python bool / np.bool_ was an int, so B * True was int32 (NumPy bool)."""
    b = np.array([[True, False], [False, True]])
    B = pc.matrix(b)
    for s in (True, False, np.True_, np.False_):
        got = B * s
        assert got.dtype == "bool"
        assert np.array_equal(np.asarray(got), b * s)
        assert np.array_equal(np.asarray(s * B), b * s)
    assert np.array_equal(np.asarray(B.T * True), b.T)
    # Integer and float matrices keep their dtype, as in NumPy.
    i = pc.matrix(np.array([[1, 2]], np.int8))
    assert (i * True).dtype == "int8" and (i + np.True_).dtype == "int8"
    f = pc.matrix(np.array([[1.5]], np.float32))
    assert (f * True).dtype == "float32"


def test_singular_matrix_is_a_value_error():
    """NumPy raises LinAlgError (a ValueError) for a singular matrix; PyCauset raised RuntimeError."""
    z = pc.matrix(np.zeros((2, 2)))
    for f in (pc.inv, lambda m: pc.matrix_power(m, -1), lambda m: pc.solve(m, pc.matrix(np.ones((2, 1))))):
        with pytest.raises(ValueError, match="(?i)singular"):
            f(z)
    d = pc.DiagonalMatrix(2, dtype="float64")  # zero diagonal: the structure rule
    with pytest.raises(ValueError, match="singular"):
        pc.inv(d)
    with pytest.raises(np.linalg.LinAlgError):  # NumPy's own class
        pc.inv(z)
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        pc.cholesky(pc.matrix(-np.eye(2)))


def test_3_8_C2_printing_shows_view_values_once():
    """Review 3.8 C-2: str() multiplied each value by the view factor again, as a complex."""
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    A = pc.matrix(a)
    for got, want in ((A * 2, a * 2), (-A, -a), (A / 2, a / 2), (A.T * 2, a.T * 2),
                      (pc.matrix(np.array([[1, 2]], np.int8)) * 3, np.array([[3, 6]], np.int8))):
        assert str(got) == str(want)  # NumPy's print of the view's values
    assert "j" not in str(A * 2)


@pytest.mark.parametrize("make", [
    lambda **k: pc.zeros(3, **k), lambda **k: pc.ones((2, 3), **k), lambda **k: pc.empty((2, 2), **k),
    lambda **k: pc.vector([1.0, 2.0], **k), lambda **k: pc.vector(np.arange(3.0), **k),
    lambda **k: pc.matrix(np.ones((2, 2)), **k),
])
def test_3_8_C3_constructors_reject_bad_dtypes_and_keywords(make):
    """Review 3.8 C-3: vector / zeros / ones / empty ignored a bad dtype (float64) and unknown
    keywords, and storage= for NumPy vector input."""
    with pytest.raises(TypeError, match="dtype"):
        make(dtype="junk")
    if _LONGDOUBLE_IS_WIDER:
        with pytest.raises(TypeError, match="dtype"):
            make(dtype=np.longdouble)
    with pytest.raises(TypeError, match="unexpected keyword"):
        make(foo=1)
    with pytest.raises(ValueError, match="storage"):
        make(storage="tape")
    assert make(storage="disk").backing_file != ":memory:"
    assert make(storage="ram").backing_file == ":memory:"
    assert make(max_in_ram_bytes=0).backing_file != ":memory:"


def test_3_8_C3_vector_keeps_the_matrix_rules():
    assert pc.vector([1, 2]).dtype == "int32"
    assert pc.vector([True, False]).dtype == "bool"
    assert pc.vector([1 + 2j]).dtype == "complex_float64"
    assert pc.vector([np.float32(1.5)]).dtype == "float32"
    v = pc.vector([1 + 2j, 3], dtype="complex_float16")
    assert v.dtype == "complex_float16" and np.allclose(np.asarray(v), [1 + 2j, 3])
    np.testing.assert_array_equal(np.asarray(pc.vector(np.arange(4), dtype="float32")), np.arange(4.0))


@pytest.mark.parametrize("n", [1, 5, 63, 64, 65, 130])
def test_3_4_C1_bit_dot_ignores_padding_bits(n):
    """Review 3.4 C-1: the bit dot counted the bits past n in the last word (~u sets them)."""
    u = pc.vector(np.zeros(n, bool))
    assert pc.dot(~u, ~u) == n and (~u) @ (~u) == n


def _degenerate_skew():
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    j = np.array([[0.0, 1.0], [-1.0, 0.0]])
    blocks = np.zeros((6, 6))
    blocks[0:2, 0:2], blocks[2:4, 2:4], blocks[4:6, 4:6] = j, j, 2 * j
    a = q @ blocks @ q.T
    return (a - a.T) / 2  # exactly skew in floating point


def test_3_4_C3_eig_skew_vectors_are_orthonormal_and_orders_agree():
    """Review 3.4 C-3: eig_skew used ?geev, whose eigenvectors are not orthogonal within a
    repeated eigenvalue (V^H V - I up to 0.2), and its order differed from eigvals_skew's."""
    a = _degenerate_skew()
    w, v = pc.eig_skew(pc.matrix(a), 6)
    w, v = np.asarray(w), np.asarray(v)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(a @ v, v * w, atol=1e-12)
    np.testing.assert_allclose(w, np.asarray(pc.eigvals_skew(pc.matrix(a), 6)), atol=1e-12)  # same order
    np.testing.assert_allclose(w.imag, [2, -2, 1, 1, -1, -1], atol=1e-12)  # +i first per cluster
    # The Sorkin-Johnston W from the positive part, against numpy's Hermitian solver.
    pos = w.imag > 0
    W = (v[:, pos] * w.imag[pos]) @ v[:, pos].conj().T
    mu, u = np.linalg.eigh(1j * a)
    Wn = (u[:, mu > 0] * mu[mu > 0]) @ u[:, mu > 0].conj().T
    np.testing.assert_allclose(W, Wn.conj(), atol=1e-12)


def test_3_4_C4_compute_k_views_and_singular_a():
    """Review 3.4 C-4: compute_k(C.T) returned K of C, and a = 0 gave inf / nan."""
    rng = np.random.default_rng(1)
    c = np.triu(rng.random((6, 6)) < 0.5, 1)
    C = pc.causal_matrix(c)
    for m, arr in ((C, c), (C.T, c.T)):
        want = arr @ np.linalg.inv(2.0 * np.eye(6) + arr)
        np.testing.assert_allclose(np.asarray(pc.compute_k(m, 2.0)), want, atol=1e-12)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        pc.compute_k(C, 0.0)
    with pytest.raises(TypeError, match="causal matrix"):
        pc.compute_k(pc.matrix(np.eye(3)), 1.0)


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="POSIX fork")
def test_3_4_C2_parallel_kernels_run_after_fork():
    """Review 3.4 C-2: a forked child inherited the pool without its threads, so the first
    parallel kernel waited forever (multiprocessing's fork start method)."""
    import os
    import signal

    big = pc.matrix(np.ones((1024, 1024)))
    _ = big + big  # the parent's pool exists
    pid = os.fork()
    if pid == 0:  # child: a hang ends in SIGALRM, an error in exit status 2
        signal.alarm(20)
        try:
            ok = float(np.asarray(big + big)[3, 4]) == 2.0
            u = pc.vector(np.ones(5000, bool))
            ok = ok and pc.dot(u, u) == 5000
            os._exit(0 if ok else 1)
        except BaseException:
            os._exit(2)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status


def test_3_8_C7_invert_is_numpys_invert():
    """Review 3.8 C-7: pc.invert was the matrix inverse; NumPy's invert is element-wise NOT."""
    for a in (np.array([[1, 2], [3, 5]], np.int8), np.array([[True, False]])):
        np.testing.assert_array_equal(np.asarray(pc.invert(pc.matrix(a))), np.invert(a))
    m = np.array([[4.0, 7.0], [2.0, 6.0]])
    np.testing.assert_allclose(np.asarray(pc.inv(pc.matrix(m))), np.linalg.inv(m))
    assert not hasattr(pc.matrix(m), "inverse") and not hasattr(pc.matrix(m), "invert")


@pytest.mark.parametrize("name", ["add", "subtract", "multiply", "divide"])
def test_3_8_C4_function_forms_compute_in_the_engine(name):
    """Review 3.8 C-4: pc.divide(ndarray, ndarray) computed in NumPy and returned an ndarray."""
    a = np.arange(1.0, 7.0).reshape(2, 3)
    b = np.full((2, 3), 2.0)
    for x, y in ((a, b), (pc.matrix(a), b), (a, pc.matrix(b)), (a, 2.0), (a.tolist(), b)):
        got = getattr(pc, name)(x, y)
        assert isinstance(got, pc.MatrixBase)
        np.testing.assert_allclose(np.asarray(got), getattr(np, name)(np.asarray(x), np.asarray(y)))
    with pytest.raises(TypeError, match="at least one operand"):
        getattr(pc, name)(2, 3)


def test_3_8_C4_bitwise_forms_compute_in_the_engine():
    b = np.array([[True, False], [True, True]])
    for f, g in ((pc.bitwise_and, np.bitwise_and), (pc.bitwise_or, np.bitwise_or), (pc.bitwise_xor, np.bitwise_xor)):
        got = f(b, ~b)
        assert isinstance(got, pc.MatrixBase)
        np.testing.assert_array_equal(np.asarray(got), g(b, ~b))
    assert isinstance(pc.bitwise_not(b), pc.MatrixBase)
    assert isinstance(pc.invert(b), pc.MatrixBase)


def _exports():
    from pycauset._internal import export_guard

    return export_guard.export_count


def test_3_8_C4_structured_constructors_do_not_export_pycauset_input():
    """Review 3.8 C-4: pc.symmetric / antisymmetric / hermitian / diagonal / causal_matrix of a
    PyCauset matrix exported it to NumPy (one export each; above set_export_max_bytes they raised)."""
    s = np.array([[1.0, 2.0, 3.0], [2.0, 5.0, 6.0], [3.0, 6.0, 9.0]])
    k = np.array([[0.0, 2.0, -1.0], [-2.0, 0.0, 4.0], [1.0, -4.0, 0.0]])
    h = np.array([[1.0, 2 + 1j], [2 - 1j, 3.0]])
    c = np.triu(np.ones((4, 4), dtype=bool), 1)
    cases = [
        (pc.symmetric, s), (pc.antisymmetric, k), (pc.hermitian, h), (pc.hermitian, s),
        (pc.diag, s), (pc.diagonal, s), (pc.causal_matrix, c), (pc.causal_matrix, c.astype(np.int32)),
    ]
    inputs = [(f, pc.matrix(x), x) for f, x in cases] + [
        (pc.diag, pc.vector(np.arange(1.0, 5.0)), np.arange(1.0, 5.0))
    ]
    for f, x, ref in inputs:
        before = _exports()
        got = f(x)
        assert _exports() == before, f.__name__
        want = f(ref)  # the same values from NumPy input
        assert type(got) is type(want) and got.dtype == want.dtype
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_3_8_C4_structured_constructors_validate_in_the_engine():
    m = pc.matrix(np.array([[1.0, 2.0], [2.0 + 1e-6, 1.0]]))
    assert isinstance(pc.symmetric(m), pc.SymmetricMatrix)  # within NumPy's default tolerance
    with pytest.raises(ValueError, match="within tolerance"):
        pc.symmetric(m, rtol=0, atol=0)
    with pytest.raises(ValueError, match="exactly"):
        pc.symmetric(pc.matrix(np.array([[1, 2], [3, 1]], dtype=np.int16)))
    with pytest.raises(ValueError, match="non-zero diagonal"):
        pc.antisymmetric(np.array([[1, 2], [-2, 0]], dtype=np.int8))
    # -128 has no negative in int8: the class cannot hold it (NumPy's -A wraps to -128)
    with pytest.raises(OverflowError, match="negative of this value"):
        pc.antisymmetric(np.array([[0, -128], [-128, 0]], dtype=np.int8))
    for dt in (np.uint8, np.bool_):
        with pytest.raises(ValueError, match="signed dtype"):
            pc.antisymmetric(np.zeros((2, 2), dtype=dt))
    with pytest.raises(ValueError, match="not Hermitian"):
        pc.hermitian(np.array([[1.0, 2j], [2j, 1.0]]))
    with pytest.raises(ValueError, match="not symmetric"):
        pc.symmetric(np.array([[1.0, np.nan], [2.0, 1.0]]))  # NaN is close only to NaN (VERIFY 129)
    np.testing.assert_array_equal(np.asarray(pc.symmetric(np.array([[1.0, np.inf], [np.inf, 1.0]]))),
                                  np.array([[1.0, np.inf], [np.inf, 1.0]]))
    # views: the transpose of a non-symmetric matrix, a scaled view
    t = pc.matrix(np.array([[1.0, 2.0], [2.0, 3.0]])) * 2
    np.testing.assert_array_equal(np.asarray(pc.symmetric(t)), [[2.0, 4.0], [4.0, 6.0]])
    with pytest.raises(ValueError, match="square"):
        pc.symmetric(pc.matrix(np.ones((2, 3))))


def test_3_8_C4_pack_as_rows_match_the_elements():
    """pack_as copies whole stored rows (memcpy, bit rows shifted); same values as before."""
    rng = np.random.default_rng(4)
    for n in (1, 2, 63, 64, 65, 130):
        b = np.triu(rng.random((n, n)) < 0.5, 1)
        c = pc.causal_matrix(b) if n > 1 else pc.causal_matrix(np.zeros((1, 1), dtype=bool))
        np.testing.assert_array_equal(np.asarray(c), np.triu(b, 1) if n > 1 else np.zeros((1, 1), bool))
        x = rng.standard_normal((n, n)).astype(np.float32)
        for structure, ref in (("triangular", np.triu(x, 1)), ("symmetric", np.triu(x) + np.triu(x, 1).T)):
            got = pc._native._pack_as(pc.matrix(x), structure)
            np.testing.assert_array_equal(np.asarray(got), ref)
        got = pc._native._pack_as(pc.matrix(x), "triangular", True)
        np.testing.assert_array_equal(np.asarray(got), np.triu(x))
        got = pc._native._pack_as(pc.matrix(x).T, "triangular", True)  # a view: written out first
        np.testing.assert_array_equal(np.asarray(got), np.triu(x.T))


def test_3_8_C4_diagonal_of_a_vector_builds_no_square_array():
    """Review 3.8 C-4: pc.diag(1-D) built an n x n NumPy array (122 MiB for n = 4000)."""
    import tracemalloc

    v = np.arange(1.0, 4001.0)
    tracemalloc.start()
    d = pc.diag(v)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1 << 20
    assert isinstance(d, pc.DiagonalMatrix) and d.shape == (4000, 4000)
    assert d[3999, 3999] == 4000.0 and d[0, 1] == 0.0
    assert pc.diag([1, 2, 3]).dtype == "int32"  # Python ints are int32 (F-103)
    assert pc.diag(pc.vector([1 + 2j, 3j])).dtype == "complex_float64"


@pytest.mark.timed
def test_3_8_C4_causal_matrix_of_data_is_packed_in_the_engine():
    """Review 3.8 C-4: pc.causal_matrix(1500 x 1500) set each bit from Python (154 ms)."""
    import time

    rng = np.random.default_rng(0)
    b = np.triu(rng.random((1500, 1500)) < 0.5, 1)
    t = time.perf_counter()
    c = pc.causal_matrix(b)
    elapsed = time.perf_counter() - t
    np.testing.assert_array_equal(np.asarray(c), np.triu(b, 1))
    assert elapsed < 0.05, elapsed
    with pytest.raises(TypeError, match="keyword"):
        pc.causal_matrix(b, storage="disk")
    with pytest.warns(pc.PyCausetDTypeWarning, match="non-binary"):
        c2 = pc.causal_matrix(np.array([[0, 2], [0, 0]]))
    assert c2[0, 1]
    with pytest.warns(pc.PyCausetWarning, match="lower triangle"):
        pc.causal_matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))
    with pytest.raises(ValueError, match="square 2-D"):
        pc.causal_matrix(np.zeros((2, 3)))


def test_3_6_C16_one_normaliser():
    """Review 3.6 C-16: materialize / write_out / cast_to / to_dense were four bodies of one
    conversion (now `convert(a, dt, Keep)` + `write_out`). The behaviours they had stay."""
    s = pc.symmetric(np.array([[1, 2], [2, 3]], dtype=np.int16)) * 2
    m = pc.materialize(s)  # keeps the structure, folds the factor
    assert isinstance(m, pc.SymmetricMatrix) and m.dtype == "int16" and m.scalar == 1
    np.testing.assert_array_equal(np.asarray(m), [[2, 4], [4, 6]])
    t = pc._native._cast(pc.matrix(np.array([[1, 2], [3, 4]], dtype=np.int8)).T, "float16")  # half: dense
    np.testing.assert_array_equal(np.asarray(t), np.array([[1, 3], [2, 4]], dtype=np.float16))
    with pytest.raises(ValueError, match="no cast to bool"):
        pc._native._cast(pc.matrix(np.ones((2, 2))), "bool")
    b = np.array([True, False, True])
    np.testing.assert_array_equal(np.asarray(pc.outer(b, b)), np.outer(b, b))  # bool rows stay bits


def test_3_6_C16_closure_values_use_the_view_rule():
    """BitClosureMatrix had a private copy of the integer view rule (value())."""
    c = pc.causal_matrix(np.triu(np.ones((4, 4), dtype=bool), 1))
    k = c - c.T
    ref = np.triu(np.ones((4, 4), np.int32), 1)
    ref = ref - ref.T
    for got, want in ((k, ref), (-k, -ref), (k.T, ref.T), (c + c.T, np.abs(ref))):
        np.testing.assert_array_equal(np.asarray(got), want)
        assert got[0, 1] == want[0, 1] and got[1, 0] == want[1, 0]


def test_3_4_C5_elementwise_ops_release_the_gil_on_large_operands():
    """Review 3.4 C-5 rest: element-wise ops, scalar ops and sums held the GIL. They release it
    from 2**14 elements on; concurrent calls on shared inputs give the serial results."""
    import threading

    rng = np.random.default_rng(1)
    A = pc.matrix(rng.random((300, 300)))
    B = pc.matrix(rng.random((300, 300)))
    v = pc.vector(rng.random(40000))
    small = pc.matrix(rng.random((4, 4)))
    jobs = {
        "add": lambda: np.asarray(A + B), "sub": lambda: np.asarray(A - B), "mul": lambda: np.asarray(A * B),
        "div": lambda: np.asarray(A / B), "scalar": lambda: np.asarray(A * 3.0), "sum": lambda: pc.sum(A),
        "vadd": lambda: np.asarray(v + v), "vscalar": lambda: np.asarray(v * 2.0), "vsum": lambda: pc.sum(v),
        "small": lambda: np.asarray(small + small),
    }
    serial = {k: f() for k, f in jobs.items()}
    errors: list = []
    out: dict = {}

    def run(k):
        try:
            for _ in range(5):
                out.setdefault(k, []).append(jobs[k]())
        except Exception as e:  # pragma: no cover - reported below
            errors.append((k, e))

    threads = [threading.Thread(target=run, args=(k,)) for k in jobs for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors and not any(t.is_alive() for t in threads)
    for k, rs in out.items():
        for r in rs:
            np.testing.assert_array_equal(r, serial[k], err_msg=k)

    big = pc.matrix(rng.random((3000, 3000)))
    done, ticks = threading.Event(), [0]
    t = threading.Thread(target=lambda: ([big + big for _ in range(3)], done.set()))
    t.start()
    while not done.is_set():
        ticks[0] += 1
    t.join()
    assert ticks[0] > 1000


def test_3_4_C16_int_matmul_work_buffers_and_small_arnoldi():
    """Review 3.4 C-16: the int-via-dgemm product kept its work buffers on the heap (now storage)
    and eigvals_arnoldi's dense path read each element virtually; same values."""
    rng = np.random.default_rng(2)
    a = rng.integers(-5, 6, (70, 50), dtype=np.int16)
    b = rng.integers(-5, 6, (50, 60), dtype=np.int16)
    got = pc.matrix(a) @ pc.matrix(b)
    assert "int_via_dgemm" in pc._debug_last_kernel_trace()
    np.testing.assert_array_equal(np.asarray(got), a @ b)
    s = pc.symmetric(np.array([[2.0, 1.0], [1.0, 3.0]])) * 2  # n <= 2: the dense path, a view
    np.testing.assert_allclose(sorted(np.asarray(pc.eigvals_arnoldi(s, 2, 4)).real),
                               sorted(np.linalg.eigvalsh(2 * np.array([[2.0, 1.0], [1.0, 3.0]]))))


def test_3_2_C10_antisymmetric_diagonal_is_plus_zero_documented():
    """Review 3.2 C-10 (decided, session 10: documented, not changed): A.T and -A share one
    representation (factor -1), so the diagonal is +0.0 for both; NumPy's -a has -0.0. Every
    other value matches NumPy."""
    k = np.array([[0.0, 2.0, -1.0], [-2.0, 0.0, 4.0], [1.0, -4.0, 0.0]])
    A = pc.antisymmetric(k)
    for got, want in ((A, k), (A.T, k.T), (-A, -k), (A * -1.0, k * -1.0)):
        g = np.asarray(got)
        np.testing.assert_array_equal(g, want)
        assert not np.signbit(np.diag(g)).any()
        assert got[1, 1] == 0.0 and not np.signbit(got[1, 1])


def test_6_6_import_writes_every_element_without_zeroing():
    """PLAN 6.6: pc.matrix(ndarray) no longer zeroes its storage before the copy (0.8x NumPy's
    copy at 1024^2, now ~2x). Storage reused from freed results must never show through, for
    every dtype and layout; bool keeps zeroed storage (packed rows may leave stride padding)."""
    rng = np.random.default_rng(3)
    for _ in range(3):  # leave garbage in the allocator's free blocks
        junk = [pc.matrix(np.full((300, 300), 7.0)) for _ in range(4)]
        del junk
    for dt in (np.float64, np.float32, np.int8, np.uint16, np.int64, np.complex128, np.float16):
        a = (rng.standard_normal((300, 300)) * 50).astype(dt)
        for x in (a, a.T, a[::2, ::3], np.asfortranarray(a)):
            np.testing.assert_array_equal(np.asarray(pc.matrix(x)), x)
        v = a[0]
        np.testing.assert_array_equal(np.asarray(pc.vector(v)), v)
    b = rng.random((5, 70)) < 0.5
    m = pc.matrix(b)
    assert pc.sum(m) == b.sum() and int(pc.sum(m @ m.T)) == int((b.astype(int) @ b.T.astype(int)).sum())


def test_6_6_large_ram_objects_ask_for_huge_pages():
    """PLAN 6.6: RAM objects of 32 MiB and more (a fresh mapping each time) are marked
    MADV_HUGEPAGE, as NumPy marks its arrays: writing one faults per 2 MiB, not per 4 KiB."""
    import sys
    from pathlib import Path

    thp = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    if not sys.platform.startswith("linux") or not thp.exists() or "[never]" in thp.read_text():
        pytest.skip("no transparent huge pages here")

    def huge_kb():
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            if line.startswith("AnonHugePages:"):
                return int(line.split()[1])
        return 0

    before = huge_kb()
    m = pc.ones((4096, 4096))  # 128 MiB, written by PyCauset (no NumPy array involved)
    after = huge_kb()
    assert m[4095, 4095] == 1.0
    assert after - before >= 32 * 1024, (before, after)


def test_3_4_C6_blas_threads_follow_the_budget():
    """Review 3.4 C-6: every float64 GEMM raised OpenBLAS to all hardware threads, even with
    OPENBLAS_NUM_THREADS=1, and set_num_threads did not reach BLAS. (The engine's OpenBLAS is
    scipy-openblas64 since PLAN 6.0: its thread count is read through that library.)"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import ctypes, numpy as np, pycauset as pc\n"
        "blas = ctypes.CDLL(pc._native._blas_info()['path'])\n"
        "get = blas.scipy_openblas_get_num_threads64_\n"
        "a = pc.matrix(np.ones((300, 300)))\n"
        "_ = a @ a\n"
        "first = get()\n"
        "pc.set_num_threads(2)\n"
        "_ = a @ a\n"
        "print(first, get(), pc.get_num_threads())\n"
    )
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(Path(pc.__file__).parent.parent)}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True
    ).stdout.split()
    assert out == ["1", "2", "2"]


def test_6_0_blas_is_the_pinned_scipy_openblas64():
    """PLAN 6.0: the engine computes with scipy-openblas64 (the prebuilt OpenBLAS NumPy and SciPy
    are built from), pinned in pyproject.toml: ILP64 (no 2^31 limits) and symbols renamed
    `scipy_<name>64_`, so it cannot clash with NumPy's own copy. It replaced a source build of
    OpenBLAS that failed where GitHub downloads are blocked."""
    import re
    from pathlib import Path

    info = pc._native._blas_info()
    assert "scipy_openblas64_" in Path(info["path"]).name
    assert "USE64BITINT" in info["config"]
    pyproject = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()
    pinned = re.search(r'"scipy-openblas64==([0-9.]+)"', pyproject).group(1)
    assert info["config"].split()[1] == pinned, (info, pinned)  # e.g. "OpenBLAS 0.3.34.481.3  USE64BITINT ..."
    # Its results are NumPy's (same OpenBLAS version and kernels) on a product and a solve.
    rng = np.random.default_rng(0)
    a, b = rng.random((150, 150)) + 150 * np.eye(150), rng.random((150, 3))
    np.testing.assert_allclose(np.asarray(pc.matrix(a) @ pc.matrix(b)), a @ b, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(pc.solve(pc.matrix(a), pc.matrix(b))), np.linalg.solve(a, b), rtol=1e-12)


def test_6_2_blas_thread_count_is_set_once():
    """PLAN 6.2 / F-014: a float64 GEMM raised OpenBLAS's process-wide thread count around each
    call and LAPACK defaulted to 8 threads; with the GIL released, another Python thread could be
    inside OpenBLAS while the count changed, which OpenBLAS does not support. The count is the
    budget now, for every call (capped at the physical cores, VERIFY 59), and
    only set_num_threads changes it."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import ctypes, threading, numpy as np, pycauset as pc\n"
        "get = ctypes.CDLL(pc._native._blas_info()['path']).scipy_openblas_get_num_threads64_\n"
        "seen = set()\n"
        "x = np.random.default_rng(0).random((400, 400))\n"
        "a, f = pc.matrix(x), pc.matrix(x.astype(np.float32))\n"
        "def work():\n"
        "    for _ in range(5):\n"
        "        a @ a; pc.inv(a); f @ f\n"
        "        seen.add(get())\n"
        "ts = [threading.Thread(target=work) for _ in range(4)]\n"
        "[t.start() for t in ts]\n"
        "while any(t.is_alive() for t in ts): seen.add(get())\n"
        "want = pc._native._blas_threads()\n"
        "print(sorted(seen) == [want], get() == want)\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    env["PYTHONPATH"] = str(Path(pc.__file__).parent.parent)
    out = subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)
    assert out.stdout.split() == ["True", "True"], out.stdout + out.stderr


def test_6_2_no_openmp_runtime():
    """PLAN 6.2 / F-014: OpenMP was a fourth thread pool (through Eigen's internal parallelism;
    our code has no `omp parallel`), outside the thread budget. The engine links no OpenMP runtime
    and Eigen runs single-threaded; `omp simd` loops vectorise through -fopenmp-simd."""
    import subprocess
    import sys
    from pathlib import Path

    if not sys.platform.startswith("linux"):
        pytest.skip("reads /proc/self/maps")
    code = (
        "import numpy as np, pycauset as pc\n"
        "a = pc.symmetric(np.eye(50) + 0.01)\n"
        "pc.eigvals_arnoldi(a, 3, 10); pc.eigvalsh(a); a + a; pc.sum(a)\n"
        "print(any('libgomp' in l or 'libomp' in l for l in open('/proc/self/maps')))\n"
    )
    import os

    env = {**os.environ, "PYTHONPATH": str(Path(pc.__file__).parent.parent)}
    out = subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)
    assert out.stdout.split() == ["False"], out.stdout + out.stderr


def test_4_1e_complex_float16_is_one_generic_class(tmp_path):
    """PLAN 4.1e: dense complex_float16 had hand-written classes with split real / imaginary
    float16 planes; it is DenseMatrix<complex_half> / DenseVector<complex_half> now, interleaved
    like every structured complex_float16 class. Same values everywhere."""
    rng = np.random.default_rng(5)
    a = (rng.standard_normal((7, 5)) + 1j * rng.standard_normal((7, 5))).astype(np.complex64)
    q = a.real.astype(np.float16).astype(np.float32) + 1j * a.imag.astype(np.float16).astype(np.float32)
    m = pc.matrix(a, dtype="complex_float16")
    assert type(m) is pc.DenseMatrix and m.dtype == "complex_float16"
    assert pc._native._storage_bytes(m) == 7 * 5 * 4  # interleaved float16 pairs
    np.testing.assert_array_equal(np.asarray(m), q)  # exported as complex64, exactly
    np.testing.assert_array_equal(np.asarray(m.T), q.T)
    np.testing.assert_array_equal(np.asarray(m * 2), (q * 2).astype(np.complex64))
    s = m + m  # element-wise, rounded once to complex32
    np.testing.assert_array_equal(np.asarray(s), (q + q).astype(np.complex64))
    v = pc.vector(a[0], dtype="complex_float16")
    np.testing.assert_array_equal(np.asarray(v), q[0])
    v[1] = 3 - 2j
    assert complex(v[1]) == 3 - 2j
    w = m * 1j  # a view; a write folds it and keeps the imaginary parts
    w[0, 0] = 1 + 1j
    assert complex(w[0, 0]) == 1 + 1j and complex(w[1, 1]) == complex(q[1, 1] * 1j)
    h = np.array([[1, 2 + 1j], [2 - 1j, 3]], dtype=np.complex64)
    herm = pc.hermitian(pc.matrix(h, dtype="complex_float16"))  # pack_as row copy
    assert herm.dtype == "complex_float16"
    np.testing.assert_array_equal(np.asarray(herm), h)
    # windows of structured complex_float16 matrices (a gather copy) keep their imaginary parts
    t = pc._native._pack_as(pc.matrix(a[:5, :5], dtype="complex_float16"), "triangular", True)
    np.testing.assert_array_equal(np.asarray(t[1:3, 0:4]), np.triu(q[:5, :5])[1:3, 0:4])
    u = pc.UnitVector(3, 1, dtype="complex_float16") * (2 + 1j)
    np.testing.assert_array_equal(np.asarray(u + u), np.array([0, 4 + 2j, 0], dtype=np.complex64))
    path = tmp_path / "c16.pycauset"
    pc.save(m, path)
    np.testing.assert_array_equal(np.asarray(pc.load(path)), q)


@pytest.mark.timed
def test_F142_complex_float16_import_is_one_engine_conversion():
    """F-142: pc.matrix(complex64 ndarray, dtype="complex_float16") set each element from Python
    (0.8 s for 1024^2); it imports as complex64 and converts once in the engine now, same values."""
    import time

    rng = np.random.default_rng(6)
    a = (rng.standard_normal((1024, 1024)) + 1j * rng.standard_normal((1024, 1024))).astype(np.complex64)
    t = time.perf_counter()
    m = pc.matrix(a, dtype="complex_float16")
    assert time.perf_counter() - t < 0.2
    ref = np.asarray(pc._native._cast(pc.matrix(a), "complex_float16"))
    np.testing.assert_array_equal(np.asarray(m), ref)
    v = pc.vector(a[3], dtype="complex_float16")
    np.testing.assert_array_equal(np.asarray(v), ref[3])
    v[0] = 1 + 2j
    assert complex(v[0]) == 1 + 2j and v.size == 1024
    w = pc.vector(a[3].astype(np.complex128), dtype="complex_float16")  # complex128 input too
    np.testing.assert_array_equal(np.asarray(w), ref[3])


def test_L1_integer_scale_views_on_diagonals_and_vectors(tmp_path):
    """PLAN L1: integer `k * A` was a view for dense / triangular / symmetric storage but a copy
    for diagonal matrices and integer (and complex_float16) vectors. Now a view everywhere (where
    the values fit the dtype: value bounds, PLAN F1.4a; int8 * 100 of these values widens)."""
    V = pc._native._storage_version
    lazy = pc._native._get_lazy()  # PYCAUSET_LAZY=0 copies; the values are checked either way
    d = np.array([1, -2, 3, 40], dtype=np.int8)
    D = pc.diag(d)
    D3 = D * 3
    assert (V(D3) == V(D)) == lazy and D3.dtype == "int8"
    ref = np.diag(d).astype(np.int64) * 3
    np.testing.assert_array_equal(np.asarray(D3), ref)
    assert D3[3, 3] == ref[3, 3]
    np.testing.assert_array_equal(np.asarray(D3 + D), ref + np.diag(d))  # int16: 160 leaves int8
    ones = np.ones((4, 4), np.int8)
    np.testing.assert_array_equal(np.asarray(D3 @ pc.matrix(ones)), ref @ ones)
    assert pc.sum(D3) == ref.sum()
    assert (D * 100).dtype == "int16" and pc.sum(D * 100) == int(np.diag(d).astype(np.int64).sum() * 100)
    v = pc.vector(d)
    v3 = v * 3
    assert (V(v3) == V(v)) == lazy and v3.dtype == "int8"
    np.testing.assert_array_equal(np.asarray(v3), d.astype(np.int64) * 3)
    assert v3[3] == 120
    np.testing.assert_array_equal(np.asarray(v3[[0, 3]]), [3, 120])  # a gather
    np.testing.assert_array_equal(np.asarray(v3[1:3]), [-6, 9])
    u = pc.vector(np.array([1, -2, 3], np.int8)) * 3  # an integer view in a product that fits int8
    assert int(np.asarray(pc.dot(u, pc.vector(np.ones(3, np.int8))))) == 6
    assert pc.dot(v3, v) == 3 + 12 + 27 + 4800  # exact in a wider dtype (NumPy wraps; PLAN F1.4c)
    assert pc.norm(v3) == pytest.approx(np.linalg.norm(d.astype(float) * 3))
    np.testing.assert_array_equal(np.asarray(-v), -d)
    w = v * 3
    w[0] = 7  # a write folds the factor into fresh storage; v is unchanged
    np.testing.assert_array_equal(np.asarray(w), [7, -6, 9, 120])
    np.testing.assert_array_equal(np.asarray(v), d)
    c = pc.vector(np.array([1 + 1j, 2], np.complex64), dtype="complex_float16")
    assert V(c * 2) == V(c)  # float / complex factors are views in both modes
    np.testing.assert_array_equal(np.asarray(c * 2), np.array([2 + 2j, 4], np.complex64))
    pc.save(D3, tmp_path / "d.pycauset")
    np.testing.assert_array_equal(np.asarray(pc.load(tmp_path / "d.pycauset")), ref)


def test_bitwise_ops_of_causal_matrices_stay_triangular():
    """Session 10: C & D, C | D, C ^ D (and C * D, the bool product) of two causal matrices were
    written out dense (twice the memory); they are the same packed triangle now."""
    rng = np.random.default_rng(8)
    ops = {"&": (lambda x, y: x & y, np.bitwise_and), "|": (lambda x, y: x | y, np.bitwise_or),
           "^": (lambda x, y: x ^ y, np.bitwise_xor), "*": (lambda x, y: x * y, np.logical_and)}
    for n in (1, 2, 63, 64, 65, 130):
        for diag in (False, True):
            k = 0 if diag else 1
            a = np.triu(rng.random((n, n)) < 0.5, k)
            b = np.triu(rng.random((n, n)) < 0.5, k)
            A = pc._native._pack_as(pc.matrix(a), "triangular", diag)
            B = pc._native._pack_as(pc.matrix(b), "triangular", diag)
            for name, (f, g) in ops.items():
                for x, y, xa, ya in ((A, B, a, b), (A.T, B.T, a.T, b.T)):
                    r = f(x, y)
                    assert type(r) is pc.TriangularMatrix and r.dtype == "bool", (n, diag, name)
                    np.testing.assert_array_equal(np.asarray(r), g(xa, ya), err_msg=f"{n} {diag} {name}")
    c = pc.causal_matrix(np.triu(rng.random((9, 9)) < 0.5, 1))
    mixed = c & c.T  # an upper and a lower triangle: no shared layout, computed dense
    np.testing.assert_array_equal(np.asarray(mixed), np.asarray(c) & np.asarray(c).T)


def test_diagonal_times_triangular_is_triangular():
    """Session 10: D @ T and T @ D (D diagonal, T triangular or causal) were dense products;
    they are the triangle of T's orientation and diagonal flag, with NumPy's values and dtype."""
    rng = np.random.default_rng(9)
    n = 7
    for dt in (np.int8, np.int32, np.float32, np.float64, np.complex128):
        d = (rng.integers(-3, 4, n)).astype(dt)
        D = pc.diag(d)
        for hd in (True, False):
            t = np.triu(rng.integers(-3, 4, (n, n)), 0 if hd else 1).astype(dt)
            T = pc._native._pack_as(pc.matrix(t), "triangular", hd)
            nd = np.diag(d)
            for x, y, xa, ya in ((D, T, nd, t), (T, D, t, nd), (D, T.T, nd, t.T), (T.T, D, t.T, nd)):
                r = x @ y
                ref = xa @ ya
                assert type(r) is pc.TriangularMatrix, (dt, hd)
                assert np.asarray(r).dtype == ref.dtype
                np.testing.assert_array_equal(np.asarray(r), ref)
    c = pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1))
    dd = pc.diag(np.arange(1, n + 1, dtype=np.int32))
    r = dd @ c
    assert type(r) is pc.TriangularMatrix and r.dtype == "int32"
    np.testing.assert_array_equal(np.asarray(r), np.diag(np.arange(1, n + 1)) @ np.asarray(c).astype(np.int32))
    big = pc.diag(np.full(n, 100, np.int8))
    tt = pc._native._pack_as(pc.matrix(np.triu(np.full((n, n), 100, np.int8))), "triangular", True)
    r = big @ tt  # entries leave int8 (value bounds; NumPy wraps): the bound 7 x 100 x 100 is int32
    assert type(r) is pc.TriangularMatrix and r.dtype == "int32"
    np.testing.assert_array_equal(np.asarray(r), np.diag(np.full(n, 100)) @ np.triu(np.full((n, n), 100)))


def test_N7_complex_structured_results():
    """Review N.7 (session 10): element-wise results of structured complex operands were always
    dense, and with a view operand (conj, a scale) some raised "Unsupported result type in
    binary_op_impl"; complex multiples of causal / triangular matrices were dense too. They keep
    the structure their zero pattern or symmetry implies now, with NumPy's values."""
    rng = np.random.default_rng(10)
    n = 6
    z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    up = np.triu(z)
    T = pc._native._pack_as(pc.matrix(up), "triangular", True)
    S = pc._native._pack_as(pc.matrix(z + z.T), "symmetric")
    D = pc.diag(pc.diagonal(pc.matrix(np.diag(np.diag(z)))))
    cases = [
        (lambda: T + T, pc.TriangularMatrix, up + up),
        (lambda: T * T.conj(), pc.TriangularMatrix, up * up.conj()),
        (lambda: T - 2 * T, pc.TriangularMatrix, up - 2 * up),
        (lambda: S + S.conj(), pc.SymmetricMatrix, (z + z.T) + (z + z.T).conj()),
        (lambda: S * (1j * S), pc.SymmetricMatrix, (z + z.T) * (1j * (z + z.T))),
        (lambda: D * S, pc.DiagonalMatrix, np.diag(np.diag(z)) * (z + z.T)),
        (lambda: T + D, pc.TriangularMatrix, up + np.diag(np.diag(z))),
    ]
    for f, cls, ref in cases:
        r = f()
        assert type(r) is cls and r.dtype == "complex_float64", (type(r), cls)
        np.testing.assert_allclose(np.asarray(r), ref, rtol=1e-14, atol=1e-14)
    tt = T @ T  # complex upper @ upper: the dense GEMM packed into the triangle (NumPy's values)
    assert type(tt) is pc.TriangularMatrix and tt.dtype == "complex_float64"
    np.testing.assert_allclose(np.asarray(tt), up @ up, rtol=1e-13, atol=1e-13)
    st = pc._native._pack_as(pc.matrix(np.triu(z, 1)), "triangular", False)
    assert np.asarray(st @ T).tolist() == np.asarray(pc.matrix(np.triu(z, 1)) @ pc.matrix(up)).tolist()
    assert type(st @ T) is pc.TriangularMatrix
    c = pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1))
    r = (0.5 - 2j) * c
    assert type(r) is pc.TriangularMatrix and r.dtype == "complex_float64"
    np.testing.assert_array_equal(np.asarray(r), (0.5 - 2j) * np.asarray(c))


def test_3_4_C7_norm_and_dot_scale_each_value():
    """Review 3.4 C-7: the norm applied the view factor after summing squares (inf for
    norm(A * 1e-100), A = 1e200; NumPy 1e100); the dot did the same."""
    m = np.array([[1e200, 0.0]])
    assert pc.norm(pc.matrix(m) * 1e-100) == pytest.approx(np.linalg.norm(m * 1e-100))
    assert pc.norm(pc.vector([1e200, 0.0]) * 1e-100) == pytest.approx(1e100)
    assert pc.norm(pc.matrix(np.array([[1e-200]])) * 1e100) == pytest.approx(1e-100)
    v = pc.vector([1e200, 1.0]) * 1e-100
    assert pc.dot(v, v) == pytest.approx(1e200)


@pytest.mark.parametrize("op,msg", [
    (lambda a: pc.eigvals(a), "infs or NaNs"),
    (lambda a: pc.eig(a), "infs or NaNs"),
    (lambda a: pc.svd(a), "SVD did not converge"),
    (lambda a: pc.lstsq(a, pc.matrix(np.ones((2, 1)))), "Linear Least Squares"),
])
def test_3_4_C9_nan_input_raises_numpys_linalgerror_quietly(op, msg, capfd):
    """Review 3.4 C-9: NaN reached LAPACK's ?gebal / ?lascl, which printed to stderr and returned
    an "illegal argument" RuntimeError."""
    a = pc.matrix(np.array([[np.nan, 1.0], [1.0, 2.0]]))
    with pytest.raises(np.linalg.LinAlgError, match=msg):
        op(a)
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("shape", [(0, 3), (3, 0)])
def test_3_4_C10_empty_svd_full_matrices_are_identities(shape):
    a = np.zeros(shape)
    u, s, vh = pc.svd(pc.matrix(a), full_matrices=True)
    nu, ns, nvh = np.linalg.svd(a, full_matrices=True)
    np.testing.assert_array_equal(np.asarray(u), nu)
    np.testing.assert_array_equal(np.asarray(vh), nvh)
    assert np.asarray(s).shape == ns.shape


def test_3_4_C11_dot_and_norm_do_not_depend_on_the_thread_count():
    """Review 3.4 C-11: BLAS ddot split a block across its own threads, so dot and norm changed
    in the last digits with the thread count."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys, numpy as np, pycauset as pc\n"
        "pc.set_num_threads(int(sys.argv[1]))\n"
        "r = np.random.default_rng(0)\n"
        "x = r.standard_normal(1_000_003) * 10.0 ** r.integers(-8, 8, 1_000_003)\n"
        "v = pc.vector(x)\n"
        "print(repr(pc.dot(v, v)), repr(pc.norm(v)), repr(pc.norm(pc.matrix(x[:1_000_000].reshape(1000, 1000)))))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(pc.__file__).parent.parent)}
    outs = [subprocess.run([sys.executable, "-c", code, str(t)], env=env, check=True, capture_output=True,
                           text=True).stdout for t in (1, 2, 3)]
    assert outs[0] == outs[1] == outs[2]


def test_3_4_C7_norm_of_scaled_views_of_every_path():
    """The per-element factor must reach every norm path (the typed one too: float16, identity)."""
    for m in (pc.matrix(np.ones((3, 3), np.float16)) * 3.0, pc.IdentityMatrix(3) * 3.0,
              pc.matrix(np.arange(6.0).reshape(2, 3)).T * -2.0, pc.matrix(np.ones((2, 2), np.int8)) * 3):
        assert pc.norm(m) == pytest.approx(np.linalg.norm(np.asarray(m).astype(np.float64)))


def test_3_7_C1_closed_objects_raise_instead_of_crashing():
    """Review 3.7 C-1: np.asarray / pc.to_numpy of a closed matrix or vector segfaulted."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import numpy as np, pycauset as pc\n"
        "cases = []\n"
        "for make in (lambda: pc.zeros((3, 3)), lambda: pc.zeros(3)):\n"
        "    window = lambda m: m[0:2, 0:2] if isinstance(m, pc.MatrixBase) else m[0]\n"
        "    for op in (np.asarray, pc.to_numpy, lambda m: m + 1, pc.sum, window):\n"
        "        m = make(); m.close()\n"
        "        try:\n            op(m); cases.append('no error')\n"
        "        except ValueError as e:\n"
        "            cases.append('ValueError' if 'closed' in str(e) else 'other ' + str(e))\n"
        "        except Exception as e:\n            cases.append(type(e).__name__ + ' ' + str(e))\n"
        "print(cases)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(pc.__file__).parent.parent)}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    out = eval(r.stdout.strip())
    assert all(c == "ValueError" for c in out), out


def test_3_7_C2_list_keys_index_rows_as_numpy():
    """Review 3.7 C-2: A[[0, 2]] read the element A[0, 2]; A[True, 0] read A[1, 0]; float index
    arrays were truncated."""
    a = np.arange(12.0).reshape(3, 4)
    A = pc.matrix(a)
    np.testing.assert_array_equal(np.asarray(A[[0, 2]]), a[[0, 2]])
    np.testing.assert_array_equal(np.asarray(A[[1]]), a[[1]])
    np.testing.assert_array_equal(np.asarray(A[1:3]), a[1:3])
    np.testing.assert_array_equal(np.asarray(A[np.array([2, 0])]), a[np.array([2, 0])])
    with pytest.raises(IndexError):
        A[True, 0]
    with pytest.raises(IndexError):
        A[np.array([0.7, 1.9]), 0]
    z = pc.zeros((3, 4))
    z[[0, 2]] = 5.0
    want = np.zeros((3, 4))
    want[[0, 2]] = 5.0
    np.testing.assert_array_equal(np.asarray(z), want)


def test_3_7_C3_numpy_import_normalises_byte_order_and_strides():
    """Review 3.7 C-3: big-endian float16 imported byte-swapped; a struct field (9-byte stride)
    read the wrong memory; '>f8' and '>i4' raised."""
    base = np.arange(1.0, 7.0).reshape(2, 3)
    rec = np.zeros((2, 3), dtype=[("x", "<f8"), ("y", "u1")])
    rec["x"] = base
    field = rec["x"]
    assert field.strides[1] == 9
    I3 = pc.matrix(np.eye(3))
    for arr in (base.astype(">f2"), base.astype(">f8"), base.astype(">i4"), field):
        want = arr.astype(np.float64)
        np.testing.assert_array_equal(np.asarray(pc.asarray(arr)).astype(np.float64), want)
        np.testing.assert_array_equal(np.asarray(pc.matrix(arr)).astype(np.float64), want)
        np.testing.assert_allclose(np.asarray(pc.zeros((2, 3)) + arr).astype(np.float64), want)
        np.testing.assert_allclose(np.asarray(I3 @ arr.T).astype(np.float64), want.T)
    np.testing.assert_array_equal(np.asarray(pc.asarray(rec["x"][0])), base[0])


def test_3_7_C4_close_from_another_thread_during_export_or_save(tmp_path):
    """Review 3.7 C-4: the GIL-released export and payload write read storage another thread
    could free (segfault, or a write from freed memory)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import threading, numpy as np, pycauset as pc, sys\n"
        "bad = 0\n"
        "for trial in range(20):\n"
        "    A = pc.matrix(np.random.rand(300, 300)); V = A.T; del A\n"
        "    v = pc.vector(np.random.rand(400_000))\n"
        "    t = threading.Thread(target=lambda: (V.close(), v.close()))\n"
        "    t.start()\n"
        "    for obj, f in ((V, np.asarray), (v, lambda o: pc.save(o, sys.argv[1]))):\n"
        "        try:\n            f(obj)\n"
        "        except ValueError:\n            pass\n"
        "        except RuntimeError as e:\n            bad += 'closed' not in str(e)\n"
        "    t.join()\n"
        "print(bad)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(pc.__file__).parent.parent), "MALLOC_MMAP_THRESHOLD_": "131072"}
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "v.pycauset")], env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])


def test_ndim_is_numpys():
    """Matrices and vectors had no `ndim` (NumPy's attribute; found writing the 3.7 C-1 test)."""
    assert pc.zeros((2, 3)).ndim == 2 and pc.zeros(4).ndim == 1 and pc.zeros(4).T.ndim == 2
    assert pc.causal_matrix(3).ndim == np.asarray(pc.causal_matrix(3)).ndim


def test_3_7_C7_rows_of_integer_scale_views_read_elementwise():
    """Review 3.7 C-7: B[0, :][1] of B = int_matrix * 3 raised "integer vector carries a scale
    factor"."""
    for dt in (np.int8, np.int64, np.uint64):
        a = np.arange(6, dtype=dt).reshape(2, 3)
        for k in (3, -1) if dt != np.uint64 else (3,):
            B = pc.matrix(a) * k
            with np.errstate(over="ignore"):
                want = (a * dt(k) if dt != np.uint64 else a * np.uint64(k)).astype(dt)
            row, col = B[0, :], B[:, 1]
            assert [row[j] for j in range(3)] == want[0].tolist()
            assert [col[i] for i in range(2)] == want[:, 1].tolist()


def test_3_7_C6_exception_classes_as_numpy():
    """Review 3.7 C-6: pybind11's cast failures and huge indices surfaced as RuntimeError."""
    A = pc.zeros((2, 2))
    with pytest.raises(ValueError):  # NumPy: could not convert string to float
        A[0, 0] = "abc"
    with pytest.raises(ValueError):
        A[-1, 0] = "abc"
    A[0, 1] = "1.5"  # NumPy converts numeric strings
    assert A[0, 1] == 1.5
    with pytest.raises(TypeError):
        A[0, 0] = object()
    with pytest.raises(IndexError):
        A[2**70, 0]
    with pytest.raises(IndexError):
        A[0, 0, 0]


def test_3_7_C5_slice_assignment_as_numpy():
    """Review 3.7 C-5: a 1-D value could not fill a column, lists / tuples / pycauset matrices
    were rejected, and slice scalars converted by other rules than element assignment."""
    def both(dtype, key, value, np_value=None):
        a = np.zeros((3, 3), dtype)
        A = pc.matrix(a.copy())
        a[key] = value if np_value is None else np_value
        A[key] = value
        np.testing.assert_array_equal(np.asarray(A), a)

    both(np.float64, (slice(None), 0), np.array([1.0, 2.0, 3.0]))
    both(np.float64, ([0, 1], 1), np.array([7.0, 8.0]))
    both(np.float64, (0, slice(None)), [1, 2, 3])
    both(np.float64, (0, slice(None)), (1, 2, 3))
    both(np.float64, (slice(0, 2), slice(0, 2)), pc.matrix(np.ones((2, 2))) * 2, np.full((2, 2), 2.0))
    both(np.float64, (slice(None), 1), np.ones((1, 3)))
    both(np.int32, (0, slice(None)), 1.5)
    both(np.float64, (slice(None), slice(None)), [[1, 2, 3]])
    A = pc.matrix(np.zeros((3, 3), np.int8))
    with pytest.raises(OverflowError):
        A[0, :] = 300
    with pytest.raises(OverflowError):
        A[0, :] = [0, 5, 300]
    assert np.asarray(A)[0].tolist() == [0, 0, 0]  # nothing written before the error
    with pytest.raises(ValueError):
        pc.matrix(np.zeros((2, 2)))[:, 0] = np.ones((2, 1))  # NumPy: (2,1) into (2,)


def test_3_6_C8_vector_matrix_product_is_1d():
    """Review 3.6 C-8: v @ M was a (1, n) row; NumPy, ndarray @ M and pc.dot gave (n,)."""
    m = np.arange(6.0).reshape(3, 2)
    v = np.array([1.0, 2.0, 3.0])
    M, V = pc.matrix(m), pc.vector(v)
    for got in (V @ M, pc.matmul(V, M), pc.dot(V, M), v @ M):
        assert got.shape == (2,)
        np.testing.assert_allclose(np.asarray(got), v @ m)
    assert (V.T @ M).shape == (1, 2)
    S = pc.symmetric(np.eye(3) + 1)  # the structured rule
    assert (V @ S).shape == (3,)


def test_3_6_C9_dot_is_the_1d_matmul():
    """Review 3.6 C-9: three dot implementations with a rule different from matmul's."""
    for a, b in (
        (np.array([1.0, 2.0]), np.array([3.0, 4.0])),
        (np.array([1 + 2j, 3]), np.array([2, 1j])),
        (np.array([True, True, False]), np.array([True, False, True])),
        (np.arange(4, dtype=np.int32), np.arange(4, dtype=np.int32)),
    ):
        A, B = pc.vector(a), pc.vector(b)
        want = pc.matmul(pc.matrix(a.reshape(1, -1)), pc.matrix(b.reshape(-1, 1)))[0, 0]
        assert pc.dot(A, B) == want and A @ B == want
    np.testing.assert_allclose(
        pc.dot(pc.vector([1 + 1j, 2]).conj(), pc.vector([1j, 1])), np.dot(np.conj([1 + 1j, 2]), [1j, 1])
    )


def test_3_7_C14_public_surface():
    """Review 3.7 C-14: pc.asarray was the native ndarray-only importer; pc.set_storage_root
    bypassed the Python runtime; any attribute could be set on a matrix."""
    A = pc.matrix(np.eye(2))
    assert pc.asarray(A) is A
    np.testing.assert_array_equal(np.asarray(pc.asarray([[1, 2], [3, 4]])), [[1, 2], [3, 4]])
    assert pc.asarray([1.0, 2.0]).shape == (2,)
    assert pc.asarray(A, dtype="float32").dtype == "float32"
    with pytest.raises(ValueError):
        pc.asarray(np.zeros((2, 2, 2)))
    assert "set_storage_root" not in pc.__all__ and not hasattr(pc._native, "set_storage_root")
    with pytest.raises(AttributeError):
        A.shpae = (9, 9)
    # Duplicates of the module functions are gone (NumPy's ndarray has none of them either).
    for name in ("eig", "eigh", "eigvals", "eigvalsh", "matmul", "determinant", "slogdet"):
        assert not hasattr(pc.MatrixBase, name)
    # Every native signature names its arguments and Python types (C++ names leaked into them).
    bad = []
    for k in dir(pc._native):
        o = getattr(pc._native, k)
        members = [(k, o)] + ([(f"{k}.{m}", getattr(o, m, None)) for m in dir(o)] if isinstance(o, type) else [])
        for name, member in members:
            doc = getattr(member, "__doc__", None) or ""
            if "arg0" in doc or "pycauset::" in doc or "std::" in doc:
                bad.append(name)
    assert not bad, bad[:10]


def test_3_8_C16_setters_validate_before_changing_anything():
    """Review 3.8 C-16: set_export_max_bytes(1.5) / ("10") changed the Python ceiling, then the
    engine raised RuntimeError; -5 was accepted; set_memory_threshold(0.5) set 0."""
    from pycauset._internal import export_guard

    before_t, before_e = pc.get_memory_threshold(), export_guard.get_max_bytes()
    for bad, exc in ((1.5, TypeError), ("10", TypeError), (-5, ValueError), (2**70, ValueError)):
        with pytest.raises(exc):
            pc.set_export_max_bytes(bad)
        with pytest.raises(exc):
            pc.set_memory_threshold(bad)
    assert pc.get_memory_threshold() == before_t and export_guard.get_max_bytes() == before_e
    pc.set_memory_threshold(np.int64(1 << 20))
    assert pc.get_memory_threshold() == 1 << 20
    pc.set_memory_threshold(before_t)


def test_3_8_C15_file_helpers_write_where_they_say(tmp_path):
    """Review 3.8 C-15: save_npy / save_npz returned a path NumPy had not written (it appended
    the suffix); convert_file ignored dtype for a .pycauset destination."""
    M = pc.matrix(np.arange(4.0).reshape(2, 2))
    for f in (pc.save_npy, pc.save_npz):
        p = f(M, tmp_path / ("nosuffix_" + f.__name__))
        assert p.exists() and p == tmp_path / ("nosuffix_" + f.__name__)
    np.testing.assert_array_equal(np.load(tmp_path / "nosuffix_save_npy"), np.arange(4.0).reshape(2, 2))
    pc.save_npy(M, tmp_path / "c.npy")
    with pytest.raises(TypeError, match="dtype"):
        pc.convert_file(tmp_path / "c.npy", tmp_path / "c.pycauset", dtype="float32")
    with pytest.raises(ValueError, match="source"):
        pc.convert_file(tmp_path / "c.bin", tmp_path / "c.npy")


def test_3_8_C19_pickle_round_trips_values_and_class():
    """Review 3.8 C-19: matrices could not be pickled (multiprocessing, joblib, deepcopy)."""
    import copy
    import pickle

    objs = [
        pc.matrix(np.arange(6.0).reshape(2, 3)),
        pc.matrix(np.arange(4, dtype=np.int8).reshape(2, 2)) * 3,
        pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1)),
        pc.TriangularMatrix(3, dtype="float64", has_diagonal=True),
        pc.symmetric(np.eye(3) + 1),
        pc.hermitian(np.array([[1, 1j], [-1j, 2]])),
        pc.diag([1.0, 2.0]),
        pc.IdentityMatrix(3) * 2.0,
        pc.IdentityMatrix(2, 3),
        pc.vector([1.0, 2.0]),
        pc.vector([1, 2]).T,
        pc.UnitVector(4, 2, dtype="float64") * 3.0,
        pc.matrix(np.eye(2)).T,
    ]
    for o in objs:
        for c in (pickle.loads(pickle.dumps(o)), copy.deepcopy(o)):
            assert type(c) is type(o) and c.dtype == o.dtype and c.shape == o.shape, (type(o), type(c))
            np.testing.assert_array_equal(np.asarray(c), np.asarray(o))


def test_3_8_C19_causal_sets_pickle():
    import pickle

    c = pc.causet(n=30, seed=3)
    d = pickle.loads(pickle.dumps(c))
    np.testing.assert_array_equal(np.asarray(d.C), np.asarray(c.C))
    assert d.n == c.n and d.spacetime.dimension() == c.spacetime.dimension()


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
def test_3_6_C12_norm_of_empty_matrices_as_numpy(shape):
    """Review 3.6 C-12: every norm order but fro raised for an empty matrix."""
    z = np.zeros(shape)
    for o in (None, "fro", "nuc", 1, -1, 2, -2, np.inf, -np.inf):
        try:
            want = float(np.linalg.norm(z, o))
        except ValueError:
            with pytest.raises(ValueError):
                pc.norm(pc.matrix(z), o)
            continue
        assert pc.norm(pc.matrix(z), o) == want


def test_3_6_C7_broadcasting_gaps():
    """Review 3.6 C-7: empty axes, length-1 vectors, 0-d arrays and vector NumPy operands."""
    assert (pc.zeros((0, 3)) + pc.ones((1, 3))).shape == (0, 3)
    assert (pc.ones((1, 3)) + pc.zeros((0, 1))).shape == (0, 3)
    np.testing.assert_array_equal(np.asarray(pc.vector([1.0]) + pc.vector([1.0, 2.0, 3.0])), [2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        pc.vector([1.0, 2.0]) + pc.vector([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(np.asarray(pc.ones((2, 2)) + np.array(3.0)), np.full((2, 2), 4.0))
    v = pc.vector([1.0, 2.0, 3.0])
    assert v @ np.ones(3) == 6.0 and np.ones(3) @ v == 6.0
    m = np.arange(6.0).reshape(3, 2)
    np.testing.assert_allclose(np.asarray(v @ m), np.array([1.0, 2.0, 3.0]) @ m)
    np.testing.assert_allclose(np.asarray(m.T @ v), m.T @ np.array([1.0, 2.0, 3.0]))


def test_3_7_C8_view_flags_are_read_only():
    """The view flags were public setters: set_scalar(0.5) on an int32 matrix gave five readers five answers."""
    m = pc.matrix(np.arange(4, dtype=np.int32).reshape(2, 2))
    v = pc.vector(np.arange(3, dtype=np.int32))
    for obj in (m, v):
        for name in ("set_scalar", "set_transposed", "set_conjugated", "set_temporary", "get_scalar"):
            assert not hasattr(obj, name)
        with pytest.raises(AttributeError):
            obj.scalar = 2
        assert obj.scalar == 1
        with pytest.raises(AttributeError):
            obj.seed = 5  # the seed is the generator's, set at construction
    np.testing.assert_array_equal(np.asarray(m * 3), np.arange(4).reshape(2, 2) * 3)


def test_3_7_C13_indexing_as_numpy():
    """Single-axis keys, masks, 0-d indices, vector keys and structured slices (they raised)."""
    a = np.arange(12.0).reshape(3, 4)
    A = pc.matrix(a)
    for key in (
        0,
        -1,
        np.int64(2),
        slice(1, None),
        [0, 2],
        a > 5,
        (np.array(1), 2),
        (np.array([0, 2]), np.array([1, 3])),
    ):
        np.testing.assert_array_equal(np.asarray(A[key]), a[key])
    np.testing.assert_array_equal(np.asarray(A[A > 5]), a[a > 5])  # a pycauset bool matrix as mask
    assert [np.asarray(r).tolist() for r in A] == a.tolist()
    for key in (1.5, None, (0, 0, 0)):
        with pytest.raises(IndexError):
            A[key]
    with pytest.raises(IndexError):
        A[np.ones((2, 2), bool)]  # a mask of the wrong shape

    vn = np.array([1.0, -2.0, 3.0, 4.0, 5.0])
    for v, ref in ((pc.vector(vn), vn), (pc.vector(vn) * 2, vn * 2)):
        for key in (1, -1, slice(1, 3), slice(None, None, -2), [0, 2], ..., ref > 2, (1,)):
            np.testing.assert_array_equal(np.asarray(v[key]), ref[key])
        np.testing.assert_array_equal(np.asarray(v[v > 2]), ref[ref > 2])
    with pytest.raises(IndexError):
        pc.vector(vn)[1, 2]
    c = np.array([1 + 2j, 3 - 1j, 2j])
    np.testing.assert_array_equal(np.asarray(pc.vector(c).conj()[0:2]), c.conj()[0:2])
    x, xn = pc.vector(vn), vn.copy()
    x[1:3] = [9, 8]; xn[1:3] = [9, 8]
    x[x > 8] = 0; xn[xn > 8] = 0
    x[::2] = -1; xn[::2] = -1
    np.testing.assert_array_equal(np.asarray(x), xn)

    # Structured and complex_float16 slices are dense copies of the source dtype, view folded in.
    dn = np.diag([1.0, 2.0, 3.0, 4.0])
    D = pc.DiagonalMatrix(4)
    for i in range(4):
        D[i, i] = i + 1
    for key in ((slice(0, 2), slice(0, 2)), 1, ([0, 3], [0, 3]), dn > 1):
        np.testing.assert_array_equal(np.asarray(D[key]), dn[key])
        np.testing.assert_array_equal(np.asarray((D * 3)[key]), (dn * 3)[key])
    Di = pc.DiagonalMatrix(3, dtype="int32")
    for i in range(3):
        Di[i, i] = i + 5
    s = (Di * -2)[0:2, 0:3]
    assert s.dtype == "int32"
    np.testing.assert_array_equal(np.asarray(s), (np.diag([5, 6, 7]) * -2)[0:2, 0:3])
    cn = np.array([[1 + 1j, 2], [3, 4j]])
    C16 = pc.matrix(cn, dtype="complex_float16")
    assert C16[0:1, 0:2].dtype == "complex_float16"
    np.testing.assert_array_equal(np.asarray(C16.conj()[0]), cn.conj()[0])
    D[D > 1] = 7
    np.testing.assert_array_equal(np.asarray(D), np.diag([1.0, 7, 7, 7]))
    B, b = pc.matrix(a), a.copy()
    B[B > 2] = np.arange(9.0); b[b > 2] = np.arange(9.0)
    B[1] = 5; b[1] = 5
    np.testing.assert_array_equal(np.asarray(B), b)


def test_3_7_C13_write_into_a_view_of_structured_complex_float16_keeps_imaginary_parts():
    """viewed_element read complex_half (structured complex_float16) as real: the fold lost every imaginary part."""
    T = pc.TriangularMatrix(3, dtype="complex_float16", has_diagonal=True)
    T[0, 1] = 1 + 2j
    T[1, 1] = 3j
    V = T.conj()
    V[2, 2] = 1
    assert V[0, 1] == 1 - 2j and V[1, 1] == -3j and V[2, 2] == 1


def test_3_7_C9_operand_coverage_as_numpy():
    """Bitwise operators took pycauset objects only; v + 2-D raised; float64 M + 2**64 raised."""
    import operator as o
    b = np.array([[True, False], [True, True]])
    i = np.array([[1, 2], [3, -4]], dtype=np.int32)
    u = np.array([[1, 200]], dtype=np.uint8)
    vb = np.array([True, False])
    operands = (True, 3, 300, -1, np.int8(3), np.array(5), b, i, 1.5, vb)

    def outcome(fn):
        try:
            r = np.asarray(fn())
        except (TypeError, ValueError, OverflowError) as e:
            return type(e).__name__
        return r.dtype, r.tolist()

    for P, N in ((pc.matrix(b), b), (pc.matrix(i), i), (pc.matrix(u), u), (pc.vector(vb), vb)):
        for op in (o.and_, o.or_, o.xor):
            for q in operands:
                assert outcome(lambda: op(P, q)) == outcome(lambda: op(N, q)), (N.dtype, op, q)
                assert outcome(lambda: op(q, P)) == outcome(lambda: op(q, N)), (N.dtype, op, q, "reflected")

    v, vn, a = pc.vector(np.arange(3.0)), np.arange(3.0), np.arange(6.0).reshape(2, 3)
    for got, ref in ((v + a, vn + a), (a - v, a - vn), (v * pc.matrix(a), vn * a)):
        assert got.shape == ref.shape
        np.testing.assert_array_equal(np.asarray(got), ref)

    F = pc.matrix(np.ones((2, 2)))
    np.testing.assert_array_equal(np.asarray(F + 2**64), np.ones((2, 2)) + 2**64)
    for m in (pc.matrix(i), pc.matrix(b)):
        with pytest.raises(OverflowError):
            m + 2**64


def test_3_7_C10_one_underpromotion_warning_for_every_operand_kind():
    """float64 M * np.float32(0.5), vector mixes and matvec gave a narrower dtype silently."""
    import itertools
    import operator as o
    import warnings

    widths = {"float16": 16, "float32": 32, "float64": 64, "complex64": 32, "complex128": 64,
              "complex_float16": 16, "complex_float32": 32, "complex_float64": 64}
    dts = ["float16", "float32", "float64", "complex64", "complex128"]
    for da, db in itertools.product(dts, dts):
        if da == db:
            continue
        A, B = pc.matrix(np.ones((2, 2), dtype=da)), pc.matrix(np.ones((2, 2), dtype=db))
        va, vb = pc.vector(np.ones(2, dtype=da)), pc.vector(np.ones(2, dtype=db))
        s = np.dtype(db).type(1)
        narrower_than_numpy = None
        for x, y, ops in (
            (A, B, (o.add, o.sub, o.mul, o.truediv, o.matmul)), (A, s, (o.add, o.sub, o.mul, o.truediv)),
            (s, A, (o.add, o.sub, o.mul, o.truediv)), (va, vb, (o.add, o.sub, o.mul, o.truediv)),
            (va, s, (o.add, o.mul)), (s, va, (o.sub, o.truediv)), (A, vb, (o.matmul,)),
        ):
            for op in ops:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    r = op(x, y)
                narrower_than_numpy = widths[str(r.dtype)] < widths[np.result_type(da, db).name]
                count = sum(issubclass(m.category, pc.PyCausetDTypeWarning) for m in w)
                assert count == (1 if narrower_than_numpy else 0), (type(x).__name__, op.__name__, da, db, r.dtype)


def test_3_7_C11_first_write_into_a_scale_view_folds_in_place():
    """The fold collected every element in a vector of tuples first: 4x the matrix in RAM."""
    import subprocess
    import sys

    code = (
        "import sys, pycauset as pc\n"
        "def peak_kb():  # resource is POSIX-only; Windows: the peak working set\n"
        "    if sys.platform == 'win32':\n"
        "        import psutil\n"
        "        return psutil.Process().memory_info().peak_wset / 1024\n"
        "    import resource\n"
        "    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "    return peak / 1024 if sys.platform == 'darwin' else peak  # macOS: bytes, Linux: KiB\n"
        "B = pc.zeros((2000, 2000)) * 2\n"
        "r0 = peak_kb()\n"
        "B[0, 0] = 1\n"
        "r1 = peak_kb()\n"
        "assert B[0, 0] == 1 and B[1, 1] == 0 and B.scalar == 1\n"
        "print((r1 - r0) / 1024)\n"
    )
    import os

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert float(out.stdout.strip()) < 1.5 * 31  # the matrix is 31 MB: its private copy, no more
    for dt in ("int32", "complex128", "float32"):
        A = pc.matrix(np.arange(1, 10).reshape(3, 3).astype(dt))
        V = (A * 3).conj() if dt == "complex128" else A * 3
        V[0, 0] = 7
        ref = (np.arange(1, 10).reshape(3, 3).astype(dt) * 3)
        ref = ref.conj() if dt == "complex128" else ref
        ref[0, 0] = 7
        np.testing.assert_array_equal(np.asarray(V), ref)
    T = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
    T[0, 1] = 2.0
    T[1, 1] = 4.0
    W = T.T * 2
    W[2, 0] = 1.0  # a transposed triangular view: the fold walks its stored (lower) part
    np.testing.assert_array_equal(np.asarray(W)[:2, :2], np.array([[0.0, 0.0], [4.0, 8.0]]))


@pytest.mark.timed
def test_3_7_C12_one_numpy_importer_for_every_path():
    """Five per-dtype ladders had diverged; the operand path set bool bits one call at a time (40x)."""
    import time

    rng = np.random.default_rng(0)
    base = rng.standard_normal((7, 9)) * 50
    for dt in ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
               "float16", "float32", "float64", "complex64", "complex128"):
        a = (base > 0) if dt == "bool" else (np.abs(base) if dt.startswith("u") else base).astype(dt)
        if dt.startswith("complex"):
            a = a + 1j * a[::-1]
        for x in (a, a.T, a[::2, ::-3], np.asfortranarray(a)):
            got = np.asarray(pc.asarray(x))
            assert got.dtype == x.dtype and (got == x).all(), (dt, x.strides)
            assert (np.asarray(pc.asarray(x[1])) == x[1]).all()
            assert (np.asarray(pc.zeros(x.shape, dtype="bool") | (x != 0)) == (x != 0)).all()  # operand path
            row = np.asarray(pc.matrix(np.zeros(x.shape, dtype=x.dtype)) + x[0])  # a 1-D operand is a row
            assert (row == np.zeros(x.shape, dtype=x.dtype) + x[0]).all()
    if _LONGDOUBLE_IS_WIDER:
        with pytest.raises(TypeError):
            pc.asarray(np.zeros(3, dtype=np.longdouble))
    b = rng.random((2000, 2000)) > 0.5
    Z = pc.zeros((2000, 2000), dtype="bool")

    def best(f):
        times = []
        for _ in range(3):
            t = time.perf_counter()
            f()
            times.append(time.perf_counter() - t)
        return min(times)

    assert best(lambda: Z * b) < 10 * best(lambda: pc.asarray(b)) + 0.002


def test_3_7_C6_element_values_and_arguments_as_numpy():
    """None into a float matrix is NaN, strings parse as NumPy's, bool elements take the truth
    value; negative dimensions are a ValueError and get / set index as A[i, j]."""
    def outcome(target, value):
        try:
            target[0, 0] = value
        except (TypeError, ValueError, OverflowError) as e:
            return type(e).__name__
        v = np.asarray(target)[0, 0]
        return "nan" if v != v else complex(v)

    for dt in ("float64", "float32", "float16", "complex128", "int32", "int8", "bool"):
        for value in (None, "abc", "1.5", "3", "1+2j", 2.5, 1000):
            assert outcome(pc.matrix(np.zeros((2, 2), dtype=dt)), value) == outcome(
                np.zeros((2, 2), dtype=dt), value
            ), (dt, value)
    for make in (lambda: pc.DenseMatrix(-1), lambda: pc.TriangularMatrix(-2), lambda: pc.DiagonalMatrix(-1),
                 lambda: pc.SymmetricMatrix(-1), lambda: pc.IdentityMatrix(-1), lambda: pc.DenseVector(-1)):
        with pytest.raises(ValueError, match="negative"):
            make()
    A = pc.matrix(np.arange(4.0).reshape(2, 2))
    assert A[-1, -1] == 3.0 and pc.vector([1.0, 2.0])[-1] == 2.0
    with pytest.raises(IndexError):
        A[2, 0]
    with pytest.raises(IndexError):
        pc.UnitVector(3, 5)


def test_3_7_C5_failed_structured_assignment_writes_nothing():
    """D[:, :] = 1 raised after writing the diagonal; int8 T[0, :] = [0, 5, 300] left T[0, 1] == 5."""
    D = pc.DiagonalMatrix(3)
    for i in range(3):
        D[i, i] = i + 1
    with pytest.raises(ValueError):
        D[:, :] = 7
    np.testing.assert_array_equal(np.asarray(D), np.diag([1.0, 2.0, 3.0]))
    T = pc.TriangularMatrix(3, dtype="int8")
    with pytest.raises(OverflowError):
        T[0, :] = [0, 5, 300]
    assert not np.asarray(T).any()
    S = pc.SymmetricMatrix(2)
    S[0, 1] = 2.0
    V = S * 3
    with pytest.raises(ValueError):
        V[0, :] = [1, "x"]
    np.testing.assert_array_equal(np.asarray(V), [[0.0, 6.0], [6.0, 0.0]])


def test_3_7_C15_operator_details_as_numpy():
    """+B of a bool matrix returned bool (NumPy 2: TypeError); len of a (1, n) row was n."""
    B = pc.matrix(np.eye(2, dtype=bool))
    with pytest.raises(TypeError):
        +B
    with pytest.raises(TypeError):
        +np.eye(2, dtype=bool)
    v = pc.vector([1.0, 2.0, 3.0])
    assert len(v) == 3 and len(v.T) == len(np.zeros((1, 3))) == 1
    assert pc.MatrixBase.__array_priority__ == pc.VectorBase.__array_priority__ == 1e6  # set once (Python)
    np.testing.assert_array_equal(np.asarray(v.conjugate()), np.asarray(v.conj()))


def test_3_7_C16_first_use_of_native_lookups_from_threads():
    """The native code's cached Python objects were function-local statics initialised under the
    C++ guard: two threads using them first could deadlock. Run the first uses from threads in a
    fresh interpreter."""
    import subprocess
    import sys

    code = (
        "import threading, numpy as np, pycauset as pc\n"
        "A = pc.matrix(np.zeros((2, 2)))\n"
        "def work():\n"
        "    for _ in range(200):\n"
        "        pc.DenseMatrix(2, dtype=np.float32); A + np.float32(1); A[0, 0] = 2.0\n"
        "ts = [threading.Thread(target=work) for _ in range(8)]\n"
        "[t.start() for t in ts]; [t.join(30) for t in ts]\n"
        "assert not any(t.is_alive() for t in ts)\n"
        "print('ok')\n"
    )
    import os

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.stdout.strip() == "ok", out.stderr


def test_3_8_C10_public_functions_take_the_same_array_likes():
    """sum, norm, materialize and slogdet raised for an ndarray or a list (pybind's dump, or
    AttributeError), while trace / det / solve imported them."""
    a = np.array([[2.0, 1.0], [1.0, 3.0]])
    fns = {
        "trace": pc.trace, "det": pc.det, "slogdet": lambda x: pc.slogdet(x)[1], "inv": pc.inv,
        "sum": pc.sum, "norm": pc.norm, "norm2": lambda x: pc.norm(x, 2), "materialize": pc.materialize,
        "eigvalsh": pc.eigvalsh, "matrix_power": lambda x: pc.matrix_power(x, 2), "cholesky": pc.cholesky,
        "matmul": lambda x: pc.matmul(x, x), "divide": lambda x: pc.divide(x, x),
    }
    for name, f in fns.items():
        ref = np.asarray(f(pc.matrix(a)))
        for x in (a, a.tolist()):
            np.testing.assert_allclose(np.asarray(f(x)), ref, err_msg=name)
    assert pc.sum([1, 2, 3]) == 6 and pc.norm([3.0, 4.0]) == 5.0
    from pycauset._internal.blockmatrix import BlockMatrix

    with pytest.raises(TypeError, match="BlockMatrix"):
        pc.sum(BlockMatrix([[pc.matrix(a)]]))  # not densified behind the caller's back


def test_3_8_C19_C20_constructors_and_len_as_numpy():
    """len(A) raised; NumPy integer sizes raised; matrix([]) / matrix([[]]) / [[1], 2] differed
    from NumPy; symmetric / diagonal of Python ints were int64; hermitian(float32) widened."""
    A = pc.matrix(np.eye(3))
    assert len(A) == 3 and [len(np.asarray(r)) for r in A] == [3, 3, 3]
    assert pc.zeros(np.int64(3)).shape == (3,) and pc.zeros((np.int64(2), 3)).shape == (2, 3)
    with pytest.raises(TypeError):
        pc.zeros(2.5)  # (2.0 is a size: whole-number floats are, VERIFY 467)
    I = pc.identity(np.int64(3), dtype="int8")
    assert I.shape == (3, 3) and I.dtype == "int8"
    assert pc.causal_matrix(np.int64(4)).shape == (4, 4)
    with pytest.raises(TypeError):
        pc.causal_matrix(4.5)
    e = pc.array([])
    assert e.shape == np.asarray([]).shape and e.dtype == "float64"
    assert pc.matrix([[]]).shape == np.zeros((1, 0)).shape
    with pytest.raises(ValueError):
        pc.matrix([[1], 2])
    with pytest.raises(ValueError):
        np.array([[1], 2])
    assert pc.symmetric([[1, 2], [2, 3]]).dtype == pc.diag([1, 2]).dtype == pc.matrix([[1]]).dtype == "int32"
    assert pc.symmetric(np.zeros((0, 0))).shape == pc.diag([]).shape == (0, 0)
    assert pc.hermitian(np.eye(2, dtype=np.float32)).dtype == "complex_float32"
    assert pc.hermitian(np.eye(2)).dtype == "complex_float64"


def test_3_8_C20_C21_debug_lines_errors_and_warnings(capsys):
    """debug_mode lines had no dtype (a missing accessor), vectors no shape, pc.matmul logged
    twice; pc.foo named the private module; causal_matrix warned UserWarning at the factory."""
    import warnings

    A, v = pc.matrix(np.eye(2)), pc.vector([1.0, 2.0])
    pc.debug_mode = True
    try:
        pc.matmul(A, v)
    finally:
        pc.debug_mode = False
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("[pycauset] matmul D")]
    assert lines == ["[pycauset] matmul DenseMatrix 2x2 float64 RAM @ DenseVector 2 float64 RAM"]
    with pytest.raises(AttributeError, match="module 'pycauset' has no attribute 'foo'"):
        pc.foo
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pc.causal_matrix(np.array([[0, 2], [1, 0]]))
    assert {m.category for m in w} == {pc.PyCausetDTypeWarning, pc.PyCausetWarning}
    assert all(m.filename == __file__ for m in w)


def test_3_8_C17_dtype_compares_with_numpy_and_every_token():
    """A.dtype was a bare str: `A.dtype == np.float64` was False; pc.int_ / pc.uint meant
    something else than NumPy's; to_numpy(dtype="int") disagreed with zeros(dtype="int")."""
    import pickle

    A, C = pc.zeros((2, 2)), pc.zeros(2, dtype="complex64")
    assert A.dtype == np.float64 and A.dtype == "float64" and A.dtype == pc.float64 and A.dtype == np.dtype("float64")
    assert A.dtype != np.float32 and not (A.dtype == "nonsense")
    assert (
        C.dtype == "complex_float32" and C.dtype == "complex64" and C.dtype == np.complex64 and C.dtype == pc.complex64
    )
    assert (
        {A.dtype: 1}["float64"] == 1
        and repr(A.dtype) == "'float64'"
        and pickle.loads(pickle.dumps(A.dtype)) == "float64"
    )
    assert pc.TriangularMatrix(2).dtype == np.float64 and pc.vector([1, 2]).dtype == np.int32
    assert pc.int_ == "int64" and pc.zeros(1, dtype=pc.int_).dtype == np.int_
    assert not hasattr(pc, "float_") and "uint" not in pc.__all__
    for token in ("int", "float", "complex16", "complex64", np.int16, np.float32, "bool", "f4"):
        assert pc.to_numpy(pc.zeros(2), dtype=token).dtype == np.dtype(
            pc._internal.dtypes.NUMPY_EXPORT[pc.zeros(2, dtype=token).dtype])


def test_3_6_C17_vector_times_closure_uses_the_bit_kernel():
    """v @ (C - C.T) wrote the closure out as an n x n float64 matrix (D @ v used the bit kernel)."""
    import warnings

    rng = np.random.default_rng(1)
    C = pc.causal_matrix(np.triu(rng.random((7, 7)) > 0.5, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for D in (C + C.T, C - C.T, (C - C.T) * 3, (C - C.T).T, (C + C.T) * -2):
            for v in (pc.vector(np.arange(7.0)), pc.vector(np.arange(7.0)).T, pc.vector(np.arange(7))):
                pc._debug_clear_kernel_trace()
                D @ pc.vector(np.arange(7.0))
                expected = pc._debug_last_kernel_trace()  # the bit kernel (or, PYCAUSET_LAZY=0, the stored matrix's)
                pc._debug_clear_kernel_trace()
                r = v @ D
                if v.dtype == "float64":
                    assert pc._debug_last_kernel_trace() == expected
                np.testing.assert_allclose(np.asarray(r).ravel(), np.asarray(v).ravel() @ np.asarray(D))


def test_3_6_C17_triangular_solve_is_one_trsm():
    """solve / solve_triangular of a triangular matrix ran a full LU (O(n^3))."""
    rng = np.random.default_rng(0)
    U = np.triu(rng.standard_normal((6, 6))) + 4 * np.eye(6)
    T = pc._native._pack_as(pc.matrix(U), "triangular", has_diagonal=True)
    b = rng.standard_normal((6, 3))
    for M, ref in ((T, U), (T.T, U.T), (T * 2, U * 2), (pc.diag([1.0, 2.0, 4.0]), np.diag([1.0, 2.0, 4.0]))):
        rhs = b[: ref.shape[0]]
        pc._debug_clear_kernel_trace()
        x = pc.solve_triangular(M, rhs)
        # (A diagonal matrix is answered from its diagonal: VERIFY 363.)
        want = "solve.diagonal" if ref.shape[0] == 3 else "cpu.solve.trsm"
        assert pc._debug_last_kernel_trace() == want
        np.testing.assert_allclose(np.asarray(x), np.linalg.solve(ref, rhs))
    for S in (pc.TriangularMatrix(3), pc.diag([1.0, 0.0, 2.0])):  # strictly triangular / a zero pivot
        with pytest.raises(np.linalg.LinAlgError, match="Singular"):
            pc.solve(S, np.ones((3, 1)))


def test_3_9_C3_saved_derived_values_are_checked_against_the_payload(tmp_path):
    """A payload edited outside PyCauset (np.memmap r+) served the determinant saved with it."""
    import warnings

    a = np.random.default_rng(0).random((6, 6))
    A = pc.matrix(a)
    pc.det(A)
    p = tmp_path / "x.pycauset"
    pc.save(A, p)
    hits = pc._native._derived_cache_stats()[0]
    assert pc.det(pc.load(p)) == pytest.approx(np.linalg.det(a))
    assert pc._native._derived_cache_stats()[0] == hits + 1  # unchanged: the saved value is used
    mm = np.memmap(p, dtype=np.float64, mode="r+", offset=4096, shape=(6, 6))
    mm[0, 0] = 1000.0
    mm.flush()
    del mm
    with pytest.raises(ValueError, match="does not match its checksum"):  # verified when asked
        pc.load(p, verify=True)
    with pytest.warns(pc.PyCausetStorageWarning, match="payload changed"):  # the default: unverified,
        B = pc.load(p)  # but its saved derived values are checked all the same (dropped here)
    a[0, 0] = 1000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pc.det(B) == pytest.approx(np.linalg.det(a))


def test_3_2_C14_division_by_a_scalar_is_numpys():
    """A / s was the view A * (1/s): 49 / 49 was 0.9999999999999999, A / 3 an ulp off in a third of the elements."""
    a = np.random.default_rng(0).random((40, 40))
    for x in (a, a.astype(np.float32), a + 1j * a[::-1]):
        X = pc.matrix(x)
        for s in (3.0, 7.0, 0.1, 49.0, 2.0, 0.25, -4.0, 1 + 2j):
            if np.isrealobj(x) and isinstance(s, complex):
                continue
            np.testing.assert_array_equal(np.asarray(X / s), x / s)
    assert (pc.matrix(a) / 2.0).is_lazy and not (pc.matrix(a) / 3.0).is_lazy
    assert np.asarray(pc.matrix([[49.0, 10.0]]) / 49.0)[0, 0] == 1.0


def test_3_4_C5_kernels_release_the_gil_and_threads_agree():
    """Kernels held the GIL: a long matmul froze every other Python thread. Matmul, matvec and
    the LAPACK entries release it (operands pinned); concurrent calls on shared inputs give the
    serial results."""
    import threading

    rng = np.random.default_rng(0)
    a = rng.random((120, 120)) + 120 * np.eye(120)
    A = pc.matrix(a)
    v = pc.vector(rng.random(120))
    jobs = {
        "matmul": lambda: np.asarray(A @ A),
        "matvec": lambda: np.asarray(A @ v),
        "inv": lambda: np.asarray(pc.inv(A)),
        "solve": lambda: np.asarray(pc.solve(A, v)),
        "det": lambda: pc.slogdet(A)[1],
        "eigvalsh": lambda: np.asarray(pc.eigvalsh(A + A.T)),
        "svd": lambda: np.asarray(pc.svd(A)[1]),
        "qr": lambda: np.asarray(pc.qr(A)[1]),
        "cholesky": lambda: np.asarray(pc.cholesky(A @ A.T)),
    }
    serial = {k: f() for k, f in jobs.items()}
    results: dict = {}
    errors: list = []

    def run(k):
        try:
            for _ in range(5):
                results.setdefault(k, []).append(jobs[k]())
        except Exception as e:  # pragma: no cover - reported below
            errors.append((k, e))

    threads = [threading.Thread(target=run, args=(k,)) for k in jobs for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors and not any(t.is_alive() for t in threads)
    for k, outs in results.items():
        for r in outs:
            np.testing.assert_allclose(r, serial[k], rtol=1e-10, atol=1e-10, err_msg=k)

    # Another Python thread runs while a long product computes. `B @ B` is lazy (L3): it is
    # computed by the element read, which holds the GIL, so the engine's runner releases it.
    B = pc.matrix(rng.random((1500, 1500)))
    done, ticks = threading.Event(), [0]
    t = threading.Thread(target=lambda: ((B @ B)[0, 0], done.set()))
    t.start()
    while not done.is_set():
        ticks[0] += 1
    t.join()
    assert ticks[0] > 1000


@pytest.mark.parametrize("n", [5, 64, 130, 1100])
@pytest.mark.parametrize("dense", [False, True])
def test_6_5_bit_matvec_sums_over_the_packed_bits(n, dense):
    """C @ v, C.T @ v, v @ C and v @ C.T of a bit matrix (causal triangular or dense) sum v over
    the packed bits for every integer / float result dtype: the bits were converted to an n x n
    matrix of the result dtype first (65x NumPy's float32 gemv at n = 256, PLAN 6.5). Integer
    results are exact, in a wider dtype when the sums do not fit the vector's."""
    rng = np.random.default_rng(n)
    bits = rng.random((n, n)) < 0.4
    if dense:
        C = pc.matrix(bits)
        ref = bits
    else:
        ref = np.triu(bits, 1)
        C = pc.causal_matrix(ref)
    vals = rng.integers(-50, 50, n)
    for dt in ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "float32", "float64"):
        x = np.abs(vals) % 2 if dt == "bool" else (np.abs(vals) if dt.startswith("u") else vals)
        x = x.astype(dt)
        v = pc.vector(x)
        for M, R in ((C, ref), (C.T, ref.T)):
            for left in (False, True):
                pc._debug_clear_kernel_trace()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = v @ M if left else M @ v
                assert pc._debug_last_kernel_trace() == "cpu.matvec.bit", (dt, left)
                xf, Rf = x.astype(np.float64), R.astype(np.float64)  # exact here; NumPy's bool @ bool is logical
                expected = xf @ Rf if left else Rf @ xf
                if dt == "bool" or dt.startswith("float"):
                    assert r.dtype == ("int32" if dt == "bool" else dt)
                else:  # an integer result is in the vector's dtype, or wider when the sums need it
                    assert str(r.dtype).lstrip("u").startswith("int")
                    assert np.dtype(str(r.dtype)).itemsize >= np.dtype(dt).itemsize
                np.testing.assert_allclose(np.asarray(r), expected, rtol=1e-6, err_msg=dt)


def test_6_5_bit_matvec_views_take_the_general_path():
    """A window or a scaled bit matrix is not plain packed bits: the general product, correct."""
    rng = np.random.default_rng(3)
    ref = np.triu(rng.random((9, 9)) < 0.5, 1)
    C = pc.causal_matrix(ref)
    x = np.arange(9.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(np.asarray(C[1:6, 2:7] @ pc.vector(x[:5])), ref[1:6, 2:7] @ x[:5])
        np.testing.assert_allclose(np.asarray((C * 3) @ pc.vector(x)), (3 * ref) @ x)
        np.testing.assert_allclose(np.asarray(pc.vector(x) @ (C * -2)), x @ (-2 * ref))


@pytest.mark.parametrize("n", [3, 65, 300])
def test_6_5_path_counts_and_triangular_powers(n):
    """C @ C (the path-count kernel), (C @ C) @ C and matrix_power(C, 3) (the triangular kernel
    on int32, summed in int64 when no sum can leave it) equal NumPy's exact int64 products."""
    rng = np.random.default_rng(n)
    ref = np.triu(rng.random((n, n)) < 0.5, 1)
    C = pc.causal_matrix(ref)
    R = ref.astype(np.int64)
    lazy = pc._native._get_lazy()
    pc._native._set_lazy(False)  # the kernels run at the product (a lazy C @ C defers them, L3)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P = C @ C
            assert pc._debug_last_kernel_trace() == "cpu.matmul.bit_triangular"
            np.testing.assert_array_equal(np.asarray(P), R @ R)
            P3 = P @ C
            assert pc._debug_last_kernel_trace() == "cpu.matmul.triangular"
            np.testing.assert_array_equal(np.asarray(P3), R @ R @ R)
            np.testing.assert_array_equal(np.asarray(pc.matrix_power(C, 3)), R @ R @ R)
    finally:
        pc._native._set_lazy(lazy)


def _upper(values, dtype="int64"):
    n = len(values)
    t = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True)
    for i in range(n):
        for j in range(i, n):
            t[i, j] = int(values[i][j])
    return t


def test_6_5_triangular_integer_overflow_still_raises():
    """Values whose sums could leave int64 take the checked 128-bit path: an overflow of the
    result dtype raises, a sum that fits after cancellation is exact."""
    big = _upper(np.triu(np.full((4, 4), 2**40, dtype=object)))
    with pytest.raises(OverflowError):
        big @ big  # 2^80 per product
    mixed = np.array([[2**62, -(2**62), 5], [0, 1, 1], [0, 0, 1]], dtype=object)
    ones = np.triu(np.ones((3, 3), dtype=object))
    r = _upper(mixed) @ _upper(ones)
    assert pc._debug_last_kernel_trace() == "cpu.matmul.triangular"
    np.testing.assert_array_equal(np.asarray(r).astype(object), np.triu(mixed) @ ones)


def test_float_symmetric_divided_by_a_scalar_stays_packed():
    """Review session 10 (found by the float64 closures): a float64 / float32 symmetric or
    antisymmetric matrix divided by a scalar that is not a power of two came out dense (the
    packed path was tried for complex results only). Division by 0 and k / A of an
    antisymmetric matrix are not antisymmetric (nan / inf diagonal): dense, as before."""
    b = np.triu(np.arange(1.0, 26.0).reshape(5, 5), 1)
    for dt in ("float64", "float32"):
        s = pc._native._pack_as(pc.matrix(b + b.T + np.eye(5), dtype=dt), "symmetric")
        a = pc._native._pack_as(pc.matrix(b - b.T, dtype=dt), "antisymmetric")
        assert type(s / 3) is pc.SymmetricMatrix and type(a / 3) is pc.AntiSymmetricMatrix
        assert type(a.T / 3) is pc.AntiSymmetricMatrix
        np.testing.assert_array_equal(to_np(a / 3), (b - b.T).astype(dt) / np.asarray(3, dtype=dt))
        np.testing.assert_array_equal(to_np(a.T / 3), (b.T - b).astype(dt) / np.asarray(3, dtype=dt))
        with np.errstate(divide="ignore", invalid="ignore"):
            assert type(a / 0) is pc.DenseMatrix and type(2 / a) is pc.DenseMatrix
        assert not np.signbit(to_np(a.T)[0, 0])  # the antisymmetric diagonal is +0.0 (F-078)


@pytest.mark.parametrize("dtype", ["int32", "float64", "complex_float64"])
def test_lower_triangular_results_stay_lower_triangular(dtype):
    """Review session 10 (area 3.6 item 13): a lower triangular matrix (a transposed upper one)
    plus a diagonal, the identity or another lower one, and times anything, came out dense; the
    structure rules only knew the upper triangle. A op B = (A^T op B^T)^T now."""
    u = np.triu(np.arange(1, 26).reshape(5, 5) % 4 + 1)
    t = pc._native._pack_as(pc.matrix(u, dtype=dtype), "triangular", True)
    low, lt = t.T, u.T
    d = pc.diag(pc.diagonal(pc.matrix(np.diag([1, 2, 3, 4, 5]), dtype=dtype)))
    dense = pc.matrix(np.arange(25).reshape(5, 5) % 3 + 1, dtype=dtype)
    cases = {
        "L + D": (lambda: low + d, lt + np.diag([1, 2, 3, 4, 5])),
        "D - L": (lambda: d - low, np.diag([1, 2, 3, 4, 5]) - lt),
        "L + I": (lambda: low + pc.IdentityMatrix(5, dtype=dtype), lt + np.eye(5)),
        "L + L": (lambda: low + low, 2 * lt),
        "L * dense": (lambda: low * dense, lt * (np.arange(25).reshape(5, 5) % 3 + 1)),
        "dense * L": (lambda: dense * low, lt * (np.arange(25).reshape(5, 5) % 3 + 1)),
    }
    for name, (f, ref) in cases.items():
        r = f()
        assert type(r) is pc.TriangularMatrix and r.is_transposed(), (name, type(r))
        np.testing.assert_array_equal(to_np(r), ref.astype(to_np(r).dtype), err_msg=name)
    assert type(low + dense) is pc.DenseMatrix  # lower + full is full
    other = pc._native._pack_as(pc.matrix(u + np.triu(np.ones((5, 5))), dtype=dtype), "triangular", True)
    assert type(low + other) is pc.DenseMatrix  # lower + upper is full (T.T + T is symmetric)


def test_3_6_materialize_keeps_a_float_symmetric_view_packed():
    """Area 3.6 (noticed in session 9): `pc.materialize` of a float symmetric / antisymmetric
    scale or transpose view was a DenseMatrix (run_for_result kept the class for integer
    symmetric input only). Fixed by the float symmetric packed path (session 10)."""
    b = np.triu(np.arange(1, 10).reshape(3, 3)).astype(float)
    for dt in ("float64", "float32"):
        s = pc._native._pack_as(pc.matrix(b + b.T, dtype=dt), "symmetric")
        a = pc._native._pack_as(pc.matrix(b - b.T, dtype=dt), "antisymmetric")
        for view, cls in ((s * 2.5, pc.SymmetricMatrix), (a * 2.5, pc.AntiSymmetricMatrix),
                          (a.T, pc.AntiSymmetricMatrix), ((s * 2.5).T, pc.SymmetricMatrix)):
            m = pc.materialize(view)
            assert type(m) is cls and not m.is_lazy and m.dtype == dt
            np.testing.assert_array_equal(to_np(m), to_np(view))


def test_3_7_C6_export_guard_is_memory_error_and_complex_none_is_nan_nan():
    """Review 3.7 C-6 leftovers: the export size guard raised RuntimeError (NumPy's class for an
    array it cannot allocate is MemoryError), and None into a complex element gave nan + 0j
    (NumPy: nan + nan j)."""
    m = pc.matrix(np.ones((10, 10)))
    pc.set_export_max_bytes(100)
    try:
        for export in (lambda: pc.to_numpy(m), lambda: np.asarray(m), lambda: m._to_numpy_fast()):
            with pytest.raises(MemoryError, match="ceiling"):
                export()
    finally:
        pc.set_export_max_bytes(None)  # the default
    z = pc.matrix(np.ones((2, 2)), dtype="complex_float64")
    z[0, 0] = None
    a = np.ones((2, 2), dtype=np.complex128)
    a[0, 0] = None
    assert np.isnan(complex(z[0, 0]).real) and np.isnan(complex(z[0, 0]).imag)
    assert np.isnan(a[0, 0].real) and np.isnan(a[0, 0].imag)


def test_3_3_C6_vector_products_warn_about_float32_results():
    """Review 3.3 C-6 (vectors): v @ M, pc.dot and the NumPy-operand products did not warn that
    float32 and float64 operands give float32 (matrix products and vector + vector did)."""
    v32, v64 = pc.vector(np.ones(2), dtype="float32"), pc.vector(np.ones(2))
    m64 = pc.matrix(np.ones((2, 2)))
    products = {"v @ M": lambda: v32 @ m64, "dot": lambda: pc.dot(v32, v64), "v @ v": lambda: v32 @ v64,
                "v @ ndarray": lambda: v32 @ np.ones((2, 2)), "ndarray @ v": lambda: np.ones((2, 2)) @ v32,
                "M @ v": lambda: m64 @ v32}
    for name, f in products.items():
        with pytest.warns(pc.PyCausetDTypeWarning):
            f()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pc.dot(v64, v64), v64 @ m64  # same dtypes: no warning


def test_3_7_C5_matrix_right_hand_sides_are_not_exported():
    """Review 3.7 C-5 leftover: `A[...] = B` with a PyCauset B of A's dtype went through an export
    to NumPy (an extra copy, refused by the export guard for a large B). It is the engine's typed
    copy now; other dtypes keep NumPy's casting (and its warning)."""
    rng = np.random.default_rng(1)
    a, b = rng.random((5, 5)), rng.random((3, 2))
    pc.set_export_max_bytes(16)  # any export would raise
    try:
        for key in ((slice(1, 4), slice(0, 2)), (slice(0, 6, 2), slice(3, 5))):
            m, ref = pc.matrix(a), a.copy()
            m[key] = pc.matrix(b) * 2.0  # a scale view
            ref[key] = b * 2.0
            np.testing.assert_array_equal(to_np(m), ref)
    finally:
        pc.set_export_max_bytes(None)
    m, ref = pc.matrix(np.zeros((3, 3)), dtype="int32"), np.zeros((3, 3), dtype=np.int32)
    with pytest.warns(pc.PyCausetDTypeWarning):  # float64 into int32: NumPy's unsafe cast, warned
        m[0:2, 0:2] = pc.matrix(np.full((2, 2), 2.7))
    ref[0:2, 0:2] = np.full((2, 2), 2.7)
    np.testing.assert_array_equal(to_np(m), ref)


def test_principal_windows_keep_the_structure():
    """Review session 10 (area 3.10 C-3): a principal window of a structured matrix (the same
    rows and columns, a positive step) was a dense copy; it has the source's structure (a causal
    matrix's is the sub-causet). Other windows stay dense; values are NumPy's either way."""
    b = np.triu(np.arange(1, 37).reshape(6, 6) % 5 + 1)
    c = pc.causal_matrix(6, seed=3)
    sources = {
        "triangular": (pc._native._pack_as(pc.matrix(b.astype(float)), "triangular", True), pc.TriangularMatrix),
        "symmetric": (pc._native._pack_as(pc.matrix((b + b.T).astype(float)), "symmetric"), pc.SymmetricMatrix),
        "antisymmetric": (pc._native._pack_as(pc.matrix((b - b.T).astype(float)), "antisymmetric"),
                          pc.AntiSymmetricMatrix),
        "diagonal": (pc.diag(pc.diagonal(pc.matrix(b, dtype="int32"))), pc.DiagonalMatrix),
        "identity": (2 * pc.IdentityMatrix(6), pc.IdentityMatrix),
        "causal": (c, pc.TriangularMatrix),
        "closure": (c - c.T, pc.AntiSymmetricMatrix),
    }
    for name, (m, cls) in sources.items():
        a = to_np(m)
        for key in ((slice(1, 4), slice(1, 4)), (slice(None), slice(None)), (slice(0, 6, 2), slice(0, 6, 2))):
            r = m[key]
            assert type(r) is cls and r.dtype == m.dtype, (name, key, type(r))
            np.testing.assert_array_equal(to_np(r), a[key], err_msg=name)
        for key in ((slice(0, 3), slice(3, 6)), (slice(0, 4, 2), slice(0, 4, 1)), (slice(4, 1, -1), slice(4, 1, -1))):
            r = m[key]
            assert type(r) is pc.DenseMatrix, (name, key)
            np.testing.assert_array_equal(to_np(r), a[key], err_msg=name)
    sub = c[2:5, 2:5]
    assert sub.dtype == "bool" and not sub.has_diagonal  # the sub-causet is a causal matrix
    low = sources["triangular"][0].T
    assert type(low[1:4, 1:4]) is pc.DenseMatrix  # a lower triangle's window


def test_complex_infinities_through_views_and_norms():
    """Found by the vector sweep (session 10). The norm of a complex vector with an infinite
    element was nan (BLAS zdotc mixed inf - inf into the sum; NumPy: inf). Through a view, the
    factor -1 is NumPy's negation (componentwise: -(inf + 0j) = -inf - 0j, it gave -inf + nan j)
    and every other factor NumPy's product (2 * (inf + inf j) = nan + nan j, it gave inf + inf j;
    (inf + 0j) * 2 = inf + nan j, F-113)."""
    z = np.array([complex(np.inf, 1), 1.0 + 0j, complex(np.inf, np.inf), complex(np.inf, 0)])
    v = pc.vector(z)
    assert pc.norm(v) == np.linalg.norm(z) == np.inf
    assert pc.norm(pc.vector(np.array([3 + 4j, 1j]))) == pytest.approx(np.linalg.norm([3 + 4j, 1j]), rel=1e-15)
    with np.errstate(invalid="ignore"):
        for got, want in ((-v, -z), (v * 1j, z * 1j), (v * (2 - 1j), z * (2 - 1j)), (2 * v, 2 * z), (v * 0.5, z * 0.5)):
            np.testing.assert_array_equal(to_np(got), want)
        m = pc.matrix(z.reshape(2, 2))
        np.testing.assert_array_equal(to_np(-m), -z.reshape(2, 2))
    assert complex(pc.sum(-v)) == complex(np.sum(-z))
    with np.errstate(invalid="ignore"):  # NumPy: 2 * (inf + inf j) is nan + nan j, so the norm is nan
        assert np.isnan(pc.norm(2 * v)) and np.isnan(np.linalg.norm(2 * z))
        assert pc.norm(-v) == np.linalg.norm(-z) == np.inf


def test_integer_division_to_float32_warns():
    """DType System section 9 promises a warning whenever a result is narrower than NumPy's;
    8 / 16-bit integer division (float32, NumPy float64) did not warn, for any operand kind."""
    for make in (lambda dt: pc.matrix(np.ones((2, 2)), dtype=dt), lambda dt: pc.vector(np.ones(2), dtype=dt)):
        for dt in ("int8", "uint8", "int16", "bool"):
            x = make(dt)
            # (Divided by a Python int it is float64, as NumPy's, with no notice: session 12,
            # option A; two arrays or a NumPy scalar of 8 / 16 bits keep float32.)
            fs = (lambda: x / x,) if dt == "bool" else (lambda: x / x, lambda: x / np.dtype(dt).type(3))
            for f in fs:
                with pytest.warns(pc.PyCausetDTypeWarning, match="division gives float32"):
                    r = f()
                assert r.dtype == "float32"
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                for g in (lambda: x / 3, lambda: 3 / x):
                    assert g().dtype == "float64"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            make("int32") / 3, make("float32") / 3  # float64 / float32: as NumPy, no notice


def test_max_and_min_norms_propagate_nan():
    """The matrix 1 / -1 norms and the vector inf / -inf norms took std::max_element of the sums,
    which skips a nan unless it comes first: finite where NumPy's max gives nan."""
    a = np.array([[1.0, np.nan], [2.0, 3.0]])
    m = pc.matrix(a)
    for order, np_order in ((1, 1), (-1, -1), (np.inf, np.inf), (-np.inf, -np.inf)):
        assert np.isnan(pc.norm(m, order)) and np.isnan(np.linalg.norm(a, np_order)), order
    for p in (np.inf, -np.inf):
        assert np.isnan(pc.norm(pc.vector([1.0, np.nan, 2.0]), p))
    assert pc.norm(pc.matrix(np.array([[1.0, -4.0], [2.0, 3.0]])), 1) == 7.0


def test_svd_family_refuses_non_finite_input():
    """Maintainer decision (session 11): an SVD-based function of a matrix with an infinite or NaN
    element raises LinAlgError("SVD did not converge"), as NumPy 2.5 does on Windows. LAPACK's
    gesdd is undefined for such input: NumPy 2.5 on Linux returns nan values for an infinity (and
    LAPACK prints "illegal value"), so PyCauset decides the same way everywhere. A NaN raised
    before. cond with p = 1 / inf / 'fro' does not use the SVD (inf, as NumPy); lstsq with a
    non-finite b gives nan."""
    for bad in (np.inf, -np.inf, np.nan):
        m = pc.matrix(np.array([[1.0, bad], [2.0, 3.0]]))
        for f in (lambda: pc.svd(m), lambda: pc.matrix_rank(m), lambda: pc.pinv(m), lambda: pc.norm(m, 2),
                  lambda: pc.norm(m, "nuc"), lambda: pc.cond(m), lambda: pc.cond(m, -2)):
            with pytest.raises(np.linalg.LinAlgError, match="SVD did not converge"):
                f()
    m = pc.matrix(np.array([[1.0, np.inf], [2.0, 3.0]]))
    for p in (1, "fro"):
        assert pc.cond(m, p) == np.inf and np.linalg.cond(np.array([[1.0, np.inf], [2.0, 3.0]]), p) == np.inf
    for b in ([np.inf, 1.0], [np.nan, 1.0]):
        assert np.isnan(to_np(pc.lstsq(pc.matrix(np.eye(2)), pc.vector(b)))).all()


def test_eigh_non_convergence_is_linalg_error():
    """Special-value sweep (session 10): ?heevd not converging on a NaN or an infinity raised
    RuntimeError; NumPy raises LinAlgError("Eigenvalues did not converge")."""
    base = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    for i, j, v in ((2, 0, np.nan), (1, 1, -np.inf)):
        a = base.copy()
        a[i, j] = v
        for np_f, pc_f in ((np.linalg.eigvalsh, lambda m: to_np(pc.eigvalsh(m))),
                           (lambda x: np.linalg.eigh(x)[0], lambda m: to_np(pc.eigh(m)[0]))):
            try:
                want = np_f(a)
            except np.linalg.LinAlgError:  # NumPy's outcome decides: LAPACK's for both
                with pytest.raises(np.linalg.LinAlgError, match="Eigenvalues did not converge"):
                    pc_f(pc.matrix(a))
            else:
                np.testing.assert_array_equal(pc_f(pc.matrix(a)), want)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0), (1, 1), (1, 3), (3, 1), (2, 3)])
def test_square_only_functions_raise_as_numpy(shape):
    """Empty and non-square shapes (area 3.6 item 12; session 10 shape sweep): a non-square operand
    of det, slogdet, inv, solve, eig, eigvals, eigh, eigvalsh, cholesky and matrix_power raised
    ValueError, NumPy LinAlgError ("Last 2 dimensions of the array must be square"); cond of an
    empty matrix raised the norm's ValueError; eig of 0 x 0 raised RuntimeError (empty in NumPy)."""
    a = (np.arange(shape[0] * shape[1]).reshape(shape) % 3 + 1).astype(float)
    m = pc.matrix(a)
    pairs = {
        "det": (np.linalg.det, pc.det), "slogdet": (np.linalg.slogdet, pc.slogdet), "inv": (np.linalg.inv, pc.inv),
        "solve": (lambda x: np.linalg.solve(x, np.ones(x.shape[0])),
                  lambda x: pc.solve(x, pc.vector(np.ones(x.rows())))),
        "eig": (np.linalg.eig, pc.eig), "eigvals": (np.linalg.eigvals, pc.eigvals), "eigh": (np.linalg.eigh, pc.eigh),
        "eigvalsh": (np.linalg.eigvalsh, pc.eigvalsh), "cholesky": (np.linalg.cholesky, pc.cholesky),
        "matrix_power": (lambda x: np.linalg.matrix_power(x, 0), lambda x: pc.matrix_power(x, 0)),
        "cond": (np.linalg.cond, pc.cond),
    }
    for name, (np_f, pc_f) in pairs.items():
        try:
            np_f(a)
        except np.linalg.LinAlgError as e:
            with pytest.raises(np.linalg.LinAlgError, match=str(e)[:20]):
                pc_f(m)
        else:
            pc_f(m)


def test_negating_a_bool_matrix_is_a_type_error():
    """Shape sweep (session 10): -B of a bool matrix, vector or causal matrix raised ValueError;
    NumPy raises TypeError (as for +B, review 3.7 C-15)."""
    for x in (pc.vector(np.ones(2, dtype=bool)), pc.matrix(np.ones((2, 2), dtype=bool)), pc.causal_matrix(3)):
        with pytest.raises(TypeError, match="bitwise_not"):
            -x
    with pytest.raises(TypeError):
        -np.ones(2, dtype=bool)


def test_pickling_a_lower_triangular_matrix_keeps_its_values():
    """Session 10 (pickling the new views): a transposed (lower) TriangularMatrix pickled its
    logical values with the structure "triangular", which unpickling packed as upper: every value
    was lost (T.T, C.T * 2). It is pickled as the upper storage and transposed back."""
    import copy
    import pickle

    t = pc._native._pack_as(pc.matrix(np.triu(np.arange(1.0, 10.0).reshape(3, 3))), "triangular", True)
    c = pc.causal_matrix(5, seed=2)
    for m in (t.T, t.T * 2, c.T, c.T * 2, (0.5 * c).T):
        for f in (lambda x: pickle.loads(pickle.dumps(x)), copy.deepcopy, copy.copy):
            r = f(m)
            assert type(r) is type(m) and r.dtype == m.dtype and r.is_transposed()
            np.testing.assert_array_equal(to_np(r), to_np(m))


def test_pickling_keeps_complex_float16():
    """complex_float16 exports as complex64 (NumPy has no complex32): a pickled complex_float16
    matrix or vector came back complex_float32. The pickle carries the dtype name."""
    import copy
    import pickle

    for x in (pc.matrix(np.arange(4.0).reshape(2, 2) + 1j, dtype="complex_float16"),
              pc.vector(np.arange(3.0) - 1j, dtype="complex_float16")):
        for f in (lambda y: pickle.loads(pickle.dumps(y)), copy.deepcopy):
            r = f(x)
            assert type(r) is type(x) and r.dtype == "complex_float16"
            np.testing.assert_array_equal(to_np(r), to_np(x))


def test_transposed_vectors_index_as_rows_and_ellipsis_fills_nothing():
    """Session 10 indexing sweep: v.T has shape (1, n) but was indexed as 1-D (v.T[2] was an
    element, v.T[0, 2] raised); it is indexed as NumPy's (1, n) array now, reads and writes.
    And `...` in a vector key fills no dimension (v[..., 1] raised "too many indices")."""
    v = pc.vector(np.arange(5.0)) * 2
    t, a = v.T, (np.arange(5.0) * 2).reshape(1, 5)
    for key in ((0, 2), 0, (slice(None), 1), (0, slice(1, 4)), (slice(None), slice(None, None, -2)), (Ellipsis, 1),
                (-1, -1), (np.array([0, 0]), np.array([1, 3]))):
        got = t[key]
        got = to_np(got) if hasattr(got, "dtype") and not isinstance(got, float) else got
        np.testing.assert_array_equal(np.asarray(got), a[key])
    with pytest.raises(IndexError):
        t[2]
    w, ref = pc.vector(np.arange(5.0)).T, np.arange(5.0).reshape(1, 5)
    w[0, 2] = 9
    w[0, 3:5] = [7, 8]
    w[:, 0:1] = [[5]]
    ref[0, 2], ref[0, 3:5], ref[:, 0:1] = 9, [7, 8], [[5]]
    np.testing.assert_array_equal(to_np(w), ref)
    with pytest.raises(IndexError):
        w[1, 0] = 3
    u = pc.vector(np.arange(4.0))
    assert u[..., 1] == u[1, ...] == 1.0
    np.testing.assert_array_equal(to_np(u[...]), np.arange(4.0))


def test_sum_along_an_axis_as_numpy():
    """NumPy's sum(axis=0 / 1 / -1 / -2) for every structure, view and dtype family: the values
    and NumPy's dtype (int64 / uint64 for integers and bool). A causal matrix's row sums (each
    element's future) come from its bits (session 10)."""
    rng = np.random.default_rng(0)
    c = pc.causal_matrix(40, seed=1)
    a = to_np(c)
    b = np.triu(np.arange(1, 26).reshape(5, 5) % 3 + 1)
    cases = [(c, a), (c.T, a.T), (c - c.T, a.astype(np.int32) - a.T.astype(np.int32)), (0.5 * c, 0.5 * a),
             (pc._native._pack_as(pc.matrix(b.astype(float)), "triangular", True) * 2, b * 2.0),
             (pc.diag(pc.diagonal(pc.matrix(b, dtype="int16"))), np.diag(np.diag(b)).astype(np.int16))]
    for dt in ("int8", "int32", "uint8", "float32", "float64", "complex128", "bool"):
        x = rng.integers(0, 5, (4, 6)).astype(dt)
        cases.append((pc.matrix(x), x))
    for m, x in cases:
        for axis in (0, 1, -1, -2):
            got, want = to_np(pc.sum(m, axis=axis)), np.sum(x, axis=axis)
            assert got.dtype == want.dtype, (m, axis, got.dtype, want.dtype)
            np.testing.assert_allclose(got, want, rtol=1e-6)
    native._debug_clear_kernel_trace()
    pc.sum(c, axis=1)
    assert native._debug_last_kernel_trace() == "reduce.sum_rows"
    v = pc.vector([1.0, 2.0])
    assert pc.sum(v, axis=0) == 3.0
    with pytest.raises(np.exceptions.AxisError):
        pc.sum(c, axis=2)
    with pytest.raises(TypeError):
        pc.sum(c, axis=1.0)


def test_ndarray_methods_as_numpy():
    """Session 10: x.sum(axis), x.mean(axis), x.any(), x.all(), x.astype(dtype), x.copy(),
    x.dot(y), x.tolist() on matrices and vectors, each the module function or one engine call.
    Values and dtypes as NumPy's; copy keeps the class and is a new object."""
    rng = np.random.default_rng(0)
    c = pc.causal_matrix(6, seed=1)
    objs = [pc.matrix(rng.integers(-3, 4, (3, 4)).astype(np.int32)), pc.matrix(rng.standard_normal((3, 4))),
            pc.matrix(rng.standard_normal((2, 3)) + 1j), c, c.T * 2, 0.5 * (c - c.T),
            pc.diag(pc.diagonal(pc.matrix(np.diag([1, 2, 3]), dtype="int16"))), pc.IdentityMatrix(3) * 2,
            pc.vector(rng.standard_normal(5)), pc.vector(np.arange(5), dtype="int8") * 3,
            pc.vector(np.array([True, False, True])), pc.UnitVector(4, 1) * 2, pc.matrix(np.zeros((2, 2)))]
    for m in objs:
        a = to_np(m)
        assert m.sum() == pytest.approx(a.sum()) and m.mean() == pytest.approx(a.mean())
        assert m.any() == bool(a.any()) and m.all() == bool(a.all())
        assert m.tolist() == a.tolist()
        if a.ndim == 2:
            np.testing.assert_allclose(to_np(m.sum(axis=0)), a.sum(axis=0))
            np.testing.assert_allclose(to_np(m.mean(axis=1)), a.mean(axis=1))
        for dt, np_dt in (("float32", np.float32), ("bool", bool), ("complex_float64", np.complex128)):
            if np.iscomplexobj(a) and dt != "complex_float64":
                continue
            r = m.astype(dt)
            assert to_np(r).dtype == np_dt
            np.testing.assert_array_equal(to_np(r), a.astype(np_dt))
        k = m.copy()
        assert k is not m and type(k) is type(m) and k.dtype == m.dtype
        np.testing.assert_array_equal(to_np(k), a)
    x = pc.matrix(np.array([[1.7, -2.5]]))
    np.testing.assert_array_equal(to_np(x.astype("int32")), np.array([[1.7, -2.5]]).astype(np.int32))
    m = pc.matrix(np.arange(4.0).reshape(2, 2))
    np.testing.assert_array_equal(to_np(m.dot(m)), np.arange(4.0).reshape(2, 2) @ np.arange(4.0).reshape(2, 2))
    k = m.copy()
    k[0, 0] = 99.0
    assert m[0, 0] == 0.0  # independent


def test_numpy_functions_use_the_methods():
    """np.sum / np.mean / np.any / np.all call the object's method with NumPy's keywords (the
    methods made np.mean(v) raise TypeError on `dtype=None` before they took NumPy's signature)."""
    v = pc.vector([1.0, 2.0, 3.0])
    m = pc.matrix(np.array([[0.0, 1.0], [2.0, 3.0]]))
    a = np.array([[0.0, 1.0], [2.0, 3.0]])
    assert np.mean(v) == 2.0 and np.sum(v) == 6.0 and np.any(v) and not np.all(m)
    assert np.std(v) == pytest.approx(np.std([1.0, 2.0, 3.0]))  # no method: NumPy converts
    for f in (np.sum, np.mean, np.any, np.all):
        for axis in (0, 1):
            np.testing.assert_array_equal(to_np(f(m, axis=axis)), f(a, axis=axis))
    with pytest.raises(TypeError, match="keepdims"):
        np.sum(m, keepdims=True)


def test_bitwise_results_keep_the_implied_structure():
    """Session 10 structure sweep: every & | ^ result but bit triangle with bit triangle was
    dense. & follows the product's zero pattern, | and ^ the sum's (A | A.T is symmetric); with a
    scalar, & k / | 0 / ^ 0 keep zeros and any k keeps symmetry; an antisymmetric operand gives no
    symmetry (bitwise operations are not odd). Values are NumPy's."""
    c = pc.causal_matrix(5, seed=1)
    t = np.triu(np.arange(25).reshape(5, 5) % 4)
    s = np.arange(25).reshape(5, 5) % 3 + np.arange(25).reshape(5, 5).T % 3
    pm = {"C": c, "T": pc._native._pack_as(pc.matrix(t, dtype="int32"), "triangular", True),
          "D": pc.diag(pc.diagonal(pc.matrix(np.diag([1, 2, 3, 4, 5]), dtype="int32"))),
          "S": pc._native._pack_as(pc.matrix(s, dtype="int32"), "symmetric"),
          "A": pc._native._pack_as(pc.matrix(t - t.T, dtype="int32"), "antisymmetric"),
          "M": pc.matrix(np.arange(25).reshape(5, 5) % 7, dtype="int32")}
    an = {k: to_np(v) for k, v in pm.items()}
    expected = {"C&True": "TriangularMatrix", "C|False": "TriangularMatrix", "C|True": "DenseMatrix",
                "T&3": "TriangularMatrix", "T|0": "TriangularMatrix", "T|1": "DenseMatrix",
                "D&3": "DiagonalMatrix", "S&3": "SymmetricMatrix", "S|1": "SymmetricMatrix",
                "S^S": "SymmetricMatrix", "T&D": "DiagonalMatrix", "T|D": "TriangularMatrix",
                "T^T": "TriangularMatrix", "A|0": "AntiSymmetricMatrix", "A&3": "DenseMatrix",
                "A^A": "DenseMatrix", "S&A": "DenseMatrix", "M|M.T": "SymmetricMatrix", "T&M": "TriangularMatrix",
                "C&C": "TriangularMatrix"}
    for expr, cls in expected.items():
        got = eval(expr, {}, pm)
        assert type(got).__name__ == cls, (expr, type(got).__name__)
        np.testing.assert_array_equal(to_np(got), eval(expr, {}, an), err_msg=expr)


def test_comparisons_keep_a_triangle_or_diagonal():
    """Session 10: comparison results were dense bool. Where f(0, 0) is False the zeros stay
    False: (C @ C) > 0 (the pairs joined by a 2-chain) is a bool triangle, D != 0 a bool diagonal,
    T != D a triangle; T == 0 and T >= 0 stay dense, and a lower triangle keeps its (transposed)
    triangle (VERIFY 388). Values are NumPy's, and the links C & ~((C @ C) > 0) stay triangular."""
    c = pc.causal_matrix(8, seed=1)
    ci = to_np(c).astype(np.int32)
    t = np.triu(np.arange(36).reshape(6, 6) % 4).astype(float)
    pm = {"C2": c @ c, "C": c, "T": pc._native._pack_as(pc.matrix(t), "triangular", True),
          "D": pc.diag(pc.diagonal(pc.matrix(np.diag([1.0, 0, 3, 4, 0, 2])))), "I": pc.IdentityMatrix(6)}
    an = {"C2": ci @ ci, "C": ci, "T": t, "D": np.diag([1.0, 0, 3, 4, 0, 2]), "I": np.eye(6)}
    expected = {"C2>0": "TriangularMatrix", "C2>C": "TriangularMatrix", "T!=0": "TriangularMatrix",
                "T>1": "TriangularMatrix", "0<T": "TriangularMatrix", "T==0": "DenseMatrix", "T>=0": "DenseMatrix",
                "D!=0": "DiagonalMatrix", "D>0.5": "DiagonalMatrix", "I!=0": "DiagonalMatrix",
                "T!=D": "TriangularMatrix", "T>T": "TriangularMatrix", "T==T": "DenseMatrix",
                "T.T>0": "TriangularMatrix"}
    for expr, cls in expected.items():
        got = eval(expr, {}, pm)
        assert type(got).__name__ == cls and got.dtype == "bool", (expr, type(got).__name__)
        np.testing.assert_array_equal(to_np(got), eval(expr, {}, an), err_msg=expr)
    links = c & ~((c @ c) > 0)
    assert type(links) is pc.TriangularMatrix and links.dtype == "bool"
    np.testing.assert_array_equal(to_np(links), (ci > 0) & ~((ci @ ci) > 0))


def test_scalar_bitwise_and_comparison_fast_paths_as_numpy():
    # Session 10: a scalar operand was broadcast into an n x n copy element by element, the
    # comparison widened its matrix to int64 first, and a bit triangle went out through int64
    # rows. The bulk paths (fill / row copy, the matrix in its own dtype, word shifts) must give
    # NumPy's values for every orientation, dtype, storage and view.
    rng = np.random.default_rng(10)
    for n in (1, 2, 63, 64, 65, 130):
        c = pc.causal_matrix(n, seed=n)
        cn = to_np(c)
        refl = pc._native._pack_as(pc.matrix(np.triu(np.ones((n, n), dtype=bool))), "triangular", True)
        for m, a in ((c, cn), (refl, np.triu(np.ones((n, n), dtype=bool))), (c.T, cn.T)):
            for k in (True, False, 0, 1, 2, -1):
                for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
                    np.testing.assert_array_equal(to_np(op(m, k)), op(a, k), err_msg=f"{n} {op} {k}")
                    np.testing.assert_array_equal(to_np(op(k, m)), op(k, a), err_msg=f"{n} {k} {op}")
            for k in (True, False):
                for op in (operator.and_, operator.or_, operator.xor):
                    np.testing.assert_array_equal(to_np(op(m, k)), op(a, k))
                    np.testing.assert_array_equal(to_np(op(k, m)), op(k, a))
            np.testing.assert_array_equal(to_np(~m), ~a)
        for dt in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint64, np.float32, np.float64):
            x = rng.integers(0, 9, (n, n)).astype(dt)
            if np.issubdtype(dt, np.floating) and n > 1:
                x[0, 1] = np.nan
            tri = np.triu(x)
            d = pc.matrix(x)
            t = pc._native._pack_as(pc.matrix(tri), "triangular", True)
            for m, a in ((d, x), (t, tri), (d.T, x.T), (t.T, tri.T), (d * 2, x * 2)):
                for k in (4, 4.5, -1, np.nan):
                    if np.issubdtype(dt, np.unsignedinteger) and k == -1 and dt == np.uint64:
                        continue
                    for op in (operator.lt, operator.ge, operator.eq, operator.ne):
                        np.testing.assert_array_equal(to_np(op(m, k)), op(a, k), err_msg=f"{dt} {n} {op} {k}")
                        np.testing.assert_array_equal(to_np(op(k, m)), op(k, a), err_msg=f"{dt} {n} {k} {op}")
                if np.issubdtype(dt, np.integer):
                    for op in (operator.and_, operator.or_, operator.xor):
                        np.testing.assert_array_equal(to_np(op(m, 3)), op(a, dt(3)))
                        np.testing.assert_array_equal(to_np(op(3, m)), op(dt(3), a))
            if np.issubdtype(dt, np.integer):
                v = rng.integers(0, 9, n).astype(dt)
                np.testing.assert_array_equal(to_np(d | pc.vector(v)), x | v)


def test_bitwise_over_packed_storage_as_numpy():
    # Session 10 (atlas timing): structured results of & | ^ were computed dense and packed (3x
    # NumPy's time for symmetric operands); now the op runs over the stored elements when the
    # operands share the result's layout. ~ of a symmetric matrix is symmetric (as S | k).
    rng = np.random.default_rng(11)
    n = 9
    pack = pc._native._pack_as

    def sym(dt):
        x = rng.integers(0, 30, (n, n)).astype(dt)  # x + x.T and its double fit int8
        x = x + x.T
        return pack(pc.matrix(x), "symmetric", False), x

    def tri(dt, diag):
        x = np.triu(rng.integers(1, 50, (n, n)), 0 if diag else 1).astype(dt)
        return pack(pc.matrix(x), "triangular", diag), x

    def anti(dt):
        x = rng.integers(0, 50, (n, n)).astype(dt)
        x = x - x.T
        return pack(pc.matrix(x), "antisymmetric", False), x

    def diag(dt):
        x = np.diag(rng.integers(0, 50, n)).astype(dt)
        return pack(pc.matrix(x), "diagonal", False), x

    ops = (operator.and_, operator.or_, operator.xor)
    for dt in (np.int8, np.int32, np.uint16, np.int64):
        s1, a1 = sym(dt)
        s2, a2 = sym(np.int16)
        t1, b1 = tri(dt, True)
        t2, b2 = tri(dt, True)
        u1, c1 = tri(dt, False)
        d1, e1 = diag(dt)
        k1, f1 = anti(np.int32)
        eye = pc.identity(n, dtype=np.dtype(dt).name)
        cases = [
            (s1, a1, s1, a1, "SymmetricMatrix"), (s1, a1, s2, a2, "SymmetricMatrix"),
            (s1, a1, s1.T, a1.T, "SymmetricMatrix"), (s1 * 2, a1 * 2, s1, a1, "SymmetricMatrix"),
            (t1, b1, t2, b2, "TriangularMatrix"), (t1, b1, u1, c1, None),
            (d1, e1, eye, np.eye(n, dtype=dt), "DiagonalMatrix"),
            (t1, b1, t2.T, b2.T, None), (k1, f1, k1, f1, None),
        ]
        for x, a, y, b, cls in cases:
            for op in ops:
                r = op(x, y)
                np.testing.assert_array_equal(to_np(r), op(a, b), err_msg=f"{dt} {op} {type(x).__name__}")
                if cls:
                    assert type(r).__name__ == cls, (dt, op, type(r).__name__, cls)
        for m, a in ((s1, a1), (t1, b1), (d1, e1), (k1, f1), (k1.T, f1.T)):
            for op in ops:
                for k in (0, 5):
                    np.testing.assert_array_equal(to_np(op(m, k)), op(a, np.asarray(k).astype(a.dtype)))
                    np.testing.assert_array_equal(to_np(op(k, m)), op(np.asarray(k).astype(a.dtype), a))
        assert type(k1 | 0).__name__ == "AntiSymmetricMatrix"
        np.testing.assert_array_equal(to_np(k1.T ^ 0), f1.T)
        for m, a in ((s1, a1), (s1 * 2, a1 * 2), (s1.T, a1.T)):  # (x 2 fits int8: a factor view)
            r = ~m
            assert type(r).__name__ == "SymmetricMatrix"
            np.testing.assert_array_equal(to_np(r), ~a)
    c = pc.causal_matrix(n, seed=2)
    cl = c + c.T  # an int32 closure
    cn = to_np(cl)
    np.testing.assert_array_equal(to_np(~cl), ~cn)
    np.testing.assert_array_equal(to_np(cl | cl), cn | cn)
    b = c | c.T  # bool symmetric storage (bytes), plain and under a conjugation flag (a no-op)
    bn = to_np(b)
    for x in (b, b.conj(), b.H):
        for op in ops:
            np.testing.assert_array_equal(to_np(op(x, b)), op(bn, bn))
            np.testing.assert_array_equal(to_np(op(x, True)), op(bn, True))
        np.testing.assert_array_equal(to_np(~x), ~bn)


@pytest.mark.parametrize("lazy", [True, False])
def test_integer_identity_scalar_ops_keep_the_structure(lazy):
    # Session 10: `pc.identity(n, dtype="int32") * 2` was a dense n x n matrix (float identities
    # were factor views). Now k * I is the identity's factor view with lazy evaluation on or off,
    # and other zero-preserving ops (* 0.5, / 2) give the diagonal of n values.
    before = pc._native._get_lazy()
    pc._native._set_lazy(lazy)
    try:
        for dt in ("int8", "int32", "int64", "uint16"):
            eye, ref = pc.identity(6, dtype=dt), np.eye(6, dtype=dt)
            k = 3 if dt.startswith("u") else -3
            for r, e, cls in ((eye * 2, ref * 2, "IdentityMatrix"), (eye * k, ref * k, "IdentityMatrix"),
                              ((eye * 2) * 5, ref * 10, "IdentityMatrix"), (eye * 0.5, ref * 0.5, "DiagonalMatrix"),
                              (eye / 4, ref / 4, "DiagonalMatrix"), (eye + 1, ref + 1, "DenseMatrix")):
                assert type(r).__name__ == cls, (dt, cls, type(r).__name__)
                np.testing.assert_allclose(to_np(r), e)
            if not dt.startswith("u"):
                assert type(-eye).__name__ == "IdentityMatrix"
                np.testing.assert_array_equal(to_np(-eye), -ref)
        big = pc.identity(1 << 40, dtype="int32") * 2  # O(1): no n x n storage
        assert big[5, 5] == 2 and big[5, 6] == 0
    finally:
        pc._native._set_lazy(before)


def test_diag_and_diagonal_follow_numpy():
    # Maintainer decision (session 10): pc.diagonal(A, offset) extracts the diagonal as a vector,
    # as np.diagonal; pc.diag(v) builds the DiagonalMatrix from a 1-D input and extracts from a
    # 2-D one, as np.diag. pc.diagonal(v) used to build the matrix.
    rng = np.random.default_rng(12)
    pack = pc._native._pack_as
    for dt in ("bool", "int8", "int32", "int64", "uint16", "uint64", "float16", "float32", "float64",
               "complex_float32", "complex_float64"):
        npdt = {"complex_float32": np.complex64, "complex_float64": np.complex128}.get(dt, dt)
        x = rng.integers(-5, 6, (6, 6))
        if dt == "bool":
            x = x > 0
        elif dt.startswith("u"):
            x = np.abs(x)
        x = x.astype(npdt)
        if dt == "int64":
            x[2, 2] = 2**61 + 1  # exact beyond 2^53 (and x 2 fits int64)
        if dt.startswith("complex"):
            x = x + 1j * rng.integers(-3, 4, (6, 6)).astype(npdt)
        sym = (x | x.T) if dt == "bool" else x + x.T
        cases = [(pc.matrix(x), x), (pc.matrix(x).T, x.T), (pc.matrix(x)[1:5, 0:6], x[1:5, 0:6]),
                 (pack(pc.matrix(np.triu(x)), "triangular", True), np.triu(x)),
                 (pack(pc.matrix(sym), "symmetric", False), sym)]
        if dt not in ("bool",) and not dt.startswith("u"):
            cases.append((pc.matrix(x) * 2, x * np.asarray(2).astype(npdt)))
            anti = x - x.T
            cases.append((pack(pc.matrix(anti), "antisymmetric", False), anti))
        tri = pack(pc.matrix(np.triu(x)), "triangular", True)
        cases.append((tri[1:5, 1:5], np.triu(x)[1:5, 1:5]))  # a structured window
        for m, a in cases:
            for off in (0, 1, -1, 2, -3, 5, -5, 6, -7):
                r = pc.diagonal(m, off)
                e = np.diagonal(a, off)
                assert str(r.dtype) == dt, (dt, r.dtype)
                np.testing.assert_array_equal(to_np(r), e, err_msg=f"{dt} {off}")
            np.testing.assert_array_equal(to_np(m.diagonal()), np.diagonal(a))
            np.testing.assert_array_equal(to_np(pc.diag(m)), np.diag(a))
            np.testing.assert_array_equal(to_np(pc.diagonal(m, 0, 1, 0)), np.diagonal(a, 0, 1, 0))
            np.testing.assert_array_equal(to_np(np.diagonal(m)), np.diagonal(a))  # NumPy calls the method
    c = pc.causal_matrix(5, seed=1)
    np.testing.assert_array_equal(to_np(pc.diagonal(c, 1)), np.diagonal(to_np(c), 1))
    np.testing.assert_array_equal(to_np(pc.diagonal(c + c.T)), np.zeros(5))
    np.testing.assert_array_equal(to_np(pc.diagonal(2 * pc.identity(4, dtype="int32"))), [2, 2, 2, 2])
    d = pc.diag([1, 2, 3])
    assert type(d).__name__ == "DiagonalMatrix" and d.dtype == "int32"
    np.testing.assert_array_equal(to_np(pc.diag(pc.vector([1.0, 2.0]))), np.diag([1.0, 2.0]))
    np.testing.assert_array_equal(to_np(pc.diag([[1, 2], [3, 4]], 1)), [2])
    with pytest.raises(ValueError):
        pc.diagonal(pc.vector([1.0, 2.0]))
    with pytest.raises(TypeError):
        pc.diag([1, 2], 1)
    with pytest.raises(ValueError):
        pc.diagonal(pc.matrix(np.eye(2)), 0, 1, 1)


def test_links_is_the_engine_triangle():
    # Maintainer decision (session 10): CausalSet.links() returns the packed bool triangle (it
    # was a dense NumPy bool array).
    c = pc.causet(n=60, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=3)
    L = c.links()
    assert isinstance(L, pc.TriangularMatrix) and L.dtype == "bool"
    C = to_np(c.C)
    ci = C.astype(np.int64)
    np.testing.assert_array_equal(to_np(L), C & ~((ci @ ci) > 0))
    assert int(L.sum()) == int(np.count_nonzero(C & ~((ci @ ci) > 0)))


def test_max_min_and_value_bounds_as_numpy():
    # PLAN F1.1 (session 10): one engine reduction for NumPy's max / min, which is also the value
    # bounds. Exact for every dtype (uint64 and int64 beyond 2^53), every structure (implicit
    # zeros count) and view; nan as NumPy; bool as any / all; cached until a write.
    rng = np.random.default_rng(13)
    pack = pc._native._pack_as
    for dt in ("bool", "int8", "int16", "int32", "int64", "uint8", "uint64", "float16", "float32", "float64",
               "complex_float32", "complex_float64"):
        npdt = {"complex_float32": np.complex64, "complex_float64": np.complex128}.get(dt, dt)
        x = rng.integers(-50, 50, (7, 7))
        if dt == "bool":
            x = x > 0
        elif dt.startswith("u"):
            x = np.abs(x) + 1
        x = x.astype(npdt)
        if dt == "int64":
            x[1, 2], x[3, 4] = 2**61 + 1, -(2**61) - 3  # beyond 2^53; x 2 fits int64
        if dt == "uint64":
            x[1, 2] = 2**64 - 5
        if dt.startswith("complex"):
            x = x + 1j * rng.integers(-5, 5, (7, 7)).astype(npdt)
        sym = (x | x.T) if dt == "bool" else x + x.T
        cases = [(pc.matrix(x), x), (pc.matrix(x).T, x.T), (pc.matrix(x)[1:4, 2:7], x[1:4, 2:7]),
                 (pack(pc.matrix(np.triu(x)), "triangular", True), np.triu(x)),
                 (pack(pc.matrix(np.triu(x)), "triangular", True)[1:5, 1:5], np.triu(x)[1:5, 1:5]),
                 (pack(pc.matrix(sym), "symmetric", False), sym),
                 (pc.diag(np.diagonal(x).copy()), np.diag(np.diagonal(x))),
                 (pc.vector(x[0]), x[0])]
        if dt not in ("bool", "uint8", "uint64"):
            cases.append((pc.matrix(x) * 2, x * np.asarray(2).astype(npdt)))  # fits int8: a factor view
            cases.append((-pc.matrix(x), -x))
            anti = x - x.T
            cases.append((pack(pc.matrix(anti), "antisymmetric", False), anti))
        for m, a in cases:
            for f, g in ((pc.max, np.max), (pc.min, np.min)):
                got, want = f(m), g(a)
                assert got == want, (dt, f.__name__, got, want)
                assert type(got) is type(want.item()), (dt, type(got), type(want.item()))
            assert m.max() == np.max(a) and m.min() == np.min(a)
            assert np.max(m) == np.max(a)  # NumPy calls the method
            vb = m.value_bounds
            if dt.startswith("complex"):
                assert vb is None
            else:
                assert vb == (np.min(a).item(), np.max(a).item())
    c = pc.causal_matrix(6, seed=2)
    assert (pc.min(c), pc.max(c)) == (False, True) and c.value_bounds == (False, True)
    assert (pc.min(c + c.T), pc.max(c + c.T)) == (0, 1)
    assert (pc.min(0.5 * (c - c.T)), pc.max(0.5 * (c - c.T))) == (-0.5, 0.5)
    assert (pc.min(pc.identity(3) * -2), pc.max(pc.identity(3) * -2)) == (-2.0, 0.0)
    f = pc.matrix(np.array([[1.0, np.nan], [3.0, -1.0]]))
    assert np.isnan(pc.max(f)) and np.isnan(pc.min(f)) and f.value_bounds is None
    with pytest.raises(ValueError):
        pc.max(pc.matrix(np.zeros((0, 3))))
    with pytest.raises(TypeError):
        pc.max(pc.matrix(np.eye(2)), axis=0)
    # A write drops the cached bounds: the next answer is the new data's.
    m = pc.matrix(np.array([[1, 2], [3, 4]], dtype=np.int32))
    assert m.value_bounds == (1, 4)
    m[0, 0] = -9
    assert m.value_bounds == (-9, 4)
    m[1, 1] = 100
    assert pc.max(m) == 100


def test_value_bounds_are_saved_with_the_file(tmp_path):
    m = pc.matrix(np.array([[1, 2], [3, 2**40]], dtype=np.int64))
    assert m.value_bounds == (1, 2**40)
    pc.save(m, tmp_path / "m.pycauset")
    hits = pc._native._derived_cache_stats()[0]
    r = pc.load(tmp_path / "m.pycauset")
    assert r.value_bounds == (1, 2**40)
    assert pc._native._derived_cache_stats()[0] == hits + 1  # from the file, no scan


def test_value_bounds_choose_the_elementwise_dtype():
    # PLAN F1.4a (maintainer decision: no silent wrapping): + - * of integer operands.
    i8 = lambda x: pc.matrix(np.array(x, dtype=np.int8))  # noqa: E731
    assert (i8([[1, 2]]) + i8([[3, 4]])).dtype == "int8"  # fits NumPy's dtype: NumPy's
    r = i8([[100, 2]]) + i8([[100, 4]])
    assert r.dtype == "int16" and to_np(r).tolist() == [[200, 6]]
    r = i8([[100, -100]]) * i8([[100, 100]])
    assert r.dtype == "int16" and to_np(r).tolist() == [[10000, -10000]]
    u = pc.matrix(np.array([[1, 5]], dtype=np.uint8)) - pc.matrix(np.array([[3, 1]], dtype=np.uint8))
    assert u.dtype == "int16" and to_np(u).tolist() == [[-2, 4]]
    # The bound passes 64 bits but no element does: computed exactly, not refused.
    a = pc.matrix(np.array([[2**62, 0]], dtype=np.int64))
    b = pc.matrix(np.array([[0, 2**62]], dtype=np.int64))
    assert to_np(a + b).tolist() == [[2**62, 2**62]]  # bound [0, 2^63]; every element fits
    r = a + a + a  # 3 * 2^62 does not fit int64: uint64 (non-negative past int64; VERIFY 58)
    assert r.dtype == "uint64" and to_np(r).tolist() == [[3 * 2**62, 0]]
    with pytest.raises(OverflowError):
        a + a + a + a + a  # 5 * 2^62 does not fit uint64
    with pytest.raises(OverflowError):
        (a - b) * 3  # [-2^62, 2^62] * 3: the range needs a sign, int64, and 3 * 2^62 does not fit it
    big = pc.matrix(np.array([[2**63 + 5]], dtype=np.uint64))
    assert to_np(big + pc.matrix(np.array([[1]], dtype=np.uint64))).tolist() == [[2**63 + 6]]
    with pytest.raises(OverflowError):
        big + big
    # Broadcasting: a vector row against a matrix.
    r = i8([[100, 1], [2, 3]]) + pc.vector(np.array([100, 1], dtype=np.int8))
    assert r.dtype == "int16" and to_np(r).tolist() == [[200, 2], [102, 4]]


def test_phase_4_1_public_methods_the_coverage_run_found_unexecuted():
    # Session 11 coverage pass (PLAN 4.1): public methods no test called.
    from pycauset._internal.persistence import _Cursor, _decode_value, _encode_value
    from pycauset._internal.submatrix_view import SubmatrixView

    c = pc.causet(n=12, seed=4)
    assert len(c) == 12 and repr(c).startswith("<CausalSet n=12")
    st = pc.spacetime.MinkowskiDiamond(2)
    assert repr(st) == "MinkowskiDiamond(dimension=2)"
    assert st.is_causal([0.1, 0.0], [0.6, 0.05]) and not st.is_causal([0.1, 0.0], [0.2, 0.4])
    v = SubmatrixView(pc.matrix(np.arange(9.0).reshape(3, 3)), 1, 1, 2, 2)
    assert str(v) == repr(v)
    for value in (-5, -(2**63), 2**64 - 1, 3, True, 1.5):
        assert _decode_value(_Cursor(_encode_value(value))) == value


def test_phase_4_1_engine_paths_the_cpp_coverage_run_found_unexecuted():
    # Session 11 C++ coverage pass (PLAN 4.1): reachable engine paths no test ran.
    native = pc._native
    # A Python int past int64 is a uint64 scalar (ScalarArg::from_uint64).
    m = pc.matrix(np.array([[1, 2], [3, 4]], dtype=np.uint64))
    r = m + 2**63
    assert r.dtype == "uint64"
    np.testing.assert_array_equal(to_np(r), np.array([[1, 2], [3, 4]], dtype=np.uint64) + np.uint64(2**63))
    assert m.is_temporary and pc.vector([1.0, 2.0]).is_temporary
    v = pc.vector([1.0, 2.0])
    v[0] = 5.0
    np.testing.assert_array_equal(to_np(v), [5.0, 2.0])
    np.testing.assert_array_equal(to_np(v.transpose()), [[5.0, 2.0]])
    d = pc.DiagonalMatrix(3)
    d[1, 1] = 7.0
    assert d[1, 1] == 7.0 and d[-1, -1] == 0.0
    assert native._physical_cores() >= 1
    # Integer structured matrix times a complex vector: row blocks through zgemv.
    t = pc.TriangularMatrix(3, dtype="int8")
    t[0, 1], t[1, 2], t[0, 2] = 2, -3, 4
    x = np.array([1, 2j, 3])
    tx = to_np(t @ pc.vector(x))
    assert native._debug_last_kernel_trace() == "cpu.matvec.rows_c128"
    np.testing.assert_allclose(tx, to_np(t) @ x)
    # lstsq in float32 and complex64 (?gelsd at the operands' precision).
    rng = np.random.default_rng(3)
    for dt in (np.float32, np.complex64):
        A = rng.standard_normal((5, 3)).astype(dt)
        B = rng.standard_normal((5, 2)).astype(dt)
        if dt is np.complex64:
            A = A + 1j * rng.standard_normal((5, 3)).astype(np.float32)
        got = pc.lstsq(pc.matrix(A), pc.matrix(B))
        assert native._debug_last_kernel_trace() == "cpu.lstsq.gelsd"
        np.testing.assert_allclose(to_np(got), np.linalg.lstsq(A, B, rcond=None)[0], rtol=1e-4, atol=1e-5)


def test_identity_is_read_only_with_one_error_whatever_its_factor():
    # A plain identity raised the engine's RuntimeError, a scaled one TypeError (session 11).
    for I in (pc.identity(3), pc.identity(3) * 2, pc.identity(3, dtype="int8"), pc.identity(3).T):
        for key in ((0, 0), (0, 1), slice(None), (slice(0, 2), 1)):
            with pytest.raises(TypeError, match="read-only"):
                I[key] = 5


def test_phase_4_2_init_is_a_facade():
    # Session 11 (PLAN 4.2 / 4.4): the public functions live in _internal/api/; __init__.py only
    # sets the environment, re-exports and builds __all__ (it was 1,600 lines of definitions).
    import ast
    import inspect
    from pathlib import Path

    src = Path(pc.__file__).read_text()
    defs = [n.name for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    # (A Windows wheel's __init__.py also holds delvewheel's DLL-directory patch.)
    assert [d for d in defs if not d.startswith("_delvewheel_patch")] == ["__getattr__", "__dir__"]
    assert len(src.splitlines()) < 400
    for name in ("matrix", "matmul", "save", "set_backing_dir", "diag", "plot_hasse"):
        assert inspect.getmodule(getattr(pc, name)).__name__.startswith("pycauset._internal.api.")


@pytest.mark.parametrize("dt", [np.float32, np.float64, np.complex64, np.complex128])
def test_dense_matvec_is_one_gemv_with_the_view_folded_in(dt):
    # Session 11: dense float / complex matvec went through the general product with an n x 1
    # right-hand side (complex64 0.29 ms vs NumPy 0.04 at n = 1024) and wrote a conjugated view
    # out first (5 ms). Now one ?gemv whatever the view; values as NumPy's (float tolerance).
    rng = np.random.default_rng(4)
    n, m = 37, 23
    a = rng.standard_normal((n, m)).astype(dt)
    if np.iscomplexobj(a):
        a = (a + 1j * rng.standard_normal((n, m))).astype(dt)
    A = pc.matrix(a)
    tol = dict(rtol=2e-5, atol=2e-5) if dt in (np.float32, np.complex64) else dict(rtol=1e-12, atol=1e-12)
    views = {"plain": (A, a), "T": (A.T, a.T), "conj": (A.conj(), a.conj()), "H": (A.conj().T, a.conj().T),
             "scaled": (A * 3, a * 3), "scaled_conj": ((A * 2).conj().T, (a * 2).conj().T)}
    for name, (M, ref) in views.items():
        x = rng.standard_normal(ref.shape[1]).astype(dt)
        y = M @ pc.vector(x)
        assert pc._debug_last_kernel_trace() == "cpu.matvec.gemv", name
        np.testing.assert_allclose(to_np(y), ref @ x, err_msg=name, **tol)
        w = rng.standard_normal(ref.shape[0]).astype(dt)
        z = pc.vector(w) @ M
        assert pc._debug_last_kernel_trace() == "cpu.matvec.gemv", name
        np.testing.assert_allclose(to_np(z), w @ ref, err_msg=name, **tol)
        s = pc.vector(x) * 2  # a scaled vector: its factor folds into alpha too
        np.testing.assert_allclose(to_np(M @ s), ref @ (2 * x), err_msg=name, **tol)


@pytest.mark.parametrize("dt", [np.bool_, np.int8, np.uint16, np.int32, np.float32, np.float64])
def test_same_dtype_comparisons_run_in_their_own_type(dt):
    # Session 11: a == b of two int8 / bool matrices widened both to 64 bits first (int8 3.9 ms,
    # bool 4.7 ms vs NumPy 0.16 / 0.14 at n = 1024). Now in the dtype (bool word by word); the
    # values are NumPy's, a row that is not whole words included, and broadcasting a row too.
    rng = np.random.default_rng(7)
    shape = (37, 70)
    a = (rng.random(shape) * 3).astype(dt) if dt is not np.bool_ else rng.random(shape) < 0.5
    b = (rng.random(shape) * 3).astype(dt) if dt is not np.bool_ else rng.random(shape) < 0.5
    A, B = pc.matrix(a), pc.matrix(b)
    import operator
    for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
        np.testing.assert_array_equal(to_np(op(A, B)), op(a, b), err_msg=op.__name__)
        assert pc._debug_last_kernel_trace().startswith("zip.")
        row = b[:1]
        np.testing.assert_array_equal(to_np(op(A, pc.matrix(row))), op(a, row), err_msg=op.__name__)


@pytest.mark.parametrize("dt", [np.int8, np.uint8, np.int16, np.uint32, np.int64, np.uint64])
def test_integer_scalar_comparisons_inside_and_outside_the_dtype(dt):
    # Session 11: an integer scalar that fits the dtype compares in it; one outside the dtype's
    # range gives every element the same answer (NumPy's values, both sides).
    import operator
    info = np.iinfo(dt)
    a = np.linspace(info.min, info.max, 70 * 3).astype(dt).reshape(3, 70)
    A = pc.matrix(a)
    edges = (int(info.max), int(info.min), int(info.max) + 1, int(info.min) - 1)
    for k in (0, 1, -1, 100, *edges, 2**64, 2**70, -(2**70)):
        for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
            want = op(a.astype(object), k)
            np.testing.assert_array_equal(to_np(op(A, k)), want.astype(bool), err_msg=f"{op.__name__} {k}")


def test_comparisons_with_ints_beyond_64_bits_answer_as_numpy():
    # Session 11: `A < 2**70` raised TypeError (the scalar has no engine dtype); NumPy 2 answers.
    import operator
    a = np.array([[1.5, -3.0], [float(2**65), 7.0]])
    for k in (2**64, 2**70, -(2**70)):
        for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
            np.testing.assert_array_equal(to_np(op(pc.matrix(a), k)), op(a, k))
            v = np.array([1, 2], dtype=np.int16)
            np.testing.assert_array_equal(to_np(op(pc.vector(v), k)), op(v, k))


def test_causet_from_a_matrix_alone_takes_its_size():
    # Session 11: pc.causet(matrix=C) raised "Must provide either 'n' or 'density'".
    C = pc.causet(n=30, seed=2).causal_matrix  # a transitive order (validated)
    c = pc.causet(matrix=C)
    # The set's matrix shares C's storage (no copy; copy on write) and is the set's source.
    assert len(c) == 30 and native._storage_version(c.causal_matrix) == native._storage_version(C)
    assert c.causal_matrix.writeable
    with pytest.raises(ValueError):
        pc.causet(n=31, matrix=C)


def test_bool_transposes_copy_and_write_out_by_bit_blocks():
    # Session 11: C.T.copy() and materialize(D.T) of bool matrices raised ValueError ("scalar
    # operation: unsupported result dtype bool"); a transposed bool matrix is now written out by
    # 64 x 64 bit-block transposes (it went through int64 rows).
    rng = np.random.default_rng(3)
    C = pc.causet(n=200, seed=5).C
    c = to_np(C).astype(bool)
    for n, m in ((1, 1), (63, 65), (64, 64), (130, 70)):
        d = rng.random((n, m)) < 0.4
        D = pc.matrix(d)
        np.testing.assert_array_equal(to_np(D.T.copy()), d.T)
        np.testing.assert_array_equal(to_np(pc.materialize(D.T)), d.T)
        np.testing.assert_array_equal(to_np(D.T == D.T), np.ones((m, n), bool))
    for X, want in ((C.T, c.T), (pc.materialize(C.T), c.T)):
        got = X.copy()
        assert got.dtype == "bool"
        np.testing.assert_array_equal(to_np(got), want)
    y = C.T.copy()
    y[5, 0] = not bool(y[5, 0])  # a copy: the original keeps its bits
    np.testing.assert_array_equal(to_np(C), c)


@pytest.mark.parametrize("op", [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge,
                                operator.and_, operator.or_, operator.xor])
def test_causal_matrix_comparisons_and_bit_ops_on_the_bits(op):
    # PLAN 6.7 (session 11): comparisons of causal matrices and their transposes ran on int64
    # rows (C == D at n = 4000: 20 ms vs NumPy 1.8): now packed words; != < > of two causal
    # matrices keep the triangle, word by word over the packed rows.
    n = 150
    C = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(3), seed=1).C
    D = pc.causet(n=n, spacetime=pc.spacetime.MinkowskiDiamond(3), seed=2).C
    c, d = to_np(C).astype(bool), to_np(D).astype(bool)
    G = pc.matrix(np.random.default_rng(1).random((n, n)) < 0.5)
    g = to_np(G).astype(bool)
    for X, x in ((C, c), (C.T, c.T), (G, g), (G.T, g.T)):
        for Y, y in ((D, d), (D.T, d.T), (G, g), (C, c)):
            np.testing.assert_array_equal(to_np(op(X, Y)).astype(bool), op(x, y))
    if op in (operator.ne, operator.lt, operator.gt):
        R = op(C, D)
        assert type(R).__name__ == "TriangularMatrix" and R.dtype == "bool"


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_bit_closure_written_out_in_parallel():
    # Session 11: C + C.T (a closure over C's bits) was written out one row at a time.
    C = pc.causet(n=300, seed=6).C
    c = to_np(C).astype(np.int64)
    for X, want in ((C + C.T, c + c.T), (C - C.T, c - c.T), (2 * (C + C.T), 2 * (c + c.T))):
        np.testing.assert_array_equal(to_np(pc.materialize(X)), want)


@pytest.mark.parametrize("dtype", ["bool", "int8", "int32", "float32", "float64", "complex128"])
def test_windows_slices_and_copies_read_rows_in_bulk(dtype):
    # Session 11: slices of bool matrices, copy() of any dense window and slices of structured
    # matrices went element by element (75-90 ms for a 1900 x 2950 window; NumPy 1-13 ms). Now
    # whole rows (bit rows shifted a word at a time); the values are NumPy's.
    rng = np.random.default_rng(7)
    a = (rng.random((150, 140)) * 5).astype(dtype) if dtype != "bool" else rng.random((150, 140)) < 0.5
    A = pc.matrix(a)
    keys = [(slice(3, 120), slice(5, 133)), (slice(0, 150, 3), slice(64, 128)), (slice(None), slice(1, 2)),
            ([4, 9, 4, 100], slice(60, 139)), (slice(10, 11), slice(0, 140)), (7, slice(3, 77)), (slice(2, 90), 5)]
    for key in keys:
        np.testing.assert_array_equal(to_np(A[key]), a[key], err_msg=str(key))
        np.testing.assert_array_equal(to_np(A[key].copy()) if hasattr(A[key], "copy") else to_np(A[key]), a[key])
        np.testing.assert_array_equal(to_np(A.T[key[::-1]]), a.T[key[::-1]], err_msg=f"T {key}")
    if dtype == "bool":
        C = pc.causet(n=300, seed=3).C
        c = to_np(C).astype(bool)
        for key in [(slice(10, 250), slice(5, 290)), (slice(100, 101), slice(None)), ([299, 0, 150], slice(0, 300)),
                    (slice(0, 300, 7), slice(130, 200))]:
            np.testing.assert_array_equal(to_np(C[key]), c[key], err_msg=str(key))
            np.testing.assert_array_equal(to_np(C.T[key]), c.T[key], err_msg=f"T {key}")
        np.testing.assert_array_equal(np.asarray(C), c)  # rows unpacked from the triangle
    else:
        sq = a[:140, :140]
        for st, want in (("triangular", np.triu(sq, 1)), ("symmetric", np.triu(sq) + np.triu(sq, 1).T)):
            if st == "symmetric" and dtype == "int8":
                continue
            M = pc._native._pack_as(pc.matrix(want), st, False)
            keys = ((slice(10, 100), slice(20, 139)), ([5, 130, 5], slice(0, 140)), (slice(0, 140, 9), slice(64, 65)))
            for key in keys:
                np.testing.assert_array_equal(to_np(M[key]), want[key], err_msg=f"{st} {key}")


def test_causal_matrix_input_checks_bits_by_words():
    # Session 11: the bool input check widened the bits to int64 rows (40 ms at n = 4000).
    a = np.triu(np.random.default_rng(1).random((130, 130)) < 0.4, 1)
    C = pc.causal_matrix(a)
    np.testing.assert_array_equal(to_np(C), a)
    for i, j in ((0, 0), (64, 63), (129, 129), (65, 0), (127, 64)):
        b = a.copy()
        b[i, j] = True
        with pytest.warns(pc.PyCausetWarning, match="lower triangle"):
            D = pc.causal_matrix(b)
        np.testing.assert_array_equal(to_np(D), np.triu(b, 1))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_triangular_products_and_inverse_through_blas(dtype):
    # Session 11: a product of float triangles ran a row loop (n = 2000: 121 ms, NumPy's dense
    # product 54) and a triangle's inverse was solve(A, I) (92 ms, ?trtri 28). Now ?trmm / ?trtri;
    # the values are NumPy's to rounding, the structures kept.
    n = 300
    rng = np.random.default_rng(2)
    u = np.triu(rng.random((n, n)) - 0.5).astype(dtype)
    u[np.diag_indices(n)] += 4  # well conditioned
    s = np.triu(rng.random((n, n)), 1).astype(dtype)  # strictly upper
    U = pc._native._pack_as(pc.matrix(u), "triangular", True)
    S = pc._native._pack_as(pc.matrix(s), "triangular", False)
    tol = 1e-4 if dtype == "float32" else 1e-11
    for X, Y, x, y in ((U, U, u, u), (U, S, u, s), (S, U, s, u), (S, S, s, s)):
        R = X @ Y
        assert type(R).__name__ == "TriangularMatrix"
        np.testing.assert_allclose(to_np(R), x.astype(np.float64) @ y.astype(np.float64), rtol=tol, atol=tol * n)
    C = pc.causet(n=n, seed=1).C
    c = to_np(C).astype(np.float64)
    np.testing.assert_allclose(to_np(C @ U), c @ u.astype(np.float64), rtol=tol, atol=tol * n)
    Ui = pc.inv(U)
    assert type(Ui).__name__ == "TriangularMatrix"
    np.testing.assert_allclose(to_np(Ui), np.linalg.inv(u.astype(np.float64)), rtol=tol * 10, atol=tol * 10)
    want = np.linalg.inv(2.0 * u.astype(np.float64))
    np.testing.assert_allclose(to_np(pc.inv(2.0 * U)), want, rtol=tol * 10, atol=tol * 10)
    u0 = u.copy()
    u0[5, 5] = 0
    with pytest.raises(np.linalg.LinAlgError):
        pc.inv(pc._native._pack_as(pc.matrix(u0), "triangular", True))


@pytest.mark.parametrize("n", [1, 2, 127, 128, 129, 300, 1100])
def test_triangle_products_through_gemm_by_block_rows(n):
    # A product of float or complex triangles is ?gemm by block rows of the product (A[I, Ib:] @
    # B[Ib:, Ib:], packed a block row at a time): ?trmm took 0.62 ms at n = 384 float32, NumPy's
    # dense product 0.30. Every combination of diagonals, the block edges (b = 128; 192 at
    # n = 1100), real triangles below 128 through the row kernel; factors on both.
    rng = np.random.default_rng(n)
    for dtype in ("float32", "float64", "complex_float32", "complex_float64"):
        np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
        cplx = np_dt.kind == "c"
        def tri(k):
            x = rng.integers(-3, 4, (n, n)) + (1j * rng.integers(-3, 4, (n, n)) if cplx else 0)
            return np.triu(x, k).astype(np_dt)
        u, s = tri(0), tri(1)
        U = pc._native._pack_as(pc.matrix(u), "triangular", True)
        S = pc._native._pack_as(pc.matrix(s), "triangular", False)
        f = (1.5 - 0.5j) if cplx else 1.5
        for X, Y, x, y in ((U, U, u, u), (U, S, u, s), (S, U, s, u), (S, S, s, s), (U * f, S * 2.0, u * f, s * 2.0)):
            R = X @ Y
            assert type(R).__name__ == "TriangularMatrix", (dtype, n)
            want = x.astype(np.complex128 if cplx else np.float64) @ y.astype(np.complex128 if cplx else np.float64)
            tol = 1e-5 if dtype in ("float32", "complex_float32") else 1e-12
            np.testing.assert_allclose(to_np(R), want, rtol=tol, atol=tol * max(1.0, np.abs(want).max()),
                                       err_msg=f"{dtype} {n}")


def test_compute_k_by_one_triangular_inverse():
    # Session 11: K = C (aI + C)^-1 = I - a (aI + C)^-1, so K is -a times the inverse's strict upper
    # part (one ?trtri; the column back substitution took 143 ms at n = 2000).
    C = pc.causet(n=400, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=5).C
    c = to_np(C).astype(np.float64)
    for a in (2.0, -6.5, 0.3):
        want = c @ np.linalg.inv(a * np.eye(400) + c)
        K = pc.compute_k(C, a)
        assert type(K).__name__ == "TriangularMatrix" and K.dtype == "float64"
        np.testing.assert_allclose(to_np(K), np.triu(want, 1), rtol=1e-9, atol=1e-9 * np.abs(want).max())


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_causal_matrix_sums_combine_the_bits_row_by_row():
    # Session 11: C + D and C - D of two causal matrices read int64 rows and wrote element by
    # element (100 ms at n = 4000, NumPy 20); each stored row's bits now pick op(0 | 1, 0 | 1).
    C = pc.causet(n=200, seed=1).C
    D = pc.causet(n=200, seed=2).C
    c, d = to_np(C).astype(np.int64), to_np(D).astype(np.int64)
    for R, want in ((C + D, c + d), (C - D, c - d), (D - C, d - c), (C + C, 2 * c), (2.5 * C + D, 2.5 * c + d)):
        np.testing.assert_array_equal(to_np(R), want)
    assert type(C + D).__name__ == "TriangularMatrix"


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
@pytest.mark.parametrize("dtype", ["int32", "int64", "float64"])
def test_symmetric_family_and_transposed_operands_take_bulk_paths(dtype):
    # Session 11 (atlas timing): K.T + K.T, K.T * K of an antisymmetric K (K.T is K with factor -1),
    # S + S / S == S of a bool symmetric S, A == A.T and B / B for bools ran per element or through
    # 64-bit copies (5-16 ms at n = 1024, NumPy 0.1-1). The values are NumPy's.
    n = 150
    C = pc.causet(n=n, seed=4).C
    c = to_np(C).astype(np.int64)
    k = (c - c.T).astype(dtype)
    K = pc._native._pack_as(pc.matrix(k), "antisymmetric", False)
    sym = (c + c.T + np.eye(n, dtype=np.int64)).astype(dtype)
    S2 = pc._native._pack_as(pc.matrix(sym), "symmetric", False)
    # References from the exported operands: K.T is K with factor -1, so a float zero reads -0.0.
    import operator as o
    for X, Y, f in ((K.T, K.T, o.add), (K.T, K, o.mul), (K, K.T, o.sub), (K.T, S2, o.sub), (S2, K.T, o.mul),
                    (-S2, K, o.add)):
        got, want = to_np(f(X, Y)), f(to_np(X), to_np(Y))
        np.testing.assert_array_equal(got, want)
        if dtype == "float64":
            np.testing.assert_array_equal(np.signbit(got), np.signbit(want))
    S = pc.materialize(C | C.T)
    s = to_np(S).astype(bool)
    np.testing.assert_array_equal(to_np(S + S), 2 * s.astype(np.int64))
    np.testing.assert_array_equal(to_np(S == S.T), np.ones((n, n), bool))
    B = pc.matrix(np.random.default_rng(1).random((n, n)) < 0.5)
    b = to_np(B).astype(bool)
    np.testing.assert_array_equal(to_np(S < B), s < b)
    np.testing.assert_allclose(to_np(B / (B | True)), b / np.ones((n, n)))
    a = (np.random.default_rng(2).random((n, n)) * 50).astype(dtype)
    A = pc.matrix(a)
    np.testing.assert_array_equal(to_np(A == A.T), a == a.T)
    np.testing.assert_array_equal(to_np(A.T < A), a.T < a)


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
@pytest.mark.parametrize("dtype", ["int8", "int32", "float64"])
def test_structured_extremes_from_stored_rows_and_closures_packed_first(dtype):
    # Session 11: max / min of triangular and symmetric-family matrices went through the row
    # reader (3 ms for a 1024 x 1024 int32 symmetric; every integer op scans them for its dtype),
    # and arithmetic between C + C.T closures read them element by element (7.7 ms, NumPy 0.15).
    # The extremes now come from the stored rows plus the values the class implies (a triangle's
    # zeros, an antisymmetric matrix's mirror); a closure operand is packed first.
    rng = np.random.default_rng(3)
    a = (rng.random((130, 130)) * 200 - 100).astype(dtype)
    for diag in (True, False):
        ref = np.triu(a, 0 if diag else 1)
        M = pc._native._pack_as(pc.matrix(ref), "triangular", diag)
        for X, r in ((M, ref), (M.T, ref.T)):
            assert pc.max(X) == r.max() and pc.min(X) == r.min()
    sym = np.triu(a) + np.triu(a, 1).T
    anti = np.triu(a, 1) - np.triu(a, 1).T
    for st, ref in (("symmetric", sym), ("antisymmetric", anti)):
        M = pc._native._pack_as(pc.matrix(ref), st, False)
        for X, r in ((M, ref), (M.T, ref.T)):
            assert pc.max(X) == r.max() and pc.min(X) == r.min(), st
    if dtype == "int8":  # an antisymmetric int8 cannot hold -128 (its mirror does not exist)
        r = np.zeros((3, 3), np.int8)
        r[0, 1] = r[1, 0] = -128
        with pytest.raises(OverflowError):
            pc._native._pack_as(pc.matrix(r), "antisymmetric", False)
    C = pc.causet(n=130, seed=2).C
    c = to_np(C).astype(np.int64)
    X, Y = C + C.T, C - C.T
    for R, want in ((X + X, 2 * (c + c.T)), (X * Y, (c + c.T) * (c - c.T)), (X - Y, 2 * c.T), (X + 1, c + c.T + 1)):
        np.testing.assert_array_equal(to_np(R), want)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_single_precision_structured_matvec_reads_the_packed_storage(dtype):
    # Session 11: float32 / complex64 structured matrices were written out to an n x n dense
    # matrix before every matvec / vecmat (a float32 symmetric 0.67 ms at n = 1024); the packed
    # kernel now runs in the result type (NumPy's single-precision values, to rounding).
    rng = np.random.default_rng(5)
    n = 140
    a = rng.random((n, n)).astype(dtype)
    if dtype == "complex64":
        a = (a + 1j * rng.random((n, n))).astype(dtype)
    x = rng.random(n).astype(np.float32 if dtype == "float32" else np.complex64)
    X = pc.vector(x)
    up = np.triu(a, 1)
    kinds = [("triangular", np.triu(a), True), ("triangular", up, False),
             ("symmetric", np.triu(a) + up.T, False), ("antisymmetric", up - up.T, False)]
    if dtype == "complex64":
        kinds.append(("hermitian", np.triu(a, 1) + np.triu(a, 1).conj().T + np.diag(np.diag(a).real), False))
    wide = np.complex128
    for st, ref, diag in kinds:
        M = pc._native._pack_as(pc.matrix(ref.astype(dtype)), st, diag)
        for Mv, r in ((M, ref), (M.T, ref.T), (M * 2, ref * 2)):
            y = Mv @ X
            assert y.dtype == dtype
            np.testing.assert_allclose(to_np(y), r.astype(wide) @ x.astype(wide), rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose(to_np(X @ Mv), x.astype(wide) @ r.astype(wide), rtol=1e-4, atol=1e-3)


def test_complex_multiple_of_a_real_symmetric_family_matrix_runs_on_the_rows():
    # Session 11: 1j * (K - K.T) (the Pauli-Jordan operator from a propagator) widened a real
    # antisymmetric matrix to complex through get / set on one thread: 39 ms at n = 2000 (NumPy
    # 26). The stored rows now convert in parallel; the values and the class are unchanged.
    C = pc.causet(n=150, seed=7).C
    K = pc.compute_k(C, 3.0)
    for X, kind in ((K - K.T, "AntiSymmetricMatrix"), (K + K.T, "SymmetricMatrix")):
        x = to_np(X)
        for R, want in ((1j * X, 1j * x), (X * (2 - 1j), x * (2 - 1j)), (X * 2.0, x * 2.0)):
            assert type(R).__name__ == kind
            np.testing.assert_array_equal(to_np(R), want)


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_closure_pairs_and_closure_extremes_read_the_bits():
    # Session 11: X op Y for two C +- C.T closures packed (or read element by element) both, and
    # every integer op scanned a closure's extremes through the view (X + Y 10.5 ms at n = 1024,
    # NumPy 0.15). The extremes follow from the cells and C's popcount; a pair of closures maps
    # each stored cell through a four-value table of the two bits.
    import operator as o
    C1, C2 = pc.causet(n=120, seed=1).C, pc.causet(n=120, seed=2).C
    c1, c2 = to_np(C1).astype(np.int64), to_np(C2).astype(np.int64)
    xs = [(C1 + C1.T, c1 + c1.T), (C1 - C1.T, c1 - c1.T), (3 * (C1 + C1.T), 3 * (c1 + c1.T)),
          (0.5 * (C1 - C1.T), 0.5 * (c1 - c1.T)), ((C1 - C1.T).T, (c1 - c1.T).T)]
    ys = [(C2 + C2.T, c2 + c2.T), (C2 - C2.T, c2 - c2.T), (-2 * (C2 - C2.T), -2 * (c2 - c2.T))]
    for X, x in xs:
        assert pc.max(X) == x.max() and pc.min(X) == x.min()
        for Y, y in ys:
            for f in (o.add, o.sub, o.mul):
                np.testing.assert_array_equal(to_np(f(X, Y)), f(x, y))
    E = pc.causal_matrix(np.zeros((4, 4), bool))
    assert pc.max(E + E.T) == 0 and pc.min(E - E.T) == 0


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_cast_view_extremes_and_symmetric_scalar_ops_with_a_view():
    # Session 11: a cast view k * C packed one row at a time and had no extremes rule (0.5 * C +
    # 0.5 * D took 7 ms at n = 1024); a scalar op on a symmetric-family matrix carrying a factor
    # or a transpose went through set() on one thread (7 ms). Values unchanged, NumPy's.
    C, D = pc.causet(n=130, seed=3).C, pc.causet(n=130, seed=4).C
    c, d = to_np(C).astype(np.int64), to_np(D).astype(np.int64)
    I = pc.identity(130)
    for X, x in ((2.5 * C, 2.5 * c), (3 * C, 3 * c), (-2 * C, -2 * c), (C + 2 * I, c + 2 * np.eye(130, dtype=np.int64)),
                 ((0.5 * C).T, 0.5 * c.T)):
        assert pc.max(X) == x.max() and pc.min(X) == x.min()
    np.testing.assert_array_equal(to_np(0.5 * C + 0.5 * D), 0.5 * c + 0.5 * d)
    np.testing.assert_array_equal(to_np(3 * C - 2 * D), 3 * c - 2 * d)
    E = pc.causal_matrix(np.zeros((3, 3), bool))
    assert pc.max(-4 * E) == 0 and pc.min(-4 * E) == 0
    rng = np.random.default_rng(6)
    a = rng.random((90, 90))
    sym = np.triu(a) + np.triu(a, 1).T
    S = pc._native._pack_as(pc.matrix(sym), "symmetric", False)
    k = (np.triu(rng.integers(-50, 50, (90, 90)), 1)).astype(np.int32)
    K = pc._native._pack_as(pc.matrix(k - k.T), "antisymmetric", False)
    kk = (k - k.T).astype(np.int64)
    for R, want in ((2.5 * S + 1, 2.5 * sym + 1), (1 - 2.5 * S, 1 - 2.5 * sym), (-K.T, -kk.T), (K.T * 3, kk.T * 3),
                    (K.T * 1.5, kk.T * 1.5)):
        np.testing.assert_array_equal(to_np(R), want)


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
@pytest.mark.filterwarnings("ignore::pycauset.PyCausetWarning")
def test_N1b_elementwise_operands_are_normalised_never_read_per_element():
    # PLAN N.1b step 1 (session 11): the element-wise entry normalises its operands (bit views
    # packed, row-unreadable operands written out) and the kernels state their contracts; the
    # element-by-element fallbacks are gone. Every pairing here reads in bulk (a few single reads
    # at most: an identity's value, a rule's probe) and gives NumPy's values on the exported operands.
    import operator as o
    n = 40
    rng = np.random.default_rng(11)
    C, D = pc.causet(n=n, seed=1).C, pc.causet(n=n, seed=2).C
    f = rng.random((n, n))
    sym = np.triu(f) + np.triu(f, 1).T
    anti = np.triu(f, 1) - np.triu(f, 1).T
    z = f + 1j * rng.random((n, n))
    herm = np.triu(z, 1) + np.triu(z, 1).conj().T + np.diag(np.diag(f))
    pack = pc._native._pack_as
    kinds = {
        "dense": pc.matrix(f), "dense.T": pc.matrix(f).T, "scaled": 2.5 * pc.matrix(f),
        "int": pc.matrix((f * 9).astype(np.int32)), "tri": pack(pc.matrix(np.triu(f)), "triangular", True),
        "tri.T": pack(pc.matrix(np.triu(f)), "triangular", True).T, "sym": pack(pc.matrix(sym), "symmetric", False),
        "anti.T": pack(pc.matrix(anti), "antisymmetric", False).T,
        "diag": pack(pc.matrix(np.diag(np.diag(f))), "diagonal", False),
        "identity": pc.identity(n), "causal": C, "causal.T": C.T, "C+C.T": C + C.T, "D-D.T": D - D.T,
        "0.5C": 0.5 * C, "bool sym": pc.materialize(C | C.T), "herm": pack(pc.matrix(herm), "hermitian", False),
        "complex": pc.matrix(z), "complex.conj": pc.matrix(z).conj(),
    }
    ref = {k: to_np(v) for k, v in kinds.items()}
    names = list(kinds)
    for i, x in enumerate(names):
        for y in names[i:i + 6]:
            for op in (o.add, o.sub, o.mul, o.truediv):
                with np.errstate(all="ignore"):
                    want = op(ref[x].astype(np.result_type(ref[x], np.int64) if ref[x].dtype == bool else ref[x].dtype),
                              ref[y].astype(np.result_type(ref[y], np.int64) if ref[y].dtype == bool else ref[y].dtype))
                pc._native._debug_access_count_start()
                try:
                    got = op(kinds[x], kinds[y])
                except (TypeError, ValueError):
                    pc._native._debug_access_count_stop()
                    continue  # a dtype rule (e.g. bool - bool raises as NumPy's)
                reads = pc._native._debug_access_count_stop()
                assert reads < n, f"{x} {op.__name__} {y}: {reads} per-element reads"  # O(1) reads only
                np.testing.assert_allclose(to_np(got), want, rtol=1e-6, atol=1e-6, equal_nan=True,
                                           err_msg=f"{x} {op.__name__} {y}")


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_N1b_comparisons_normalise_mixed_dtypes_views_and_symmetric_pairs():
    # PLAN N.1b step 2 (session 11): the comparison entry packs bit views, converts the narrower of
    # two dtypes when the other holds it exactly (NumPy compares in that common dtype), and two
    # symmetric matrices compare their stored upper rows (the lower triangle is the transpose).
    # Mixed dtypes were widened to 64-bit copies (int32 < float64 5.9 ms, NumPy 3.7; with a
    # transpose 16.9 ms); closures were read through the view.
    import operator as o
    rng = np.random.default_rng(3)
    n = 70
    dts = ["bool", "int8", "uint8", "int16", "int32", "int64", "uint64", "float16", "float32", "float64"]
    vals = {}
    for d in dts:
        if d == "bool":
            a = rng.random((n, n)) < 0.5
        elif d.startswith("u"):
            a = rng.integers(0, 60, (n, n)).astype(d)
        elif d.startswith("int"):
            a = rng.integers(-60, 60, (n, n)).astype(d)
        else:
            a = (rng.integers(-60, 60, (n, n)) + rng.choice([0, 0.5], (n, n))).astype(d)
        vals[d] = a
    ops = (o.eq, o.ne, o.lt, o.le, o.gt, o.ge)
    for d1 in dts:
        for d2 in dts:
            A, B = pc.matrix(vals[d1]), pc.matrix(vals[d2])
            for X, Y, x, y in ((A, B, vals[d1], vals[d2]), (A.T, B, vals[d1].T, vals[d2])):
                for op in ops:
                    np.testing.assert_array_equal(to_np(op(X, Y)), op(x, y), err_msg=f"{d1} {op.__name__} {d2}")
    C, D = pc.causet(n=n, seed=1).C, pc.causet(n=n, seed=2).C
    c, d = to_np(C).astype(np.int64), to_np(D).astype(np.int64)
    s1 = np.triu(vals["float64"]) + np.triu(vals["float64"], 1).T
    s2 = np.triu(vals["int32"]).astype(np.float64)
    s2 = s2 + np.triu(s2, 1).T
    S1 = pc._native._pack_as(pc.matrix(s1), "symmetric", False)
    S2 = pc._native._pack_as(pc.matrix(s2), "symmetric", False)
    pairs = ((C + C.T, D + D.T, c + c.T, d + d.T), (0.5 * C, D, 0.5 * c, d), (S1, S2, s1, s2), (S1, S2.T, s1, s2),
             (C - C.T, D + D.T, c - c.T, d + d.T))
    for X, Y, x, y in pairs:
        for op in ops:
            np.testing.assert_array_equal(to_np(op(X, Y)), op(x, y))
    for m in (1, 2, 63, 64, 65, 130):  # two C + C.T closures: words of the bits, any size
        E = pc.causet(n=m, seed=1).C if m > 1 else pc.causal_matrix(np.zeros((1, 1), bool))
        F = pc.causet(n=m, seed=2).C if m > 1 else E
        e, f2 = to_np(E).astype(np.int64), to_np(F).astype(np.int64)
        cases = ((E + E.T, F + F.T, e + e.T, f2 + f2.T),
                 (0.5 * (E + E.T), -1 * (F + F.T), 0.5 * (e + e.T), -(f2 + f2.T)))
        for X, Y, x, y in cases:
            for op in ops:
                np.testing.assert_array_equal(to_np(op(X, Y)), op(x, y), err_msg=f"{m} {op.__name__}")


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_scalar_ops_on_bool_symmetric_and_long_rows_in_bulk():
    # Session 11 (N.1b step 3): a scalar op on a bool symmetric matrix read every element through
    # the class's checked get (5 ms at n = 1024), and a vector (one long row) took the row tiles on
    # one thread (bool vector * 2.5: 5 ms for 2^20 elements, NumPy 0.6). Values unchanged.
    C = pc.causet(n=150, seed=8).C
    S = pc._native._pack_as(C | C.T, "symmetric")  # (C | C.T itself is dense bits)
    assert type(S).__name__ == "SymmetricMatrix"
    s = to_np(S).astype(np.int64)
    for R, want in ((S + 1, s + 1), (3 - S, 3 - s), (S * 2.5, s * 2.5), (S / 4, s / 4)):
        np.testing.assert_array_equal(to_np(R), want)
        assert type(R).__name__ == "SymmetricMatrix"  # S * 2.5 came out dense
    rng = np.random.default_rng(2)
    for dt in ("bool", "int16", "float32"):
        v = (rng.random(70000) < 0.5) if dt == "bool" else (rng.random(70000) * 9).astype(dt)
        V = pc.vector(v)
        for R, want in ((V * 2.5, v * 2.5), (V + 3, v.astype(np.int64) + 3 if dt == "bool" else v + 3)):
            np.testing.assert_allclose(to_np(R), want, rtol=1e-6)
        M = pc.matrix(v.reshape(2, 35000))
        np.testing.assert_allclose(to_np(M * 2.5), v.reshape(2, 35000) * 2.5, rtol=1e-6)


@pytest.mark.parametrize("dt", ["complex64", "complex128"])
def test_complex_vector_reductions_and_conjugate_dot_in_parallel(dt):
    # Session 11 (N.1b step 4): a complex vector (one row) was summed and scanned on one thread
    # (2^20 complex128: sum 4.9 ms, max 8.2, NumPy 0.6 / 2.5), and x.conj() @ y went to the
    # generic product (10.7 ms, NumPy 0.4). Flat chunks in parallel through the view; ?dotc.
    rng = np.random.default_rng(4)
    for shape in ((70000,), (120, 130), (1, 5)):
        a = (rng.integers(-50, 50, shape) + 1j * rng.integers(-50, 50, shape)).astype(dt)
        X = pc.vector(a) if len(shape) == 1 else pc.matrix(a)
        views = [(X, a), (X.conj(), a.conj()), (X * (2 - 1j), a.astype(np.complex128) * (2 - 1j))]
        for V, v in views:
            assert complex(pc.max(V)) == complex(v.max()) and complex(pc.min(V)) == complex(v.min())
            np.testing.assert_allclose(complex(pc.sum(V)), v.sum(), rtol=1e-9)
    x = (rng.random(70000) + 1j * rng.random(70000)).astype(dt)
    y = (rng.random(70000) + 1j * rng.random(70000)).astype(dt)
    X, Y = pc.vector(x), pc.vector(y)
    tol = 1e-5 if dt == "complex64" else 1e-12
    for got, want in ((pc.dot(X.conj(), Y), np.dot(x.conj(), y)), (pc.dot(X, Y.conj()), np.dot(x, y.conj())),
                      (pc.dot(X.conj(), Y.conj()), np.dot(x.conj(), y.conj()))):
        np.testing.assert_allclose(complex(np.asarray(got).ravel()[0]), want, rtol=tol)


def _np_of(v):
    return np.asarray(v).ravel()


@pytest.mark.parametrize("dt", ["float16", "float32", "float64", "complex_float16", "complex64", "complex128", "int16",
                                "uint64"])
def test_long_vectors_in_parallel_spans(dt):
    # Session 11 (vectors, Adding Operations §7): a vector is one long row, and the row-parallel
    # kernels (element-wise with a view, the row readers, comparisons, bool counts, the exact
    # 64-bit integer path) ran it on one thread; the readers also copied it whole first. Spans
    # of a row in parallel, values unchanged: checked here against NumPy past the span size,
    # n not a multiple of 64 (the bit words' tails).
    n = 600_001
    rng = np.random.default_rng(7)
    cplx = dt.startswith("complex")
    np_dt = {"complex_float16": np.complex64}.get(dt, dt)
    a = rng.integers(1, 9, n).astype(np_dt)
    b = rng.integers(1, 9, n).astype(np_dt)
    if cplx:
        a = (a + 1j * rng.integers(1, 9, n)).astype(np_dt)
        b = (b + 1j * rng.integers(1, 9, n)).astype(np_dt)
    X, Y = pc.vector(a, dtype=dt), pc.vector(b, dtype=dt)
    views = [(X, a, Y, b)]
    if dt not in ("int16", "uint64"):
        views += [(X * 2.0, a * 2, Y * 0.5, b * 0.5), (X.conj(), a.conj(), Y, b)]
    for XV, av, YV, bv in views:
        tol = 2e-3 if "16" in dt else 1e-12
        ea, eb = (av.astype(np.int64), bv.astype(np.int64)) if dt in ("int16", "uint64") else (av, bv)  # exact
        for got, want in ((XV + YV, ea + eb), (XV - YV, ea - eb), (XV * YV, ea * eb)):
            np.testing.assert_allclose(_np_of(got), want, rtol=tol)
        for got, want in ((XV == YV, av == bv), (XV == XV, np.ones(n, bool))):
            assert np.array_equal(_np_of(got), want)
        if not cplx:
            assert np.array_equal(_np_of(XV < YV), av < bv) and np.array_equal(_np_of(XV >= 3), av >= 3)
        if "16" not in dt:  # (a half-precision dot of 600,001 products overflows, as NumPy's)
            rt = 1e-5 if dt in ("float32", "complex64") else 1e-12
            np.testing.assert_allclose(complex(pc.dot(XV, YV)), np.dot(av.astype(np.complex128), bv), rtol=rt)
    if dt == "uint64":
        # Exact past NumPy's wrapping: the range fits int64, so no 128-bit path is needed.
        np.testing.assert_array_equal(_np_of(X - Y), a.astype(np.int64) - b.astype(np.int64))
        np.testing.assert_array_equal(_np_of(-X), -a.astype(np.int64))
        np.testing.assert_array_equal(_np_of(3 - X), 3 - a.astype(np.int64))
        big = pc.vector(np.full(3, 2**64 - 1, dtype=np.uint64))
        with pytest.raises(OverflowError):
            big - pc.vector(np.array([-1, 0, 1], dtype=np.int64))


def test_long_bool_vectors_count_and_divide_in_spans():
    n = 600_001
    rng = np.random.default_rng(8)
    a, b = rng.random(n) < 0.5, rng.random(n) < 0.5
    X, Y = pc.vector(a), pc.vector(b)
    assert int(pc.dot(X, Y)) == int(np.count_nonzero(a & b))
    np.testing.assert_array_equal(_np_of(X + Y), a.astype(np.int32) + b.astype(np.int32))
    np.testing.assert_array_equal(_np_of(X - Y), a.astype(np.int32) - b.astype(np.int32))
    assert np.array_equal(_np_of(X == Y), a == b) and np.array_equal(_np_of(X < Y), a < b)


def test_bounded_widening_reads_operands_in_place_and_real_conj_is_plain():
    # Session 11: an integer + - * whose exact range needs a wider dtype (uint8 - uint8 is int16)
    # copied both operands into it first (two passes, two allocations: 10x NumPy's time); the
    # kernels now read the narrow operands while computing in the wide dtype. Structured,
    # transposed and broadcast operands as well. And conj() of real values sets no flag (it sent
    # every kernel down its view path).
    rng = np.random.default_rng(9)
    a = rng.integers(0, 255, (70, 70)).astype(np.uint8)
    b = rng.integers(0, 255, (70, 70)).astype(np.uint8)
    A, B = pc.matrix(a), pc.matrix(b)
    ea, eb = a.astype(np.int64), b.astype(np.int64)
    for got, want in ((A - B, ea - eb), (A + B, ea + eb), (A * B, ea * eb), (A.T - B, ea.T - eb),
                      (A - pc.matrix(b[:1]), ea - eb[:1])):
        assert np.array_equal(np.asarray(got), want) and np.asarray(got).dtype.itemsize >= 2
    t = np.triu(rng.integers(-128, 127, (40, 40))).astype(np.int8)
    T2 = pc.TriangularMatrix(40, dtype="int8", has_diagonal=True)
    for i, j in zip(*np.nonzero(t)):
        T2[i, j] = int(t[i, j])
    for got, want in ((T2 * T2, t.astype(np.int64) ** 2), (T2 + T2.T, t.astype(np.int64) + t.T)):
        assert np.array_equal(np.asarray(got), want)
    v = pc.vector(rng.integers(0, 255, 600_001).astype(np.uint8))
    w = pc.vector(rng.integers(0, 255, 600_001).astype(np.uint8))
    assert np.array_equal(np.asarray(v - w), np.asarray(v).astype(np.int64) - np.asarray(w).astype(np.int64))
    # Real conj: the same values, no flag; complex conj still conjugates.
    x = rng.random(1000) < 0.5
    X = pc.vector(x)
    assert np.array_equal(np.asarray(X.conj()), x)
    R = pc.matrix(rng.random((5, 5)))
    assert np.array_equal(np.asarray(R.H), np.asarray(R).T) and np.array_equal(np.asarray(R.conj()), np.asarray(R))
    C = pc.matrix(rng.random((5, 5)) + 1j * rng.random((5, 5)))
    assert np.array_equal(np.asarray(C.conj()), np.asarray(C).conj())
    assert np.array_equal(np.asarray(C.H), np.asarray(C).conj().T)


@pytest.mark.parametrize("n", [70, 1000])
def test_bool_symmetric_and_diagonal_paths(n):
    # Session 11 (atlas timing's slowest cells): the comparability matrix S = C | C.T (bool
    # symmetric, a byte per stored element) went through the general product for S @ x (2.7 ms
    # at n = 1024; now packed into bits, 0.4) and the n^2 row reader for max / min (1.1 ms; now
    # its stored bytes); bool diagonals were read as n^2 elements for D + E, D == E (6.6 / 3.2
    # ms; now O(n)); v @ S of a float32 symmetric S took the general product (now the packed
    # single-precision kernel).
    rng = np.random.default_rng(10)
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    S = pc.causal_matrix(c) | pc.causal_matrix(c).T
    s = c | c.T
    x = rng.random(n) < 0.5
    X = pc.vector(x)
    assert np.array_equal(np.asarray(S @ X), s.astype(np.int64) @ x)
    assert np.array_equal(np.asarray(X @ S), x.astype(np.int64) @ s)
    assert (pc.max(S), pc.min(S)) == (s.max(), s.min())
    full = pc.causal_matrix(np.triu(np.ones((n, n), bool), 1))
    assert pc.min(full | full.T) == 0 and pc.max(full | full.T) == 1  # the diagonal is False
    D, E = pc.DiagonalMatrix(n, dtype="bool"), pc.DiagonalMatrix(n, dtype="bool")
    d, e = rng.random(n) < 0.5, rng.random(n) < 0.5
    for i in range(n):
        D[i, i], E[i, i] = bool(d[i]), bool(e[i])
    dd, ee = np.diag(d), np.diag(e)
    r = D + E
    assert type(r) is pc.DiagonalMatrix and np.array_equal(np.asarray(r), dd.astype(np.int64) + ee)
    for got, want in ((D == E, dd == ee), (D < E, dd < ee), (D != E, dd != ee)):
        assert np.array_equal(np.asarray(got), want)
    f = np.triu(rng.random((n, n))).astype(np.float32)
    F = pc.matrix(f) + pc.matrix(f).T
    v = rng.random(n).astype(np.float32)
    np.testing.assert_allclose(np.asarray(pc.vector(v) @ F), v @ (f + f.T), rtol=1e-4)


def test_cast_view_scalar_ops_read_the_bits():
    # Session 11: + / - on a cast view k * C (BitScaledMatrix) materialized the int32 triangle
    # first ((C * 2) + 1 took 24 ms at n = 4000, C + 1 8); the typed kernel reads the view from the
    # bits. Values against NumPy for the cast views and their diagonal shifts.
    rng = np.random.default_rng(11)
    n = 150
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc.causal_matrix(c)
    ci = c.astype(np.int64)
    eye = np.eye(n, dtype=np.int64)
    cases = (
        (lambda: (C * 2) + 1, ci * 2 + 1), (lambda: (C * 2) - 3, ci * 2 - 3), (lambda: 5 - (C * 2), 5 - ci * 2),
        (lambda: (C * 0.5) + 1, c * 0.5 + 1), (lambda: (C * -3) + 7, ci * -3 + 7),
        (lambda: ((C + pc.identity(n, dtype="int32")) * 2) + 1, (ci + eye) * 2 + 1),
        (lambda: (C.T * 2) + 1, ci.T * 2 + 1),
    )
    for f, want in cases:
        assert np.array_equal(np.asarray(f()), want)


@pytest.mark.parametrize("dt", ["int8", "uint8", "int32", "uint64", "float32", "float64"])
def test_structured_scalar_comparisons_in_their_structure(dt):
    # Session 11: a triangle or diagonal against a scalar, where the result keeps the structure
    # (False on the zeros), was computed dense and packed ((C @ C) > 0 at n = 4000 2.2 ms; now 0.86
    # from the stored rows; an identity >= 3 1.7 ms, now 0.02). Exact against NumPy, scalars inside
    # and outside the dtype, float scalars against integers, NaN.
    rng = np.random.default_rng(12)
    n = 70
    info = np.iinfo(dt) if dt.startswith(("int", "uint")) else None
    lo, hi = (max(int(info.min), -100), min(int(info.max), 100)) if info else (-100, 100)
    t = np.triu(rng.integers(lo, hi, (n, n))).astype(dt)
    T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
    S = pc.TriangularMatrix(n, dtype=dt)  # strict
    for i, j in zip(*np.nonzero(t)):
        T[i, j] = t[i, j].item()
        if j > i:
            S[i, j] = t[i, j].item()
    s = np.triu(t, 1)
    D = pc.DiagonalMatrix(n, dtype=dt)
    d = np.diag(np.diag(t))
    for i in range(n):
        D[i, i] = t[i, i].item()
    ks = [0, 3, -1, 2.5, 300, 2**63, float("nan")] if info else [0, 3, -1, 2.5, 1e300, float("nan")]
    for X, x in ((T, t), (S, s), (D, d)):
        for k in ks:
            for got, want in ((X > k, x > k), (X >= k, x >= k), (X < k, x < k), (X != k, x != k), (X == k, x == k)):
                assert np.array_equal(np.asarray(got), want), (dt, type(X).__name__, k)
        assert type(X > 3) is type(X) and type(X == 3) is type(X)  # False on the zeros: the structure kept


@pytest.mark.parametrize("dt", ["int8", "int16", "int32", "uint8", "float32", "float64"])
def test_symmetric_family_scalar_comparisons_from_the_stored_rows(dt):
    # Session 11: a symmetric / antisymmetric matrix against a scalar was read through the tile
    # reader (mirroring element by element: 0.3-0.58x NumPy); now the upper rows' bits from the
    # stored values and the lower triangle by 64 x 64 bit transposes (antisymmetric: the mirrored
    # values' bits first). Against the matrix's own export (the class's mirror rule: the int8
    # minimum's mirror wraps), sizes around the 64-bit blocks.
    rng = np.random.default_rng(13)
    for n in (5, 64, 70, 130):
        for kind in ("symmetric", "antisymmetric"):
            if kind == "antisymmetric" and dt.startswith("uint"):
                continue
            M = pc.SymmetricMatrix(n, dtype=dt) if kind == "symmetric" else pc.AntiSymmetricMatrix(n, dtype=dt)
            # (an antisymmetric matrix refuses the int8 minimum: it has no negative)
            lo = (-128 if kind == "symmetric" else -127) if dt == "int8" else (0 if dt.startswith("uint") else -50)
            for i in range(n):
                for j in range(i if kind == "symmetric" else i + 1, n):
                    v = rng.integers(lo, 50).item()
                    M[i, j] = float(v) if dt.startswith("float") else v
            if dt.startswith("float") and n > 5:
                M[0, 3] = float("nan")
            x = np.asarray(M)
            for k in (0, 3, -2, 2.5, float("nan")):
                for got, want in ((M > k, x > k), (M >= k, x >= k), (M < k, x < k), (M == k, x == k), (M != k, x != k)):
                    assert np.array_equal(np.asarray(got), want), (kind, n, k)


@pytest.mark.parametrize("dt", ["complex_float32", "complex_float64"])
def test_complex_symmetric_family_matvec_fused(dt):
    # Session 11: complex symmetric / antisymmetric / Hermitian / skew-Hermitian matrix-vector
    # products ran a BLAS dot and a separate scatter per stored row (0.62-0.78x NumPy's dense gemv
    # at n = 4000); now the fused four-row pass of the real case on the interleaved parts (the
    # scatter conjugated for the Hermitian kinds; 1.0-1.4x). Sizes at and off the four-row groups,
    # M @ v, v @ M and the transposes, against NumPy.
    from tests.atlas import atlas as A

    old = A.N
    try:
        for n in (4, 5, 71, 130):
            A.N = n
            for st in ("symmetric", "antisymmetric", "hermitian", "skew_hermitian"):
                X = A.build(st, dt, A.reference(st, dt, 2), 2)
                x = np.asarray(X).astype(np.complex128)
                rng = np.random.default_rng(n)
                v = rng.random(n) + 1j * rng.random(n)
                V = pc.vector(v.astype(np.asarray(X).dtype))
                vv = np.asarray(V).astype(np.complex128)
                tol = 1e-5 if dt == "complex_float32" else 1e-12
                scale = np.max(np.abs(x)) * np.max(np.abs(vv)) * n
                for got, want in ((X @ V, x @ vv), (V @ X, vv @ x), (X.T @ V, x.T @ vv), (X.H @ V, x.conj().T @ vv)):
                    assert np.max(np.abs(np.asarray(got) - want)) <= tol * scale, (st, n)
    finally:
        A.N = old


@pytest.mark.parametrize("dt", ["float32", "float64", "complex_float32", "complex_float64", "int32"])
def test_packed_matvec_one_fused_pass_for_every_layout(dt):
    # Session 11: the packed matrix-vector kernel has one pass for every stored layout (the
    # symmetric family gathers and scatters, an upper triangle gathers, a transposed one scatters
    # with its diagonal), four rows at a time with an AVX2 copy of the inner loop. Triangles took
    # a BLAS dot per row and a separate scatter (complex M.T @ v 0.14x NumPy at n = 1024). Sizes
    # at and off the four-row groups, strict and non-strict triangles, against NumPy.
    from tests.atlas import atlas as A

    old = A.N
    try:
        for n in (3, 4, 9, 66):
            A.N = n
            for st in ("triangular", "strict_triangular", "symmetric", "antisymmetric", "hermitian"):
                try:
                    X = A.build(st, dt, A.reference(st, dt, 3), 3)
                except A.Unavailable:  # (hermitian: complex dtypes only)
                    continue
                x = np.asarray(X).astype(np.complex128)
                v = np.random.default_rng(n).integers(-3, 4, n).astype(np.asarray(X).dtype)
                V = pc.vector(v)
                vv = v.astype(np.complex128)
                tol = 1e-5 if dt in ("float32", "complex_float32") else 1e-12
                scale = max(np.max(np.abs(x)) * np.max(np.abs(vv)) * n, 1.0)
                for got, want in ((X @ V, x @ vv), (V @ X, vv @ x), (X.T @ V, x.T @ vv)):
                    assert np.max(np.abs(np.asarray(got) - want)) <= tol * scale, (st, n)
    finally:
        A.N = old


@pytest.mark.parametrize("dt", ["int32", "float32", "float64", "complex_float32", "complex_float64"])
def test_frobenius_norm_of_packed_storage(dt):
    # Session 11: the norm of a triangle, a symmetric-family matrix or a diagonal read all n^2
    # logical elements (0.14-0.6x NumPy for float / complex at n = 1024); now their stored
    # values, the symmetric family's off-diagonal ones twice (a diagonal: O(n)). Against NumPy,
    # with factor views.
    from tests.atlas import atlas as A

    old = A.N
    try:
        for n in (1, 7, 66):
            A.N = n
            for st in ("triangular", "strict_triangular", "symmetric", "antisymmetric", "hermitian", "skew_hermitian",
                       "diagonal"):
                try:
                    X = A.build(st, dt, A.reference(st, dt, 4), 4)
                except A.Unavailable:  # (the Hermitian kinds: complex dtypes only)
                    continue
                x = np.asarray(X).astype(np.complex128)
                tol = 1e-5 if dt in ("float32", "complex_float32") else 1e-12
                views = [(X, x), (X * 2.0, x * 2)] if dt != "int32" else [(X, x)]
                if dt.startswith("complex"):
                    views.append((X * (1 - 2j), x * (1 - 2j)))
                for V, v in views:
                    np.testing.assert_allclose(pc.norm(V), np.linalg.norm(v), rtol=tol, err_msg=f"{st} {n}")
    finally:
        A.N = old


def test_principal_windows_in_bulk_and_bit_scatter_by_rows():
    # Session 11 (a causal-set panel at n = 4000): C[:2000, :2000] (a principal window, so a
    # causal matrix) was gathered element by element (62 ms; now the bulk window copy, 0.4 ms), and
    # v @ C scattered each set bit from column blocks that scanned every row (0.42x NumPy; now
    # whole rows into per-task buffers summed in order, dense words by lanes). Exact values.
    rng = np.random.default_rng(14)
    for n, p in ((300, 0.1), (900, 0.45), (130, 0.02)):
        c = np.triu(rng.random((n, n)) < p, 1)
        C = pc.causal_matrix(c)
        for sl in (slice(0, n // 2), slice(n // 3, n), slice(5, n - 7), slice(0, n, 3)):
            W = C[sl, sl]
            assert type(W) is pc.TriangularMatrix and np.array_equal(np.asarray(W), c[sl, sl])
        v = rng.integers(-4, 5, n).astype(np.int32)
        x = rng.random(n)
        x[3] = 0.0
        assert np.array_equal(np.asarray(pc.vector(v) @ C), v.astype(np.int64) @ c)
        np.testing.assert_allclose(np.asarray(pc.vector(x) @ C), x @ c, rtol=1e-12)
        y = x.copy()
        y[1] = np.inf
        # A stored False times inf is nan (NumPy), the empty triangle's zeros are structural
        # (skipped): VERIFY 194 (the bit kernels had skipped every zero of C).
        with np.errstate(all="ignore"):
            want = np.where(np.tril(np.ones((n, n), bool)), 0.0, y[:, None] * c).sum(axis=0)
        np.testing.assert_array_equal(np.asarray(pc.vector(y) @ C), want)


@pytest.mark.parametrize("dt", ["uint8", "int8", "uint16", "int16", "uint32", "int32"])
def test_widened_scalar_ops_in_one_pass(dt):
    # Session 11: an integer scalar op whose exact range needs a wider dtype (3 - x of uint8 is
    # int16) copied the operand into that dtype first (0.7 ms at 2^20, NumPy's wrapping 0.04);
    # now one pass from the operand, modulo 2^bits in the wider type (exact: the result fits).
    # Exact values, extreme operands, scalars beyond the operand's dtype.
    info = np.iinfo(dt)
    rng = np.random.default_rng(15)
    a = rng.integers(info.min, info.max, 5000, endpoint=True).astype(dt)
    a[:2] = [info.min, info.max]
    X = pc.vector(a)
    ea = a.astype(object)
    for got, want in ((3 - X, 3 - ea), (-X, -ea), (X + 300, ea + 300), (X * -7, ea * -7), (X - 200, ea - 200),
                      (X * 70000, ea * 70000), (100000 - X, 100000 - ea)):
        g = np.asarray(got)
        assert np.array_equal(g.astype(object), want) and g.min() == min(want) and g.max() == max(want)


@pytest.mark.parametrize("dt", ["bool", "int8", "uint64", "float16", "float64", "complex_float16", "complex128"])
def test_grid_selections_read_rows_in_bulk(dt):
    # Session 11: a grid selection (slices with steps, or a slice with an index array) was read
    # element by element through the accessor (C[::2, ::2] of a 4000 causal matrix: 60 ms); now
    # each selected row once through the typed reader (views applied), its columns written
    # straight into the result. Against NumPy, every class the atlas builds, views included.
    from tests.atlas import atlas as A

    old = A.N
    try:
        A.N = 70
        for st in ("dense", "triangular", "causal", "symmetric", "antisymmetric", "diagonal", "identity"):
            try:
                X = A.build(st, dt, A.reference(st, dt, 5), 5)
            except A.Unavailable:  # (not every class has every dtype)
                continue
            for V in (X, X.T) + ((X * 2,) if dt != "bool" else ()):
                v = np.asarray(V)
                for key in ((slice(None, None, 2), slice(1, None, 3)), (slice(3, 68), slice(None, None, -2)),
                            (slice(0, 70, 5), [3, 1, 4, 1, 59])):
                    got = np.asarray(V[key])
                    want = v[key]
                    assert got.shape == want.shape and np.array_equal(got, want, equal_nan=True), (st, key)
    finally:
        A.N = old


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_symmetric_family_to_dense_in_one_pass(dt):
    # Session 11: a symmetric / antisymmetric float matrix written out dense (a product's operand)
    # went through a wide copy and a narrowing one; now its stored rows in one pass when it has
    # no view. Values (the antisymmetric diagonal +0, F-078) and products against NumPy.
    from tests.atlas import atlas as A

    old = A.N
    try:
        for n in (1, 5, 70):
            A.N = n
            for st in ("symmetric", "antisymmetric"):
                X = A.build(st, dt, A.reference(st, dt, 6), 6)
                x = np.asarray(X)
                d = np.asarray(X.copy())
                assert np.array_equal(d, x) and not np.signbit(np.diag(d)).any() if st == "antisymmetric" else True
                np.testing.assert_allclose(np.asarray(X @ X), x.astype(np.float64) @ x, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(np.asarray(X @ pc.matrix(x)), x.astype(np.float64) @ x, rtol=1e-5, atol=1e-6)
    finally:
        A.N = old


@pytest.mark.parametrize("dt", [np.complex64, np.complex128])
def test_conjugated_dense_operands_go_to_gemm(dt):
    # Session 11: a conjugated dense complex operand of a product was written out first (conj(A)
    # @ conj(B) at n = 384 took 2.5x NumPy's time); zgemm / cgemm now take BLAS's conj op
    # (ConjNoTrans, ConjTrans) and the result carries conj(factor). Shapes, transposes, factors,
    # matrix-vector shapes, against NumPy.
    rng = np.random.default_rng(16)
    tol = 1e-4 if dt == np.complex64 else 1e-10
    for (m, k, n) in ((40, 30, 20), (5, 7, 3), (7, 1, 9), (1, 50, 1), (50, 50, 1)):
        a = (rng.random((m, k)) + 1j * rng.random((m, k))).astype(dt)
        b = (rng.random((k, n)) + 1j * rng.random((k, n))).astype(dt)
        A, B = pc.matrix(a), pc.matrix(b)
        At, Bt = pc.matrix(a.T.copy()).T, pc.matrix(b.T.copy()).T
        cases = ((A.conj(), B, a.conj(), b), (A, B.conj(), a, b.conj()),
                 (A.conj(), B.conj(), a.conj(), b.conj()), (At.conj(), B, a.conj(), b),
                 (A.conj() * (2 - 1j), Bt.conj() * 3, a.conj() * (2 - 1j), b.conj() * 3),
                 (pc.matrix(a.conj().T.copy()).H, B, a, b))
        for X, Y, x, y in cases:
            want = x.astype(np.complex128) @ y.astype(np.complex128)
            np.testing.assert_allclose(np.asarray(X @ Y), want, rtol=tol, atol=tol * k)


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_precision_matvec_reads_rows(dt):
    # Session 11: a float16 / complex32 matrix-vector product wrote the matrix out widened (n x n
    # float32 / complex64) through the general product (complex32 at n = 1024 0.01-0.02x NumPy's
    # complex64); it reads blocks of rows in float64 / complex128 and rounds the n results once.
    # Every structure, plain / T / scaled / conj, matvec and vecmat, against NumPy in 64 bits.
    rng = np.random.default_rng(17)
    n = 70
    cplx = dt == "complex_float16"
    npdt = np.complex64 if cplx else np.float32

    def rnd(*shape):
        x = rng.standard_normal(shape)
        return x + 1j * rng.standard_normal(shape) if cplx else x

    def half(x):  # the values half storage holds
        x = np.asarray(x)
        r = x.real.astype(np.float16).astype(np.float64)
        return r + 1j * x.imag.astype(np.float16).astype(np.float64) if cplx else r

    a = rnd(n, n)
    shapes = {"dense": a, "triangular": np.triu(a), "strict_triangular": np.triu(a, 1), "diagonal": np.diag(np.diag(a)),
              "symmetric": np.triu(a) + np.triu(a, 1).T, "antisymmetric": np.triu(a, 1) - np.triu(a, 1).T}
    classes = {"triangular": lambda: pc.TriangularMatrix(n, dtype=dt, has_diagonal=True),
               "strict_triangular": lambda: pc.TriangularMatrix(n, dtype=dt, has_diagonal=False),
               "diagonal": lambda: pc.DiagonalMatrix(n, dtype=dt),
               "symmetric": lambda: pc.SymmetricMatrix(n, dtype=dt),
               "antisymmetric": lambda: pc.AntiSymmetricMatrix(n, dtype=dt)}
    if cplx:
        shapes["hermitian"] = np.triu(a) + np.triu(a, 1).conj().T
        np.fill_diagonal(shapes["hermitian"], np.diag(a).real)
        classes["hermitian"] = lambda: pc.HermitianMatrix(n, dtype=dt)
    x = rnd(n)
    xv = pc.vector(x.astype(npdt), dtype=dt)
    xh = half(x)
    for name, ref in shapes.items():
        ref = half(ref)
        if name in classes:
            m = classes[name]()
            pc._native._debug_fill(m, np.asarray(ref, dtype=np.complex128))
        else:
            m = pc.matrix(ref.astype(npdt), dtype=dt)
        views = [(m, ref), (m.T, ref.T), (m * 2, ref * 2)]
        if cplx:
            views.append((m.conj(), ref.conj()))
        for M, r in views:
            for got, want in ((M @ xv, r @ xh), (xv @ M, xh @ r)):
                assert got.dtype == dt, (name, got.dtype)
                g = np.asarray(got).astype(np.complex128)
                assert np.allclose(g, want, rtol=2e-3, atol=2e-3 * np.abs(want).max()), name


@pytest.mark.parametrize("dt", ["int8", "int32", "int64", "uint64", "float32", "float64", "complex128"])
def test_trace_and_diagonal_read_packed_row_starts(dt):
    # Session 11: the main diagonal of a packed triangle / symmetric-family matrix is each stored
    # row's first value (none when strictly triangular or antisymmetric), read by offset; integer
    # traces sum the typed diagonal reader's values (get() per element: 8-10 us at n = 1024,
    # NumPy 1.4-2.2). Values against NumPy for every view.
    rng = np.random.default_rng(18)
    n = 9
    a = rng.integers(-40, 40, (n, n)).astype(np.float64)
    if dt == "complex128":
        a = a + 1j * rng.integers(-40, 40, (n, n))
    if dt == "uint64":
        a = np.abs(a)
    shapes = {"triangular": (np.triu(a), lambda: pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)),
              "strict_triangular": (np.triu(a, 1), lambda: pc.TriangularMatrix(n, dtype=dt, has_diagonal=False)),
              "symmetric": (np.triu(a) + np.triu(a, 1).T, lambda: pc.SymmetricMatrix(n, dtype=dt))}
    if dt != "uint64":
        shapes["antisymmetric"] = (np.triu(a, 1) - np.triu(a, 1).T, lambda: pc.AntiSymmetricMatrix(n, dtype=dt))
    if dt == "complex128":
        h = np.triu(a) + np.triu(a, 1).conj().T
        np.fill_diagonal(h, np.diag(a).real)
        shapes["hermitian"] = (h, lambda: pc.HermitianMatrix(n, dtype=dt))
    shapes["dense"] = (a, None)
    for name, (ref, make) in shapes.items():
        if make is None:
            m = pc.matrix(ref.astype(dt))
        else:
            m = make()
            pc._native._debug_fill(m, np.asarray(ref, dtype=np.complex128))
        ref = ref.astype(dt)
        views = [(m, ref), (m.T, ref.T), (m * 3, ref * np.asarray(3, dtype=ref.dtype))]
        if dt == "complex128":
            views += [(m.conj(), ref.conj()), (m * (2 - 1j), ref * (2 - 1j))]
        for M, r in views:
            want = np.trace(r)
            got = M.trace()
            assert got == want, (name, got, want)
            np.testing.assert_array_equal(np.asarray(M.diagonal()), np.diagonal(r))


@pytest.mark.parametrize("dt", ["int8", "int16", "uint8", "float32", "float64"])
def test_negated_operands_compare_stored_values(dt):
    # Session 11: -x op -y is x mirror(op) y; two negated real operands (an antisymmetric A^T is
    # the view -A) compare their stored values in the bulk kernels (A.T < B.T int8 at n = 1024
    # took the general path, 5 ms vs NumPy 0.11). Values against NumPy, NaN and -128 included.
    rng = np.random.default_rng(19)
    n = 70
    a = rng.integers(-3, 4, (n, n)).astype(np.float64)
    b = rng.integers(-3, 4, (n, n)).astype(np.float64)
    if dt.startswith("float"):
        a[0, 1] = np.nan
        b[2, 3] = np.nan
    pairs = []
    if not dt.startswith("uint"):
        au, bu = np.triu(a, 1), np.triu(b, 1)
        A, B = pc.AntiSymmetricMatrix(n, dtype=dt), pc.AntiSymmetricMatrix(n, dtype=dt)
        pc._native._debug_fill(A, (au - au.T).astype(np.complex128))
        pc._native._debug_fill(B, (bu - bu.T).astype(np.complex128))
        pairs.append((A.T, B.T, -(au - au.T), -(bu - bu.T)))
    if dt == "int8":
        a[5, 5] = -128
    X, Y = pc.matrix(a.astype(dt)), pc.matrix(b.astype(dt))
    pairs.append((-X, -Y, -a.astype(dt).astype(np.float64), -b.astype(dt).astype(np.float64)))
    for P, Q, p, q in pairs:
        for f in (lambda x, y: x < y, lambda x, y: x <= y, lambda x, y: x > y, lambda x, y: x >= y,
                  lambda x, y: x == y, lambda x, y: x != y):
            with np.errstate(invalid="ignore"):
                np.testing.assert_array_equal(np.asarray(f(P, Q)), f(p, q))


def test_diagonal_pair_compares_fill_and_diagonal():
    # Session 11: two diagonal / identity operands compare as op(zero_a, zero_b) off the diagonal
    # and elementwise on it (I == I uint8 at n = 1024 wrote both out as 64-bit matrices: 1.9 ms,
    # NumPy 0.11). Every operator, mixed dtypes, views.
    n = 67
    d = np.arange(n) % 5 - 2.0
    ops = (lambda x, y: x < y, lambda x, y: x <= y, lambda x, y: x > y, lambda x, y: x >= y,
           lambda x, y: x == y, lambda x, y: x != y)
    D = pc.diag(d)
    cases = [(pc.IdentityMatrix(n, dtype="uint8"), pc.IdentityMatrix(n, dtype="uint8")),
             (pc.IdentityMatrix(n, dtype="int8"), D), (D, D.T * 2), (D * -1.5, pc.IdentityMatrix(n, dtype="float32")),
             (pc.diag(d.astype(np.complex128) * 1j), D)]  # (inf factors: NEXT §6, open)
    for X, Y in cases:
        with np.errstate(invalid="ignore"):
            x, y = np.asarray(X), np.asarray(Y)
            for f in ops:
                np.testing.assert_array_equal(np.asarray(f(X, Y)), f(x, y))


@pytest.mark.parametrize("dt", ["uint8", "int8", "uint16", "uint32"])
def test_widened_scalar_ops_of_a_transposed_operand(dt):
    # Session 11: A.T op k (and -A.T) widening to a larger integer dtype is (A op k).T, computed
    # over the storage in order and returned transposed (it took the widened copy: -A.T of uint8
    # at n = 1024 2.6 ms, NumPy 0.05). Values and dtypes against the exact integers.
    rng = np.random.default_rng(20)
    info = np.iinfo(dt)
    a = rng.integers(info.min, int(info.max) + 1, (37, 23), dtype=np.int64)
    A = pc.matrix(a.astype(dt))
    at = a.T
    for got, want in ((-A.T, -at), (3 - A.T, 3 - at), (A.T + 300, at + 300), (A.T - 300, at - 300),
                      (A.T * 1000, at * 1000)):
        g = np.asarray(got)
        assert g.shape == want.shape
        np.testing.assert_array_equal(g.astype(np.int64), want)
        lo, hi = np.iinfo(g.dtype).min, np.iinfo(g.dtype).max
        assert lo <= want.min() and want.max() <= hi  # no wrapping


def test_identity_and_diagonal_fill_paths():
    # Session 11: diagonal-class operands with a dense result are one fill plus the diagonal
    # (I + 3, k - D, ~I: 1-1.3 ms at n = 1024 for int8, NumPy 0.05); norm(I * s) is O(1); a
    # complex32 identity matvec is the product's scaling rule. Against NumPy, views included.
    n = 37
    d = np.arange(n) % 7 - 3
    for dt in ("int8", "uint8", "int32", "float32", "complex128"):
        I = pc.IdentityMatrix(n, dtype=dt)
        D = pc.diag(np.abs(d).astype(dt) if dt == "uint8" else d.astype(dt))
        for M in (I, I.T, D, D.T, D * 2):
            m = np.asarray(M)
            with np.errstate(over="ignore"):
                for f in (lambda x: x + 3, lambda x: 3 - x, lambda x: x - 1, lambda x: x * 2 + 1):
                    got, want = np.asarray(f(M)), f(m.astype(np.complex128 if dt == "complex128" else np.int64
                                                       if dt != "float32" else np.float64))
                    np.testing.assert_allclose(got.astype(want.dtype), want, rtol=1e-6)
            if dt in ("int8", "uint8", "int32"):
                np.testing.assert_array_equal(np.asarray(~M), ~m)
        assert np.isclose(pc.norm(I * 3), np.linalg.norm(np.asarray(I * 3)))
    R = pc.IdentityMatrix(5, 3, dtype="int16")
    np.testing.assert_array_equal(np.asarray(R + 2), np.eye(5, 3, dtype=np.int16) + 2)
    np.testing.assert_array_equal(np.asarray(~R), ~np.eye(5, 3, dtype=np.int16))
    v = pc.vector((np.arange(n) + 1j).astype(np.complex64), dtype="complex_float16")
    I16 = pc.IdentityMatrix(n, dtype="complex_float16")
    for M, s in ((I16, 1), (I16 * 2, 2)):
        got = M @ v
        assert got.dtype == "complex_float16"
        np.testing.assert_allclose(np.asarray(got), np.asarray(v) * s, rtol=1e-3)


def test_complex32_elementwise_views_and_transposed_pairs():
    # Session 11: complex32 element-wise with views ran on one thread (16 tasks of 64-row tiles
    # for n = 1024, below ParallelFor's floor of 32: tiles_and_spans now splits columns), and
    # A.T op B.T / lower triangles excluded complex32 from the transposed rules (its dense class
    # is the generic one now). Values against NumPy on the complex32 grid, rounded once.
    rng = np.random.default_rng(21)
    n = 600
    a = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    b = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    X, Y = pc.matrix(a, dtype="complex_float16"), pc.matrix(b, dtype="complex_float16")
    x, y = np.asarray(X).astype(np.complex128), np.asarray(Y).astype(np.complex128)
    for P, Q, p, q in ((X.T, Y.T, x.T, y.T), (X.conj(), Y.conj(), x.conj(), y.conj()), (X * 2, Y * 2, x * 2, y * 2),
                       (X.T, Y, x.T, y)):
        for f in (lambda u, v: u + v, lambda u, v: u - v, lambda u, v: u * v):
            got = f(P, Q)
            assert got.dtype == "complex_float16"
            np.testing.assert_allclose(np.asarray(got), f(p, q), rtol=2e-3, atol=2e-3)
    T = pc.TriangularMatrix(n, dtype="complex_float16", has_diagonal=True)
    pc._native._debug_fill(T, np.triu(x))
    L = T.T
    got = L + L
    np.testing.assert_allclose(np.asarray(got), np.tril(x.T) * 2, rtol=2e-3, atol=2e-3)  # (dense: StructureResolver)


def test_complex32_plain_elementwise_is_bit_exact():
    # Session 11: two plain complex32 operands convert in spans (F16C where present) and compute
    # in double as before: X + Y at n = 1024 3.7 -> 0.47 ms. Bit-exact against the same rule in
    # NumPy (double result, rounded to float then to half per part), specials included.
    rng = np.random.default_rng(22)
    n = 300
    a = (rng.standard_normal((n, n)) * 100 + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    b = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)) * 1e-3).astype(np.complex64)
    a[0, :4] = [np.inf, -np.inf + 1j, np.nan, 6.0e4 + 6.0e4j]
    b[0, :4] = [1.0, np.inf, 2.0, 6.0e4 - 1j]
    X, Y = pc.matrix(a, dtype="complex_float16"), pc.matrix(b, dtype="complex_float16")
    x, y = np.asarray(X).astype(np.complex128), np.asarray(Y).astype(np.complex128)

    def half_round(z):
        z = z.astype(np.complex64)
        return z.real.astype(np.float16), z.imag.astype(np.float16)

    with np.errstate(all="ignore"):
        prod = np.empty_like(x)  # parts assigned: re + 1j * im would spread a nan im into re
        prod.real, prod.imag = x.real * y.real - x.imag * y.imag, x.real * y.imag + x.imag * y.real
        refs = {"+": x + y, "-": x - y, "*": prod}
    for op, ref in refs.items():
        got = np.asarray({"+": X + Y, "-": X - Y, "*": X * Y}[op]).astype(np.complex128)
        for g, w in zip((got.real.astype(np.float16), got.imag.astype(np.float16)), half_round(ref)):
            assert (np.isnan(g) == np.isnan(w)).all(), op
            np.testing.assert_array_equal(g[~np.isnan(g)].view(np.uint16), w[~np.isnan(w)].view(np.uint16), err_msg=op)
    # Views (the strided reader: conj and factors in spans, results rounded in spans).
    with np.errstate(all="ignore"):
        for P, Q, p, q in ((X.conj(), Y.conj(), x.conj(), y.conj()), (X * 2, Y, x * 2, y), (X.T, Y, x.T, y)):
            got = np.asarray(P + Q).astype(np.complex128)
            for g, w in zip((got.real.astype(np.float16), got.imag.astype(np.float16)), half_round(p + q)):
                assert (np.isnan(g) == np.isnan(w)).all()
                np.testing.assert_array_equal(g[~np.isnan(g)].view(np.uint16), w[~np.isnan(w)].view(np.uint16))


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_scalar_ops_in_spans_are_bit_exact(dt):
    # Session 11: a plain half-precision operand with a result of its own dtype converts in spans
    # (F16C where present) and computes in double as the wide path did (complex32 X + 3 at
    # n = 1024 2.4 -> 0.61 ms). Bit-exact against double arithmetic rounded float -> half.
    rng = np.random.default_rng(23)
    cplx = dt == "complex_float16"
    a = rng.standard_normal((200, 300)) * 300
    if cplx:
        a = a + 1j * rng.standard_normal((200, 300))
    a = a.astype(np.complex64 if cplx else np.float32)
    a.flat[:3] = [np.inf, np.nan, 6.5e4]
    X = pc.matrix(a, dtype=dt)
    x = np.asarray(X).astype(np.complex128 if cplx else np.float64)
    ks = (3, -2.5, 1e-3) + ((1.5 - 2j),) * cplx
    for k in ks:
        with np.errstate(all="ignore"):
            for got, want in ((X + k, x + k), (k - X, k - x), (X - k, x - k)):
                assert got.dtype == dt
                g = np.asarray(got)
                w = want.astype(np.complex64 if cplx else np.float32)
                for gp, wp in ((g.real, w.real), (g.imag, w.imag)) if cplx else ((g, w),):
                    gh, wh = gp.astype(np.float16), wp.astype(np.float16)
                    assert (np.isnan(gh) == np.isnan(wh)).all()
                    np.testing.assert_array_equal(gh[~np.isnan(gh)].view(np.uint16), wh[~np.isnan(wh)].view(np.uint16))


def test_unit_vector_reductions_by_proxy():
    # Session 11: sum / min / max / norm of a unit vector are those of the length-2 one-hot vector
    # with its dtype and view (no n-element write-out: 8-16 MB for 2^20 elements). Against NumPy on
    # the exported values, views and special factors included.
    n = 1000
    for dt in ("bool", "int8", "uint16", "int64", "float32", "float64", "complex64", "complex128"):
        views = [lambda u: u]
        if dt not in ("bool",):
            views.append(lambda u: u * 3)
        if dt.startswith("float") or dt.startswith("complex"):
            views += [lambda u: u * -0.0, lambda u: u * -2.5]
        if dt.startswith("complex"):
            views += [lambda u: u.conj(), lambda u: u * (1 - 2j)]
        for k in (0, 517, n - 1):
            for f in views:
                U = f(pc.UnitVector(n, k, dtype=dt))
                u = np.asarray(U)
                assert pc.sum(U) == u.sum(), (dt, k)
                assert np.isclose(pc.norm(U), np.linalg.norm(u.astype(np.complex128)), rtol=1e-6)
                if not dt.startswith("complex"):
                    assert pc.max(U) == u.max() and pc.min(U) == u.min(), (dt, k)
    assert pc.sum(pc.UnitVector(1, 0, dtype="int32") * 5) == 5


@pytest.mark.parametrize("dt", ["int8", "uint8", "int16", "int32", "int64", "uint64"])
def test_integer_matvec_exact_in_float64(dt):
    # Session 11: integer matrix-vector products whose partial sums stay below 2^53 run as one
    # float64 gemv over the blocked row reader and convert to the product rule's dtype (they
    # widened the whole matrix: 1.0-2.2 ms at n = 1024, NumPy 0.5). Values exact, dtypes as the
    # general product (checked against the 2-D product of the same operands).
    rng = np.random.default_rng(24)
    n = 90
    info = np.iinfo(dt)
    hi = min(int(info.max), 100)
    lo = max(int(info.min), -100)
    a = rng.integers(lo, hi + 1, (n, n))
    x = rng.integers(lo, hi + 1, n)
    shapes = {"dense": a, "triangular": np.triu(a), "symmetric": np.triu(a) + np.triu(a, 1).T,
              "diagonal": np.diag(np.diag(a))}
    classes = {"triangular": lambda: pc.TriangularMatrix(n, dtype=dt, has_diagonal=True),
               "symmetric": lambda: pc.SymmetricMatrix(n, dtype=dt), "diagonal": lambda: pc.DiagonalMatrix(n, dtype=dt)}
    X = pc.vector(x.astype(dt))
    for name, ref in shapes.items():
        ref = np.clip(ref, lo, hi)
        if name in classes:
            M = classes[name]()
            pc._native._debug_fill(M, ref.astype(np.complex128))
        else:
            M = pc.matrix(ref.astype(dt))
        for V, r in ((M, ref), (M.T, ref.T), (M * 2, ref * 2)):
            got, back = V @ X, X @ V
            want = (V @ pc.matrix(x.astype(dt).reshape(n, 1)))  # the general 2-D product
            assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
            np.testing.assert_array_equal(np.asarray(got).astype(object), (r.astype(object) @ x.astype(object)))
            np.testing.assert_array_equal(np.asarray(back).astype(object), (x.astype(object) @ r.astype(object)))
    # Non-square (the device's packed kernel assumed n x n and overran x for these).
    w = rng.integers(lo, hi + 1, (37, 53))
    W = pc.matrix(w.astype(dt))
    for got, want in ((W @ pc.vector(x[:53].astype(dt)), w.astype(object) @ x[:53].astype(object)),
                      (pc.vector(x[:37].astype(dt)) @ W, x[:37].astype(object) @ w.astype(object))):
        np.testing.assert_array_equal(np.asarray(got).astype(object), want)


def test_packed_elementwise_with_views_matches_the_general_path():
    # Session 11: packed float / complex operands with a factor or conjugation (finite, not a
    # transposed layout other than symmetric / diagonal, not antisymmetric) run the packed kernel,
    # each stored element through the view rule (complex64 S * 2.5 + S * 2.5 at n = 1024 6.4 ms,
    # NumPy 1.4). Bit for bit the values of the same op on the operands written out dense.
    rng = np.random.default_rng(25)
    n = 50
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    b = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    for dt in ("float32", "float64", "complex64", "complex128"):
        cplx = dt.startswith("complex")
        x, y = (a, b) if cplx else (a.real, b.real)
        builds = {"symmetric": (pc.SymmetricMatrix, np.triu(x) + np.triu(x, 1).T, np.triu(y) + np.triu(y, 1).T),
                  "triangular": (lambda k, dtype: pc.TriangularMatrix(k, dtype=dtype, has_diagonal=True),
                                 np.triu(x), np.triu(y)),
                  "diagonal": (pc.DiagonalMatrix, np.diag(np.diag(x)), np.diag(np.diag(y)))}
        if cplx:
            h = lambda z: np.triu(z, 1) + np.triu(z, 1).conj().T + np.diag(np.diag(z).real)  # noqa: E731
            builds["hermitian"] = (pc.HermitianMatrix, h(x), h(y))
        for name, (cls, rx, ry) in builds.items():
            X, Y = cls(n, dtype=dt), cls(n, dtype=dt)
            pc._native._debug_fill(X, rx.astype(np.complex128))
            pc._native._debug_fill(Y, ry.astype(np.complex128))
            views = [(X * 2.5, Y * -1.25), (X * 2.5, Y)]
            if cplx:
                views += [(X.conj(), Y.conj()), (X.conj() * 3, Y)]
            if name in ("symmetric", "diagonal"):
                views.append((X.T * 2, Y))
            for P, Q in views:
                for f in (lambda u, v: u + v, lambda u, v: u - v, lambda u, v: u * v):
                    got = f(P, Q)
                    want = f(pc.matrix(np.asarray(P)), pc.matrix(np.asarray(Q)))  # dense: the general kernel
                    np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=f"{dt} {name}")


@pytest.mark.parametrize("n", [70, 1100, 2051])
def test_bit_matvec_byte_tables(n):
    # Session 11: bit matrices (causal triangles, dense bool) times a vector and vector times
    # them use byte tables above ~5% set bits (a 256-entry subset-sum table per 8 columns for
    # C @ v; per-byte buckets per 64-column chunk for v @ C): C @ v and v @ C at n = 8000 about
    # 1.8x NumPy's float32 gemv. Exact for integer vectors, every layout, sizes not multiples of 8.
    rng = np.random.default_rng(26)
    for dens in (0.02, 0.2, 0.7):
        c = rng.random((n, n)) < dens
        xi = rng.integers(-50, 50, n)
        xf = rng.standard_normal(n)
        for strict in (True, False):
            t = np.triu(c, 1 if strict else 0)
            C = pc._native._pack_as(pc.matrix(t, dtype="bool"), "triangular", not strict)
            for M, m in ((C, t), (C.T, t.T), (pc.matrix(c, dtype="bool"), c)):
                mi = m.astype(np.int64)
                np.testing.assert_array_equal(np.asarray(M @ pc.vector(xi)), mi @ xi)
                np.testing.assert_array_equal(np.asarray(pc.vector(xi) @ M), xi @ mi)
                np.testing.assert_allclose(np.asarray(M @ pc.vector(xf)), m.astype(float) @ xf, rtol=1e-12, atol=1e-9)
                np.testing.assert_allclose(np.asarray(pc.vector(xf) @ M), xf @ m.astype(float), rtol=1e-12, atol=1e-9)


def test_norm_of_bits_is_the_root_of_the_count():
    # Session 11: the Frobenius norm of a bit matrix with factor 1 is sqrt(number of set bits),
    # from sum's popcount (POPCNT where the CPU has it): norm(C) at n = 4000 8.2 -> 0.12 ms.
    rng = np.random.default_rng(27)
    for n in (1, 63, 64, 65, 700):
        c = rng.random((n, n)) < 0.3
        for strict in (True, False):
            t = np.triu(c, 1 if strict else 0)
            C = pc._native._pack_as(pc.matrix(t, dtype="bool"), "triangular", not strict)
            for M, m in ((C, t), (C.T, t.T), (pc.matrix(c, dtype="bool"), c)):
                assert pc.norm(M) == np.sqrt(m.sum())
                assert pc.sum(M) == m.sum()
            assert np.isclose(pc.norm(C * 2.5), np.linalg.norm(t * 2.5))


@pytest.mark.parametrize("n", [1, 63, 64, 65, 130, 517])
def test_bit_gram_products_and_word_ranges(n):
    # Session 11: M @ M.T and M.T @ M of one stored bit matrix compute the symmetric half over one
    # set of packed rows (C @ C.T at n = 4000 95 -> 37 ms), and every bit x bit product reads only
    # the overlap of the two rows' set-word ranges. Exact against NumPy, square and not.
    rng = np.random.default_rng(28)
    c = rng.random((n, n)) < 0.3
    for strict in (True, False):
        t = np.triu(c, 1 if strict else 0)
        C = pc._native._pack_as(pc.matrix(t, dtype="bool"), "triangular", not strict)
        ti = t.astype(np.int64)
        np.testing.assert_array_equal(np.asarray(C.T @ C), ti.T @ ti)
        np.testing.assert_array_equal(np.asarray(C @ C.T), ti @ ti.T)
    for shape in ((n, n + 37), (n + 70, max(n - 1, 1))):
        r = rng.random(shape) < 0.4
        R = pc.matrix(r, dtype="bool")
        ri = r.astype(np.int64)
        np.testing.assert_array_equal(np.asarray(R @ R.T), ri @ ri.T)
        np.testing.assert_array_equal(np.asarray(R.T @ R), ri.T @ ri)
        S = pc.matrix(rng.random(shape[::-1]) < 0.4, dtype="bool")
        np.testing.assert_array_equal(np.asarray(R @ S), ri @ np.asarray(S).astype(np.int64))


def test_compare_wide_tiles_every_kind():
    # Session 11: two row-readable operands (structured classes, views; finite factors) compare
    # over tiles of rows read in the wide type instead of writing both out whole (complex32
    # triangle == triangle at n = 1024 25 -> 6 ms). Against NumPy, mixed kinds, every operator.
    rng = np.random.default_rng(29)
    n = 75
    base = np.round(rng.standard_normal((n, n)) * 2)
    def build(kind, dt):
        if kind == "triangular":
            m = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
            pc._native._debug_fill(m, np.triu(base).astype(np.complex128))
            return m
        if kind == "symmetric":
            m = pc.SymmetricMatrix(n, dtype=dt)
            pc._native._debug_fill(m, (np.triu(base) + np.triu(base, 1).T).astype(np.complex128))
            return m
        return pc.matrix(base.astype(np.complex128 if dt.startswith("complex") else np.float64).astype(
            {"complex_float16": np.complex64}.get(dt, dt)), dtype=dt)
    ops = (lambda x, y: x == y, lambda x, y: x != y, lambda x, y: x < y, lambda x, y: x >= y)
    for da, db in (("complex_float16", "complex_float16"), ("complex64", "complex128"), ("int16", "float64"),
                   ("complex128", "int32"), ("float32", "complex64")):
        for ka, kb in (("triangular", "symmetric"), ("symmetric", "dense"), ("triangular", "triangular")):
            X, Y = build(ka, da), build(kb, db)
            for P, Q in ((X, Y), (X.T, Y), (X * 2, Y), (X, Y.conj() if db.startswith("complex") else Y.T)):
                p, q = np.asarray(P), np.asarray(Q)
                for f in ops:
                    np.testing.assert_array_equal(np.asarray(f(P, Q)), f(p, q), err_msg=f"{da} {ka} {db} {kb}")


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_scalar_ops_from_any_operand_in_tiles(dt):
    # Session 11: a dense half-precision result from a view or a triangle / diagonal under an op
    # that does not keep zeros reads tiles of rows in float64 / complex128 and rounds in spans
    # (it wrote an n x n complex128 intermediate: complex32 triangle + 3 at n = 1024 12.5 -> 2.6
    # ms). Bit-exact against the rule: the double result rounded to float, then to half.
    rng = np.random.default_rng(30)
    n = 90
    cplx = dt == "complex_float16"
    a = rng.standard_normal((n, n)) * 50
    if cplx:
        a = a + 1j * rng.standard_normal((n, n)) * 50
    T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
    pc._native._debug_fill(T, np.triu(a).astype(np.complex128))
    D = pc.DiagonalMatrix(n, dtype=dt)
    pc._native._debug_fill(D, np.diag(np.diag(a)).astype(np.complex128))
    M = pc.matrix(a.astype(np.complex64 if cplx else np.float32), dtype=dt)
    wide = np.complex128 if cplx else np.float64
    t, d, m = (np.asarray(X).astype(wide) for X in (T, D, M))
    # (view, its values: the stored values through the factor, rounded to the storage's half
    # precision as every route reads a view, VERIFY 38)
    def r(z):
        z = np.asarray(z)
        h = lambda p: p.astype(np.float32).astype(np.float16).astype(np.float64)  # noqa: E731
        return h(z.real) + 1j * h(z.imag) if cplx else h(z)

    views = [(T, t), (T.T, t.T), (T * 2.5, r(t * 2.5)), (D, d), (D * -1.5, r(d * -1.5)), (M.T, m.T),
             (M * 3, r(m * 3)), (pc.IdentityMatrix(n, dtype=dt) * 2, np.eye(n) * 2)]
    S = pc.SymmetricMatrix(n, dtype=dt)
    pc._native._debug_fill(S, (np.triu(a) + np.triu(a, 1).T).astype(np.complex128))
    sv = np.asarray(S).astype(wide)
    views += [(S, sv), (S.T, sv), (S * 2.5, r(sv * 2.5))]
    if cplx:
        views += [(T.conj(), t.conj()), (M.conj(), m.conj()), (D.conj(), d.conj()), (S.conj(), sv.conj())]

    def halves(z):
        z = np.asarray(z)
        parts = (z.real, z.imag) if cplx else (z,)
        return [p.astype(np.float32).astype(np.float16) for p in parts]

    for V, v in views:
        for k in (3, -1.25) + (((2 - 1j),) if cplx else ()):
            for got, want in ((V + k, v + k), (k - V, k - v)):
                assert got.dtype == dt
                for g, w in zip(halves(np.asarray(got).astype(np.complex128 if cplx else np.float64)), halves(want)):
                    np.testing.assert_array_equal(g.view(np.uint16), w.view(np.uint16))


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_rows_read_in_spans(dt):
    # Session 11: the typed row reader converts half-precision storage a span at a time (F16C
    # where present), then applies the view rule to the same values; sums read rows in parallel
    # tiles (complex32 sum at n = 1024 4.5 -> 0.9 ms). Same values: a structured or viewed half
    # matrix sums exactly as its dense copy does, and as NumPy within rounding.
    rng = np.random.default_rng(31)
    n = 300
    cplx = dt == "complex_float16"
    a = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if cplx else 0)
    T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
    pc._native._debug_fill(T, np.triu(a).astype(np.complex128))
    S = pc.SymmetricMatrix(n, dtype=dt)
    pc._native._debug_fill(S, (np.triu(a) + np.triu(a, 1).T).astype(np.complex128))
    for V in (T, T.T, S, T * 2.5, S * -1.5) + ((T.conj(), S.conj()) if cplx else ()):
        v = np.asarray(V)
        dense = pc.matrix(v, dtype=dt) if not (V.scalar != 1) else None
        if dense is not None:
            assert pc.sum(V) == pc.sum(dense)
        assert np.isclose(pc.sum(V), v.astype(np.complex128).sum(), rtol=1e-3, atol=1e-3 * n)  # (half sums round)
        np.testing.assert_array_equal(np.asarray(V == V), np.ones((n, n), bool))


def test_unit_vector_elementwise_by_proxy():
    # Session 11: element-wise ops of unit vectors (u op w, -u, u op k) are one fill plus the active
    # positions, read off the op on short one-hot proxies (the n elements were written out
    # first). Dtype and values (bits, nan included) as the general path on dense copies.
    import warnings
    n = 1000
    for dt in ("bool", "int8", "uint8", "int32", "float32", "float64", "complex64"):
        views = [lambda u: u]
        if dt != "bool":
            views.append(lambda u: u * 3)
        if dt.startswith("complex"):
            views.append(lambda u: u.conj() * (1 - 2j))
        for f in views:
            for ka, kb in ((5, 5), (5, 900), (999, 0)):
                U, W = f(pc.UnitVector(n, ka, dtype=dt)), f(pc.UnitVector(n, kb, dtype=dt))
                Ud, Wd = pc.vector(np.asarray(U)), pc.vector(np.asarray(W))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pairs = [(U + W, Ud + Wd), (U - W, Ud - Wd), (U * W, Ud * Wd)]
                    if dt != "bool":
                        pairs += [(-U, -Ud), (U + 7, Ud + 7), (3 - U, 3 - Ud), (U / W, Ud / Wd)]
                for got, want in pairs:
                    assert got.dtype == want.dtype, (dt, ka, kb, got.dtype, want.dtype)
                    # (values: a folded factor's signed zeros, -(u * 3), are the general path's
                    # own; nan positions must match)
                    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_unit_vector_dot_by_proxy():
    # Session 11: dot of two unit vectors with a float / complex result is the dot of length-3
    # one-hot proxies (the same products, the rest exact zeros): 2^20 elements were written out
    # first. Same values and dtypes as the dense copies; integer results keep the general path.
    n = 5000
    for dt in ("float32", "float64", "complex64", "complex128", "int16"):
        for ka, kb in ((7, 7), (7, 4000)):
            for fa, fb in ((lambda u: u, lambda u: u), (lambda u: u * 2.5, lambda u: u * -3)) + (
                    ((lambda u: u.conj() * (1 + 2j), lambda u: u * 1j),) if dt.startswith("complex") else ()):
                U, W = fa(pc.UnitVector(n, ka, dtype=dt)), fb(pc.UnitVector(n, kb, dtype=dt))
                got = pc.dot(U, W)
                want = pc.dot(pc.vector(np.asarray(U)), pc.vector(np.asarray(W)))
                assert got == want and type(got) is type(want), (dt, ka, kb, got, want)


def test_unit_vector_compare_with_a_scalar():
    # Session 11: a unit vector compared with a scalar is a word fill plus the active bit (read
    # off the length-2 proxy); it was written out first (2^20 elements: u >= k 0.37x NumPy).
    import operator as o
    for n in (3, 64, 65, 1000):
        for dt in ("bool", "int8", "uint16", "float32", "float64", "complex128"):
            for k in (0, n // 2, n - 1):
                U = pc.UnitVector(n, k, dtype=dt)
                views = [U] + ([U * 3, U * -2.5] if dt != "bool" else [])
                views += [U.conj() * 1j] if dt == "complex128" else []
                for V in views:
                    v = np.asarray(V)
                    for s in (0, 1, -1, 2.5, float("nan")) + ((1j,) if dt == "complex128" else ()):
                        for f in (o.eq, o.ne, o.lt, o.le, o.gt, o.ge):
                            if dt == "complex128" and f not in (o.eq, o.ne):
                                continue  # (complex order: lexicographic, compared elsewhere)
                            got = f(V, s)
                            np.testing.assert_array_equal(np.asarray(got), f(v, s), err_msg=f"{n} {dt} {k} {s}")


def test_scalar_ops_on_causal_cast_views_by_rows():
    # Session 11: a scalar op keeping the triangle of a cast view over causal bits (k * C,
    # C + cI) reads the view's rows in bulk and runs the span loop ((C * 2.5) * 1j at n = 1024 37
    # -> 2.1 ms; it went through get / set per element). Values against NumPy.
    rng = np.random.default_rng(32)
    n = 300
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(c, dtype="bool"), "triangular", False)
    cf = c.astype(np.float64)
    for V, v in ((C * 2.5, cf * 2.5), (C * -3, cf * -3), (C + pc.IdentityMatrix(n) * 2, cf + 2 * np.eye(n)),
                 (C / 4, cf / 4)):
        for k in (1j, 2.5 - 1j, -2, 0.5):
            got, want = V * k, v * k
            np.testing.assert_array_equal(np.asarray(got), want)
            assert type(got).__name__ == "TriangularMatrix"


def test_bitwise_on_causal_closure_pairs():
    # Session 11: & | ^ of two C + C.T closures and ~ of one are computed from the bits (a cell
    # table by the bit pattern) into the symmetric integer result (int8 since PLAN F1.4b); both
    # closures were packed first (X & Y at n = 1024 3.9 ms). Values and class against the
    # materialized operands.
    rng = np.random.default_rng(33)
    n = 200
    for k1, k2 in ((1, 1), (3, -2)):
        c = np.triu(rng.random((n, n)) < 0.3, 1)
        d = np.triu(rng.random((n, n)) < 0.4, 1)
        C = pc._native._pack_as(pc.matrix(c, dtype="bool"), "triangular", False)
        D = pc._native._pack_as(pc.matrix(d, dtype="bool"), "triangular", False)
        X, Y = (C + C.T) * k1, (D + D.T) * k2
        x, y = np.asarray(X), np.asarray(Y)
        for got, want in ((X & Y, x & y), (X | Y, x | y), (X ^ Y, x ^ y), (~X, ~x), (X.T & Y, x.T & y)):
            np.testing.assert_array_equal(np.asarray(got), want)
            assert type(got).__name__ == "SymmetricMatrix" and got.dtype == "int8"


def test_eigvals_of_triangular_and_diagonal_are_their_diagonal():
    # Session 11: eigenvalues of triangular (either orientation), diagonal and identity matrices
    # are their diagonal entries, exactly, in ?geev's result dtype (the dense solve took 1.3-16 ms
    # at n = 384). Any inf / nan element still raises, as NumPy.
    rng = np.random.default_rng(34)
    n = 40
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    for dt, rdt in (("float64", "complex_float64"), ("float32", "complex_float32"), ("complex64", "complex_float32"),
                    ("complex128", "complex_float64"), ("int16", "complex_float64"), ("bool", "complex_float64")):
        src = a if dt.startswith("complex") else (np.abs(a.real) > 1 if dt == "bool" else np.round(a.real * 5))
        T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
        pc._native._debug_fill(T, np.triu(src).astype(np.complex128))
        D = pc.DiagonalMatrix(n, dtype=dt)
        pc._native._debug_fill(D, np.diag(np.diag(src)).astype(np.complex128))
        views = [T, T.T, D, pc.IdentityMatrix(n, dtype=dt)] + ([T * 2.5] if dt != "bool" else [])
        for V in views:
            got = pc.eigvals(V)
            assert got.dtype == rdt, (dt, got.dtype)
            want = np.linalg.eigvals(np.asarray(V).astype(np.complex128))
            np.testing.assert_allclose(np.sort_complex(np.asarray(got).astype(np.complex128)), np.sort_complex(want),
                                       rtol=1e-5, atol=1e-5)
    T = pc.TriangularMatrix(3, dtype="float64", has_diagonal=True)
    pc._native._debug_fill(T, np.array([[1, np.inf, 0], [0, 2, 0], [0, 0, 3]], dtype=complex))
    with pytest.raises(np.linalg.LinAlgError):
        pc.eigvals(T)


def test_compare_cast_views_by_their_bits():
    # Session 11: two cast views over causal bits with the same values (k * C, C + cI) compare as
    # their bit matrices do (the mirrored operator for a negative factor); each was written out
    # as packed float64 first ((2.5 C) < (2.5 D) at n = 1024 3-3.8 ms, NumPy 0.64). Values and
    # classes as the dense copies' comparison.
    import operator as o
    rng = np.random.default_rng(35)
    n = 150
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    d = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(c, dtype="bool"), "triangular", False)
    D = pc._native._pack_as(pc.matrix(d, dtype="bool"), "triangular", False)
    I = pc.IdentityMatrix(n)
    for f in (lambda m: m * 2.5, lambda m: m * -3, lambda m: m + I * 2, lambda m: m * 2):
        X, Y = f(C), f(D)
        for P, Q in ((X, Y), (X.T, Y.T)):
            p, q = np.asarray(P), np.asarray(Q)
            for op in (o.eq, o.ne, o.lt, o.le, o.gt, o.ge):
                got = op(P, Q)
                np.testing.assert_array_equal(np.asarray(got), op(p, q))


def test_compare_cast_view_with_a_scalar_by_its_bits():
    # Session 11: a cast view over causal bits against a scalar is its bits compared with 0 when
    # the clear-bit and structural-zero cells compare alike ((2.5 C) >= 1 at n = 1024 1.15 ms).
    # Values as NumPy's, classes as the same comparison of a stored float triangle.
    import operator as o
    rng = np.random.default_rng(36)
    n = 130
    c = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(c, dtype="bool"), "triangular", False)
    for V in (C * 2.5, C * -3, C / 4, C * 2):
        v = np.asarray(V)
        stored = pc._native._pack_as(pc.matrix(v.astype(np.float64)), "triangular", False)
        for P, p, S in ((V, v, stored), (V.T, v.T, stored.T)):
            for k in (1, -1, 0, 2.5, -3, float("nan"), 10):
                for op in (o.eq, o.ne, o.lt, o.le, o.gt, o.ge):
                    got = op(P, k)
                    np.testing.assert_array_equal(np.asarray(got), op(p, k))
                    assert type(got) is type(op(S, k)), (k, op)


def test_bulk_sum_reuses_its_tile_buffers():
    # Session 11: bulk sums of structured matrices keep a per-thread tile buffer between calls
    # (fresh 256 KB tiles paid their page faults each time); the tiles and chunks are unchanged,
    # so repeated sums of matrices of different sizes give identical values.
    rng = np.random.default_rng(37)
    mats = []
    for n in (50, 700, 90):
        a = rng.standard_normal((n, n))
        T = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True)
        pc._native._debug_fill(T, np.triu(a).astype(np.complex128))
        S = pc.SymmetricMatrix(n, dtype="float32")
        pc._native._debug_fill(S, (np.triu(a) + np.triu(a, 1).T).astype(np.complex128))
        mats += [(T, np.triu(a)), (S * 2.5, (np.triu(a) + np.triu(a, 1).T).astype(np.float32) * 2.5)]
    first = [pc.sum(M) for M, _ in mats]
    for _ in range(3):
        assert [pc.sum(M) for M, _ in mats] == first
    for (M, ref), s in zip(mats, first):
        assert np.isclose(s, ref.astype(np.float64).sum(), rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_scaled_symmetric_product_operands(dt):
    # Session 11: a symmetric-family product operand with a real factor is written out from its
    # stored values with the factor kept for the kernel to fold (as a dense operand's); one
    # operand used twice is written out once ((2.5 S) @ (2.5 S) float32 at n = 384 1.1 ms).
    rng = np.random.default_rng(38)
    n = 120
    a = rng.standard_normal((n, n))
    s = np.triu(a) + np.triu(a, 1).T
    k = np.triu(a, 1) - np.triu(a, 1).T
    S = pc.SymmetricMatrix(n, dtype=dt)
    pc._native._debug_fill(S, s.astype(np.complex128))
    K = pc.AntiSymmetricMatrix(n, dtype=dt)
    pc._native._debug_fill(K, k.astype(np.complex128))
    M = pc.matrix(a.astype(dt))
    tol = 1e-4 if dt == "float32" else 1e-10
    for X, x in ((S * 2.5, s * 2.5), (K * -1.5, k * -1.5), (K.T * 3, k.T * 3)):
        for P, Q, p, q in ((X, X, x, x), (X, M, x, a), (M, X, a, x)):
            got = P @ Q
            np.testing.assert_allclose(np.asarray(got), p @ q, rtol=tol, atol=tol * n)
            assert got.dtype == dt
    want = np.linalg.matrix_power(s * 2.5, 3)
    got = np.asarray(pc.matrix_power(S * 2.5, 3))
    np.testing.assert_allclose(got, want, rtol=tol * 10, atol=tol * 10 * np.abs(want).max())


def test_checked_int64_elementwise_product_no_int128_overflow():
    # The checked element-wise product multiplied two 64-bit values in int128 without a check:
    # near 2^64 the product overflows int128 (UBSan, sanitizers since ab061e7). It now uses
    # mul_overflow and raises OverflowError (integers never wrap).
    big = np.array([[2**64 - 2, 3]], dtype=np.uint64)
    with pytest.raises(OverflowError):
        _ = pc.matrix(big) * pc.matrix(big)
    ok = np.array([[2**32 - 1, 3]], dtype=np.uint64)
    np.testing.assert_array_equal(np.asarray(pc.matrix(ok) * pc.matrix(ok)), ok * ok)
    neg = np.array([[-(2**31), 3], [7, -(2**62)]], dtype=np.int64)
    with pytest.raises(OverflowError):
        _ = pc.matrix(neg) * pc.matrix(neg)
    small_vals = np.array([[-(2**31), 3]], dtype=np.int64)
    np.testing.assert_array_equal(np.asarray(pc.matrix(small_vals) * pc.matrix(small_vals)), small_vals * small_vals)


def test_diagonal_and_trace_fast_readers():
    # Diagonals and traces read bit words (dense bits, bit triangles, cast views of causal bits),
    # a DiagonalMatrix's stored values, and round float16 / complex32 results in bulk; the trace
    # sums with four accumulators. Every offset, transposes and factors against NumPy.
    rng = np.random.default_rng(7)
    n = 70
    C = pc.causal_matrix(n)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.4:
                C[i, j] = True
    B = pc.matrix(rng.random((n, 67)) > 0.5)
    T = pc.TriangularMatrix(n, dtype="bool", has_diagonal=True)
    for i in range(n):
        for j in range(i, n):
            if rng.random() < 0.5:
                T[i, j] = True
    D16 = pc.DiagonalMatrix(n, dtype="float16")
    for i in range(n):
        D16[i, i] = rng.standard_normal()
    Z = pc.matrix((rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)).astype(
        "complex_float16")
    views = []
    for M in (C, B, T, D16, Z):
        views += [M, M.T, M * 2.5, M.T * -3]
    views += [C + pc.identity(n), (C - 2 * pc.identity(n)).T, C * 2]
    for X in views:
        a = np.asarray(X)
        tol = 2e-3 if X.dtype in ("float16", "complex_float16") else 1e-12
        for k in (-3, -1, 0, 1, 2, 5):
            got = np.asarray(pc.diagonal(X, k))
            np.testing.assert_allclose(got, np.diagonal(a, k), rtol=tol, atol=tol)
        np.testing.assert_allclose(complex(pc.trace(X)), complex(np.trace(a)), rtol=tol, atol=tol * n)
    assert pc.diagonal(B, 1).dtype == "bool"
    assert int(pc.trace(B)) == int(np.trace(np.asarray(B)))



def test_half_matvec_interleaved_and_column_kernels():
    # complex32 / float16 A @ v reads a plain dense A in place (the interleaved complex kernel),
    # v @ A of one by column blocks of the stored rows; views (factor, conj, transpose) and sizes
    # off the vector width against NumPy in complex128.
    rng = np.random.default_rng(1)
    for n, m in ((1, 1), (5, 3), (37, 70), (300, 129), (260, 1024)):
        a = (rng.standard_normal((n, m)) + 1j * rng.standard_normal((n, m))).astype(np.complex64)
        A = pc.matrix(a).astype("complex_float16")
        ar = np.asarray(A).astype(np.complex128)
        X = pc.vector((rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64))
        X = X.astype("complex_float16")
        xr = np.asarray(X).astype(np.complex128)
        Y = pc.vector((rng.standard_normal(m) + 1j * rng.standard_normal(m)).astype(np.complex64))
        Y = Y.astype("complex_float16")
        yr = np.asarray(Y).astype(np.complex128)
        cases = [(X @ A, xr @ ar), (A @ Y, ar @ yr), ((A.T * 2.5) @ X, (ar.T * 2.5) @ xr),
                 (A.conj().T @ X, ar.conj().T @ xr), (X @ A.conj(), xr @ ar.conj())]
        for got, ref in cases:
            assert got.dtype == "complex_float16"
            g = np.asarray(got).astype(np.complex128)
            assert np.abs(g - ref).max() <= 5e-3 * (np.abs(ref).max() + 1e-9)
        F = pc.matrix(a.real).astype("float16")
        fr = np.asarray(F).astype(np.float64)
        fx = pc.vector(a.real[:, 0].copy()).astype("float16")
        ref = np.asarray(fx).astype(np.float64) @ fr
        assert np.abs(np.asarray(fx @ F).astype(np.float64) - ref).max() <= 5e-3 * (np.abs(ref).max() + 1e-9) + 1e-3


def test_complex32_structured_elementwise_keeps_structure():
    # complex_float16 X op Y of one packed layout keeps the structure and runs over the stored
    # halves (packed_complex16); it was a dense result through the general kernel. Views (a real
    # or complex factor, conj; symmetric / diagonal transposes), every kind, values against NumPy.
    rng = np.random.default_rng(3)
    n = 37

    def cz(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    def filled(cls, ref, lo=0, **kw):
        m = cls(n, dtype="complex_float16", **kw)
        for i in range(n):
            for j in range(i + lo, n):
                if cls is pc.DiagonalMatrix and i != j:
                    continue
                m[i, j] = complex(ref[i, j])
        return m

    kinds = []
    for _ in range(2):
        z = cz((n, n))
        kinds.append([
            ("symmetric", filled(pc.SymmetricMatrix, z)),
            ("hermitian", filled(pc.HermitianMatrix, z + z.conj().T)),
            ("antisymmetric", filled(pc.AntiSymmetricMatrix, z, lo=1)),
            ("skew_hermitian", filled(pc.SkewHermitianMatrix, z - z.conj().T)),
            ("triangular", filled(pc.TriangularMatrix, z, has_diagonal=True)),
            ("strict", filled(pc.TriangularMatrix, z, lo=1, has_diagonal=False)),
            ("diagonal", filled(pc.DiagonalMatrix, z)),
        ])
    for (name, X), (_, Y) in zip(kinds[0], kinds[1]):
        views = [(X, Y), (X * 2.5, Y), (X, Y.conj())]
        if name in ("symmetric", "diagonal"):
            views += [(X.T, Y * (1 - 2j))]
        for P, Q in views:
            p = np.asarray(P).astype(np.complex128)
            q = np.asarray(Q).astype(np.complex128)
            for opname, f in (("add", lambda u, v: u + v), ("sub", lambda u, v: u - v), ("mul", lambda u, v: u * v)):
                got = f(P, Q)
                assert got.dtype == "complex_float16"
                want = f(p, q)
                np.testing.assert_allclose(np.asarray(got).astype(np.complex128), want, rtol=3e-3,
                                           atol=3e-3 * np.abs(want).max())
                if opname != "mul" or name in ("symmetric", "hermitian", "triangular", "strict", "diagonal"):
                    if name not in ("antisymmetric",) or P is X and Q is Y:
                        assert type(got).__name__ != "DenseMatrix", (name, opname)


def test_symmetric_rows_signs_widening_and_grouped_extremes():
    # The symmetric-rows kernel fixes each operand's sign per call (a factor -1, an antisymmetric
    # transpose), reads narrower integer storage into a wider bounds dtype (uint16 S - S is
    # int32), and packed extremes scan row groups (in parallel past ~2M stored elements).
    rng = np.random.default_rng(5)

    def sym(n, dtype, anti=False, lo=-100, hi=100):
        cls = pc.AntiSymmetricMatrix if anti else pc.SymmetricMatrix
        m = cls(n, dtype=dtype)
        vals = rng.integers(lo, hi, (n, n))
        pc._native._debug_fill(m, np.asarray((vals - vals.T) if anti else (vals + vals.T) // 2, dtype=np.complex128))
        return m

    n = 67
    S1, S2 = sym(n, "int8"), sym(n, "int8")
    K1, K2 = sym(n, "int16", anti=True), sym(n, "int16", anti=True)
    U1, U2 = sym(n, "uint16", lo=0, hi=60000), sym(n, "uint16", lo=0, hi=60000)
    pairs = ((S1, S2), (S1.T, S2), (S1 * -1, S2.T), (K1.T, K2), (K1 * -1, K2.T), (K1.T, K2.T), (U1, U2), (U1.T, U2))
    for P, Q in pairs:
        p = np.asarray(P).astype(np.int64)
        q = np.asarray(Q).astype(np.int64)
        for f in (lambda u, v: u + v, lambda u, v: u - v, lambda u, v: u * v):
            got = f(P, Q)
            np.testing.assert_array_equal(np.asarray(got).astype(np.int64), f(p, q))
    assert (U1 - U2).dtype == "int32" and type(U1 - U2).__name__ == "SymmetricMatrix"
    big = 2100  # n (n + 1) / 2 >= 2^21: grouped in parallel
    for M in (sym(big, "int8"), sym(big, "int16", anti=True)):
        a = np.asarray(M)
        assert int(pc.max(M)) == int(a.max()) and int(pc.min(M)) == int(a.min())
    T = pc.TriangularMatrix(big, dtype="float32", has_diagonal=False)
    pc._native._debug_fill(T, np.triu(rng.standard_normal((big, big)) + 3, 1).astype(np.complex128))
    t = np.asarray(T)
    assert float(pc.max(T)) == float(t.max()) and float(pc.min(T)) == float(t.min())


def test_uint64_products_past_128_bits_raise():
    # uint64 dot / diagonal products of values near 2^64 reach 2^128, past int128: they were
    # computed unchecked (undefined, UBSan) and now raise OverflowError like any other overflow.
    big = np.array([2**64 - 1, 2**64 - 2], dtype=np.uint64)
    v = pc.vector(big)
    with pytest.raises(OverflowError):
        _ = v @ v
    D = pc.diag(big)
    with pytest.raises(OverflowError):
        _ = D @ D
    small = np.array([2**32 - 1, 3], dtype=np.uint64)
    assert int(pc.vector(small) @ pc.vector(small)) == int(small.astype(object) @ small.astype(object))


def test_bool_extremes_word_scan_vector_chunk_sums_and_widened_triangles():
    # bool max / min stop at the first set and clear bits (dense bits, bit triangles); dense
    # complex / half vectors sum in parallel chunks through the view rule; k - T, T + k, T - k of
    # an integer triangle into a wider dtype are one pass into the dense result.
    rng = np.random.default_rng(9)
    for n in (1, 2, 63, 64, 65, 130):
        for fill in (0.0, 1.0, 0.5):
            a = rng.random((n, n + 3)) < fill
            for M, ref in ((pc.matrix(a), a), (pc.matrix(a).T, a.T)):
                assert bool(pc.max(M)) == bool(ref.max()) and bool(pc.min(M)) == bool(ref.min())
        for diag in (True, False):
            T = pc.TriangularMatrix(n, dtype="bool", has_diagonal=diag)
            lo = 0 if diag else 1
            for i in range(n):
                for j in range(i + lo, n):
                    T[i, j] = True
            t = np.asarray(T)
            assert bool(pc.max(T)) == bool(t.max()) and bool(pc.min(T)) == bool(t.min())
    for dt, npdt in (("complex_float16", np.complex64), ("complex_float32", np.complex64),
                     ("complex_float64", np.complex128), ("float16", np.float32)):
        for n in (1, 4095, 4097, 20000):
            x = rng.standard_normal(n) + (1j * rng.standard_normal(n) if dt.startswith("complex") else 0)
            v = pc.vector(x.astype(npdt)).astype(dt)
            ref = np.asarray(v).astype(np.complex128)
            # (a scaled single-precision view holds the rounded products, VERIFY 38)
            tol = 2e-3 if "16" in dt else 1e-6 if dt == "complex_float32" else 1e-9
            for V, r in ((v, ref.sum()), (v * 2.5, 2.5 * ref.sum()), (v.conj(), np.conj(ref).sum())):
                assert abs(complex(pc.sum(V)) - r) <= tol * (np.abs(ref).sum() + 1)
    for dt, npdt in (("uint8", np.uint8), ("int8", np.int8), ("int16", np.int16)):
        n = 70
        T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=True)
        vals = rng.integers(np.iinfo(npdt).min, np.iinfo(npdt).max, (n, n), endpoint=True)
        pc._native._debug_fill(T, np.triu(vals).astype(np.complex128))
        t = np.asarray(T).astype(np.int64)
        for X, x in ((T, t), (T.T, t.T)):
            for k in (300, -300, 7):
                for got, want in ((k - X, k - x), (X + k, x + k), (X - k, x - k)):
                    np.testing.assert_array_equal(np.asarray(got).astype(np.int64), want)


def test_compare_scaled_symmetric_pairs_on_the_upper_triangle():
    # Two float symmetric matrices with real finite factors compare their upper stored rows as
    # double(x) * f (the view rule) and mirror the bits; NaN and every operator against NumPy.
    rng = np.random.default_rng(13)
    n = 70
    for dt, npdt in (("float32", np.float32), ("float64", np.float64)):
        def sym():
            m = pc.SymmetricMatrix(n, dtype=dt)
            v = rng.integers(-3, 4, (n, n)).astype(np.float64)
            v = np.triu(v) + np.triu(v, 1).T
            v[3, 5] = v[5, 3] = np.nan
            pc._native._debug_fill(m, v.astype(np.complex128))
            return m

        X, Y = sym(), sym()
        x = np.asarray(X).astype(np.float64)
        y = np.asarray(Y).astype(np.float64)
        for fa, fb in ((2.5, 2.5), (2.5, -1.25), (1.0, 0.5)):
            P, Q = X * fa, Y * fb
            for name in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"):
                with np.errstate(invalid="ignore"):
                    want = getattr(x * fa, name)(y * fb)
                np.testing.assert_array_equal(np.asarray(getattr(P, name)(Q)), want)


def test_half_scalar_ops_on_views_and_diagonal_classes():
    # float16 / complex32 scalar ops read a dense operand's view (factor, conj, transpose) from
    # its storage in spans, and a diagonal / identity operand is a fill plus its diagonal (the
    # structural zero's viewed value read by the row reader, signed zero included).
    rng = np.random.default_rng(21)
    n = 37
    z = (rng.standard_normal((n, n + 2)) + 1j * rng.standard_normal((n, n + 2))).astype(np.complex64)
    A = pc.matrix(z).astype("complex_float16")
    F = pc.matrix(z.real.copy()).astype("float16")
    v = pc.vector(z[0]).astype("complex_float16")
    D = pc.DiagonalMatrix(n, dtype="complex_float16")
    for i in range(n):
        D[i, i] = complex(z[i, i])
    Df = pc.DiagonalMatrix(n, dtype="float16")
    for i in range(n):
        Df[i, i] = float(z[i, i].real)
    Id = pc.IdentityMatrix(n, dtype="complex_float16")
    ops = (lambda X: X + 3, lambda X: X - (1 - 2j), lambda X: (2 + 1j) - X, lambda X: X * (0.5 - 1j))
    real_ops = (lambda X: X + 3, lambda X: X - 1.5, lambda X: 2 - X, lambda X: X * -0.5)
    for M, opset in ((A, ops), (v, ops), (D, ops), (Id, ops), (F, real_ops), (Df, real_ops)):
        views = [M, M * 2.5, M.T, M.T * -1.5]
        if M.dtype == "complex_float16":
            views += [M.conj(), M.conj() * (1 + 1j)]
        for X in views:
            x = np.asarray(X).astype(np.complex128)
            for f in opset:
                got = f(X)
                assert got.dtype == X.dtype
                want = f(x)
                np.testing.assert_allclose(np.asarray(got).astype(np.complex128), want, rtol=2e-3,
                                           atol=2e-3 * (np.abs(want).max() + 1))
    neg = pc.IdentityMatrix(4, dtype="float16") * -2.0
    r = np.asarray(neg * 1.0)
    assert np.signbit(r[0, 1]) == np.signbit(np.float16(-2.0) * np.float16(0.0))


def test_scalar_ops_flat_vectorized_and_transposed_in_storage_order():
    # Scalar ops over packed / dense storage dispatch the op outside the loop (apply_span's bound
    # a local: int8 stores no longer alias it), the widened kernels too, and a transposed dense or
    # triangular source is computed in its storage's orientation then viewed transposed.
    rng = np.random.default_rng(23)
    n = 67
    for dt, npdt in (("int8", np.int8), ("uint8", np.uint8), ("int16", np.int16), ("float32", np.float32)):
        info = np.iinfo(npdt) if np.issubdtype(npdt, np.integer) else None
        lo, hi = (info.min, info.max) if info else (-50, 50)
        vals = rng.integers(lo, hi, (n, n), endpoint=True).astype(np.float64)
        D = pc.matrix(vals.astype(npdt))
        S = pc.SymmetricMatrix(n, dtype=dt)
        pc._native._debug_fill(S, (np.triu(vals) + np.triu(vals, 1).T).astype(np.complex128))
        T = pc.TriangularMatrix(n, dtype=dt, has_diagonal=False)
        pc._native._debug_fill(T, np.triu(vals, 1).astype(np.complex128))
        for M in (D, S, T):
            for X in (M, M.T, M * 2, M.T * 3):
                x = np.asarray(X).astype(np.float64)
                for f in (lambda u: u + 3, lambda u: u - 3, lambda u: 3 - u, lambda u: u * 2, lambda u: 300 - u):
                    got = f(X)
                    want = f(x)
                    g = np.asarray(got).astype(np.float64)
                    if info:
                        np.testing.assert_array_equal(g, want)
                    else:
                        np.testing.assert_allclose(g, want, rtol=1e-6)
    # A conversion (multiply by the integer 1) materializes in the logical orientation: svd of a
    # transposed view recursed on a transposed result (session 12).
    a = rng.standard_normal((5, 3))
    np.testing.assert_allclose(np.asarray(pc.svdvals(pc.matrix(a).T)), np.linalg.svd(a.T, compute_uv=False))
    t = np.triu(rng.standard_normal((4, 4))) + 4 * np.eye(4)
    np.testing.assert_allclose(np.asarray(pc.inv(pc.matrix(t).T)), np.linalg.inv(t.T), rtol=1e-12, atol=1e-12)


def test_bool_counts_in_int8_and_views_widen_lazily():
    # PLAN F1.4b (session 12): bool +- bool counts in int8 (values in [-1, 2]); a Python int with a
    # bool matrix takes part as int8 and the value bounds widen as the value needs. Closures and
    # cast views over causal bits have int8 / int16 / int32 cells and stay lazy when they widen;
    # a Python int divisor gives float64 (as NumPy; the closures stay float64 views).
    import warnings as _w

    rng = np.random.default_rng(41)
    n = 70
    up = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(up, dtype="bool"), "triangular", False)
    c = up.astype(np.int64)
    B = pc.matrix(rng.random((n, n + 3)) < 0.5)
    b = np.asarray(B).astype(np.int64)
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        cases = [
            (C + C.T, c + c.T, "int8", True), (C - C.T, c - c.T, "int8", True), (C.T - C, c.T - c, "int8", True),
            (C * 2, 2 * c, "int8", True), (C * 300, 300 * c, "int16", True), (C * 70000, 70000 * c, "int32", True),
            ((C + C.T) * 300, 300 * (c + c.T), "int16", True), ((C - C.T) * -200, -200 * (c - c.T), "int16", True),
            (C + 1, c + 1, "int8", False), (B + B, 2 * b, "int8", False), (B - B, 0 * b, "int8", False),
            (C / 3, c / 3, "float64", True), ((C - C.T) / 2, (c - c.T) / 2, "float64", True),
            ((C + C.T) / 3, (c + c.T) / 3, "float64", True),
            (-128 * C - (-128 * C).T, -128 * (c - c.T), "int16", False),
        ]
        for got, want, dt, lazy in cases:
            assert got.dtype == dt, (got.dtype, dt)
            if lazy and pc._native._get_lazy():  # (PYCAUSET_LAZY=0: every result eager)
                assert got.is_lazy, dt
            np.testing.assert_allclose(np.asarray(got).astype(np.float64), want.astype(np.float64), rtol=1e-15)
            # Reductions and extremes from the bits agree with the values.
            assert float(pc.sum(got)) == pytest.approx(float(want.sum()))
            assert float(pc.max(got)) == float(want.max()) and float(pc.min(got)) == float(want.min())
        X, Y = C + C.T, (C + C.T) * 3
        for got, want in ((X & Y, (c + c.T) & (3 * (c + c.T))), (~X, ~(c + c.T)), (X | Y, (c + c.T) | (3 * (c + c.T)))):
            assert got.dtype == "int8"
            np.testing.assert_array_equal(np.asarray(got), want)
        v = rng.standard_normal(n)
        np.testing.assert_allclose(np.asarray((C * 300) @ pc.vector(v)), (300 * c) @ v, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(((C - C.T) * -200) @ pc.vector(v)), (-200 * (c - c.T)) @ v, rtol=1e-12)


def test_memory_pool_reuses_freed_storage_and_clears_when_asked():
    # Maintainer decision (session 12): freed RAM storage blocks (>= 128 KiB) are kept for reuse,
    # up to a configurable limit; a reused block is cleared wherever zeroed storage is asked for.
    import gc

    before = pc.set_memory_pool(64 * 1024**2)
    try:
        n = 300  # 720 KB of float64
        a = pc.matrix(np.full((n, n), 7.0))
        b = a + 1.0
        del a, b
        gc.collect()
        assert pc.get_memory_pool()["held"] > 0
        z = pc.zeros((n, n))  # zeroed storage: a reused block of 7s is cleared
        assert float(np.abs(np.asarray(z)).max()) == 0.0
        t = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True)
        assert float(np.abs(np.asarray(t)).max()) == 0.0
        x = pc.matrix(np.arange(n * n, dtype=np.float64).reshape(n, n))
        for _ in range(3):  # results through reused blocks: the values are the computed ones
            np.testing.assert_array_equal(np.asarray(x * 2.0 + 1.0), np.arange(n * n).reshape(n, n) * 2.0 + 1.0)
        assert pc.set_memory_pool(0) == 64 * 1024**2  # off: frees what it holds
        assert pc.get_memory_pool() == {"limit": 0, "held": 0}
        del x, z, t
        gc.collect()
        assert pc.get_memory_pool()["held"] == 0
        with pytest.raises(ValueError):
            pc.set_memory_pool(-1)
        with pytest.raises(TypeError):
            pc.set_memory_pool(1.5)
    finally:
        pc.set_memory_pool(before)
    assert pc.set_memory_pool(None) == before  # None: the default
    assert pc.get_memory_pool()["limit"] == 256 * 1024**2


def test_structural_zeros_are_zero_under_infinite_and_nan_views():
    # Maintainer decision (session 12): 0 times anything is 0 for a structural zero (an unstored
    # element). Export, M[i, j], comparisons, the row reader, sums and diagonals agreed only for
    # finite factors (export / M[i, j] / compare gave nan for 0 * inf, the row reader 0).
    n = 4
    D = pc.DiagonalMatrix(n, dtype="float64")
    for i in range(n):
        D[i, i] = i + 1.0
    T = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True)
    S = pc.TriangularMatrix(n, dtype="float64", has_diagonal=False)
    for i in range(n):
        for j in range(i, n):
            T[i, j] = 1.0
            if j > i:
                S[i, j] = -2.0
    I = pc.IdentityMatrix(n, dtype="float64")
    lower = np.tril(np.ones((n, n), bool), -1)
    off = ~np.eye(n, dtype=bool)
    not_strict_upper = ~np.triu(np.ones((n, n), bool), 1)
    cases = ((D, off), (I, off), (T, lower), (S, not_strict_upper), (T.T, lower.T), (S.T, not_strict_upper.T))
    for M, structural in cases:
        stored = np.asarray(M)
        for f in (np.inf, -np.inf, np.nan):
            X = M * f
            exp = np.asarray(X)
            with np.errstate(invalid="ignore"):
                want = np.where(structural, 0.0, stored * f)
            np.testing.assert_array_equal(exp, want)
            np.testing.assert_array_equal([X[1, 0], X[0, 1]], [want[1, 0], want[0, 1]])
            np.testing.assert_array_equal(np.asarray(X == 0), want == 0)
            np.testing.assert_array_equal(np.asarray(X + 0), want)
            np.testing.assert_array_equal(np.asarray(pc.diagonal(X, 1)), np.diagonal(want, 1))
            np.testing.assert_array_equal(np.asarray(pc.diagonal(X, -1)), np.diagonal(want, -1))
            s, ws = float(pc.sum(X)), float(np.sum(want))
            assert s == ws or (np.isnan(s) and np.isnan(ws))
    # Finite factors: unchanged, signed zeros included (the view rule's 0 * -2.5 = -0.0).
    X = D * -2.5
    assert np.signbit(np.asarray(X)[0, 1])


def test_float_and_complex_closure_sums_and_norms_by_value_counts():
    # Maintainer decision (session 12): sums and Frobenius norms of closures C +- C^T (any cell
    # type, any factor) come from each logical value times how often it appears (C's popcount),
    # not from all n^2 elements; NumPy's summation order differs only in rounding.
    rng = np.random.default_rng(57)
    n = 90
    up = np.triu(rng.random((n, n)) < 0.3, 1)
    C = pc._native._pack_as(pc.matrix(up, dtype="bool"), "triangular", False)
    c = up.astype(np.float64)
    cases = [
        (0.5 * (C - C.T), 0.5 * (c - c.T)), ((C + C.T) / 3, (c + c.T) / 3), (C + C.T, c + c.T),
        (0.5j * (C - C.T), 0.5j * (c - c.T)), (((C - C.T) * 2.5).T, ((c - c.T) * 2.5).T),
        ((C + C.T) * -7, -7 * (c + c.T)),
    ]
    for X, x in cases:
        assert X.is_lazy or not pc._native._get_lazy()
        s = complex(pc.sum(X))
        assert abs(s - complex(x.sum())) <= 1e-12 * max(1.0, np.abs(x).sum())
        assert float(pc.norm(X)) == pytest.approx(float(np.linalg.norm(x)), rel=1e-13)
    # Empty counts contribute nothing: a closure with no set bits times inf is 0 off the
    # pattern's set cells (0 * inf would be nan).
    E = pc._native._pack_as(pc.matrix(np.zeros((5, 5), bool)), "triangular", False)
    assert float(pc.sum((E + E.T) / 3)) == 0.0


def test_bool_vector_times_bit_matrix_counts_by_popcount():
    # Session 12: a bool vector against a bit matrix counts with the vectors' bits (popcount of
    # row & x; bit-sliced column counters for x @ M), not through x as int64. Every orientation,
    # dense and triangular (causal) storage, sizes off the 64-bit grid.
    rng = np.random.default_rng(58)
    for n in (1, 63, 64, 65, 200, 1100, 4200):  # (4200: the parallel paths)
        b = rng.random((n, n)) < 0.4
        up = np.triu(rng.random((n, n)) < 0.4, 1)
        x = rng.random(n) < 0.5
        X = pc.vector(x, dtype="bool")
        B = pc.matrix(b, dtype="bool")
        C = pc._native._pack_as(pc.matrix(up, dtype="bool"), "triangular", False)
        bi, ci, xi = b.astype(np.int64), up.astype(np.int64), x.astype(np.int64)
        bs = b | b.T
        S = pc._native._pack_as(pc.matrix(bs, dtype="bool"), "symmetric", False)
        si = bs.astype(np.int64)
        for M, m in ((B, bi), (B.T, bi.T), (C, ci), (C.T, ci.T), (S, si), (S.T, si)):
            np.testing.assert_array_equal(np.asarray(M @ X), m @ xi)
            np.testing.assert_array_equal(np.asarray(X @ M), xi @ m)


def test_norm_of_cast_views_over_causal_bits_by_counts():
    # Session 12: the Frobenius norm of k * C and C + cI (cast views over causal bits) from C's
    # popcount (it read every element: 0.06x NumPy).
    rng = np.random.default_rng(59)
    for n in (1, 5, 130):
        up = np.triu(rng.random((n, n)) < 0.3, 1)
        C = pc._native._pack_as(pc.matrix(up, dtype="bool"), "triangular", False)
        c = up.astype(np.float64)
        for X, x in ((2.5 * C, 2.5 * c), (C * -3, -3 * c), (C - 0.5 * pc.identity(n), c - 0.5 * np.eye(n)),
                     ((C * 1.5).T, 1.5 * c.T)):
            assert float(pc.norm(X)) == pytest.approx(float(np.linalg.norm(x)), rel=1e-13, abs=1e-300)
            assert float(pc.sum(X)) == pytest.approx(float(x.sum()), rel=1e-13, abs=1e-12)


def test_complex32_dot_in_blocks():
    # Session 12: complex32 . complex32 widens blocks of halves to floats and sums in double (it
    # took the general 1 x n @ n x 1 product: 0.05x NumPy's complex64 dot). Conjugated operands
    # follow ?dotc's rule; the result is complex32, rounded once.
    rng = np.random.default_rng(60)
    for n in (1, 7, 5000, 70000):
        z = (rng.random(n) - 0.5 + 1j * (rng.random(n) - 0.5)).astype(np.complex64)
        w = (rng.random(n) - 0.5 + 1j * (rng.random(n) - 0.5)).astype(np.complex64)
        Z, W = pc.vector(z, dtype="complex_float16"), pc.vector(w, dtype="complex_float16")
        zz, ww = np.asarray(Z).astype(np.complex128), np.asarray(W).astype(np.complex128)
        for got, want in ((pc.dot(Z, W), zz @ ww), (pc.dot(Z.conj(), W), zz.conj() @ ww),
                          (pc.dot(Z, W.conj()), zz @ ww.conj()), (pc.dot(Z.conj(), W.conj()), np.conj(zz @ ww))):
            assert abs(complex(got) - want) <= 2e-3 * max(1.0, abs(want))


def test_bool_diagonal_extremes_from_the_diagonal():
    # Session 12: max / min of a bool diagonal or identity from its n diagonal bits (and the
    # zeros off it), not a sum over n^2.
    for d in ([True], [False], [True, True], [False, True, False], [True] * 70):
        D = pc.diag(pc.vector(np.array(d), dtype="bool"))
        full = np.diag(np.array(d))
        assert bool(pc.max(D)) == bool(full.max()) and bool(pc.min(D)) == bool(full.min())
    for n in (1, 3):
        I = pc.identity(n, dtype="bool")
        assert bool(pc.max(I)) and bool(pc.min(I)) == (n == 1)


def test_structured_lower_reads_of_small_elements():
    # Session 12: the row reader's lower triangle of symmetric-family and transposed triangular
    # storage, for 1- and 2-byte elements, is transposed 16 x 16 / 8 x 8 in registers (SSE2).
    # Every size around the tile edges, every mirror (antisymmetric negates).
    rng = np.random.default_rng(61)
    for n in (1, 15, 16, 17, 40, 100):
        for dt in (np.int8, np.uint8, np.int16, np.float16):
            a = rng.integers(0, 100, (n, n)).astype(dt)
            sym = np.triu(a) + np.triu(a, 1).T
            S = pc._native._pack_as(pc.matrix(sym), "symmetric", False)
            np.testing.assert_array_equal(np.asarray(S + 1), sym + dt(1))
            T = pc._native._pack_as(pc.matrix(np.triu(a)), "triangular", True)
            np.testing.assert_array_equal(np.asarray(T.T + 1), np.triu(a).T + dt(1))
            if dt != np.uint8:
                anti = np.triu(a, 1) - np.triu(a, 1).T
                A = pc._native._pack_as(pc.matrix(anti), "antisymmetric", False)
                np.testing.assert_array_equal(np.asarray(A + 1), anti + dt(1))


def test_narrow_integer_triangles_and_diagonals_widen_on_read():
    # Session 12: uint8 T - T2 is int16 (value bounds); triangles and diagonals of one narrower
    # integer type are widened row by row in their packed layout (the general kernel: 0.05x NumPy).
    rng = np.random.default_rng(62)
    for n in (1, 9, 70):
        for dt in (np.uint8, np.int8, np.uint16):
            a = rng.integers(0, 120, (n, n)).astype(dt)
            b = rng.integers(0, 120, (n, n)).astype(dt)
            for diag in (True, False):
                ua, ub = (np.triu(a), np.triu(b)) if diag else (np.triu(a, 1), np.triu(b, 1))
                A = pc._native._pack_as(pc.matrix(ua), "triangular", diag)
                B = pc._native._pack_as(pc.matrix(ub), "triangular", diag)
                wa, wb = ua.astype(np.int64), ub.astype(np.int64)
                for X, x in ((A - B, wa - wb), (A + B, wa + wb), (A * B, wa * wb), (A.T - B.T, (wa - wb).T)):
                    np.testing.assert_array_equal(np.asarray(X).astype(np.int64), x)
            D, E = pc.diag(pc.vector(a[0])), pc.diag(pc.vector(b[0]))
            np.testing.assert_array_equal(np.asarray(D - E).astype(np.int64),
                                          np.diag(a[0].astype(np.int64) - b[0].astype(np.int64)))


def test_widening_scalar_ops_keep_packed_classes():
    # Session 12: -T, k * T of a narrow integer triangle, S +- k / k * S of a symmetric one, -A /
    # k * A of an antisymmetric one and -D / k * D of a diagonal widen in one pass over the
    # packed rows into the same class of the bounds dtype (a widened copy, then the op, before).
    rng = np.random.default_rng(63)
    for n in (1, 13, 80):
        u = rng.integers(0, 250, (n, n)).astype(np.uint8)
        T = pc._native._pack_as(pc.matrix(np.triu(u)), "triangular", True)
        Ts = pc._native._pack_as(pc.matrix(np.triu(u, 1)), "triangular", False)
        s = np.triu(u) + np.triu(u, 1).T
        S = pc._native._pack_as(pc.matrix(s), "symmetric", False)
        i8 = rng.integers(-100, 100, (n, n)).astype(np.int8)
        an = (np.triu(i8, 1) - np.triu(i8, 1).T).astype(np.int8)
        A = pc._native._pack_as(pc.matrix(an), "antisymmetric", False)
        D = pc.diag(pc.vector(u[0]))
        w = lambda x: x.astype(np.int64)  # noqa: E731
        cases = [(-T, -w(np.triu(u))), (T * 300, 300 * w(np.triu(u))), (-Ts, -w(np.triu(u, 1))),
                 (-T.T, -w(np.triu(u)).T),
                 (3 - S, 3 - w(s)), (S + 300, w(s) + 300), (S * -2, -2 * w(s)), (-A, -w(an)), (A * 3, 3 * w(an)),
                 (-D, -w(np.diag(u[0]))), (D * 1000, 1000 * w(np.diag(u[0])))]
        for X, x in cases:
            np.testing.assert_array_equal(np.asarray(X).astype(np.int64), x)
        assert type(-T).__name__ == "TriangularMatrix" and type(3 - S).__name__ == "SymmetricMatrix"


def test_integer_closure_times_integer_vector_over_the_bits():
    # Session 12: (C +- C^T) v and v (C +- C^T) for integer / bool v are k (C v +- C^T v) over C's
    # bits (the closure was written out as an n x n float64 matrix for a dgemm: 0.13x NumPy).
    rng = np.random.default_rng(64)
    for n in (1, 2, 67, 300):
        up = np.triu(rng.random((n, n)) < 0.4, 1)
        C = pc.causal_matrix(up)
        c = up.astype(np.int64)
        xb = rng.random(n) < 0.5
        xi = rng.integers(-50, 50, n).astype(np.int16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cases = [(C + C.T, c + c.T), (C - C.T, c - c.T), ((C + C.T) * 3, 3 * (c + c.T)),
                     ((C - C.T) * -2, -2 * (c - c.T))]
        for X, x in cases:
            for v, vv in ((pc.vector(xb, dtype="bool"), xb.astype(np.int64)), (pc.vector(xi), xi.astype(np.int64))):
                np.testing.assert_array_equal(np.asarray(X @ v).astype(np.int64), x @ vv)
                np.testing.assert_array_equal(np.asarray(v @ X).astype(np.int64), vv @ x)


def test_closure_against_a_scalar_by_bit_words():
    # Session 12: C +- C^T (any cells, a real factor) compared with a scalar is computed from C's
    # and C^T's bit words (each value is one of `one`, `zero`, their mirrors, the diagonal).
    rng = np.random.default_rng(65)
    for n in (1, 2, 63, 64, 65, 130):
        up = np.triu(rng.random((n, n)) < 0.4, 1)
        C = pc.causal_matrix(up)
        c = up.astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cases = [(C + C.T, c + c.T), (C - C.T, c - c.T), ((C + C.T) * 2.5, 2.5 * (c + c.T)),
                     ((C - C.T) * -0.5, -0.5 * (c - c.T)), ((C + C.T) * 3, 3 * (c + c.T))]
        for X, x in cases:
            for k in (-1, 0, 0.5, 1, 2.5, 3):
                for got, want in ((X >= k, x >= k), (X > k, x > k), (X == k, x == k), (X != k, x != k),
                                  (X < k, x < k), (X <= k, x <= k)):
                    np.testing.assert_array_equal(np.asarray(got), want)


def test_cast_views_over_causal_bits_pair_by_table():
    # Session 12: k * C op m * D (and with a bit triangle) picks each stored cell from a
    # four-value table by the two bits (both were packed to float64 triangles first).
    rng = np.random.default_rng(66)
    for n in (1, 5, 70, 200):
        a = np.triu(rng.random((n, n)) < 0.4, 1)
        b = np.triu(rng.random((n, n)) < 0.4, 1)
        C, D = pc.causal_matrix(a), pc.causal_matrix(b)
        ca, cb = a.astype(np.float64), b.astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cases = [((C * 2.5) + (D * 2.5), 2.5 * ca + 2.5 * cb), ((C * 0.1) - (D * 0.3), 0.1 * ca - 0.3 * cb),
                     ((C * 2.5) * (D * -1.5), (2.5 * ca) * (-1.5 * cb)), ((C * 0.5) + D, 0.5 * ca + cb),
                     ((C * 3) + (D * 5), 3 * ca + 5 * cb)]
            for X, x in cases:
                np.testing.assert_array_equal(np.asarray(X), x)


def test_transposed_bit_triangles_compare_in_stored_orientation():
    # Session 12: C.T op D.T is (C op D)^T, computed on the stored triangles.
    rng = np.random.default_rng(67)
    for n in (1, 3, 64, 100):
        a = np.triu(rng.random((n, n)) < 0.5, 1)
        b = np.triu(rng.random((n, n)) < 0.5, 1)
        C, D = pc.causal_matrix(a), pc.causal_matrix(b)
        for got, want in ((C.T == D.T, a.T == b.T), (C.T != D.T, a.T != b.T), (C.T < D.T, a.T < b.T),
                          (C.T >= D.T, a.T >= b.T)):
            np.testing.assert_array_equal(np.asarray(got), want)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.testing.assert_array_equal(np.asarray(C + D).astype(np.int64), a.astype(np.int64) + b)
            np.testing.assert_array_equal(np.asarray(C - D).astype(np.int64), a.astype(np.int64) - b)


def test_symmetric_division_stays_symmetric():
    # Session 12: S / S' is symmetric, nan where both are zero included (it was computed dense);
    # closures C + C^T over bits too. K / K' of antisymmetric matrices stays dense: (-a) / 0 is
    # -(a / 0) where the zero has no sign.
    rng = np.random.default_rng(68)
    n = 50
    a = rng.integers(-5, 6, (n, n)).astype(np.int8)
    b = rng.integers(-5, 6, (n, n)).astype(np.int8)
    s1, s2 = np.triu(a) + np.triu(a, 1).T, np.triu(b) + np.triu(b, 1).T
    k1, k2 = np.triu(a, 1) - np.triu(a, 1).T, np.triu(b, 1) - np.triu(b, 1).T
    S1, S2 = (pc._native._pack_as(pc.matrix(x), "symmetric", False) for x in (s1, s2))
    K1, K2 = (pc._native._pack_as(pc.matrix(x), "antisymmetric", False) for x in (k1, k2))
    up = np.triu(rng.random((n, n)) < 0.5, 1)
    C = pc.causal_matrix(up)
    c = up.astype(np.int8)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        np.testing.assert_allclose(np.asarray(K1 / K2), (k1 / k2).astype(np.float32), rtol=1e-6, equal_nan=True)
        for X, x in ((S1 / S2, s1 / s2), ((C + C.T) / (C + C.T), (c + c.T) / (c + c.T)),
                     (S1.astype("float64") / S2.astype("float64"), s1.astype(np.float64) / s2)):
            assert type(X).__name__ == "SymmetricMatrix"
            np.testing.assert_allclose(np.asarray(X), x.astype(np.asarray(X).dtype), rtol=1e-6, equal_nan=True)
        assert type(S1 / K2).__name__ == "DenseMatrix"  # s / 0 on the diagonal: not antisymmetric


def test_copy_of_a_packed_class_copies_its_storage():
    # Session 12: A.copy() of a plain triangle / symmetric / diagonal matrix copies its packed
    # storage (it was written out dense and packed again); the copy is independent.
    rng = np.random.default_rng(69)
    n = 40
    a = rng.integers(-9, 9, (n, n)).astype(np.int16)
    cases = [pc._native._pack_as(pc.matrix(np.triu(a)), "triangular", True),
             pc._native._pack_as(pc.matrix(np.triu(a, 1)), "triangular", False),
             pc._native._pack_as(pc.matrix(np.triu(a) + np.triu(a, 1).T), "symmetric", False),
             pc._native._pack_as(pc.matrix(np.triu(a, 1) - np.triu(a, 1).T), "antisymmetric", False),
             pc.diag(pc.vector(a[0]))]
    for M in cases:
        before = np.asarray(M).copy()
        K = M.copy()
        assert type(K) is type(M)
        np.testing.assert_array_equal(np.asarray(K), before)
        K[0, 1] = 77 if not isinstance(M, pc.DiagonalMatrix) else 0
        if isinstance(M, pc.DiagonalMatrix):
            K[0, 0] = 77
        np.testing.assert_array_equal(np.asarray(M), before)


def test_closure_written_out_dense_from_the_bits():
    # Session 12: a closure C +- C^T converted to a dense float result reads C's and C^T's bits
    # (the map family along its bit runs; the generic element reader before). Integer and float
    # cells, factors, both signs, sizes off the 64-bit grid.
    rng = np.random.default_rng(70)
    for n in (1, 2, 63, 65, 130):
        up = np.triu(rng.random((n, n)) < 0.4, 1)
        C = pc.causal_matrix(up)
        c = up.astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cases = [(C + C.T, c + c.T), (C - C.T, c - c.T), ((C - C.T) * 0.5, 0.5 * (c - c.T)),
                     ((C + C.T) * -2.5, -2.5 * (c + c.T)), ((C - C.T) * 3, 3 * (c - c.T))]
        for X, x in cases:
            for dt in ("float64", "float32"):
                np.testing.assert_array_equal(np.asarray(pc._native._cast(X, dt)), x.astype(dt))


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "float16"])
def test_structural_zeros_times_a_nonfinite_scalar_are_zero(dtype):
    # Maintainer decision 1 (session 12): a structural zero times anything is 0 in every result.
    # A triangle / diagonal times a complex or integer-promoted non-finite scalar computes a
    # dense result; its empty part was 0 * inf = nan (T * (inf + 1j), int32 T * inf). Stored
    # values, stored zeros included, are NumPy's.
    rng = np.random.default_rng(71)
    n = 5
    a = np.triu(rng.random((n, n)) + 1)
    a[0, 3] = 0.0  # a stored zero
    T = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True)
    pc._native._debug_fill(T, a.astype(np.complex128))
    D = pc.DiagonalMatrix(n, dtype=dtype)
    pc._native._debug_fill(D, np.diag(np.diag(a)).astype(np.complex128))
    t = a.astype(dtype)
    d = np.diag(np.diag(a)).astype(dtype)
    cases = [(T, t, np.triu(np.ones((n, n), bool))), (T.T, t.T, np.tril(np.ones((n, n), bool))),
             (D, d, np.eye(n, dtype=bool)), (D.T, d, np.eye(n, dtype=bool))]
    for s in (complex(np.inf, 1), complex(np.nan, 0), complex(-np.inf, 0), np.inf, np.nan):
        for M, x, stored in cases:
            with np.errstate(invalid="ignore", over="ignore"):
                want = np.where(stored, x * s, 0)
            got = np.asarray(M * s)
            np.testing.assert_array_equal(got, want.astype(got.dtype))
            np.testing.assert_array_equal(np.asarray(s * M), got)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int8"])
def test_real_matrix_times_a_complex_scalar_is_numpys(dtype):
    # Session 12: a real x times a complex s is (x sr - 0 si, x si + 0 sr) (no full complex
    # product per element), and float32 -> complex64 takes the contiguous kernel. NumPy's values,
    # with inf / nan in the matrix or the scalar; dense, transposed and triangular sources.
    rng = np.random.default_rng(72)
    n = 37
    a = rng.integers(-5, 6, (n, n)).astype(np.float64)
    if dtype.startswith("float"):
        a[0, 0], a[1, 2], a[3, 1] = np.inf, -np.inf, np.nan
    x = a.astype(dtype)
    M = pc.matrix(x)
    T = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True)
    pc._native._debug_fill(T, np.triu(x).astype(np.complex128))
    for s in (1.5j, complex(-2, 0.5), complex(0, -1), complex(np.inf, 1), complex(1, np.nan)):
        with np.errstate(invalid="ignore", over="ignore"):
            up = np.triu(np.ones((n, n), bool))
            for P, y, stored in ((M, x, None), (M.T, x.T, None), (T, np.triu(x), up), (T.T, np.triu(x).T, up.T)):
                want = y * s if stored is None else np.where(stored, y * s, 0)  # structural zeros: 0
                got = np.asarray(P * s)
                assert got.dtype == want.dtype
                np.testing.assert_array_equal(got, want)


def test_closure_pair_into_a_dense_result():
    # Session 12: two closures whose result has no structure (a symmetric and an antisymmetric
    # one: X + Y, X / Y) read both from the bits (C^T's for the lower part) instead of the row
    # reader. Factors, transposes, int and float cells, sizes off the 64-bit grid.
    rng = np.random.default_rng(73)
    lazy = pc._native._get_lazy()
    for n in (1, 2, 63, 65, 130):
        c = np.triu(rng.random((n, n)) < 0.4, 1)
        d = np.triu(rng.random((n, n)) < 0.4, 1)
        C, D = pc.causal_matrix(c), pc.causal_matrix(d)
        ci, di = c.astype(np.int64), d.astype(np.int64)
        pairs = [(C + C.T, D - D.T, ci + ci.T, di - di.T), (C - C.T, D + D.T, ci - ci.T, di + di.T),
                 ((C - C.T).T, D + D.T, (ci - ci.T).T, di + di.T),
                 ((C + C.T) * 0.5, (D - D.T) * -2.5, 0.5 * (ci + ci.T), -2.5 * (di - di.T)),
                 ((C - C.T) * 3, D + D.T, 3 * (ci - ci.T), di + di.T)]
        for X, Y, x, y in pairs:
            xn = np.asarray(X)
            yn = np.asarray(Y)
            np.testing.assert_array_equal(xn, x)
            np.testing.assert_array_equal(yn, y)
            with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                warnings.simplefilter("ignore")
                for f in (operator.add, operator.sub, operator.mul, operator.truediv):
                    got = f(X, Y)
                    if lazy:  # (PYCAUSET_LAZY=0: closures are materialized storage)
                        assert pc._debug_last_kernel_trace().startswith("zip."), (f, n)
                    got = np.asarray(got)
                    # (pc's dtype rule: 8 / 16-bit integer division is float32; DType System.md.)
                    assert got.dtype == np.asarray(f(pc.matrix(xn), pc.matrix(yn))).dtype, (f, n)
                    np.testing.assert_array_equal(got, f(xn, yn).astype(got.dtype))


def test_bitwise_of_two_transposed_dense_matrices():
    # Session 12: A.T op B.T for dense integer operands is (A op B).T, computed on the stored
    # orientation (the strided read made int8 A.T & B.T 0.28x NumPy). Values and dtypes are
    # NumPy's, mixed dtypes and non-square shapes included.
    rng = np.random.default_rng(74)
    for da, db, shape in (("int8", "int8", (70, 70)), ("int16", "uint8", (65, 130)), ("uint32", "int64", (3, 200)),
                          ("int64", "int64", (1, 1))):
        a = rng.integers(0, 100, shape).astype(da)
        b = rng.integers(0, 100, shape).astype(db)
        A, B = pc.matrix(a), pc.matrix(b)
        for f in (operator.and_, operator.or_, operator.xor):
            got = np.asarray(f(A.T, B.T))
            want = f(a.T, b.T)
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)


@requires_lazy
def test_materialize_computes_a_pending_product():
    # pc.materialize returned a deferred product (C @ C, A @ B) still pending: its docstring
    # promises a stored result, and a benchmark that forced C @ C with it timed nothing.
    C = pc.causal_matrix(300, seed=3)
    P = C @ C
    assert P._pending
    M = pc.materialize(P)
    assert not M._pending and not M.is_lazy
    Cn = to_np(C).astype(np.int64)
    np.testing.assert_array_equal(to_np(M), Cn @ Cn)
    A = pc.matrix(np.arange(300 * 300, dtype=np.float64).reshape(300, 300) / 1e4)
    Q = pc.materialize(A @ A)
    assert not Q._pending
    np.testing.assert_allclose(to_np(Q), to_np(A) @ to_np(A))


@pytest.mark.parametrize("dtype", ["int32", "float32", "float64", "complex_float32", "complex_float64"])
def test_astype_of_a_bit_view_keeps_the_structure(dtype):
    # (C - C.T).astype("complex_float32") came back dense: the complex64 Pauli-Jordan matrix took
    # twice the memory of the complex128 one built as 0.5j * (C - C.T).
    C = pc.causal_matrix(200, seed=4)
    for view, cls in ((C - C.T, pc.AntiSymmetricMatrix), (C + C.T, pc.SymmetricMatrix),
                      (0.5 * (C - C.T), pc.AntiSymmetricMatrix), (2 * C, pc.TriangularMatrix)):
        out = view.astype(dtype)
        assert isinstance(out, cls) and str(out.dtype) == dtype
        np.testing.assert_array_equal(to_np(out), to_np(view).astype(to_np(out).dtype))


@pytest.mark.parametrize("cls,dtype", [(pc.SymmetricMatrix, "float64"), (pc.AntiSymmetricMatrix, "float64"),
                                       (pc.HermitianMatrix, "complex128"), (pc.SymmetricMatrix, "float32"),
                                       (pc.TriangularMatrix, "float64")])
def test_packed_matvec_is_deterministic(cls, dtype):
    # The packed kernel's parallel tasks claimed whichever scatter buffer was free, so each
    # buffer's sum depended on the schedule: repeated products of one stored symmetric matrix
    # differed in their last bits, and so did eigvals_arnoldi of it (lazy results off).
    n = 1500  # above the 4 MB of storage where the kernel goes parallel
    rng = np.random.default_rng(3)
    r = rng.standard_normal((n, n))
    if dtype == "complex128":
        r = r + 1j * rng.standard_normal((n, n))
    a = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True) if cls is pc.TriangularMatrix else cls(n, dtype=dtype)
    pc._native._debug_fill(a, r + (r.conj().T if cls is pc.HermitianMatrix else
                                   -r.T if cls is pc.AntiSymmetricMatrix else r.T))
    x = pc.vector(rng.standard_normal(n).astype(dtype))
    first = to_np(a @ x)
    for view in (a, a.T):
        ref = to_np(view @ x)
        for _ in range(10):
            np.testing.assert_array_equal(to_np(view @ x), ref)
    np.testing.assert_allclose(first, to_np(a) @ to_np(x), rtol=1e-5 if dtype == "float32" else 1e-12,
                               atol=1e-3 if dtype == "float32" else 1e-9)


@pytest.mark.filterwarnings("ignore:pycauset subtract")  # documented: C - C.T counts its bits
@pytest.mark.parametrize("fill", ["empty", "full", "random", "one_relation", "all_but_one"])
@pytest.mark.parametrize("n", [2, 70])
def test_extremes_and_diagonals_of_views_over_causal_bits(fill, n):
    # max / min of C +- C^T and k C counted every bit of C (now a scan that stops once a set and a
    # clear bit are seen), and diagonal(C + C.T, k) read each element through a bounds-checked
    # get() (now from its bit's word): exact for causal sets with no relation, every relation,
    # one, or all but one.
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    c = {"empty": np.zeros((n, n), dtype=bool), "full": upper,
         "random": upper & (np.random.default_rng(1).random((n, n)) < 0.5),
         "one_relation": np.zeros((n, n), dtype=bool), "all_but_one": upper.copy()}[fill]
    if fill == "one_relation":
        c[0, n - 1] = True
    if fill == "all_but_one":
        c[0, n - 1] = False
    C = pc.causal_matrix(c)
    ci = c.astype(np.int64)
    views = [(C + C.T, ci + ci.T), (C - C.T, ci - ci.T), ((C - C.T).T, ci.T - ci), (0.5 * (C - C.T), 0.5 * (ci - ci.T)),
             (3 * (C + C.T), 3 * (ci + ci.T)), (-2.5 * (C + C.T), -2.5 * (ci + ci.T)), (2 * C, 2 * ci),
             (-1.5 * C, -1.5 * ci)]
    for view, ref in views:
        assert pc.max(view) == ref.max() and pc.min(view) == ref.min()
        for k in sorted({-(n - 1), -2, -1, 0, 1, 2, n - 1}):
            if abs(k) < n:
                np.testing.assert_array_equal(to_np(pc.diagonal(view, k)), np.diagonal(ref, k))


@pytest.mark.parametrize("dtype", ["bool", "int8", "int32", "float64", "complex_float64"])
def test_unit_vector_operations_on_transposed_and_paired_operands(dtype):
    # u.T + w.T wrote both unit vectors out (the shortcut wanted its proxy result transposed, which
    # a proxy never is), and u == w had no shortcut (both wrote 2^20 elements: 0.3-0.5x NumPy).
    # The shortcuts give what the dense vectors give, shape included.
    n = 100
    np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
    ops = [operator.eq, operator.ne, operator.lt, operator.ge, operator.add, operator.mul]
    if dtype != "bool":
        ops += [operator.sub]
    for ka, kb in ((3, 70), (5, 5)):
        a, b = np.zeros(n, dtype=np_dt), np.zeros(n, dtype=np_dt)
        a[ka] = b[kb] = 1
        u, w = pc.UnitVector(n, ka, dtype=dtype), pc.UnitVector(n, kb, dtype=dtype)
        dense_u, dense_w = pc.vector(a, dtype=dtype), pc.vector(b, dtype=dtype)
        for x, y, dx, dy in ((u, w, dense_u, dense_w), (u.T, w.T, dense_u.T, dense_w.T)):
            for f in ops:
                got, want = f(x, y), f(dx, dy)
                assert got.shape == want.shape and got.dtype == want.dtype, (f, got.shape, want.shape)
                np.testing.assert_array_equal(to_np(got), to_np(want))
                if dtype != "bool" or f in (operator.eq, operator.ne, operator.lt, operator.ge):
                    np.testing.assert_array_equal(to_np(got).ravel(), f(a, b))  # (bool + bool counts)
            unary = [lambda v: v + 2, lambda v: 3 * v] + ([lambda v: -v, lambda v: 3 - v] if dtype != "bool" else [])
            for g in unary:
                got, want = g(x), g(dx)
                assert got.shape == want.shape and got.dtype == want.dtype
                np.testing.assert_array_equal(to_np(got), to_np(want))


@pytest.mark.parametrize("dtype", ["bool", "int32", "float32", "float64", "complex_float32", "complex_float64",
                                   "float16", "complex_float16"])
@pytest.mark.parametrize("cls", ["triangular", "strict", "symmetric", "antisymmetric", "hermitian", "diagonal"])
def test_diagonals_of_packed_matrices_under_views(cls, dtype):
    # diagonal(A, k) of a packed triangle or half off the main diagonal read each element through
    # get() and the view rule one call at a time (complex symmetric under a view: 0.2x NumPy);
    # it now reads the packed rows and applies the rule over the span. Every offset, every view.
    n = 7
    rng = np.random.default_rng(3)
    np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
    if (cls == "hermitian" and np_dt.kind != "c") or (cls == "antisymmetric" and dtype == "bool"):
        pytest.skip("not offered for the dtype")
    a = rng.integers(-5, 6, (n, n)).astype(np_dt)
    if np_dt.kind == "c":
        a = a + 1j * rng.integers(-5, 6, (n, n)).astype(np_dt)
    if cls == "triangular":
        ref, m = np.triu(a), pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True)
    elif cls == "strict":
        ref, m = np.triu(a, 1), pc.TriangularMatrix(n, dtype=dtype, has_diagonal=False)
    elif cls == "symmetric":
        ref, m = np.triu(a) + np.triu(a, 1).T, pc.SymmetricMatrix(n, dtype=dtype)
    elif cls == "antisymmetric":
        ref, m = np.triu(a, 1) - np.triu(a, 1).T, pc.AntiSymmetricMatrix(n, dtype=dtype)
    elif cls == "hermitian":
        u = np.triu(a, 1) + np.diag(np.diag(a).real).astype(np_dt)
        ref, m = u + np.triu(u, 1).conj().T, pc.HermitianMatrix(n, dtype=dtype)
    else:
        ref, m = np.diag(np.diag(a)), pc.DiagonalMatrix(n, dtype=dtype)
    for i in range(n):
        for j in range(n):
            stored = (i == j) if cls == "diagonal" else (j > i if cls in ("strict", "antisymmetric") else j >= i)
            if stored and ref[i, j]:
                m[i, j] = ref[i, j].item()
    views = [(m, ref), (m.T, ref.T), (m.conj(), ref.conj()), (m.H, ref.conj().T), (m * 2.5, None), (m.T * 3, None)]
    if dtype != "bool":
        views.append((-m, -ref))
    if np_dt.kind == "c":
        views.append((m.conj() * 2j, ref.conj() * 2j))
    for view, want in views:
        dense = to_np(view)
        if want is not None:
            np.testing.assert_array_equal(dense, want.astype(dense.dtype))
        for k in range(-(n - 1), n):
            got = pc.diagonal(view, k)
            assert got.dtype == view.dtype
            np.testing.assert_array_equal(to_np(got), np.diagonal(dense, k))


@pytest.mark.parametrize("n", [1, 2, 31, 32, 33, 65, 130, 400])
@pytest.mark.parametrize("cls", ["triangular", "strict", "symmetric", "antisymmetric", "hermitian", "skew_hermitian"])
def test_packed_matrices_written_out_dense_by_tiles(cls, n):
    # A packed class written out dense (export, write_out, a structured matmul operand) went
    # through the scalar kernel's row reader, which gathered each mirrored element from its own
    # packed row (a 384 float32 symmetric 85 us, NumPy's copy 14); it is now copied by rows and
    # 32 x 32 tiles, in parallel from 2 MiB (n = 400 complex128). Every class, orientation and
    # tile edge; the mirror's signed zeros (IEEE negation).
    rng = np.random.default_rng(n)
    dtypes = ("int8", "int64", "float32", "float64", "complex_float32", "complex_float64", "float16", "complex_float16")
    for dtype in dtypes if n < 400 else ("float64", "complex_float64"):
        np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
        cplx = np_dt.kind == "c"
        if cls in ("hermitian", "skew_hermitian") and not cplx:
            continue
        a = rng.integers(-4, 5, (n, n)).astype(np_dt)
        if cplx:
            a = a + 1j * rng.integers(-4, 5, (n, n)).astype(np_dt)
        a[rng.random((n, n)) < 0.2] = 0
        if cls in ("triangular", "strict"):
            ref = np.triu(a, 0 if cls == "triangular" else 1)
            m = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=cls == "triangular")
        else:
            d = np.diag(a)
            u = np.triu(a, 1)
            if cls == "symmetric":
                d, mirror = d, lambda x: x
            elif cls == "antisymmetric":
                d, mirror = np.zeros_like(d), np.negative
            elif cls == "hermitian":
                d, mirror = d.real.astype(np_dt), np.conj
            else:
                d, mirror = (1j * d.imag).astype(np_dt), lambda x: np.negative(np.conj(x))
            ref = mirror(u.T).astype(np_dt)  # the stored mirrored by placement: -0 below a stored 0
            ref[np.triu_indices(n, 1)] = u[np.triu_indices(n, 1)]
            ref[np.diag_indices(n)] = d
            m = {"symmetric": pc.SymmetricMatrix, "antisymmetric": pc.AntiSymmetricMatrix,
                 "hermitian": pc.HermitianMatrix, "skew_hermitian": pc.SkewHermitianMatrix}[cls](n, dtype=dtype)
        if n < 400:
            for i in range(n):
                for j in range(i + (cls in ("strict", "antisymmetric")), n):
                    if ref[i, j]:
                        m[i, j] = ref[i, j].item()
        else:
            pc._native._debug_fill(m, ref.astype(np.complex128))
        for view, want in ((m, ref), (m.T, ref.T)):
            got = to_np(view)
            np.testing.assert_array_equal(got, want.astype(got.dtype))
            if np_dt.kind == "f":
                assert np.array_equal(np.signbit(got), np.signbit(want.astype(got.dtype))), (dtype, cls)


@pytest.mark.parametrize("cls", ["triangular", "strict", "symmetric", "antisymmetric", "hermitian", "skew_hermitian"])
def test_matmul_of_scaled_and_conjugated_packed_operands(cls):
    # A packed matmul operand with a factor or conjugated is written out from its stored values
    # and keeps the factor and the conjugation as the dense operand's (the kernel folds them);
    # they were applied element by element (complex64 conj(T) @ conj(T) at n = 384 2.1 ms,
    # NumPy 1.0). Real and complex factors, conjugation, transposition, against NumPy.
    n = 70
    rng = np.random.default_rng(len(cls))
    for dtype in ("float32", "float64", "complex_float32", "complex_float64"):
        cplx = dtype.startswith("complex")
        if cls in ("hermitian", "skew_hermitian") and not cplx:
            continue
        mats = []
        for seed in (0, 1):
            m = {"triangular": lambda: pc.TriangularMatrix(n, dtype=dtype, has_diagonal=True),
                 "strict": lambda: pc.TriangularMatrix(n, dtype=dtype, has_diagonal=False),
                 "symmetric": lambda: pc.SymmetricMatrix(n, dtype=dtype),
                 "antisymmetric": lambda: pc.AntiSymmetricMatrix(n, dtype=dtype),
                 "hermitian": lambda: pc.HermitianMatrix(n, dtype=dtype),
                 "skew_hermitian": lambda: pc.SkewHermitianMatrix(n, dtype=dtype)}[cls]()
            a = np.asarray(rng.integers(-3, 4, (n, n)) + (1j * rng.integers(-3, 4, (n, n)) if cplx else 0),
                           dtype=np.complex128)
            if cls == "hermitian":
                a[np.diag_indices(n)] = a.diagonal().real
            elif cls == "skew_hermitian":
                a[np.diag_indices(n)] = 1j * a.diagonal().imag
            pc._native._debug_fill(m, a)
            mats.append(m)
        x, y = mats
        factors = (2.5, -0.5) + (((2 - 1j), 1j) if cplx else ())
        views = [(x * factors[0], y * factors[1]), (x.T * factors[1], y), (x, y.T * factors[0])]
        if cplx:
            views += [(x.conj(), y.conj()), (x.conj() * factors[2], y * factors[3]),
                      (x.T.conj() * factors[3], y.conj().T)]
        for p, q in views:
            got = to_np(p @ q)
            want = to_np(p) @ to_np(q)
            tol = 1e-4 if dtype in ("float32", "complex_float32") else 1e-12
            np.testing.assert_allclose(got, want, rtol=tol, atol=tol * np.abs(want).max(), err_msg=f"{dtype} {cls}")


def test_elementwise_ops_of_symmetric_family_views_over_stored_values():
    # Symmetric-family operands under views (a factor, conj, .T: a factor and conj on these
    # classes) into a symmetric-family result run over the stored values, of mixed kinds too, an
    # antisymmetric diagonal +0 whatever its view; they read whole rows, the mirrored half element
    # by element (complex64 2.5 K + 2.5 K at n = 1024 3.5 ms, NumPy 1.0). S1 * S2 of two
    # skew-Hermitian matrices is Hermitian and H * S skew-Hermitian (both were dense). Every pair
    # of kinds, against NumPy on the exported views.
    n = 37
    rng = np.random.default_rng(11)
    kinds = {"symmetric": pc.SymmetricMatrix, "antisymmetric": pc.AntiSymmetricMatrix,
             "hermitian": pc.HermitianMatrix, "skew_hermitian": pc.SkewHermitianMatrix}
    for dtype in ("float32", "float64", "complex_float32", "complex_float64"):
        cplx = dtype.startswith("complex")
        mats = {}
        for name, cls in kinds.items():
            if name in ("hermitian", "skew_hermitian") and not cplx:
                continue
            a = np.asarray(rng.integers(-3, 4, (n, n)) + (1j * rng.integers(-3, 4, (n, n)) if cplx else 0),
                           dtype=np.complex128)
            if name == "hermitian":
                a[np.diag_indices(n)] = a.diagonal().real
            elif name == "skew_hermitian":
                a[np.diag_indices(n)] = 1j * a.diagonal().imag
            m = cls(n, dtype=dtype)
            pc._native._debug_fill(m, a)
            mats[name] = m
        def views(m):
            out = [m, m.T, m * 2.5, m.T * -0.5]
            if cplx:
                out += [m.conj(), m.conj().T * (1 - 2j), m * 1j]
            return out
        for ka, x in mats.items():
            for kb, y in mats.items():
                for p in views(x):
                    for q in views(y):
                        for op in (operator.add, operator.sub, operator.mul):
                            r = op(p, q)
                            herm = (pc.HermitianMatrix, pc.SkewHermitianMatrix)
                            if op is operator.mul and type(p) in herm and type(q) in herm:
                                want_cls = herm[type(p) is not type(q)]
                                assert type(r) is want_cls, (dtype, ka, kb, type(r).__name__)
                            got = to_np(r)
                            want = op(to_np(p), to_np(q))
                            tol = 1e-6 if dtype in ("float32", "complex_float32") else 1e-14
                            np.testing.assert_allclose(got, want.astype(got.dtype), rtol=tol, atol=0,
                                                       err_msg=f"{dtype} {ka} {kb} {op.__name__}")


def test_scalar_comparisons_of_symmetric_views_from_stored_rows():
    # A symmetric or antisymmetric matrix under a factor (.T of an antisymmetric one is a factor
    # -1; float: real factors, integers: integer ones, wrapping) compared with a scalar reads its
    # stored rows (the lower half by bit transposes), as a plain one did; it went through the tile
    # reader, which mirrors element by element (float32 2.5 S >= k 0.75 ms at n = 1024, NumPy
    # 0.19; int8 K.T >= k 0.17 ms, NumPy 0.05). The factor as the tile reader applies it.
    n = 70
    rng = np.random.default_rng(13)
    for dtype in ("int8", "int32", "float32", "float64"):
        for cls in (pc.SymmetricMatrix, pc.AntiSymmetricMatrix):
            m = cls(n, dtype=dtype)
            a = rng.integers(-4, 5, (n, n)).astype(np.float64) / (1 if dtype.startswith("int") else 3)
            pc._native._debug_fill(m, a.astype(np.complex128))
            views = [m, m.T, m * 3, m.T * -2, m * 100]  # int8 * 100 wraps, as NumPy's
            if dtype.startswith("float"):
                views = [m, m.T, m * 2.5, m.T * -0.7, m * -1.0]
            for v in views:
                x = to_np(v)
                for k in (0, 1, -2, 0.5):
                    for op in (operator.ge, operator.lt, operator.eq, operator.gt):
                        np.testing.assert_array_equal(
                            to_np(op(v, k)), op(x, k), err_msg=f"{dtype} {cls.__name__} {op.__name__} {k}"
                        )


@pytest.mark.parametrize("n", [1, 2, 3, 64, 65, 300])
def test_sum_and_norm_of_bool_symmetric_matrices_from_stored_bytes(n):
    # A bool symmetric matrix's sum is the count of its stored bytes (the diagonal's once, the rest
    # twice) and its norm the root of it; both read every element through the row reader / get()
    # (n = 1024: sum 0.68 ms, NumPy 0.35; norm 2.8 ms, NumPy 0.95).
    rng = np.random.default_rng(n)
    for density in (0.0, 0.3, 1.0):
        u = np.triu(rng.random((n, n)) < density)
        x = u | u.T
        m = pc.SymmetricMatrix(n, dtype="bool")
        pc._native._debug_fill(m, x.astype(np.complex128))
        for v in (m, m.T):
            assert pc.sum(v) == int(x.sum())
            assert pc.norm(v) == np.linalg.norm(x.astype(np.float64))


def test_matmul_results_are_written_whole_over_reused_storage():
    # A float or complex product's result storage is no longer zeroed before BLAS (beta = 0
    # writes every element): over storage that held NaN, every shape (k = 0, a row, a column)
    # comes out NumPy's.
    rng = np.random.default_rng(5)
    for dtype in ("float32", "float64", "complex_float32", "complex_float64"):
        np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
        for m, k, n in ((300, 300, 300), (300, 0, 300), (1, 300, 300), (300, 300, 1), (2, 1, 2)):
            junk = pc.matrix(np.full((300, 300), np.nan, dtype=np_dt))
            del junk  # its storage goes back to the pool
            a = rng.integers(-3, 4, (m, k)).astype(np_dt)
            b = rng.integers(-3, 4, (k, n)).astype(np_dt)
            got = to_np(pc.matrix(a) @ pc.matrix(b))
            np.testing.assert_array_equal(got, a @ b, err_msg=f"{dtype} {m}x{k}x{n}")


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64", "uint8"])
def test_dot_of_integer_unit_vectors_keeps_the_full_length_dtype(dtype):
    # dot(u, w) of two integer unit vectors wrote both out (2^20 elements: 1.8 ms, NumPy 0.4); it
    # is now the dot of length-3 proxies, with the dtype the full length gives (an integer dot's
    # dtype depends on the length: int8 at 2^20 is int32) and its value.
    n = 1 << 12
    for ka, kb in ((3, 70), (5, 5)):
        u, w = pc.UnitVector(n, ka, dtype=dtype), pc.UnitVector(n, kb, dtype=dtype)
        du, dw = pc.vector(to_np(u), dtype=dtype), pc.vector(to_np(w), dtype=dtype)
        for x, y, dx, dy in ((u, w, du, dw), (u * 3, w * 2, du * 3, dw * 2), (u.T, w, du.T, dw)):
            got, want = pc.dot(x, y), pc.dot(dx, dy)
            assert got == want and type(got) is type(want), (got, want, type(got), type(want))
            assert np.asarray(got).dtype == np.asarray(want).dtype


def test_closure_cells_written_eight_at_a_time():
    # One-byte closure cells are written eight at a time from each byte of C's bits (one multiply
    # spreads eight bits to eight lanes): & | ^ of two C + C.T closures, ~ of one and every
    # write-out of a closure. Wider cells keep the per-cell loop. Rows end inside a word, at a
    # word edge and past it; factors keep int8 cells, wrap nothing and widen.
    rng = np.random.default_rng(71)
    for n in (1, 2, 63, 64, 65, 66, 127, 128, 129, 200, 513):
        c = np.triu(rng.random((n, n)) < 0.4, 1)
        d = np.triu(rng.random((n, n)) < 0.5, 1)
        C, D = pc.causal_matrix(c), pc.causal_matrix(d)
        u, w = (c | c.T).astype(np.int64), (d | d.T).astype(np.int64)
        for k1, k2 in ((1, 1), (-3, 5), (40, -60), (300, 1)):
            X, Y = (C + C.T) * k1, (D + D.T) * k2
            x, y = np.asarray(X), np.asarray(Y)
            np.testing.assert_array_equal(x.astype(np.int64), u * k1, err_msg=f"{n} {k1}")
            np.testing.assert_array_equal(y.astype(np.int64), w * k2, err_msg=f"{n} {k2}")
            for got, want in ((X & Y, x & y), (X | Y, x | y), (X ^ Y, x ^ y), (~X, ~x)):
                assert got.dtype == pc.matrix(want).dtype, (n, k1, k2, got.dtype, want.dtype)
                np.testing.assert_array_equal(np.asarray(got), want, err_msg=f"{n} {k1} {k2}")
                assert type(got).__name__ == "SymmetricMatrix"
            if X.dtype == "int8" and Y.dtype == "int8" and pc._native._get_lazy():  # (lazy off: no closures)
                _ = X ^ Y
                assert pc._debug_last_kernel_trace() == "zip.xor"


def test_scalar_ops_of_complex_symmetric_family_views_read_the_stored_rows():
    # A complex symmetric, antisymmetric, Hermitian or skew-Hermitian matrix under a view (a
    # factor, conj, .T: a factor and conj on these classes) with a scalar into the same dtype:
    # the typed kernel applies the view to the stored rows (it went through a complex128 copy of
    # the whole operand: complex64 (2.5 * H) * 1j at n = 1024 1.6 ms, NumPy 0.63). The viewed
    # value is rounded to the dtype once, then the op: + and - bit-equal to the same op on the
    # viewed values written out dense, signed zeros included (an antisymmetric diagonal is +0
    # under every view); a Hermitian kind times a complex scalar (computed, not a view) equal to
    # the product's plain formula in the dtype.
    n = 67
    rng = np.random.default_rng(72)
    kinds = (pc.SymmetricMatrix, pc.AntiSymmetricMatrix, pc.HermitianMatrix, pc.SkewHermitianMatrix)
    ops = (lambda v: v + 1.5, lambda v: 2 - v, lambda v: (1 + 1j) - v, lambda v: v - 0.5j)
    for dtype in ("complex_float32", "complex_float64"):
        for cls in kinds:
            a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            if cls is pc.HermitianMatrix:
                a[np.diag_indices(n)] = a.diagonal().real
            elif cls is pc.SkewHermitianMatrix:
                a[np.diag_indices(n)] = 1j * a.diagonal().imag
            m = cls(n, dtype=dtype)
            pc._native._debug_fill(m, a)
            for v in (m * 2.5, m.T, m.conj(), m * (1 - 2j), m * -1, m.T * -0.5, m.conj().T * 3j):
                x = to_np(v)
                d = pc.matrix(x)
                for k, op in enumerate(ops):
                    got, want = to_np(op(v)), to_np(op(d))
                    assert got.dtype == want.dtype, (dtype, cls.__name__, k)
                    np.testing.assert_array_equal(got, want, err_msg=f"{dtype} {cls.__name__} op {k}")
                    for part, wpart in ((got.real, want.real), (got.imag, want.imag)):
                        assert np.array_equal(np.signbit(part), np.signbit(wpart)), (dtype, cls.__name__, k)
                if cls in (pc.HermitianMatrix, pc.SkewHermitianMatrix):
                    for sc in (1j, 0.5 - 2j):
                        r = v * sc
                        assert type(r).__name__ == "DenseMatrix"
                        f = x.real.dtype.type
                        sr, si = f(np.real(sc)), f(np.imag(sc))
                        want = (x.real * sr - x.imag * si) + 1j * (x.real * si + x.imag * sr)
                        np.testing.assert_array_equal(to_np(r), want.astype(x.dtype), err_msg=f"{dtype} {sc}")


def test_division_of_transposed_triangles_is_the_transposed_quotient():
    # A.T / B.T of two triangles (or a triangle and a dense matrix) is (A / B).T: computed in the
    # storage's orientation and viewed transposed, as for dense pairs (it read the column-stored
    # triangles row by row: float32 at n = 1024 1.35 ms, A / B 0.32). The quotient is dense
    # (0 / 0 is nan in the empty part), with NumPy's values, nan and signed zeros included (integer
    # operands: the dense route's, whose float dtype is PyCauset's).
    rng = np.random.default_rng(73)
    n = 70
    for dtype in ("float32", "float64", "int16"):
        np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
        for da, db in ((True, True), (False, True), (True, False)):
            a = np.triu(rng.integers(-4, 5, (n, n)), 0 if da else 1).astype(np_dt)
            b = np.triu(rng.integers(-4, 5, (n, n)), 0 if db else 1).astype(np_dt)
            A = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=da)
            B = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=db)
            pc._native._debug_fill(A, a.astype(np.complex128))
            pc._native._debug_fill(B, b.astype(np.complex128))
            D = pc.matrix(b)
            for x, y, wx, wy in ((A.T, B.T, a.T, b.T), (A.T * 2.5, B.T, a.T * 2.5, b.T), (A.T, D.T, a.T, b.T),
                                 (D.T, A.T, b.T, a.T)):
                with np.errstate(all="ignore"):
                    want = wx / wy
                if dtype == "int16":  # PyCauset's integer quotient dtype: the dense route's
                    want = to_np(pc.matrix(np.ascontiguousarray(wx)) / pc.matrix(np.ascontiguousarray(wy)))
                got = to_np(x / y)
                assert got.dtype == want.dtype, (dtype, got.dtype, want.dtype)
                np.testing.assert_array_equal(got, want, err_msg=f"{dtype} {da} {db}")
                assert np.array_equal(np.signbit(got), np.signbit(want)), (dtype, da, db)


def test_bool_operands_into_floats_pick_between_two_values_without_branches():
    # Plain bits into a float or complex result: element-wise (B / B, B / X, X * B, ...) a span of
    # up to 1024 columns unpacked at a time (whole rows were loaded as float64 first: B / B at
    # n = 1024 2.7 ms, NumPy 1.2), and a scalar op's two results op(0) and op(1) picked per element
    # by masks (the product of a bit and 2.5 became a branch per element on random bits: B * 2.5
    # 1.25 ms, NumPy 0.65). NumPy's values (PyCauset's dtype where its rule differs: bool / bool),
    # nan, infinities and signed zeros included, across the span and word boundaries.
    rng = np.random.default_rng(91)

    def same(got, want, what):
        got = to_np(got)
        if got.dtype != want.dtype:  # PyCauset's quotient dtype for bool / bool (float32)
            want = want.astype(got.dtype)
        np.testing.assert_array_equal(got, want, err_msg=what)
        for g, w in ((got.real, want.real), (got.imag, want.imag)) if np.iscomplexobj(got) else ((got, want),):
            num = ~np.isnan(w)  # a nan's sign is the hardware's
            assert np.array_equal(np.signbit(g[num]), np.signbit(w[num])), what

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for shape in ((1, 1), (3, 70), (64, 64), (65, 1030), (1, 1025), (1, 70000)):
            ba, bb = rng.random(shape) < 0.5, rng.random(shape) < 0.5
            A, B = pc.matrix(ba), pc.matrix(bb)
            assert str(A.dtype) == "bool"
            same(A / B, ba / bb, f"{shape} B / B")
            if shape[0] == shape[1]:
                same(A.T / B.T, ba.T / bb.T, f"{shape} B.T / B.T")
            for s in (2.5, -2.5, 3, 1j, 1 - 2j):
                for got, want, what in ((A * s, ba * s, "*"), (A / s, ba / s, "/"), (s - A, s - ba, "r-"),
                                        (A + s, ba + s, "+"), (A.T * s, ba.T * s, ".T *")):
                    same(got, want, f"{shape} {what} {s}")
            for dtype in ("float32", "float64", "complex64"):
                x = (rng.standard_normal(shape) * 4).astype(dtype)
                x.flat[0] = 0  # a 0 / 0
                X = pc.matrix(x)
                for got, want, what in ((A / X, ba / x, "B / X"), (X / B, x / bb, "X / B"), (X * B, x * bb, "X * B"),
                                        (A * X, ba * x, "B * X"), (X - A, x - ba, "X - B"), (A + X, ba + x, "B + X")):
                    same(got, want, f"{shape} {dtype} {what}")
        for length in (1, 1000, 70000):
            va, vb = rng.random(length) < 0.5, rng.random(length) < 0.5
            same(pc.vector(va) / pc.vector(vb), va / vb, f"vector {length} /")
            same(pc.vector(va) * -2.5, va * -2.5, f"vector {length} * -2.5")


def test_scaled_operands_compare_with_a_scalar_as_stored():
    # (f * A) op k of a dense matrix, a triangle or a vector under a factor the loop applies (a
    # real one the float dtype holds, an exact integer one on integer storage): read as stored and
    # scaled per element by the view rule, no written-out copy (float32 (2.5 * A) >= k at n = 1024
    # 0.49 ms, NumPy 0.19); a triangle keeps its structure in one pass when f(0, k) is False. The
    # values are the view's own (np.asarray of the view), other factors (0.1 on float32) included.
    rng = np.random.default_rng(17)
    ops = (operator.ge, operator.lt, operator.eq, operator.ne, operator.gt, operator.le)
    for dtype, factors, ks in (("float32", (2.5, -3.0, 0.1), (0.5, -1.25, 0)),
                               ("float64", (2.5, -0.75), (0.5, 1e300)),
                               ("int8", (3, -2), (2, -3, 0, 300)),
                               ("int32", (7, -1), (5, -2**40))):
        for n in (5, 70):
            x = rng.integers(-6, 7, (n, n)).astype(dtype)
            dense, vec = pc.matrix(x), pc.vector(x.ravel())
            tris = []
            for diag in (True, False):
                t = pc.TriangularMatrix(n, dtype=dtype, has_diagonal=diag)
                pc._native._debug_fill(t, np.triu(x, 0 if diag else 1).astype(np.complex128))
                tris.append(t)
            for f in factors:
                for m in (dense, dense.T, vec, *tris):
                    v = m * f
                    want_vals = to_np(v)
                    for k in ks:
                        for op in ops:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                got = op(v, k)
                            what = f"{dtype} {n} {f} {k} {op}"
                            np.testing.assert_array_equal(to_np(got), op(want_vals, k), err_msg=what)
                            if any(m is t for t in tris) and not op(0, k) and type(v).__name__ == "TriangularMatrix":
                                assert type(got).__name__ == "TriangularMatrix", (dtype, f, k, op)


def test_scalar_ops_of_real_symmetric_family_views_run_over_spans():
    # A scalar op of a real or integer symmetric / antisymmetric matrix under a view (a factor,
    # `.T` of an antisymmetric one) runs over the stored rows through the span loop, which applies
    # the factor as the typed reader does (an op switch per element did not vectorize: int8 -K.T
    # at n = 1024 0.24 ms, -K 0.05). Values and dtype equal the dense route's (the view's values
    # written out, then the op); the structure is kept.
    n = 75
    rng = np.random.default_rng(23)
    # (Factors of powers of two: a factor times a float view composes the two factors, one rounding,
    # where the dense route rounds twice.)
    ops = (operator.neg, lambda v: v + 3, lambda v: 2 - v, lambda v: v * 2, lambda v: v * -4, lambda v: v / 4)
    for dtype in ("int8", "int16", "int32", "float32", "float64"):
        for cls in (pc.SymmetricMatrix, pc.AntiSymmetricMatrix):
            a = rng.integers(-100, 100, (n, n)).astype(np.float64)
            if dtype.startswith("float"):
                a = a + rng.standard_normal((n, n))
            m = cls(n, dtype=dtype)
            pc._native._debug_fill(m, a.astype(np.complex128))
            views = (m.T, m * 3, m * -1, m.T * 2) if dtype.startswith("int") else (m.T, m * 2.5, m * -1, m.T * -0.5)
            for v in views:
                x = to_np(v)
                d = pc.matrix(x)
                for k, op in enumerate(ops):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        r, w = op(v), op(d)
                    got, want = to_np(r), to_np(w)
                    assert got.dtype == want.dtype, (dtype, cls.__name__, k, got.dtype, want.dtype)
                    np.testing.assert_array_equal(got, want, err_msg=f"{dtype} {cls.__name__} op {k}")
                    if k != 5 and not (cls is pc.AntiSymmetricMatrix and k in (1, 2)):  # + / - k: not antisymmetric
                        assert type(r).__name__ == cls.__name__, (dtype, cls.__name__, k, type(r).__name__)


def test_antisymmetric_and_transposed_pairs_compare_from_storage():
    # Two antisymmetric matrices (float storage under real factors, `.T` = factor -1; integer
    # storage plain) compare from their stored rows: the lower triangle's bits are the upper
    # values compared by the mirrored operator (-u op -v is v op u), moved down by bit transposes,
    # the diagonal +0 op +0 (float32 2.5 K == 2.5 L at n = 1024 1.5 ms through the tiles, NumPy
    # 0.34). Two transposed dense operands compare as (X op Y).T (complex64 X.T == Y.T 5.0 ms,
    # X == Y 1.3). NumPy's answers on the views' own values, nan and signed zeros included.
    rng = np.random.default_rng(29)
    ops = (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge)
    for n in (1, 2, 63, 64, 65, 130):
        for dtype in ("float32", "float64", "int8", "int32"):
            a = rng.integers(-3, 4, (n, n)).astype(np.float64)
            b = rng.integers(-3, 4, (n, n)).astype(np.float64)
            if dtype.startswith("float") and n > 2:
                a[0, 2], b[1, 2], a[0, 1], b[0, 1] = np.nan, np.nan, -0.0, 0.0
            K, L = pc.AntiSymmetricMatrix(n, dtype=dtype), pc.AntiSymmetricMatrix(n, dtype=dtype)
            pc._native._debug_fill(K, a.astype(np.complex128))
            pc._native._debug_fill(L, b.astype(np.complex128))
            pairs = [(K, L), (K, K)]
            if dtype.startswith("float"):
                pairs += [(K * 2.5, L * 2.5), (K.T, L), (K * -0.5, L.T * 3)]
            for x, y in pairs:
                vx, vy = to_np(x), to_np(y)
                for op in ops:
                    got = to_np(op(x, y))
                    np.testing.assert_array_equal(got, op(vx, vy), err_msg=f"{n} {dtype} {op}")
            for dt in (dtype, "complex64", "bool"):
                xs = rng.integers(-2, 3, (n, n + 3))
                ys = rng.integers(-2, 3, (n, n + 3))
                X, Y = pc.matrix(xs.astype(dt)), pc.matrix(ys.astype(dt))
                for x, y in ((X.T, Y.T), (X.T * 2, Y.T), (X.T, X.T)):
                    vx, vy = to_np(x), to_np(y)
                    for op in ops:
                        got = op(x, y)
                        np.testing.assert_array_equal(to_np(got), op(vx, vy), err_msg=f"{n} {dt} .T {op}")


@pytest.mark.parametrize("n", [1, 2, 129, 300])
def test_conjugated_complex_triangles_multiply_without_a_copy(n):
    # conj(A) @ conj(B) of complex triangles: the conjugation is BLAS's conj op inside the block-row
    # ?gemm and a factor is conjugated onto the product, as for dense operands; each operand was
    # written out first (complex64 n = 384 2.4 ms, NumPy 0.97). One or both conjugated, under
    # complex factors (conj(A * s) is conj(A) * conj(s)), strict and with diagonals; the product
    # stays triangular. Small integer values: every sum is exact.
    rng = np.random.default_rng(n + 3)
    for dtype in ("complex_float32", "complex_float64"):
        np_dt = np.complex64 if dtype == "complex_float32" else np.complex128
        def tri(k):
            return np.triu(rng.integers(-3, 4, (n, n)) + 1j * rng.integers(-3, 4, (n, n)), k).astype(np_dt)
        u, s = tri(0), tri(1)
        U = pc._native._pack_as(pc.matrix(u), "triangular", True)
        S = pc._native._pack_as(pc.matrix(s), "triangular", False)
        cases = ((U.conj(), U.conj(), u.conj(), u.conj()), (U.conj(), S, u.conj(), s),
                 (S, U.conj(), s, u.conj()), (S.conj(), S.conj(), s.conj(), s.conj()),
                 ((U * 2j).conj(), (S * (1 - 1j)).conj(), (u * 2j).conj(), (s * (1 - 1j)).conj()),
                 (U.conj() * 2j, U * 3, u.conj() * 2j, u * 3))
        for X, Y, x, y in cases:
            R = X @ Y
            assert type(R).__name__ == "TriangularMatrix", (dtype, n)
            want = x.astype(np.complex128) @ y.astype(np.complex128)
            np.testing.assert_array_equal(to_np(R).astype(np.complex128), want, err_msg=f"{dtype} {n}")


def test_complex_division_is_smiths_method_without_branches():
    # Complex division picks Smith's order and NumPy's zero-denominator case by selects, not
    # branches, so a loop of divisions vectorizes (complex64 2 / v of 2^20 random values: 26 ms on
    # one thread, a mispredicted branch every other element and a call per element; NumPy 7.6).
    # The same operations in each order: NumPy's values, signed zeros, infinities and NaNs
    # included, for every pair of special parts, random values in both orders, under views, for
    # vector / vector, scalar / vector and vector / scalar.
    specials = [0.0, -0.0, 1.0, -2.5, 3.0, np.inf, -np.inf, np.nan, 1e-30, -7e30]
    parts = np.array([complex(r, i) for r in specials for i in specials])
    rng = np.random.default_rng(23)
    for dt in (np.complex64, np.complex128):
        x = np.repeat(parts, parts.size)
        y = np.tile(parts, parts.size)
        r = rng.standard_normal(3000) * 10.0 ** rng.integers(-3, 4, 3000)
        q = rng.standard_normal(3000) * 10.0 ** rng.integers(-3, 4, 3000)
        x = np.concatenate([x, r + 1j * q]).astype(dt)
        y = np.concatenate([y, q + 1j * r]).astype(dt)

        def same(got, want, what):
            got = to_np(got)
            assert got.dtype == want.dtype, what
            for g, w in ((got.real, want.real), (got.imag, want.imag)):
                assert np.array_equal(np.isnan(g), np.isnan(w)), what
                ok = ~np.isnan(w)
                np.testing.assert_array_equal(g[ok], w[ok], err_msg=what)
                assert np.array_equal(np.signbit(g[ok]), np.signbit(w[ok])), what

        X, Y = pc.vector(x), pc.vector(y)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            same(X / Y, x / y, f"{dt} x / y")
            for k in (2.0, 1 - 3j, -0.5j):
                same(k / Y, (k / y).astype(dt), f"{dt} {k} / y")
                same(Y / k, (y / k).astype(dt), f"{dt} y / {k}")
            same(2.0 / Y.conj(), (2.0 / np.conj(y)).astype(dt), f"{dt} 2 / conj(y)")
            same(2.0 / (Y * 2.5), (2.0 / (y * dt(2.5))).astype(dt), f"{dt} 2 / (2.5 y)")


# ---------------------------------------------------------------- opened files and the memory reserve
@pytest.mark.skipif(not hasattr(native, "_resident_bytes"), reason="needs the write-behind diagnostics")
def test_opened_file_pages_are_released_and_values_kept(tmp_path):
    # Pages read through the mapping of an opened file stayed in the process until it exited
    # (two scans of an opened 62.5 GB causal matrix took the available memory to 0.1 GB): the
    # write-behind passes now release them, except the resident part. The values, and writes to
    # the opened (copy-on-write) matrix, are unchanged by a release.
    import sys

    psutil = pytest.importorskip("psutil")
    n = 2896  # 64 MB of float64
    a = np.random.default_rng(5).standard_normal((n, n))
    pc.save(pc.matrix(a), tmp_path / "m.pycauset")
    m = pc.load(tmp_path / "m.pycauset")
    try:
        np.testing.assert_array_equal(to_np(m), a)  # every page read
        # A small file fits in the resident part whole: a pass keeps it (Windows; elsewhere the
        # page cache decides, and no mapping has a resident part).
        if sys.platform == "win32":
            assert native._resident_bytes() > 0 or native._get_ram_safety_margin() > 2**40
        else:
            assert native._resident_bytes() == 0
        m[3, 4] = 7.5
        native._set_io_hints(True, True, False)  # no resident part: the pass releases every page
        before = psutil.Process().memory_info().rss
        native._write_behind_flush_now()
        after = psutil.Process().memory_info().rss
        if sys.platform == "win32":
            assert before - after > 48 * 2**20
        a[3, 4] = 7.5
        np.testing.assert_array_equal(to_np(m), a)
    finally:
        native._set_io_hints(True, True, True)


# ---------------------------------------------------------------- Windows timing run
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_extremes_over_lanes_match_numpy(dtype):
    # MSVC left the float min / max loop scalar (float32 max of 2^20 elements 0.86 ms, NumPy
    # 0.08): there it runs over SSE2 / AVX lanes. Every length around the lane counts, the
    # extreme in every position, nan, infinities and signed values.
    rng = np.random.default_rng(11)
    for n in [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 1000, 70001]:
        a = (rng.standard_normal(n) * 50).astype(dtype)
        cases = [a]
        for pos in sorted({0, n // 2, n - 1}):
            for v in (1e6, -1e6, np.inf, -np.inf, np.nan):
                b = a.copy()
                b[pos] = v
                cases.append(b)
        for b in cases:
            v = pc.vector(b)
            with np.errstate(all="ignore"):
                np.testing.assert_array_equal(float(pc.max(v)), b.max())
                np.testing.assert_array_equal(float(pc.min(v)), b.min())
    m = (rng.standard_normal((300, 300)) * 50).astype(dtype)
    for x, ref in ((pc.matrix(m), m), (-2.5 * pc.matrix(m).T, dtype(-2.5) * m.T)):
        assert float(pc.max(x)) == ref.max() and float(pc.min(x)) == ref.min()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_recursive_lu_factors_as_getrf(dtype):
    # OpenBLAS's threaded ?getrf lost to its serial one on small matrices (`solve` at n = 384 on
    # a 10-core CPU: 4.4 ms, NumPy 1.4): the LU is the recursive ?getrf2 on ?trsm / ?gemm now
    # (LuFactor.hpp). Sizes around its panel and small-triangle thresholds, tall and wide
    # shapes, zero pivots, a singular matrix.
    rng = np.random.default_rng(17)
    real = np.dtype(dtype).kind == "f"
    tol = 2e-3 if np.dtype(dtype).itemsize in (4, 8) and dtype in (np.float32, np.complex64) else 1e-9

    def rand(m, n):
        a = rng.standard_normal((m, n))
        return (a if real else a + 1j * rng.standard_normal((m, n))).astype(dtype)

    for m, n in [(1, 1), (2, 2), (15, 15), (16, 16), (17, 17), (33, 33), (64, 64), (65, 65), (66, 130), (130, 66),
                 (129, 129), (200, 200), (5, 40), (40, 5), (17, 300), (300, 17)]:
        a = rand(m, n)
        p, l, u = (to_np(x) for x in pc.lu(pc.matrix(a)))
        k = min(m, n)
        assert l.shape == (m, k) and u.shape == (k, n)
        assert np.array_equal(np.triu(l, 1), np.zeros_like(l)) and np.array_equal(np.diag(l), np.ones(k, dtype=l.dtype))
        assert np.array_equal(np.tril(u, -1), np.zeros_like(u))
        # Partial pivoting: |l| <= 1, or sqrt(2) for complex (getrf's pivot measure is |re| + |im|).
        assert np.abs(l).max() <= (1.0 if real else np.sqrt(2.0)) + 1e-6
        np.testing.assert_allclose(p @ l @ u, a, atol=tol * max(m, n))
        if m == n:
            b = rand(n, 3)
            A = pc.matrix(a)
            np.testing.assert_allclose(a @ to_np(pc.solve(A, pc.matrix(b))), b, atol=tol * n * 20)
            sign, logdet = np.linalg.slogdet(a.astype(np.complex128 if not real else np.float64))
            s2, l2 = pc.slogdet(A)
            np.testing.assert_allclose(float(l2), logdet, rtol=0, atol=tol * n)
            np.testing.assert_allclose(complex(s2), sign, atol=tol * n)
    # A zero first column (a zero pivot at the start) and a zero pivot inside a later block.
    for n, z in [(40, 0), (100, 70), (150, 149)]:
        a = rand(n, n)
        a[:, z] = 0
        with pytest.raises(np.linalg.LinAlgError):
            pc.solve(pc.matrix(a), pc.matrix(rand(n, 1)))
        assert complex(pc.det(pc.matrix(a))) == 0
        p, l, u = (to_np(x) for x in pc.lu(pc.matrix(a)))
        np.testing.assert_allclose(p @ l @ u, a, atol=tol * n)
    # The pivot is the first largest |a| (|re| + |im| for complex): the permutation of getrf.
    a = np.array([[1, 2, 3], [4, 5, 6], [4, 9, 1]]).astype(dtype)
    p = to_np(pc.lu(pc.matrix(a))[0])
    np.testing.assert_array_equal(p[:, 0], [0, 1, 0])


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_views_and_scalar_compares_match_numpy(dtype):
    # Windows timing run: the view rule was a call per element under MSVC (complex diagonals and
    # traces under a factor or conjugation), a transposed complex matrix against a scalar was
    # written out transposed first, and a complex diagonal or identity against a scalar was
    # compared dense. Values against NumPy for each of those paths.
    rng = np.random.default_rng(29)
    n = 37
    z = (rng.integers(-2, 3, (n, n)) + 1j * rng.integers(-2, 3, (n, n))).astype(dtype)
    Z = pc.matrix(z)
    views = [(Z, z), (Z.T, z.T), (Z.conj(), z.conj()), (2.5 * Z, dtype(2.5) * z), (-Z, -z),
             ((1 - 2j) * Z.conj(), dtype(1 - 2j) * z.conj())]
    for X, x in views:
        np.testing.assert_array_equal(to_np(pc.diagonal(X)), np.diagonal(x))
        np.testing.assert_allclose(complex(pc.trace(X)), np.trace(x), rtol=1e-6)
    ops = [operator.ge, operator.gt, operator.le, operator.lt, operator.eq, operator.ne]
    for k in (0.5, -1, 0, 1 + 1j, -2j, 1):
        for op in ops:
            for X, x in views[:3]:
                np.testing.assert_array_equal(to_np(op(X, k)), op(x, k), err_msg=f"{op.__name__} {k}")
            np.testing.assert_array_equal(to_np(op(k, Z.T)), op(k, z.T), err_msg=f"r{op.__name__} {k}")
    d = (rng.integers(-2, 3, n) + 1j * rng.integers(-2, 3, n)).astype(dtype)
    D = pc.DiagonalMatrix(n, dtype=dtype)
    for i in range(n):
        D[i, i] = d[i].item()
    dd = np.diag(d)
    for k in (0.5, -1, 0, 1 + 1j, -2j, 1):
        for op in ops:
            for X, x in ((D, dd), (D.conj(), dd.conj()), (D.T, dd.T), (2.5 * D, dtype(2.5) * dd)):
                np.testing.assert_array_equal(to_np(op(X, k)), op(x, k), err_msg=f"diagonal {op.__name__} {k}")
    eye, e = pc.IdentityMatrix(n, dtype=dtype), np.eye(n, dtype=dtype)
    for k in (0.5, 1, 1j, 0):
        for op in ops:
            np.testing.assert_array_equal(to_np(op(eye, k)), op(e, k), err_msg=f"identity {op.__name__} {k}")


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128, np.int32])
def test_packed_classes_under_views_write_out_as_numpy(dtype):
    # A packed class (triangles, the symmetric family) under a factor or a conjugation, or read
    # in another dtype, was written out through the general reader, which gathers each mirrored
    # element from its own packed row (complex128 H.conj() >= k at n = 1024: 4.9 ms, NumPy 1.4).
    # A complex class's stored values are copied out dense and the view applied to the copy,
    # and the comparison reads complex64 in its own dtype. Exports, scalar comparisons and
    # products of every class and view against NumPy; a structural zero under an infinite factor
    # stays 0 (the copy's stored zeros would give nan).
    rng = np.random.default_rng(31)
    n = 70  # more than two of the copy's 32 x 32 tiles
    cplx = np.issubdtype(dtype, np.complexfloating)
    base = rng.integers(-3, 4, (n, n)).astype(dtype)
    if cplx:
        base = (base + 1j * rng.integers(-3, 4, (n, n))).astype(dtype)
    up, strict = np.triu(base), np.triu(base, 1)
    refs = [(pc.TriangularMatrix, {"has_diagonal": True}, up), (pc.TriangularMatrix, {"has_diagonal": False}, strict),
            (pc.SymmetricMatrix, {}, up + strict.T), (pc.AntiSymmetricMatrix, {}, strict - strict.T)]
    if cplx:
        refs += [(pc.HermitianMatrix, {}, strict + strict.conj().T + np.diag(up.diagonal().real)),
                 (pc.SkewHermitianMatrix, {}, strict - strict.conj().T + 1j * np.diag(up.diagonal().imag))]
    other = rng.integers(-2, 3, (n, n)).astype(dtype)
    Other = pc.matrix(other)
    f = dtype(3) if dtype is np.int32 else dtype(2.5)
    for cls, kwargs, ref in refs:
        ref = ref.astype(dtype)
        m = cls(n, dtype=dtype, **kwargs)
        for i, j in zip(*np.nonzero(np.triu(ref))):
            m[int(i), int(j)] = ref[i, j].item()
        views = [(m, ref), (m.T, ref.T), (m.conj(), ref.conj()), (m.H, ref.conj().T), (f.item() * m, f * ref),
                 (-m, -ref), (f.item() * m.T, f * ref.T)]
        if cplx:
            views.append(((1 - 2j) * m.conj(), dtype(1 - 2j) * ref.conj()))
        for X, x in views:
            name = f"{cls.__name__} {kwargs}"
            got = to_np(X)
            assert got.dtype == x.dtype, name
            np.testing.assert_array_equal(got, x, err_msg=name)
            if cls is pc.AntiSymmetricMatrix and dtype is not np.int32:
                # An antisymmetric diagonal is +0 under every view (not the view of a stored zero).
                dg = got.diagonal()
                assert not np.signbit(dg.real).any() and not np.signbit(dg.imag).any(), name
            for k in (0.5, -1, 1 + 1j) if cplx else (0.5, -1):
                for op in (operator.ge, operator.lt, operator.eq):
                    np.testing.assert_array_equal(to_np(op(X, k)), op(x, k), err_msg=f"{name} {op.__name__} {k}")
            np.testing.assert_allclose(to_np(X @ Other), x @ other, rtol=1e-5, atol=1e-4, err_msg=name)
            np.testing.assert_allclose(to_np(Other @ X), other @ x, rtol=1e-5, atol=1e-4, err_msg=name)
        if cls is pc.TriangularMatrix and dtype is not np.int32:
            with np.errstate(invalid="ignore"):
                below = np.tril(to_np(float("inf") * m), -1)
                below_conj = np.tril(to_np((float("inf") * m).conj()), -1)
            assert np.all(below == 0) and np.all(below_conj == 0), f"{cls.__name__} {kwargs}"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scaled_float_operands_compare_from_stored_values(dtype):
    # Two operands of one float dtype under real factors (2.5 * T == 2.5 * U of triangles) were
    # read through the wide tiles (float32 at n = 1024: 0.73 ms, NumPy 0.28): their stored values
    # are read in bulk and the view rule applied per element. Every operator, class pair and
    # factor pair against NumPy, with nan, infinities and signed zeros among the values; under an
    # infinite factor (structural zeros stay 0) against the engine's own exported values.
    rng = np.random.default_rng(37)
    n = 70

    def values():
        a = rng.integers(-3, 4, (n, n)).astype(dtype)
        a[rng.integers(0, n, 6), rng.integers(0, n, 6)] = [np.nan, np.inf, -np.inf, -0.0, 0.0, 1.5]
        return a

    def packed(cls, ref, **kwargs):
        m = cls(n, dtype=dtype, **kwargs)
        for i, j in zip(*np.nonzero(np.triu(ref))):
            m[int(i), int(j)] = ref[i, j].item()
        return m, ref

    u, v, w = np.triu(values()), np.triu(values(), 1), np.triu(values())
    d = values()
    with np.errstate(invalid="ignore"):
        operands = [packed(pc.TriangularMatrix, u, has_diagonal=True),
                    packed(pc.TriangularMatrix, v, has_diagonal=False),
                    packed(pc.SymmetricMatrix, w + np.triu(w, 1).T), packed(pc.AntiSymmetricMatrix, v - v.T),
                    (pc.matrix(d), d), (pc.matrix(d).T, d.T)]
    ops = [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge]
    with np.errstate(invalid="ignore"):
        for fa, fb in ((2.5, 2.5), (2.5, 1.0), (1.0, -1.5), (-1.5, 2.5)):
            for X, x in operands:
                for Y, y in operands:
                    for op in ops:
                        name = f"{op.__name__} {fa} {fb} {type(X).__name__} {type(Y).__name__}"
                        np.testing.assert_array_equal(to_np(op(fa * X, fb * Y)), op(dtype(fa) * x, dtype(fb) * y),
                                                      err_msg=name)
        inf = float("inf")
        for X, _ in operands[:4]:
            for Y, _ in operands[:2]:
                for op in ops:
                    np.testing.assert_array_equal(to_np(op(inf * X, 2.5 * Y)), op(to_np(inf * X), to_np(2.5 * Y)),
                                                  err_msg=f"inf {op.__name__} {type(X).__name__}")


def test_tile_buffers_come_from_the_memory_pool():
    # A kernel that reads a structured operand a tile of rows at a time took each tile's buffer
    # from the C library's heap. On Windows that heap gives back the pages of a freed block of
    # 128 KiB or more, so every tile faulted its pages in again: the same comparison of two
    # 1024 x 1024 triangles took 0.2 to 1 ms. The buffers come from the memory pool, which keeps
    # them: after one comparison it holds at least one tile's buffer (the transposed operand's;
    # the symmetric one is read from its stored rows).
    n = 1024
    a = np.random.default_rng(41).standard_normal((n, n))
    s, d = pc.symmetric(a + a.T), pc.matrix(a)
    before = pc.set_memory_pool(0)  # empties the pool
    try:
        pc.set_memory_pool(256 * 2**20)
        got = to_np(s == d.T)  # float64 tiles of 32 rows: 256 KiB each
        assert pc.get_memory_pool()["held"] >= 256 * 2**10
        np.testing.assert_array_equal(got, (a + a.T) == a.T)
    finally:
        pc.set_memory_pool(before)


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.complex128, np.int16, np.bool_])
def test_identity_diagonals_are_one_value(dtype):
    # The diagonal of an identity was read element by element through get() and the view rule
    # (complex64 under conj at n = 1024: 14 us, NumPy 3.7): it is one value along any diagonal.
    # Every view and offset against NumPy; under an infinite factor the zeros off the main
    # diagonal stay 0.
    n = 37
    eye, e = pc.IdentityMatrix(n, dtype=dtype), np.eye(n, dtype=dtype)
    views = [(eye, e), (eye.T, e.T), (eye.conj(), e.conj())]
    if dtype is not np.bool_:
        views += [(3 * eye, dtype(3) * e), (-eye, -e)]
    if np.issubdtype(dtype, np.complexfloating):
        views.append(((1 - 2j) * eye.conj(), dtype(1 - 2j) * e.conj()))
    for X, x in views:
        for k in (0, 1, -2, n - 1, n, -n):
            got = to_np(pc.diagonal(X, k))
            assert got.dtype == x.dtype
            np.testing.assert_array_equal(got, np.diagonal(x, k), err_msg=f"offset {k}")
        assert complex(pc.trace(X)) == complex(np.trace(x))
    if dtype is np.float32:
        scaled = float("inf") * eye
        assert np.all(to_np(pc.diagonal(scaled, 1)) == 0) and np.all(np.isinf(to_np(pc.diagonal(scaled))))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_packed_matvec_matches_numpy_at_every_length(dtype):
    # The packed matrix-vector kernel reads four stored rows at a time. Its complex loop is
    # written over SIMD lanes for MSVC, which left it scalar (a complex64 Hermitian matrix times
    # a vector at n = 1024 took 0.20 ms, NumPy 0.10), with the scalar loop as the tail. Every
    # length around the lane widths, every packed complex class and view, both products, against
    # NumPy; the operands are small integers, so every sum is exact and the values are equal
    # whatever the order of the lanes.
    rng = np.random.default_rng(41)
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 16, 17, 23, 37, 70):
        base = (rng.integers(-3, 4, (n, n)) + 1j * rng.integers(-3, 4, (n, n))).astype(dtype)
        up, strict = np.triu(base), np.triu(base, 1)
        refs = [(pc.TriangularMatrix, {"has_diagonal": True}, up),
                (pc.TriangularMatrix, {"has_diagonal": False}, strict),
                (pc.SymmetricMatrix, {}, up + strict.T), (pc.AntiSymmetricMatrix, {}, strict - strict.T),
                (pc.HermitianMatrix, {}, strict + strict.conj().T + np.diag(up.diagonal().real)),
                (pc.SkewHermitianMatrix, {}, strict - strict.conj().T + 1j * np.diag(up.diagonal().imag))]
        v = (rng.integers(-3, 4, n) + 1j * rng.integers(-3, 4, n)).astype(dtype)
        V = pc.vector(v)
        for cls, kwargs, ref in refs:
            ref = ref.astype(dtype)
            m = cls(n, dtype=dtype, **kwargs)
            for i, j in zip(*np.nonzero(np.triu(ref))):
                m[int(i), int(j)] = ref[i, j].item()
            views = [(m, ref), (m.T, ref.T), (m.conj(), ref.conj()), (m.H, ref.conj().T), (2.5 * m, dtype(2.5) * ref),
                     ((1 - 2j) * m.conj(), dtype(1 - 2j) * ref.conj())]
            for q, (X, x) in enumerate(views):
                name = f"{cls.__name__} {kwargs} n={n} view {q}"
                got = to_np(X @ V)
                assert got.dtype == dtype, name
                np.testing.assert_array_equal(got.ravel(), x @ v, err_msg=name)
                np.testing.assert_array_equal(to_np(V @ X).ravel(), v @ x, err_msg=name)


@pytest.mark.filterwarnings("ignore:pycauset add")  # documented: C + C.T counts its bits
def test_bit_diagonals_are_read_by_table_at_every_offset():
    # A diagonal of bit storage, or of a view over causal bits, picked each element's value with
    # a select on its bit: a branch, mispredicted on random bits (diagonal(2.5 * C, 1) at
    # n = 1024: 7.4 us; 4.1 on equal bits; NumPy 3.7). The value comes from a two-entry table
    # and the tests that are the same along a diagonal are made once. Random bits, every class
    # and view, every offset, against NumPy.
    n = 70
    rng = np.random.default_rng(43)
    bits = rng.random((n, n)) < 0.5
    up, strict = np.triu(bits), np.triu(bits, 1)
    T = pc.TriangularMatrix(n, dtype=bool, has_diagonal=True)
    S = pc.TriangularMatrix(n, dtype=bool, has_diagonal=False)
    for i, j in zip(*np.nonzero(up)):
        T[int(i), int(j)] = True
        if i != j:
            S[int(i), int(j)] = True
    D, C = pc.matrix(bits), pc.causal_matrix(strict)
    si = strict.astype(np.int64)
    views = [(T, up), (T.T, up.T), (S, strict), (S.T, strict.T), (D, bits), (D.T, bits.T), (2.5 * T, 2.5 * up),
             (2.5 * T.T, 2.5 * up.T), (2.5 * S, 2.5 * strict), (3 * S, 3 * si), (2.5 * C, 2.5 * strict),
             ((2.5 * C).T, 2.5 * strict.T), (-3 * C, -3 * si), (C + C.T, si + si.T),
             (0.5 * (C + C.T), 0.5 * (si + si.T))]
    for q, (X, x) in enumerate(views):
        for k in range(-(n - 1), n):
            got = to_np(pc.diagonal(X, k))
            np.testing.assert_array_equal(got, np.diagonal(x, k), err_msg=f"view {q} offset {k}")
        assert to_np(pc.diagonal(X)).dtype == to_np(X).dtype, f"view {q}"


def test_complex64_diagonals_are_read_as_complex64():
    # A complex64 matrix's diagonal was read into complex128 and narrowed again, the values under
    # a view through a second buffer (1.5 us of a 5 us diagonal at n = 1024: 0.5x NumPy for the
    # packed classes under a view). The reader writes complex64 into the result and applies the
    # rule there: each value still goes through the view rule in complex128 and is rounded once,
    # so it is the element the export gives, bit for bit. Every class, view and offset.
    n = 37
    rng = np.random.default_rng(47)
    base = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    up, strict = np.triu(base), np.triu(base, 1)
    refs = [(pc.TriangularMatrix, {"has_diagonal": True}, up), (pc.TriangularMatrix, {"has_diagonal": False}, strict),
            (pc.SymmetricMatrix, {}, up + strict.T), (pc.AntiSymmetricMatrix, {}, strict - strict.T),
            (pc.HermitianMatrix, {}, strict + strict.conj().T + np.diag(up.diagonal().real)),
            (pc.SkewHermitianMatrix, {}, strict - strict.conj().T + 1j * np.diag(up.diagonal().imag)),
            (pc.DiagonalMatrix, {}, np.diag(up.diagonal()))]
    mats = [(pc.matrix(base), base)]
    for cls, kwargs, ref in refs:
        ref = ref.astype(np.complex64)
        m = cls(n, dtype=np.complex64, **kwargs)
        for i, j in zip(*np.nonzero(np.triu(ref))):
            m[int(i), int(j)] = ref[i, j].item()
        mats.append((m, ref))
    for m, ref in mats:
        np.testing.assert_array_equal(to_np(m), ref)
        for q, X in enumerate([m, m.T, m.conj(), m.H, 2.5 * m, 0.1 * m, (1 - 2j) * m.conj(), (0.3 + 0.7j) * m.T]):
            whole = to_np(X)
            assert whole.dtype == np.complex64
            for k in (0, 1, -1, 2, -5, n - 1, -(n - 1), n):
                got = to_np(pc.diagonal(X, k))
                assert got.dtype == np.complex64
                np.testing.assert_array_equal(got, np.diagonal(whole, k),
                                              err_msg=f"{type(m).__name__} view {q} offset {k}")
            assert pc.trace(X) == pytest.approx(complex(np.trace(whole.astype(np.complex128))), rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex_float32", "complex_float64"])
def test_eigvals_of_diagonal_classes_check_only_their_diagonal(dtype):
    # eigvals of a float or complex diagonal or identity matrix read every row to look for an
    # inf or nan before taking the diagonal (0.64-1.3 ms at n = 384, NumPy 0.5-0.9; the integer
    # ones 3 us): such a matrix has no elements but its diagonal's, so only those are checked.
    # Values under every view; a non-finite diagonal entry or factor still raises, as NumPy.
    n = 41
    rng = np.random.default_rng(53)
    np_dt = to_np(pc.vector([0], dtype=dtype)).dtype
    vals = rng.standard_normal(n).astype(np_dt)
    if np_dt.kind == "c":
        vals = (vals + 1j * rng.standard_normal(n)).astype(np_dt)
    D = pc.DiagonalMatrix(n, dtype=dtype)
    for i in range(n):
        D[i, i] = vals[i].item()
    eye = pc.IdentityMatrix(n, dtype=dtype)
    views = [D, D.T, 2.5 * D, eye, 2.5 * eye, -eye] + ([D.conj(), (1 - 2j) * D, 2j * eye] if np_dt.kind == "c" else [])
    for q, X in enumerate(views):
        pc._native._debug_clear_kernel_trace()
        got = pc.eigvals(X)
        # (Empty: the derived-value cache answered from an earlier view's eigenvalues.)
        assert pc._debug_last_kernel_trace() in ("eigvals.diagonal", ""), q
        ref = np.diagonal(to_np(X))
        assert got.dtype == ("complex_float32" if "32" in dtype else "complex_float64"), q
        np.testing.assert_array_equal(to_np(got).ravel(), ref.astype(to_np(got).dtype), err_msg=f"view {q}")
    for bad in (float("inf"), float("nan")):
        B = pc.DiagonalMatrix(n, dtype=dtype)
        for i in range(n):
            B[i, i] = vals[i].item()
        B[n // 2, n // 2] = bad
        with pytest.raises(np.linalg.LinAlgError):
            pc.eigvals(B)
    for X in (float("inf") * D, float("inf") * eye):
        with pytest.raises(np.linalg.LinAlgError):
            pc.eigvals(X)


def test_bool_identity_scalar_ops_keep_a_diagonal():
    # A bool identity under a scalar op that keeps zeros (I * 2.5, I / 2, I * (1 + 2j)) was
    # written out dense, 8 n^2 bytes, where the integer and float identities give a diagonal of n
    # values (the rule listed every dtype but bool); eigvals of it was then a dense solve
    # (1.3 ms at n = 384, NumPy 0.69). Classes and values; an op that fills the zeros is dense.
    n = 9
    eye, e = pc.IdentityMatrix(n, dtype=bool), np.eye(n, dtype=bool)
    for q, (f, dt) in enumerate([(lambda m: m * 2.5, np.float64), (lambda m: 2.5 * m.T, np.float64),
                                 (lambda m: m / 2, np.float64), (lambda m: m * (1 + 2j), np.complex128),
                                 (lambda m: m * 0.0, np.float64)]):
        got = f(eye)
        assert isinstance(got, pc.DiagonalMatrix), (q, type(got).__name__)
        assert to_np(got).dtype == dt, q
        np.testing.assert_array_equal(to_np(got), f(e), err_msg=f"op {q}")
    assert pc.eigvals(eye * 2.5).dtype == "complex_float64"
    assert pc._debug_last_kernel_trace() == "eigvals.diagonal"
    np.testing.assert_array_equal(to_np(pc.eigvals(eye * 2.5)).ravel(), np.full(n, 2.5 + 0j))
    filled = eye + 1.5
    assert isinstance(filled, pc.DenseMatrix)
    np.testing.assert_array_equal(to_np(filled), e + 1.5)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_integer_storage_under_integer_factors_reads_by_span(dtype):
    # The typed reader applied an integer factor to integer storage one element at a time, the
    # factor's case tested for each (diagonal(A.T, 1) of an int8 antisymmetric matrix at
    # n = 1024: 5.6 us, the plain one 4.1): the case is decided once per span. Diagonals at
    # every offset and the whole matrix, for A.T (the factor -1 of an antisymmetric matrix), an
    # integer factor and a float one, against NumPy.
    n = 37
    rng = np.random.default_rng(59)
    base = rng.integers(-5, 6, (n, n)).astype(dtype)
    up, strict = np.triu(base), np.triu(base, 1)
    refs = [(pc.AntiSymmetricMatrix, {}, strict - strict.T), (pc.SymmetricMatrix, {}, up + strict.T),
            (pc.TriangularMatrix, {"has_diagonal": True}, up), (pc.TriangularMatrix, {"has_diagonal": False}, strict)]
    mats = [(pc.matrix(base), base)]
    for cls, kwargs, ref in refs:
        m = cls(n, dtype=dtype, **kwargs)
        for i, j in zip(*np.nonzero(np.triu(ref))):
            m[int(i), int(j)] = ref[i, j].item()
        mats.append((m, ref.astype(dtype)))
    for m, ref in mats:
        views = [(m, ref), (m.T, ref.T), (3 * m, 3 * ref.astype(np.int64)), (-7 * m.T, -7 * ref.T.astype(np.int64)),
                 (2.5 * m, 2.5 * ref)]
        for q, (X, x) in enumerate(views):
            name = f"{type(m).__name__} view {q}"
            np.testing.assert_array_equal(to_np(X), x, err_msg=name)
            for k in (0, 1, -1, 3, -(n - 1), n - 1):
                np.testing.assert_array_equal(to_np(pc.diagonal(X, k)), np.diagonal(x, k), err_msg=f"{name} offset {k}")
            assert pc.sum(X) == x.sum(), name


def test_value_ranges_stay_remembered_with_the_result_cache_off():
    # The speed gate computes every result (the derived-value cache is off) but keeps the
    # operands' value ranges remembered, as they are by default (maintainer, 2026-12-04): the
    # integer dtype rule scans an operand once, not on every call (with the ranges dropped too,
    # ~40 int8 / int16 cells of the timing table paid the scan per call). With the cache off and
    # the ranges kept, a second integer addition reads the kept ranges and stores nothing new,
    # and no result is kept; with both off nothing is read or kept.
    native = pc._native
    a = pc.matrix(np.arange(12, dtype=np.int8).reshape(3, 4))
    b = pc.matrix(np.full((3, 4), 120, dtype=np.int8))
    try:
        native._set_derived_cache(False)
        native._keep_value_ranges(True)
        before = native._derived_cache_stats()
        first = to_np(a + b)
        scanned = native._derived_cache_stats()
        assert scanned[1] > before[1]  # the operands' ranges were measured and kept
        second = to_np(a + b)
        reread = native._derived_cache_stats()
        assert reread[1] == scanned[1] and reread[0] > scanned[0]  # read, not measured again
        assert pc.sum(a) == 66 and pc.sum(a) == 66
        assert native._derived_cache_stats()[1] == reread[1]  # a result is never kept
        native._keep_value_ranges(False)
        off = native._derived_cache_stats()
        third = to_np(a + b)
        assert native._derived_cache_stats() == off
    finally:
        native._set_derived_cache(True)
        native._keep_value_ranges(False)
    for got in (first, second, third):
        assert got.dtype == np.int16  # 131 does not fit int8: the ranges decided
        np.testing.assert_array_equal(got, np.arange(12).reshape(3, 4) + 120)


def test_every_comparison_operator_through_every_row_kernel():
    # The comparison kernels are compiled once per kind of right-hand side, the operator only in
    # their row functions, picked by the runtime operator (they were compiled once per operator:
    # 18 units). The atlas checks ==, < and >= against a scalar; here all six operators go
    # through each kernel (named by its trace) for pairs and scalars, plain and viewed, sizes
    # around the 64-bit words, against NumPy on the operands' own values.
    rng = np.random.default_rng(41)
    ops = (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge)
    seen = set()

    def check(x, y, what):
        vx = to_np(x) if not np.isscalar(x) else x
        vy = to_np(y) if not np.isscalar(y) else y
        for op in ops:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                native._debug_kernel_log_start()
                got = to_np(op(x, y))
                seen.update(native._debug_kernel_log_stop())
                want = op(vx, vy)
            np.testing.assert_array_equal(got, want, err_msg=f"{what} {op.__name__}")

    def filled(cls, n, dtype, lo=-3, hi=4):
        m = cls(n, dtype=dtype)
        native._debug_fill(m, rng.integers(lo, hi, (n, n)).astype(np.complex128))
        return m

    for n in (3, 64, 67, 130):
        for dtype in ("int8", "int32", "int64", "float32", "float64"):
            fl = dtype.startswith("float")
            a = rng.integers(-3, 4, (n, n + 2)).astype(dtype)
            b = rng.integers(-3, 4, (n, n + 2)).astype(dtype)
            if fl:
                a[0, 1], b[1, 1], a[0, 0], b[0, 0] = np.nan, np.nan, -0.0, 0.0
            A, B = pc.matrix(a), pc.matrix(b)
            scalars = [0, 2, -1, 1000, 2.5, float("nan"), 1 + 0j, 2**40]
            # Dense: in place, viewed, tiles (a transpose against a plain operand), broadcast rows.
            check(A, B, f"dense {dtype} {n}")
            check(A, pc.matrix(b[:1]), f"dense row {dtype} {n}")
            check(A, pc.matrix(b[:, :1]), f"dense column {dtype} {n}")
            check(A * 2, B * 3, f"dense scaled {dtype} {n}")
            check(pc.matrix(a[:, :n]).T, pc.matrix(b[:, :n]), f"dense T {dtype} {n}")
            check(A, pc.matrix(b.astype("complex64")), f"dense mixed {dtype} {n}")
            for k in scalars:
                check(A, k, f"dense {dtype} {n} k={k}")
                check(A * 2, k, f"dense scaled {dtype} {n} k={k}")
                check(A.T, k, f"dense T {dtype} {n} k={k}")
            # The symmetric family: pairs and scalars from the stored rows.
            for cls in (pc.SymmetricMatrix, pc.AntiSymmetricMatrix):
                S, U = filled(cls, n, dtype), filled(cls, n, dtype)
                check(S, U, f"{cls.__name__} {dtype} {n}")
                if fl:
                    check(S * 2.5, U * -0.5, f"{cls.__name__} scaled {dtype} {n}")
                for k in scalars:
                    check(S, k, f"{cls.__name__} {dtype} {n} k={k}")
                    check(S * 2, k, f"{cls.__name__} scaled {dtype} {n} k={k}")
                    check(S.T, k, f"{cls.__name__} T {dtype} {n} k={k}")
            # Triangles and diagonals: a structured result, or the dense fill.
            T1, T2 = filled(pc.TriangularMatrix, n, dtype), filled(pc.TriangularMatrix, n, dtype)
            D1, D2 = filled(pc.DiagonalMatrix, n, dtype), filled(pc.DiagonalMatrix, n, dtype)
            check(T1, T2, f"triangles {dtype} {n}")
            check(D1, D2, f"diagonals {dtype} {n}")
            for k in scalars:
                check(T1, k, f"triangle {dtype} {n} k={k}")
                check(T1 * 2, k, f"triangle scaled {dtype} {n} k={k}")
                check(D1, k, f"diagonal {dtype} {n} k={k}")
        # Complex operands: the view rule per element, and the general kernel.
        for dtype in ("complex64", "complex128"):
            z = (rng.integers(-2, 3, (n, n)) + 1j * rng.integers(-2, 3, (n, n))).astype(dtype)
            w = (rng.integers(-2, 3, (n, n)) + 1j * rng.integers(-2, 3, (n, n))).astype(dtype)
            Z, W = pc.matrix(z), pc.matrix(w)
            check(Z, W, f"complex {dtype} {n}")
            check(Z.conj(), W * 2, f"complex views {dtype} {n}")
            check(Z, pc.matrix(w.real.astype("int32")), f"complex with int {dtype} {n}")
            for k in (0, 1 - 1j, 2.5):
                check(Z, k, f"complex {dtype} {n} k={k}")
        # Bits: dense bool pairs and scalars, causal triangles, closures over them.
        p, q = rng.random((n, n + 2)) < 0.5, rng.random((n, n + 2)) < 0.5
        check(pc.matrix(p), pc.matrix(q), f"bool {n}")
        C, E = pc.causal_matrix(n, populate=True, seed=3), pc.causal_matrix(n, populate=True, seed=4)
        check(C, E, f"causal {n}")
        check(C.T, E.T, f"causal T {n}")
        check(C + C.T, E + E.T, f"closures {n}")
        for k in (0, 1, 2, 0.5, -1):
            check(pc.matrix(p), k, f"bool {n} k={k}")
            check(C, k, f"causal {n} k={k}")
            check((C + C.T) * 2.5, k, f"closure {n} k={k}")
            check(C - C.T, k, f"antisymmetric closure {n} k={k}")
    wanted = {"zip.eq", "zip.ne", "zip.lt", "zip.le", "zip.gt", "zip.ge"}
    assert wanted <= seen, sorted(wanted - seen)


def test_a_1d_ndarray_times_a_matrix_warns_like_every_other_spelling():
    """`ndarray @ M` for a 1-D array called the engine's vector-matrix product directly, past the
    binding helper the other spellings share: a float32 array with a float64 matrix gave float32
    (the documented under-promotion) without the PyCausetDTypeWarning that says so."""
    m = np.arange(6.0).reshape(2, 3)
    v32 = np.array([1.0, 2.0], dtype=np.float32)
    M = pc.matrix(m)
    for spell in (lambda: v32 @ M, lambda: pc.vector(v32) @ M, lambda: pc.matmul(v32, M)):
        with pytest.warns(pc.PyCausetDTypeWarning, match="float32"):
            r = spell()
        assert r.dtype == "float32" and r.shape == (3,)
        np.testing.assert_allclose(np.asarray(r), v32 @ m, rtol=1e-6)
    B = pc.matrix(np.array([[True, False], [True, True]]))
    r = np.array([True, True]) @ B
    np.testing.assert_array_equal(np.asarray(r), [2, 1])
    with warnings.catch_warnings():  # same dtypes: nothing to say
        warnings.simplefilter("error")
        r = np.array([1.0, 2.0]) @ M
    np.testing.assert_array_equal(np.asarray(r), np.array([1.0, 2.0]) @ m)


def test_hermitian_classes_default_to_complex128():
    # HermitianMatrix(n) and SkewHermitianMatrix(n) raised: the shared constructor's default
    # dtype was float64, which neither class has.
    for cls in (pc.HermitianMatrix, pc.SkewHermitianMatrix):
        m = cls(3)
        assert type(m) is cls and m.dtype == "complex_float64" and m.shape == (3, 3)
        assert not to_np(m).any()
    assert pc.SymmetricMatrix(3).dtype == "float64"  # the real classes keep float64
    assert pc.AntiSymmetricMatrix(3).dtype == "float64"


@pytest.mark.parametrize("shape", [(2, 3), (3, 2), (1, 4), (4, 1)])
@pytest.mark.parametrize("dtype", ["bool", "int32", "uint8", "float16", "float64", "complex_float64"])
def test_a_rectangular_identity_keeps_its_shape_under_scalar_operations(shape, dtype):
    # k * I, I / k, -I, astype and the comparisons of a rectangular IdentityMatrix gave a square
    # DiagonalMatrix of order `rows` (IdentityMatrix(2, 3) * 0.5 had shape (2, 2)): the scalar
    # kernel's diagonal branch built a DiagonalMatrix, which is always n x n.
    ident = pc.IdentityMatrix(*shape, dtype=dtype)
    eye = np.eye(*shape, dtype={"complex_float64": "complex128"}.get(dtype, dtype))
    cases = [
        ("I * 0.5", lambda m: m * 0.5), ("2 * I", lambda m: 2 * m), ("I * 1j", lambda m: m * 1j),
        ("I / 2", lambda m: m / 2), ("I / 3", lambda m: m / 3), ("I * 0", lambda m: m * 0),
        ("I + 1", lambda m: m + 1), ("I == 1", lambda m: m == 1), ("I < 1", lambda m: m < 1),
        ("float32", lambda m: m.astype("float32")), ("int64", lambda m: m.astype("int64")),
        ("bool", lambda m: m.astype("bool")),
    ]
    if dtype not in ("bool", "uint8"):  # (-bool raises as in NumPy; -uint8 widens where NumPy wraps)
        cases.append(("-I", lambda m: -m))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, f in cases:
            got, want = to_np(f(ident)), f(eye)
            assert got.shape == want.shape, (name, got.shape)
            np.testing.assert_allclose(got, want, err_msg=name)
    # A square identity still keeps the O(n) class.
    assert type(pc.IdentityMatrix(3, 3, dtype="int32") * 0.5) is pc.DiagonalMatrix


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex_float32", "complex_float64"])
def test_lu_of_matrices_that_need_row_exchanges_at_every_block_size(dtype):
    # The LU hands row exchanges of 4096 elements or more to ?laswp and does smaller ones
    # itself; both must give ?getrf's factorization. A matrix with a zero diagonal exchanges
    # rows in every column (the suite's dominant matrices never do).
    npdt = {"complex_float32": "complex64", "complex_float64": "complex128"}.get(dtype, dtype)
    rng = np.random.default_rng(7)
    tol = 2e-3 if "32" in dtype else 1e-9
    for shape in ((40, 40), (150, 150), (300, 300), (260, 140), (140, 260)):
        a = rng.standard_normal(shape)
        if npdt.startswith("complex"):
            a = a + 1j * rng.standard_normal(shape)
        a = a.astype(npdt)
        np.fill_diagonal(a, 0)
        m = pc.matrix(a)
        p, lo, up = pc.lu(m)
        np.testing.assert_allclose(to_np(p) @ to_np(lo) @ to_np(up), a, atol=tol * 10, err_msg=str(shape))
        # Partial pivoting by ?getrf's measure, |re| + |im|: no multiplier's modulus above sqrt(2).
        assert np.abs(to_np(lo)).max() <= (2 ** 0.5 if npdt.startswith("complex") else 1) + 1e-6
        if shape[0] == shape[1]:
            b = rng.standard_normal((shape[0], 3)).astype(npdt)
            want = np.linalg.solve(a.astype("complex128" if npdt.startswith("complex") else "float64"), b)
            np.testing.assert_allclose(to_np(pc.solve(m, pc.matrix(b))), want, rtol=tol * 50, atol=tol * 50)
            sign, logdet = pc.slogdet(m)
            wsign, wlogdet = np.linalg.slogdet(a.astype("complex128" if npdt.startswith("complex") else "float64"))
            np.testing.assert_allclose(logdet, wlogdet, rtol=tol)
            np.testing.assert_allclose(sign, wsign, atol=tol * 50)


@pytest.mark.parametrize("threads", [9, 12, 20])
def test_a_large_copy_on_several_threads_keeps_its_last_bytes(threads):
    # The threaded memcpy cut `bytes` into one slice a worker, each bytes / workers rounded up
    # to a cache line. When that quotient was already a multiple of 64 and the division had a
    # remainder, the last `bytes % workers` bytes were never copied: the last element of an
    # imported or copied matrix was 0 (1547 x 1547 float64 on 9 or more threads). Sizes chosen
    # so that it happens for this thread count.
    before = pc.get_num_threads()
    pc.set_num_threads(threads)
    try:
        per_worker = (2 << 20) + 64 * 5                # a multiple of 64, at least 2 MiB
        for dtype, extra in (("float64", 8), ("int64", 8), ("complex128", 16 if threads > 16 else 8)):
            item = np.dtype(dtype).itemsize
            if extra % item:
                continue
            n = (threads * per_worker + extra) // item
            a = np.arange(1, n + 1).astype(dtype)
            v = pc.vector(a)
            assert to_np(v)[-1] == a[-1] and np.array_equal(to_np(v), a)
            assert np.array_equal(to_np(v.copy()), a)
            m = pc.matrix(a.reshape(1, n))
            assert np.array_equal(to_np(m), a.reshape(1, n))
            assert np.array_equal(to_np(m.copy()), a.reshape(1, n))
    finally:
        pc.set_num_threads(before)


def test_det_beyond_double_range_is_not_nan():
    # The determinant was the running product of the LU pivots: a product that left double
    # range on the way gave nan (inf * 1e-200 * ...; any complex product with an infinite
    # part), where the determinant is finite or +-inf. NumPy: sign * exp(log|det|).
    a = np.diag([1e200, 1e200, 1e-200, 1e-200, 3.0])
    assert pc.det(pc.matrix(a)) == pytest.approx(3.0, rel=1e-12)
    assert pc.det(pc.matrix(a.astype(complex) * 1j)) == pytest.approx(3.0j, rel=1e-12)
    big = np.random.default_rng(0).standard_normal((400, 400))
    with np.errstate(all="ignore"):
        want = np.linalg.det(big)
    assert np.isinf(want) and pc.det(pc.matrix(big)) == want
    tiny = big * 1e-3
    assert pc.det(pc.matrix(tiny)) == 0.0 == np.linalg.det(tiny)
    c = big + 1j * np.random.default_rng(1).standard_normal((400, 400))
    got = complex(pc.det(pc.matrix(c)))
    assert not np.isnan(got.real) and not np.isnan(got.imag) and np.isinf(abs(got))
    assert pc.det(pc.matrix(np.zeros((3, 3)))) == 0.0
    assert np.isnan(pc.det(pc.matrix(np.array([[np.nan, 1.0], [2.0, 3.0]]))))


def test_poset_refuses_pairs_it_cannot_represent():
    # poset() dropped every pair with i >= j or an index out of range without a word:
    # poset([(2, 1), (1, 0)]) was three unrelated elements, a cycle was accepted.
    import pycauset.synthetic as synthetic

    assert to_np(synthetic.poset([(0, 1), (1, 2)]).C).astype(int).tolist() == [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
    assert synthetic.poset([], n=3).n == 3
    for bad in ([(2, 1), (1, 0)], [(0, 1), (1, 0)], [(0, 0)]):
        with pytest.raises(ValueError, match="i >= j"):
            synthetic.poset(bad)
    with pytest.raises(ValueError, match="outside"):
        synthetic.poset([(0, 5)], n=3)
    with pytest.raises(ValueError, match="outside"):
        synthetic.poset([(-1, 2)])


def test_dimension_estimate_never_returns_a_search_bound():
    # The bisection returned dmin or dmax when the relation fraction had no root between
    # them: 8.0 for a set with no relations, 3.0 for a 2D sprinkle searched from dmin = 3.
    import pycauset.synthetic as synthetic

    cs = pc.causet(n=800, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=3)
    assert cs.myrheim_meyer_dimension() == pytest.approx(2.0, abs=0.2)
    assert cs.myrheim_meyer_dimension(dmin=1.5, dmax=2.5) == pytest.approx(cs.myrheim_meyer_dimension(), abs=1e-9)
    with pytest.raises(ValueError, match="no dimension between"):
        cs.myrheim_meyer_dimension(dmin=3)
    with pytest.raises(ValueError, match="dmin < dmax"):
        cs.myrheim_meyer_dimension(dmin=5, dmax=2)
    with pytest.raises(ValueError, match="no dimension between"):
        synthetic.antichain(10).myrheim_meyer_dimension()
    assert synthetic.chain(10).myrheim_meyer_dimension() == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError, match="fewer than two"):
        synthetic.chain(1).myrheim_meyer_dimension()


@pytest.mark.parametrize("cols", [1, 7, 63, 64, 65, 129, 511, 512, 513, 600])
def test_bit_matrix_padding_stays_zero_after_not_and_fill(cols):
    # A bit row is padded to 64 bytes. ~A and fill(True) cleared the padding only in the row's
    # last word, so every earlier padding bit was set, and a kernel that counts whole words
    # counted them: (~A) @ (~A).T of a 2 x 7 matrix of zeros was 455 where 7 is right.
    rng = np.random.default_rng(cols)
    z = rng.random((5, cols)) < 0.4
    n = ~pc.matrix(z)
    ref = (~z).astype(np.int64)
    assert np.array_equal(to_np(n @ n.T).astype(np.int64), ref @ ref.T)
    assert np.array_equal(to_np(n.T @ n).astype(np.int64), ref.T @ ref)
    assert int(pc.sum(n)) == int(ref.sum())
    for name, np_fn in (("bitwise_nand", lambda a, b: ~(a & b)), ("bitwise_nor", lambda a, b: ~(a | b)),
                        ("bitwise_xnor", lambda a, b: ~(a ^ b))):
        m = getattr(pc, name)(pc.matrix(z), pc.matrix(z.copy()))
        r = np_fn(z, z).astype(np.int64)
        assert np.array_equal(to_np(m @ m.T).astype(np.int64), r @ r.T), name
    ones = pc.ones((5, cols), dtype="bool")
    assert np.array_equal(to_np(ones @ ones.T).astype(np.int64), np.full((5, 5), cols))
    full = pc.matrix(z)
    full.fill(True)
    assert np.array_equal(to_np(full @ full.T).astype(np.int64), np.full((5, 5), cols))


def test_not_of_a_causal_matrix_times_its_transpose():
    cs = pc.causet(n=300, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=4)
    c = to_np(cs.C).astype(bool)
    n = ~cs.C
    ref = (~c).astype(np.int64)
    assert np.array_equal(to_np(n @ n.T).astype(np.int64), ref @ ref.T)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("n", [31, 32, 64, 1000, 20000])
def test_single_precision_norm_is_computed_in_double(dtype, n):
    # The norm of float32 / complex64 storage summed its squares with BLAS dsdot, whose
    # OpenBLAS kernel multiplies 32 values at a time in single precision: from 32 elements
    # the norm of (3e19, 4e19, 0, ...) was inf, and of n values of 1e-25 zero or a fraction
    # of the right one.
    big = np.zeros(n, dtype)
    big[0], big[1] = 3e19, 4e19
    assert pc.norm(pc.vector(big)) == pytest.approx(5e19, rel=1e-6)
    tiny = np.full(n, 1e-25, dtype)
    want = np.linalg.norm(tiny.astype(np.complex128))
    assert pc.norm(pc.vector(tiny)) == pytest.approx(want, rel=1e-6)
    assert pc.norm(pc.matrix(tiny.reshape(1, n))) == pytest.approx(want, rel=1e-6)


def test_slice_assignment_from_a_list_keeps_large_uint64_values():
    # v[:] = [2**64 - 1, 2**63 + 5, 7] went through np.asarray(list), which is float64 for such
    # a list: the uint64 vector stored 2**63 twice, without a word.
    want = [2**64 - 1, 2**63 + 5, 7]
    v = pc.vector(np.zeros(3, np.uint64))
    v[:] = want
    assert [int(x) for x in to_np(v)] == want
    v = pc.vector(np.zeros(5, np.uint64))
    v[1:4] = tuple(want)
    assert [int(x) for x in to_np(v)] == [0] + want + [0]
    w = pc.vector(np.zeros(3, np.int64))
    w[:] = [2**62 + 1, -(2**63), 3]
    assert [int(x) for x in to_np(w)] == [2**62 + 1, -(2**63), 3]
    m = pc.matrix(np.zeros((2, 3), np.uint64))
    m[0, :] = want
    assert [int(x) for x in to_np(m)[0]] == want
    f = pc.vector(np.zeros(3))
    f[:] = [1.5, 2, True]
    assert to_np(f).tolist() == [1.5, 2.0, 1.0]


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64"])
def test_antisymmetric_refuses_the_value_without_a_negative(dtype):
    # The most negative integer has no negative in its dtype. An antisymmetric matrix stored
    # it, and the mirrored element was -128 in an export, +128 in A - 1 and absent from max().
    low = int(np.iinfo(dtype).min)
    a = pc.AntiSymmetricMatrix(3, dtype=dtype)
    with pytest.raises(OverflowError):
        a[0, 1] = low
    with pytest.raises(OverflowError):
        a[2, 0] = low
    a[0, 1] = low + 1
    assert to_np(a)[1, 0] == -(low + 1) and to_np(a)[0, 1] == low + 1


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_hermitian_accepts_a_diagonal_real_within_rounding(dtype):
    # pc.hermitian(G @ G.conj().T) raised "Diagonal of a Hermitian matrix must be real": the
    # product's diagonal has imaginary parts of rounding size, the off-diagonal check had a
    # tolerance and the diagonal none.
    rng = np.random.default_rng(1)
    g = (rng.standard_normal((40, 40)) + 1j * rng.standard_normal((40, 40))).astype(dtype)
    h = g @ g.conj().T
    h[3, 3] += 1e-6j * abs(h[3, 3])  # within the default rtol
    m = pc.hermitian(h)
    assert type(m).__name__ == "HermitianMatrix"
    got = to_np(m)
    assert np.all(got.diagonal().imag == 0)
    want = np.triu(h, 1) + np.triu(h, 1).conj().T + np.diag(h.diagonal().real)
    np.testing.assert_array_equal(got, want.astype(dtype))
    bad = h.copy()
    bad[5, 5] += 1j * abs(bad[5, 5])
    with pytest.raises(ValueError, match="not Hermitian"):
        pc.hermitian(bad)
    s = pc._native._pack_as(pc.matrix(1j * h), "skew_hermitian") if hasattr(pc._native, "_pack_as") else None
    assert s is None or np.all(to_np(s).diagonal().real == 0)


def test_causal_set_arguments_are_checked_in_words():
    # n = 2.5 was 2, n = "10" was 10, a density next to n was ignored, and a negative n or seed
    # printed the binding's "incompatible function arguments"; past(50.7) was past(50) and
    # is_chain([500]) on 100 elements was True.
    for bad in (2.5, "10", None.__class__):
        with pytest.raises(TypeError, match="n must be an integer"):
            pc.causet(n=bad, seed=1)
    with pytest.raises(ValueError, match="negative"):
        pc.causet(n=-5, seed=1)
    with pytest.raises(ValueError, match="not both"):
        pc.causet(n=10, density=5.0, seed=1)
    for bad in (-1.0, 0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="density"):
            pc.causet(density=bad, seed=1)
    for bad in (-1, 2**70):
        with pytest.raises(ValueError, match="seed"):
            pc.causet(n=10, seed=bad)
    with pytest.raises(TypeError, match="spacetime"):
        pc.causet(n=10, spacetime=4, seed=1)
    with pytest.raises(ValueError, match="does not match n"):
        pc.CausalSet(5, matrix=np.zeros((4, 4), bool))
    cs = pc.causet(n=np.int64(100), seed=1)
    assert cs.n == 100
    assert np.array_equal(cs.past(-1), cs.past(99))
    for call in (lambda: cs.past(50.7), lambda: cs.future("3")):
        with pytest.raises(TypeError, match="integer index"):
            call()
    for call in (lambda: cs.past(100), lambda: cs.is_chain([500]), lambda: cs.is_antichain([0, 600]),
                 lambda: cs.interval(0, 100)):
        with pytest.raises(IndexError, match="out of range"):
            call()
    assert pc.causet(n=0, seed=1).n == 0


def test_a_causal_set_tells_its_seed():
    # The guide said a CausalSet holds its seed; there was no way to read it, so a sprinkle
    # made without a seed could not be made again.
    c = pc.causet(n=200, spacetime=pc.spacetime.MinkowskiDiamond(2))
    again = pc.causet(n=200, spacetime=c.spacetime, seed=c.seed)
    assert np.array_equal(to_np(c.C), to_np(again.C)) and f"seed={c.seed}" in repr(c)
    assert pc.causet(n=10, seed=7).seed == 7
    named = pc.causet(n=50, seed="run A")
    assert np.array_equal(to_np(named.C), to_np(pc.causet(n=50, seed=named.seed).C))
    import pycauset.synthetic as synthetic

    assert synthetic.chain(5).seed is None and "seed" not in repr(synthetic.chain(5))


@pytest.mark.parametrize("other", [(3, 1), (1, 4), (3, 4), "vector", "triangular"])
def test_bool_times_bool_with_broadcasting(other):
    # bool * bool of different shapes raised "CpuSolver::mul: no element-wise kernel for bool"
    # (equal dense shapes take the AND of the packed words).
    rng = np.random.default_rng(2)
    a = rng.random((3, 4)) < 0.6
    A = pc.matrix(a)
    if other == "vector":
        b = rng.random(4) < 0.6
        B = pc.vector(b)
    elif other == "triangular":
        a = rng.random((4, 4)) < 0.6
        A = pc.matrix(a)
        b = np.triu(rng.random((4, 4)) < 0.6, 1)
        B = pc.causal_matrix(b)
    else:
        b = rng.random(other) < 0.6
        B = pc.matrix(b)
    got = A * B
    assert str(got.dtype) == "bool"
    assert np.array_equal(to_np(got), a & b)
    assert np.array_equal(to_np(B * A), a & b)


@pytest.mark.parametrize("dtype", ["int8", "int16", "uint8", "int32"])
@pytest.mark.parametrize("shape", [(2, 3), (70, 300), (5, 5)])
def test_bit_matrix_times_integer_vector_widens(dtype, shape):
    # ones((2, 3), bool) @ int8 [100, 100, 100] raised "Integer matmul overflow": the bit rule
    # computed in the vector's dtype (a (3, 1) matrix in the vector's place gave int16 300).
    rows, cols = shape
    a = np.ones(shape, bool)
    top = int(np.iinfo(dtype).max) - 3
    v = np.full(cols, top, dtype)
    got = pc.matrix(a) @ pc.vector(v)
    assert [int(x) for x in to_np(got)] == [cols * top] * rows
    if rows == cols:
        t = pc.causal_matrix(np.triu(a, 1))
        want = np.triu(a, 1).astype(object) @ v.astype(object)
        assert [int(x) for x in to_np(t @ pc.vector(v))] == [int(x) for x in want]


def test_mean_of_nothing_and_of_large_integers():
    # mean() of an empty matrix raised ZeroDivisionError (NumPy: nan); mean(axis) of int64
    # values whose column sums pass 64 bits raised OverflowError (NumPy: float64).
    assert np.isnan(pc.zeros((0, 0)).mean()) and np.isnan(pc.zeros((0, 3)).mean())
    assert np.isnan(pc.vector(np.zeros(0)).mean())
    a = np.full((4, 3), 2**62, np.int64)
    m = pc.matrix(a)
    assert m.mean() == 2.0**62
    for axis in (0, 1):
        np.testing.assert_allclose(to_np(m.mean(axis=axis)), a.astype(np.float64).mean(axis=axis))
    u = np.full((3, 2), 2**64 - 1, np.uint64)
    np.testing.assert_allclose(to_np(pc.matrix(u).mean(axis=0)), u.astype(np.float64).mean(axis=0))


def test_half_precision_mixed_with_a_wider_float_widens():
    # float16 with float32 was float16 (three digits, inf from 65,504; maintainer 2026-12-05:
    # follow NumPy). float32 with float64 stays float32.
    h = np.full((3, 3), 1.0009765625, np.float16)
    w = np.full((3, 3), 70000.0, np.float32)
    got = pc.matrix(h) + pc.matrix(w)
    assert got.dtype == "float32" and np.array_equal(to_np(got), h + w)
    assert (pc.matrix(h) + np.float32(1)).dtype == "float32"
    assert (pc.matrix(h) * pc.matrix(np.ones((3, 3)))).dtype == "float64"
    assert (pc.vector(h[0]) + pc.vector(w[0])).dtype == "float32"
    ch = pc.matrix(h.astype(np.complex64)).astype("complex_float16")
    assert (ch + pc.matrix(np.ones((3, 3), np.complex128))).dtype == "complex_float64"
    assert (ch + pc.matrix(np.ones((3, 3), np.float32))).dtype == "complex_float32"
    assert (pc.matrix(np.ones((3, 3), np.float32)) + pc.matrix(np.ones((3, 3)))).dtype == "float32"
    assert (pc.matrix(h) * 1.5).dtype == "float16"  # a Python float stays weak




def test_block_integer_results_do_not_wrap():
    # A block result's dtype was resolved from the operands' dtypes before evaluation and the
    # result was exported and cast as an operand in it, while the engine widens an integer
    # result by its values (DType System §5.1): int8 blocks of 100 exported B + B as -56, B * 3
    # as 44, B @ B as 64; -U of uint8 200 as 56; the 9th power of a block chain(100) was wrong
    # in its elements too (the 8th, evaluated in int64, went into the next product as int32).
    b = pc.matrix(np.full((2, 2), 100, np.int8))
    B = pc.matrix(((b, b), (b, b)))
    for got, want in ((B + B, 200), (B * B, 10000), (B * 3, 300), (B @ B, 40000), (-(B + B), -200)):
        out = to_np(got)
        assert (out == want).all() and got[3, 3] == want
        assert out.dtype == np.dtype(got.dtype)  # evaluated: the grid reports its blocks' dtype
    U = pc.matrix(((pc.matrix(np.full((2, 2), 200, np.uint8)),),))
    assert (to_np(-U) == -200).all() and (to_np(U + U) == 400).all()
    c = np.triu(np.ones((100, 100), bool), 1)
    BC = pc.matrix(((pc.causal_matrix(c),),))
    X = BC
    for _ in range(8):
        X = X @ BC
    want = np.linalg.matrix_power(c.astype(np.int64), 9)  # largest entry 157,366,449,604
    assert np.array_equal(to_np(X), want) and X[0, 99] == want[0, 99]
    # Float leaves are still cast to the grid's dtype: a float32 leaf beside an int32 one (a
    # float64 grid) computes in float64 (skipping that cast made the result float32: 2**31 + 2
    # exported as 2**31).
    f, i = np.ones((2, 2), np.float32), np.full((2, 2), 2**30 + 1, np.int32)
    F = pc.matrix(((pc.matrix(f), pc.matrix(i)),))
    assert np.array_equal(to_np(F + F), 2 * np.hstack([f.astype(np.float64), i.astype(np.float64)]))


def test_structured_constructors_read_the_mirrored_half_of_a_structured_input():
    # pc.symmetric / antisymmetric / hermitian compared a structured input with its transpose
    # read through the transposed flag, which the symmetric family and C +- C.T do not read
    # (their transpose is a factor and a conjugation): the mirrored half was read as a copy of
    # the stored half. pc.symmetric(0.5 * (C - C.T)) returned a SymmetricMatrix;
    # pc.hermitian(0.5j * (C - C.T)) and pc.antisymmetric(C - C.T) were refused.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = pc.causet(n=5, seed=1).C
        d = c - c.T
        big = pc.causet(n=400, seed=2).C  # more rows than one block of the check
        k = np.array([[0.0, 2.0, -1.0], [-2.0, 0.0, 3.0], [1.0, -3.0, 0.0]])
        h = np.array([[1.0, 2 + 1j], [2 - 1j, 3.0]])
        s = np.array([[1.0, 2.0], [2.0, 3.0]])
        inputs = [d, 0.5 * d, 0.5j * d, c + c.T, pc.materialize(d), big - big.T, big + big.T,
                  pc.antisymmetric(k), pc.antisymmetric(k).T, pc.hermitian(h), pc.hermitian(h).T,
                  pc.hermitian(h).conj(), pc.symmetric(s), pc.symmetric(s.astype(np.complex128)) * 1j]
        for x in inputs:
            v = to_np(x)  # small integers, halves and imaginary units: NumPy's checks are exact
            for f, holds, cls in ((pc.symmetric, np.array_equal(v, v.T), pc.SymmetricMatrix),
                                  (pc.antisymmetric, np.array_equal(v, -v.T), pc.AntiSymmetricMatrix),
                                  (pc.hermitian, np.array_equal(v, v.conj().T), pc.HermitianMatrix)):
                if not holds:
                    with pytest.raises(ValueError):
                        f(x)
                    continue
                got = f(x)
                assert type(got) is cls, (f.__name__, x)
                assert f is pc.hermitian or got.dtype == x.dtype, (f.__name__, x)
                np.testing.assert_array_equal(to_np(got), v)
    with pytest.raises(ValueError, match="not symmetric"):
        pc.symmetric(0.5 * d)




def test_rows_columns_and_slices_of_scaled_structured_views_read_structural_zeros_as_zero():
    # Rows, columns, slices, fancy indexing and iteration of a structured matrix under an inf or
    # nan factor read its structural zeros as nan (the stored 0 times the factor) where export
    # and M[i, j] give 0, and an antisymmetric view's diagonal as -0.0 under a negative factor
    # where they give +0.0; a principal window of an antisymmetric view under inf or nan raised
    # (its nan diagonal refused). Expected: NumPy's m * f where the class stores the element, a
    # structural zero 0 times the factor's sign (ViewValue.hpp's structural_zero), and +0.0 on
    # an antisymmetric diagonal.
    n = 4
    D = pc.DiagonalMatrix(n, dtype="float64")
    Dc = pc.DiagonalMatrix(n, dtype="complex128")
    T = pc.TriangularMatrix(n, dtype="float32", has_diagonal=True)
    A = pc.AntiSymmetricMatrix(n, dtype="float64")
    for i in range(n):
        D[i, i] = i + 1.0
        Dc[i, i] = complex(i + 1, 1)
        for j in range(i, n):
            T[i, j] = 1.0 + j
            if j > i:
                A[i, j] = 1.0 + i
    eye = np.eye(n, dtype=bool)
    upper = np.triu(np.ones((n, n), dtype=bool))
    cases = [(D, eye), (Dc, eye), (T, upper), (T.T, upper.T), (A, ~eye), (pc.identity(n), eye)]

    def same(x, y):  # the same values, nan where nan, the sign of a real zero included
        x, y = np.asarray(x), np.asarray(y)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(np.signbit(x.real), np.signbit(y.real))

    for M, stored in cases:
        m = to_np(M)
        for f in (np.inf, -np.inf, np.nan, -2.0):
            g = f if np.isfinite(f) else np.copysign(1.0, f)
            with np.errstate(invalid="ignore"):
                want = np.where(stored, m * f, m * g)
            if M is A:
                np.fill_diagonal(want, 0.0)
            X = M * f
            same(to_np(X), want)
            same(np.array([[X[i, j] for j in range(n)] for i in range(n)], dtype=want.dtype), want)
            same(np.array([to_np(X[i]) for i in range(n)]), want)
            same(np.array([to_np(r) for r in X]), want)  # iteration: the rows
            same(np.array([to_np(X[:, j]) for j in range(n)]).T, want)
            same(to_np(X[0:2, 0:3]), want[0:2, 0:3])
            same(to_np(X[[0, 2], [1, 2]]), want[[0, 2], [1, 2]])
            # Principal windows keep the class; a computed structured result's zeros are +0.0.
            np.testing.assert_array_equal(to_np(X[1:3, 1:3]), want[1:3, 1:3])
            np.testing.assert_array_equal(to_np(X[::2, ::2]), want[::2, ::2])




def test_a_scaled_causal_matrix_reads_its_empty_triangle_as_zero_under_an_infinite_factor():
    # A lazily scaled causal matrix (0.5 * C, a view over C's bits) times inf or nan read nan at
    # M[i, j] of its empty triangle and diagonal (the stored 0 times the factor) where export
    # gives 0, the structural zero of every triangle (ViewValue.hpp's structural_zero).
    n = 6
    C = pc.causet(n, seed=3).C
    c = to_np(C).astype(np.float64)
    strict = np.triu(np.ones((n, n), dtype=bool), 1)
    for M, m, stored in ((0.5 * C, 0.5 * c, strict), ((0.5 * C).T, (0.5 * c).T, strict.T)):
        for f in (np.inf, -np.inf, np.nan):
            with np.errstate(invalid="ignore"):
                want = np.where(stored, m * f, m * np.copysign(1.0, f))
            X = M * f
            for got in (to_np(X), np.array([[X[i, j] for j in range(n)] for i in range(n)])):
                np.testing.assert_array_equal(got, want)
                np.testing.assert_array_equal(np.signbit(got), np.signbit(want))




def test_a_refused_write_into_a_scaled_view_leaves_the_view_unchanged():
    # A write into a view folds the view's factor into the storage first. The factor was
    # cleared before the values were rewritten, so a viewed value the class refuses (a
    # Hermitian view's diagonal (inf + 0j) * -2 = -inf + nan j; a skew-Hermitian one's under an
    # inf factor) raised half way and the view had lost its factor: its values changed though
    # the write failed. Every value is now checked before the first is written.
    H = pc.HermitianMatrix(2)
    H[:, :] = np.array([[np.inf, 2 + 1j], [2 - 1j, 3]])
    H2 = pc.HermitianMatrix(2)
    H2[:, :] = np.array([[1, 2 + 1j], [2 - 1j, 3]])
    K = pc.SkewHermitianMatrix(2)
    K[0, 1] = 1 + 1j
    K[0, 0] = 1j
    # The fold reads a Hermitian (skew-Hermitian) diagonal as the view does (real: -inf + 0j, not
    # the complex product's -inf + nan j), so these views are values the class holds and the
    # write goes through (VERIFY 287).
    for V, value, mirror in ((-2.0 * H, 1 + 1j, 1 - 1j), (H2 * np.inf, 1 + 1j, 1 - 1j), (K * np.inf, 5.0, -5.0)):
        with np.errstate(all="ignore"):
            want = to_np(V).copy()
        V[0, 1] = value
        want[0, 1], want[1, 0] = value, mirror
        np.testing.assert_array_equal(to_np(V), want)
    # A view the class can hold is folded and written as before.
    V = -2.0 * H2
    V[0, 1] = 1 + 1j
    np.testing.assert_array_equal(to_np(V), [[-2, 1 + 1j], [1 - 1j, -6]])




@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_antisymmetric_times_symmetric_of_two_dtypes_keeps_a_zero_diagonal():
    # A * S (antisymmetric times symmetric) is antisymmetric, its diagonal a structural zero.
    # With two different float or complex dtypes and inf or nan on S's diagonal it raised
    # "Diagonal of an antisymmetric matrix must be zero" (0 * inf = nan written through set());
    # one dtype gave the zero.
    pairs = (("float32", "float64"), ("float64", "float32"), ("float16", "float64"), ("float64", "float64"),
             ("complex64", "complex128"), ("float64", "complex128"), ("complex128", "complex128"))
    for adt, sdt in pairs:
        for d in (np.inf, np.nan):
            A = pc.AntiSymmetricMatrix(3, dtype=adt)
            A[0, 1] = 1.0
            A[1, 2] = -2.0
            S = pc.SymmetricMatrix(3, dtype=sdt)
            S[0, 0] = d
            S[0, 1] = 2.0
            S[1, 2] = 0.5
            S[2, 2] = 3.0
            with np.errstate(invalid="ignore"):
                want = to_np(A).astype(np.complex128) * to_np(S).astype(np.complex128)
            np.fill_diagonal(want, 0.0)
            for R in (A * S, S * A):
                assert isinstance(R, pc.AntiSymmetricMatrix), (adt, sdt)
                np.testing.assert_array_equal(to_np(R).astype(np.complex128), want, err_msg=f"{adt} {sdt} {d}")


def test_matrix_power_exact_when_only_an_intermediate_power_passes_64_bits():
    # matrix_power squared through matmul, whose exact integer products raised OverflowError when
    # an intermediate power passed 64 bits although the result fits: C^32 of a 70-element chain
    # holds binom(68, 31) ~ 2.8e19 at its corner, while C^68 is at most 68 and C^70 is zero.
    import math

    from pycauset import synthetic

    n = 70

    def chain_power(k):  # exact: the chains of k steps from i to j in a total order
        return np.array([[math.comb(j - i - 1, k - 1) if j - i >= k else 0 for j in range(n)]
                         for i in range(n)], dtype=object)

    C = synthetic.chain(n).C
    for k in (42, 48, 60, 68, 69, 70, 100):
        P = pc.matrix_power(C, k)
        assert isinstance(P, pc.TriangularMatrix)
        np.testing.assert_array_equal(to_np(P).astype(object), chain_power(k))
    P = pc.matrix_power(C, 29)  # binom(68, 28) ~ 1.0e19 passes int64: uint64 (VERIFY 58)
    assert P.dtype == "uint64"
    np.testing.assert_array_equal(to_np(P).astype(object), chain_power(29))
    with pytest.raises(OverflowError):
        pc.matrix_power(C, 32)  # binom(68, 31) ~ 2.8e19 passes uint64
    U = pc.matrix(np.triu(np.ones((n, n), np.uint8), 1))  # unsigned: uint64 holds up to 2^64 - 1
    P = pc.matrix_power(U, 40)  # binom(68, 39) ~ 1.4e19
    assert P.dtype == "uint64"
    np.testing.assert_array_equal(to_np(P).astype(object), chain_power(40))
    # A dense non-negative matrix that is not nilpotent, past the bound: exact against object ints.
    rng = np.random.default_rng(0)
    A = np.triu(rng.integers(0, 3, size=(12, 12)), 1) + np.eye(12, dtype=np.int64)
    exact = np.linalg.matrix_power(A.astype(object), 20)
    np.testing.assert_array_equal(to_np(pc.matrix_power(pc.matrix(A), 20)).astype(object), exact)


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
@pytest.mark.parametrize("vdt", [np.int32, np.int64, np.uint32, np.float64])
def test_half_structured_matrix_times_a_wide_vector_is_computed_in_double(dt, vdt):
    # A float16 / complex_float16 structured matrix @ a float64 or 32 / 64-bit integer vector is
    # float64 / complex128 (NumPy's dtype), but the half kernel read the vector in single
    # precision: 2**24 + 1 came out 2**24 (the dense class was right).
    big = 2**24 + 1
    x = pc.vector(np.array([3, big], vdt))
    S = pc.SymmetricMatrix(2, dtype=dt)
    S[0, 1] = 1.0
    T = pc.TriangularMatrix(2, dtype=dt)
    T[0, 1] = 1.0
    assert to_np(S @ x).tolist() == [big, 3]
    assert to_np(x @ S).tolist() == [big, 3]
    assert to_np(T @ x).tolist() == [big, 0]
    assert to_np(x @ T).tolist() == [0, 3]
    assert (S @ pc.vector(np.array([3, 100], np.int8))).dtype == dt  # a half result keeps the half kernel


def test_complex_order_with_a_nan_imaginary_part_is_numpys():
    # <, <=, >, >= of complex values with a nan imaginary part: the real parts decided
    # ((1 + nan j) < 2 was True); NumPy lets them decide only when neither imaginary part is nan.
    n = np.array([complex(np.inf, np.nan), complex(1, np.nan), complex(-5, np.nan), complex(2, np.nan), 3 + 0j, 2 + 1j])
    o = np.array([2, complex(2, np.nan), 1 + 0j, complex(2, np.nan), complex(1, np.nan), 2 + 0j])
    with np.errstate(invalid="ignore"):
        for op in (operator.lt, operator.le, operator.gt, operator.ge):
            assert to_np(op(pc.vector(n), 2)).tolist() == op(n, 2).tolist()
            assert to_np(op(pc.vector(n), pc.vector(o))).tolist() == op(n, o).tolist()
            a, b = n.reshape(2, 3), o.reshape(2, 3)
            assert to_np(op(pc.matrix(a), pc.matrix(b))).tolist() == op(a, b).tolist()
            c64 = a.astype(np.complex64)
            assert to_np(op(pc.matrix(c64), 2)).tolist() == op(c64, 2).tolist()


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "int64"])
def test_antisymmetric_constructor_refuses_the_value_without_a_negative(dtype):
    # pc.antisymmetric(array) stored the dtype's most negative value (NumPy's wrapping -A finds
    # [[0, -128], [-128, 0]] antisymmetric in int8), which an element write refuses: the
    # mirrored element read -128 in an export and +128 in A - 1.
    low = np.iinfo(dtype).min
    a = np.array([[0, 1, low], [-1, 0, 2], [low, -2, 0]], dtype=dtype)
    for x in (a, pc.matrix(a)):
        with pytest.raises(OverflowError):
            pc.antisymmetric(x)
    b = a.copy()
    b[0, 2], b[2, 0] = low + 1, -(low + 1)
    np.testing.assert_array_equal(to_np(pc.antisymmetric(b)), b)


def test_written_lazy_views_of_a_causal_matrix_compare_and_combine():
    # A write into a lazy view over causal bits (K = 3 * C; K[0, 1] = 5) makes it a packed copy;
    # the tile reader still called it bulk-readable by its class, so comparisons, any / all(axis)
    # and bitwise operations with it raised "a bulk-readable operand could not be read".
    C = pc.causal_matrix(np.triu(np.ones((4, 4), bool), 1))
    for make in (lambda: 3 * C, lambda: 2.5 * C, lambda: C + C.T, lambda: C - C.T,
                 lambda: C + pc.identity(4, dtype="int8")):
        K = make()
        K[0, 1] = 5
        a = to_np(K)
        assert to_np(K < 4).tolist() == (a < 4).tolist()
        assert to_np(K == 3).tolist() == (a == 3).tolist()
        assert to_np(K.any(axis=0)).tolist() == a.any(axis=0).tolist()
        assert to_np(K.all(axis=1)).tolist() == a.all(axis=1).tolist()
        if a.dtype.kind == "i":
            assert to_np(K | 1).tolist() == (a | 1).tolist()
            assert to_np(K & K).tolist() == (a & a).tolist()


@pytest.mark.parametrize("f", [np.inf, -np.inf, np.nan])
def test_real_matrix_times_inf_sums_along_an_axis_and_multiplies_a_vector(f):
    # M * inf is a view with the factor inf; composed with the vector's factor 1 as complex numbers
    # ((inf + 0j) * (1 + 0j) = inf + nan j) the matrix-vector product refused it as "a complex
    # factor on real storage": sum(axis), mean(axis) and M @ x raised. As a BLAS alpha it would
    # give inf where NumPy has nan (a zero element: 0 * inf).
    for a in (np.arange(1.0, 7.0).reshape(2, 3), np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 0.0]])):
        V = pc.matrix(a) * f
        with np.errstate(invalid="ignore"):
            want = a * f
            np.testing.assert_array_equal(to_np(V.sum(axis=1)), want.sum(axis=1))
            np.testing.assert_array_equal(to_np(V.sum(axis=0)), want.sum(axis=0))
            np.testing.assert_array_equal(to_np(V.mean(axis=0)), want.mean(axis=0))
            np.testing.assert_array_equal(to_np(V @ pc.vector(np.ones(3))), want @ np.ones(3))
            np.testing.assert_array_equal(to_np(pc.vector(np.ones(2)) @ V), np.ones(2) @ want)
            x = np.array([1.0, 0.0, 2.0])
            np.testing.assert_array_equal(to_np(pc.matrix(a) @ (pc.vector(x) * f)), a @ (x * f))


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_half_precision_slices_take_arrays_and_matrices_of_other_dtypes(dt):
    # pybind11 has no NumPy type for the half elements: every ndarray (and every matrix of another
    # dtype, which goes through one) assigned into a slice of a float16 / complex_float16 matrix
    # raised "NumPy type info missing for struct pycauset::float16_t".
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = pc.zeros((2, 3), dtype=dt)
        M[:, :] = np.arange(6, dtype=np.float32).reshape(2, 3) + 0.5
        M[1] = np.array([1.25, -2.5, 65504.0])
        M[0, 1:] = pc.matrix(np.array([[7.0, 8.0]]))
        M[:, 0] = np.array([3, 4], np.int64)
        want = np.arange(6, dtype=np.float64).reshape(2, 3) + 0.5
        want[1] = [1.25, -2.5, 65504.0]
        want[0, 1:] = [7.0, 8.0]
        want[:, 0] = [3, 4]
        assert to_np(M).tolist() == want.tolist()
        if dt == "float16":
            M[0, :] = np.array([0.1, 0.2, 0.3])  # NumPy's rounding to half
            assert to_np(M)[0].tolist() == np.array([0.1, 0.2, 0.3]).astype(np.float16).tolist()
        else:
            M[0, :] = np.array([1 + 2j, 0.5j, -3])
            assert to_np(M)[0].tolist() == [1 + 2j, 0.5j, -3]


@pytest.mark.parametrize("dt, k, op, want", [
    (np.int16, -2147483649, operator.add, "int64"),
    (bool, -65536, operator.add, "int32"),
    (bool, 65536, operator.sub, "int32"),
    (bool, 256, lambda a, k: k + a, "int16"),
])
def test_an_empty_integer_operand_with_an_int_outside_its_dtype(dt, k, op, want):
    # The value bounds widen the result to the smallest dtype holding 0 op k (a Python int outside
    # the operand's dtype); for an empty operand the widening read its extremes, and the extremes
    # of nothing raised "zero-size array to reduction operation maximum which has no identity".
    for shape in ((0,), (0, 3)):
        e = op(pc.asarray(np.zeros(shape, dt)), k)
        assert to_np(e).shape == shape and str(e.dtype) == want
        assert str(op(pc.asarray(np.zeros((1,) + shape[1:], dt)), k).dtype) == want  # as one zero element


def test_copy_of_a_bool_identity_and_unit_vector_keeps_bool():
    # copy() of a bool identity was `I * 1`: a DiagonalMatrix of int8 (a dense int8 matrix for a
    # rectangular one; a bool unit vector's copy an int8 vector).
    for shape in (3, (2, 3)):
        identity = pc.identity(shape, dtype="bool")
        c = identity.copy()
        assert type(c) is type(identity) and str(c.dtype) == "bool"
        assert to_np(c).tolist() == to_np(identity).tolist()
    u = pc.UnitVector(4, 1, dtype="bool")
    assert str(u.copy().dtype) == "bool" and to_np(u.copy()).tolist() == [False, True, False, False]


def test_pickled_complex_float16_identity_and_unit_vector_keep_their_dtype():
    # The unpickler read the dtype off the exported array, complex64 for complex_float16 (NumPy has
    # no complex32): an identity or a unit vector came back complex_float32.
    import pickle

    for obj in (pc.identity(3, dtype="complex_float16"), pc.identity(3, dtype="complex_float16") * (2 + 1j),
                pc.UnitVector(4, 1, dtype="complex_float16")):
        back = pickle.loads(pickle.dumps(obj))
        assert type(back) is type(obj) and str(back.dtype) == "complex_float16"
        assert to_np(back).tolist() == to_np(obj).tolist()


@pytest.mark.parametrize("dt", ["float16", "complex_float16", "complex_float32", "complex_float64"])
def test_copy_and_astype_of_a_view_of_a_packed_class_keep_the_class(dt):
    # convert(Keep::Structure), behind copy(), materialize() and astype(), wrote the complex and
    # half-precision views of the packed classes out dense (2 * D of a complex diagonal, T.T of a
    # complex_float16 triangle, every view of a Hermitian matrix).
    D = pc.diag(pc.vector(np.array([1, 2, 3]))).astype(dt)
    T = pc.TriangularMatrix(3, dtype=dt)
    T[0, 1], T[1, 2] = 1, 3
    S = pc.SymmetricMatrix(3, dtype=dt)
    S[0, 1] = 1
    A = pc.AntiSymmetricMatrix(3, dtype=dt)
    A[0, 1] = 1
    mats = [D, T, S, A]
    if dt.startswith("complex"):
        H = pc.HermitianMatrix(3, dtype=dt)
        H[0, 1] = 1 + 1j
        mats.append(H)
    for X in mats:
        for Y in (2 * X, X.T, X.conj(), -X):
            for c in (Y.copy(), pc.materialize(Y), Y.astype(dt)):
                assert type(c) is type(Y) and str(c.dtype) == dt
                assert to_np(c).tolist() == to_np(Y).tolist()
    if dt.startswith("complex"):
        Y = 2 * D
        for other in ("complex_float16", "complex_float32", "complex_float64"):
            c = Y.astype(other)
            assert type(c) is type(Y) and str(c.dtype) == other


def test_unary_plus_of_a_vector():
    # Matrices had unary +, vectors raised TypeError ("bad operand type for unary +").
    x = np.array([1.0, 2.0, 3.0])
    assert to_np(+pc.vector(x)).tolist() == x.tolist()
    assert str((+pc.vector(np.array([1, 2], np.int8))).dtype) == "int8"
    with pytest.raises(TypeError):
        +pc.vector(np.array([True, False]))  # NumPy 2: no `positive` for bool


def test_materialize_of_a_vector():
    # pc.materialize's page takes a matrix or a vector; a vector raised pybind's "incompatible
    # function arguments".
    x = np.array([1.0, 2.0, 3.0])
    v = pc.vector(x)
    w = pc.materialize(2 * v)
    assert type(w) is type(v) and w.scalar == 1 and to_np(w).tolist() == (2 * x).tolist()
    assert to_np(pc.materialize((2 * v).T)).tolist() == [(2 * x).tolist()]
    assert pc.materialize(v) is v


def test_matrix_times_a_row_vector_is_numpys_matmul():
    # A transposed vector is a (1, n) row, but M @ v.T ignored it: (3, 3) @ (1, 3) gave M @ v
    # (NumPy raises) and (3, 1) @ (1, 3) raised (NumPy: the 3 x 3 product).
    x = np.array([1.0, 2.0, 3.0])
    v = pc.vector(x)
    with pytest.raises(ValueError):
        pc.matrix(np.arange(9.0).reshape(3, 3)) @ v.T
    np.testing.assert_array_equal(to_np(pc.matrix(np.ones((3, 1))) @ v.T), np.ones((3, 1)) @ x[None, :])


def test_vector_dot_a_matrix():
    # v.dot(M) raised (it took vectors only); NumPy's ndarray.dot is v @ M.
    x = np.array([1.0, 2.0, 3.0])
    m = np.arange(9.0).reshape(3, 3)
    np.testing.assert_array_equal(to_np(pc.vector(x).dot(pc.matrix(m))), x.dot(m))


def test_infinity_norm_of_an_empty_vector():
    # NumPy 2.4: the inf norm of an empty vector is 0.0 (it raised "norm: empty vector"); -inf
    # raises, NumPy's minimum of nothing.
    e = pc.vector(np.zeros(0))
    assert pc.norm(e, np.inf) == np.linalg.norm(np.zeros(0), np.inf) == 0.0
    with pytest.raises(ValueError):
        pc.norm(e, -np.inf)




def test_coordinates_take_element_indices():
    # coordinates(indices) dropped an index out of range ([0, 7, 1] on 5 elements gave 2 rows),
    # truncated 0.9 to 0, read a bool mask as indices 1 / 0, refused -1 with the binding's
    # "incompatible function arguments", and gave shape (0,) for no rows.
    c = pc.causet(n=5, seed=1)
    X = c.coordinates()
    for bad in ([5], [0, 7, 1]):
        with pytest.raises(IndexError, match="out of range"):
            c.coordinates(bad)
    for bad in ([0.9], np.array([True, False, True, False, True])):
        with pytest.raises(TypeError, match="integer index"):
            c.coordinates(bad)
    np.testing.assert_array_equal(c.coordinates([-1, 0]), X[[4, 0]])
    np.testing.assert_array_equal(c.coordinates(np.array([2, 3])), X[2:4])
    assert c.coordinates([]).shape == (0, 2)
    assert pc.causet(n=0, seed=1, spacetime=pc.spacetime.MinkowskiDiamond(4)).coordinates().shape == (0, 4)




def test_eigvals_arnoldi_zero_triangular_and_argument_checks():
    # The zero matrix (n >= 3, dense or the closure 0.5 * (C - C.T) of an antichain) raised
    # "TridiagEigen: eigen decomposition failed": the Krylov start A v0 / ||A v0|| was 0 / 0. The
    # causal matrix (strictly triangular, every eigenvalue 0) gave "converged" values of modulus
    # 0.09-6.4, eigenvalues of matrices within about 1e-15 ||C|| of it; a triangular matrix's
    # eigenvalues are its diagonal (an inf or nan off it still raises, as NumPy). k = 2.5 and "2"
    # were truncated / parsed, and tol <= 0 or nan ran every restart to "did not converge".
    import pycauset.synthetic as synthetic

    for n in (3, 30):
        w = to_np(pc.eigvals_arnoldi(pc.zeros((n, n)), 2))
        assert w.shape == (2,) and np.all(w == 0)
    for n in (3, 50):
        c = synthetic.antichain(n).C
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = 0.5 * (c - c.T)
        w = to_np(pc.eigvals_arnoldi(d, 1))
        assert w.shape == (1,) and np.all(w == 0)
    c = pc.causet(n=500, seed=2).C
    for a in (c, c.T):
        w = to_np(pc.eigvals_arnoldi(a, 2))
        assert w.shape == (2,) and np.all(w == 0)
    t, ref = _tri(40, "float64", True, 3)
    d = np.diag(ref)
    got = to_np(pc.eigvals_arnoldi(t, 5))
    np.testing.assert_array_equal(got, d[np.argsort(-np.abs(d), kind="stable")][:5].astype(complex))
    t[0, 5] = float("nan")
    with pytest.raises(RuntimeError):
        pc.eigvals_arnoldi(t, 2)
    s = pc.matrix(np.add.outer(np.arange(20.0), np.arange(20.0)))
    for k in (2.5, "2"):
        with pytest.raises(TypeError):
            pc.eigvals_arnoldi(s, k)
    with pytest.raises(TypeError):
        pc.eigvals_arnoldi(s, 2, 10.5)
    for tol in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            pc.eigvals_arnoldi(s, 2, tol=tol)


def test_matrix_product_of_a_matrix_times_inf_is_numpys():
    # The general product carries an operand's factor ((s A) @ B is computed as s (A @ B)); with
    # s = inf and a zero element of A, NumPy's product of the logical values is nan (0 * inf) and
    # the carried factor gives inf.
    a = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 0.0]])
    with np.errstate(invalid="ignore"):
        want = (a * np.inf) @ np.ones((3, 2))
    np.testing.assert_array_equal(to_np((pc.matrix(a) * np.inf) @ pc.matrix(np.ones((3, 2)))), want)




def test_a_causal_set_takes_a_bool_matrix_only():
    # CausalSet(matrix=M) accepted any matrix whose non-zeros formed an order and computed on its
    # values: relation_fraction() was 3.0 for 3 * C and -1.0 for -C; links() then raised an
    # internal "_transitive_reduction expects ..." TypeError, also for a dense bool order.
    C3 = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetDTypeWarning)
        valued = [3 * C3, C3 + C3, pc.matrix(-np.triu(np.ones((3, 3)), 1)),
                  pc.matrix(0.5 * np.triu(np.ones((3, 3)), 1))]
    for M in valued:
        for validate in (True, False):
            with pytest.raises(ValueError, match="0 and 1 only"):
                pc.CausalSet(matrix=M, validate=validate)
    c = pc.CausalSet(matrix=C3)
    assert c.relation_fraction() == 1.0 and int(c.links().sum()) == 2
    # A dense bool order is packed into a causal matrix (its links() said "time order").
    dense = pc.CausalSet(matrix=pc.matrix(np.triu(np.ones((3, 3), bool), 1)))
    assert dense.relation_fraction() == 1.0 and int(dense.links().sum()) == 2




def test_a_causal_set_from_an_array():
    # pc.causet(matrix=ndarray) and a list of lists said "Must provide either 'n' or 'density'";
    # then a TypeError asked for a PyCauset matrix; now they are read as 0 / 1 data.
    for data in (np.triu(np.ones((3, 3), bool), 1), [[0, 1], [0, 0]]):
        assert pc.causet(matrix=data).relation_fraction() == 1.0




def test_a_causal_set_from_a_matrix_refuses_a_density():
    # CausalSet(matrix=C3, density=4.0) drew a Poisson n and compared it with the matrix ("shape
    # (3, 3) does not match n (2)"), or accepted it when the draw happened to be 3.
    C3 = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    with pytest.raises(ValueError, match="density applies to sprinkling"):
        pc.CausalSet(matrix=C3, density=4.0)




def test_a_seed_with_a_matrix_is_not_dropped():
    # CausalSet(matrix=C3, seed=5) dropped the seed (.seed None, no coordinates) without a word.
    C3 = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    with pytest.raises(ValueError, match="spacetime"):
        pc.CausalSet(matrix=C3, seed=5)
    st = pc.spacetime.MinkowskiDiamond(2)
    kept = pc.CausalSet(matrix=pc.causet(n=3, spacetime=st, seed=5).causal_matrix, seed=5, spacetime=st)
    assert kept.seed == 5




def test_causet_takes_validate_as_causal_set_does():
    # pc.causet is "the same as pycauset.CausalSet(...)" but refused validate=False.
    M = np.zeros((3, 3), bool)
    M[0, 1] = M[1, 2] = True  # not transitive
    c = pc.causet(matrix=pc.causal_matrix(M), validate=False)
    assert len(c) == 3
    with pytest.raises(ValueError, match="not transitive"):
        pc.causet(matrix=pc.causal_matrix(M))




def test_numpy_integer_seeds_are_integers():
    # seed=np.int64(4) raised random.Random's "The only supported seed types are ...".
    a, b = pc.causet(n=30, seed=np.int64(4)), pc.causet(n=30, seed=4)
    assert a.seed == 4 and np.array_equal(to_np(a.C), to_np(b.C))




def test_a_float_or_bool_seed_is_refused():
    # seed=1.0 went through random.Random(1.0) and gave another set than seed=1; seed=True was
    # kept as the seed (repr "seed=True").
    for bad in (1.0, True, np.True_, b"ab"):
        with pytest.raises(TypeError, match="seed must be an integer or a string"):
            pc.causet(n=3, seed=bad)




def test_a_sprinkle_too_large_for_memory_says_how_large(monkeypatch):
    # density=1e12 (n ~ 5e11) raised MemoryError "bad allocation" with no size. The engine's
    # refusal is simulated (a real one allocates terabytes).
    import sys

    native = sys.modules["pycauset.causet"]._native

    def refuse(*args):
        raise MemoryError("bad allocation")

    monkeypatch.setattr(native, "_sprinkle", refuse)
    with pytest.raises(MemoryError, match=r"sprinkling 1000000 elements needs .* bytes"):
        pc.causet(n=10**6, seed=1)




def test_a_backing_file_the_disk_cannot_hold_says_so():
    # A backing file the disk cannot hold (a causal set of n = 10**7 needs 6 TB) raised
    # RuntimeError "Failed to set end of file", with no file, size or reason. 800 TB of float64
    # zeros exceeds any disk, so the check does not depend on the machine's free space. Since
    # VERIFY 99 the space is reserved on every system and no room is MemoryError.
    with pytest.raises(MemoryError, match=r"Could not size the backing file .* bytes \("):
        pc.zeros((10**7, 10**7))




def test_a_causal_set_where_a_matrix_is_expected_says_so():
    # pc.eigvalsh(c) and pc.matrix_power(c, 2) said "matrix() expects 2-D input, got 0-D" (NumPy
    # made the CausalSet a 0-d object array).
    c = pc.causet(n=5, seed=1)
    for call in (lambda: pc.eigvalsh(c), lambda: pc.matrix_power(c, 2), lambda: pc.sum(c),
                 lambda: pc.trace(c)):
        with pytest.raises(TypeError, match="pass its causal matrix, c.C"):
            call()




def test_a_repeated_element_is_one_element():
    # is_chain([2, 2]) was False (2 "not comparable" with itself) while is_antichain([2, 2])
    # was True; a set of elements is meant, as for [2].
    c = pc.causet(n=10, seed=3)
    C = to_np(c.C)
    assert c.is_chain([2, 2]) and c.is_antichain([2, 2]) and c.is_chain([2])
    related = bool(C[0, 2] or C[2, 0])
    assert c.is_chain([0, 2, 2, 0]) == related and c.is_antichain([0, 0, 2]) == (not related)
    assert c.is_chain([-1, 9])  # one element, once counted from the end




def test_booleans_are_not_elements():
    # past(True) was past(1): a bool passed operator.index.
    c = pc.causet(n=10, seed=3)
    for call in (lambda: c.past(True), lambda: c.future(np.False_), lambda: c.is_chain([True, 2])):
        with pytest.raises(TypeError, match="integer index"):
            call()




def test_past_and_future_are_not_held_to_the_export_ceiling():
    # Under set_export_max_bytes(10), past(5) of a 40-element set raised MemoryError advising
    # "pass allow_huge=True via pycauset.to_numpy(...)", which past cannot take. A row or column is
    # O(n), as layers() and longest_chain(), which never were.
    c = pc.causet(n=40, seed=1)
    C = to_np(c.C)
    pc.set_export_max_bytes(10)
    try:
        np.testing.assert_array_equal(c.past(5), np.flatnonzero(C[:, 5]))
        np.testing.assert_array_equal(c.future(5), np.flatnonzero(C[5, :]))
        np.testing.assert_array_equal(c.interval(0, 39), np.intersect1d(np.flatnonzero(C[0]), np.flatnonzero(C[:, 39])))
    finally:
        pc.set_export_max_bytes(None)




def test_plots_of_an_empty_set():
    # plot_embedding of a set of no elements (or with max_points=0) raised IndexError ("tuple
    # index out of range": coordinates() had shape (0,)).
    pytest.importorskip("plotly")
    empty, c = pc.causet(n=0, seed=1), pc.causet(n=10, seed=3)
    for fig in (empty.plot_embedding(), empty.plot_hasse(), empty.plot_causal_matrix()):
        assert type(fig).__name__ == "Figure"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)  # "a subset of 0 elements"
        for fig in (c.plot_embedding(max_points=0), c.plot_hasse(max_points=0)):
            assert type(fig).__name__ == "Figure"




def test_set_num_threads_takes_a_count_of_threads():
    # set_num_threads(0) set 1 silently, -2 printed the binding's "incompatible function
    # arguments", 2.0 likewise, and 2**40 was accepted (every loop then ran on one thread, and
    # OpenBLAS's int count wrapped).
    before = pc.get_num_threads()
    try:
        for bad in (0, -2, 2**40):
            with pytest.raises(ValueError, match="between 1 and"):
                pc.set_num_threads(bad)
        for bad in (2.5, "4", True):  # (2.0 is a count: whole-number floats are, VERIFY 467)
            with pytest.raises(TypeError, match="integer"):
                pc.set_num_threads(bad)
        assert pc.get_num_threads() == before
        import os

        with pytest.warns(pc.PyCausetPerformanceWarning, match="hardware threads"):
            pc.set_num_threads((os.cpu_count() or 1) + 1)
        pc.set_num_threads(np.int64(1))
        assert pc.get_num_threads() == 1
    finally:
        pc.set_num_threads(before)




def test_synthetic_random_orders_take_string_seeds_and_keep_them():
    # transitive_percolation / random_dag_order refused a string seed (pc.causet takes one:
    # "SeedSequence expects int") and the set did not keep its seed (c.seed was None), so a set
    # made without a seed could not be made again.
    import pycauset.synthetic as synthetic

    a = synthetic.transitive_percolation(0.3, 40, seed="run A")
    assert isinstance(a.seed, int) and f"seed={a.seed}" in repr(a)
    again = synthetic.transitive_percolation(0.3, 40, seed=a.seed)
    assert np.array_equal(to_np(a.C), to_np(again.C)) and again.seed == a.seed
    drawn = synthetic.random_dag_order(0.3, 40)
    assert np.array_equal(to_np(drawn.C), to_np(synthetic.random_dag_order(0.3, 40, seed=drawn.seed).C))
    assert synthetic.transitive_percolation(0.3, 40, seed=5).seed == 5
    with pytest.raises(ValueError, match=r"between 0 and 2\*\*64"):
        synthetic.transitive_percolation(0.3, 40, seed=-1)
    assert synthetic.chain(5).seed is None and synthetic.poset([(0, 1)]).seed is None
    # A NumPy integer is an integer seed (the generators took one before; pc.causet refused it).
    numpy_seeded = synthetic.transitive_percolation(0.3, 40, seed=np.int64(5))
    assert type(numpy_seeded.seed) is int and numpy_seeded.seed == 5
    assert np.array_equal(to_np(numpy_seeded.C), to_np(synthetic.transitive_percolation(0.3, 40, seed=5).C))
    assert np.array_equal(to_np(pc.causet(n=30, seed=np.uint64(5)).C), to_np(pc.causet(n=30, seed=5).C))




def test_synthetic_percolation_refuses_a_p_that_is_no_probability():
    # transitive_percolation(2, n) related every pair, p = -1 and p = nan none, without a word.
    import pycauset.synthetic as synthetic

    for p in (2, -0.5, float("nan")):
        with pytest.raises(ValueError, match="probability"):
            synthetic.transitive_percolation(p, 5, seed=1)
        with pytest.raises(ValueError, match="probability"):
            synthetic.random_dag_order(p, 5, seed=1)
    with pytest.raises(TypeError, match="real number"):
        synthetic.transitive_percolation("0.5", 5, seed=1)
    assert int(pc.sum(synthetic.transitive_percolation(1, 5, seed=1).C)) == 10
    assert int(pc.sum(synthetic.transitive_percolation(np.float32(0.0), 5, seed=1).C)) == 0




def test_synthetic_sizes_are_checked_in_words():
    # A negative size reached NumPy ("negative dimensions are not allowed"); product_order
    # truncated a float chain length (2.5 was 2).
    import pycauset.synthetic as synthetic

    makers = (synthetic.chain, synthetic.antichain, lambda n: synthetic.transitive_percolation(0.5, n, seed=1))
    for make in makers:
        with pytest.raises(ValueError, match="must not be negative"):
            make(-1)
        with pytest.raises(TypeError, match="integer"):
            make(2.5)
        assert make(0).n == 0
    with pytest.raises(ValueError, match="must not be negative"):
        synthetic.product_order([2, -1])
    with pytest.raises(TypeError, match="integer"):
        synthetic.product_order([2.5, 2])
    with pytest.raises(ValueError, match="must not be negative"):
        synthetic.poset([], n=-1)




def test_product_order_of_no_chains_is_one_element():
    # product_order(()) raised NumPy's "multiple indices are not supported for 0d arrays"; the
    # empty product of chains is the one-element order.
    import pycauset.synthetic as synthetic

    one = synthetic.product_order(())
    assert one.n == 1 and int(pc.sum(one.C)) == 0
    grid = synthetic.product_order((2, 3, 2))
    points = list(np.ndindex(2, 3, 2))
    want = np.array([[a != b and all(x <= y for x, y in zip(a, b)) for b in points] for a in points])
    assert np.array_equal(to_np(grid.C).astype(bool), want)




def test_poset_refuses_bool_elements():
    # poset([(True, 2)]) took True as element 1.
    import pycauset.synthetic as synthetic

    for bad in ([(True, 2)], [(0, np.True_)]):
        with pytest.raises(TypeError, match="bool"):
            synthetic.poset(bad)
    assert synthetic.poset([(1, 2)]).n == 3




@pytest.mark.timed
def test_synthetic_generators_do_not_loop_over_pairs_in_python():
    # The random orders drew pair by pair in Python and closed with Floyd-Warshall (n dense
    # n x n passes); product_order compared every pair in Python: percolation at n = 1500 took
    # 2.4 s, product_order((40, 40)) 8 s, a 2,000-element poset chain 4 s. The draws are now row
    # by row (the same values), the closure runs over the direct relations, the grid is compared
    # a coordinate at a time.
    import time

    import pycauset.synthetic as synthetic

    n, p, seed = 120, 0.05, 11
    rng = np.random.default_rng(seed)
    closed = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(i + 1, n):
            closed[i, j] = rng.random() < p
    for k in range(n):
        closed |= closed[:, k, None] & closed[None, k, :]
    assert np.array_equal(to_np(synthetic.transitive_percolation(p, n, seed=seed).C).astype(bool), closed)

    for make in (lambda: synthetic.transitive_percolation(0.02, 1500, seed=1),
                 lambda: synthetic.product_order((40, 40)),
                 lambda: synthetic.poset([(i, i + 1) for i in range(1999)])):
        start = time.perf_counter()
        c = make()
        assert time.perf_counter() - start < 1.5  # 2.4-8 s before; sanitized builds about 1 s
    assert int(pc.sum(c.C)) == 2000 * 1999 // 2




def test_minkowski_diamond_takes_an_integer_dimension():
    # MinkowskiDiamond(2.5) was the 2-D diamond and MinkowskiDiamond('3') the 3-D one (int()).
    for bad in (2.5, "3", True):
        with pytest.raises(TypeError, match="dimension must be an integer"):
            pc.spacetime.MinkowskiDiamond(bad)
    assert pc.spacetime.MinkowskiDiamond(np.int64(3)).dimension() == 3
    with pytest.raises(ValueError, match=">= 2"):
        pc.spacetime.MinkowskiDiamond(1)




def test_matrix_power_takes_an_integer_exponent():
    # matrix_power(A, 0.5) raised "unsupported operand type(s) for &" from the squaring loop.
    A = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    for bad in (0.5, 2.0, "2"):
        with pytest.raises(TypeError, match="exponent must be an integer"):
            pc.matrix_power(A, bad)
    np.testing.assert_allclose(to_np(pc.matrix_power(A, np.int64(2))), np.linalg.matrix_power(to_np(A), 2))




def test_order_errors_print_on_a_cp1252_console():
    # The transitivity and antisymmetry errors held the arrows and the precedes sign: printing
    # them on a cp1252 Windows console raised UnicodeEncodeError instead.
    M = np.zeros((3, 3), bool)
    M[0, 1] = M[1, 2] = True
    with pytest.raises(ValueError, match="not transitive") as info:
        pc.causet(matrix=pc.causal_matrix(M))
    str(info.value).encode("cp1252")
    sym = np.zeros((2, 2), bool)
    sym[0, 1] = sym[1, 0] = True
    with pytest.raises(ValueError, match="below the diagonal") as info:
        pc.causet(matrix=pc.matrix(sym))
    str(info.value).encode("cp1252")




def test_a_grid_of_numpy_arrays_is_refused_in_words():
    # pc.matrix of a grid of 2-D NumPy arrays raised NumPy's "cannot reshape array of size 8
    # into shape (1,2)" (blocks of different sizes: "inhomogeneous shape"; beside a PyCauset
    # matrix: "mixes matrices and scalars"); a grid of 1 x 1 arrays was squeezed into a matrix.
    a = np.ones((2, 2))
    for grid in ([[a, a]], [[a, np.ones((2, 3))]], [[a, pc.matrix(a)]], [[np.ones((1, 1)), np.ones((1, 1))]]):
        with pytest.raises(TypeError, match="grid of NumPy arrays"):
            pc.matrix(grid)
    with pytest.raises(TypeError, match="1-D or 2-D"):
        pc.matrix([[np.ones(2), np.ones(2)]])
    assert np.array_equal(to_np(pc.matrix([[np.float64(1), np.int8(2)]])), [[1.0, 2.0]])  # NumPy scalars stay




def test_block_indices_out_of_range_name_the_grid():
    # get_block / set_block out of range raised Python's "list index out of range".
    a = pc.matrix(np.eye(2))
    B = pc.matrix(((a, a), (a, a)))
    for r, c in ((5, 5), (2, 0), (0, -3)):
        with pytest.raises(IndexError, match="2 x 2 block grid"):
            B.get_block(r, c)
        with pytest.raises(IndexError, match="2 x 2 block grid"):
            B.set_block(r, c, a)
    assert B.get_block(-1, -1) is a




def test_block_grids_with_empty_blocks():
    # A block column's width 0 meant "not yet seen": a 2 x 0 block above a 2 x 3 one passed as
    # a column of width 3 (element reads then raised); a grid with an empty block row was
    # accepted and its transpose refused ("block widths must be positive"); a refinement
    # looked up an empty last block past the end of the grid (IndexError in G @ G.T).
    a = np.arange(6.0).reshape(2, 3)
    z, t = pc.matrix(np.zeros((2, 0))), pc.matrix(a)
    with pytest.raises(ValueError, match="inconsistent widths"):
        pc.matrix(((z, t), (t, t)))
    G = pc.matrix(((z, t),))
    assert G.shape == (2, 3) and G[1, 0] == 3.0
    np.testing.assert_array_equal(to_np(G.T @ G), a.T @ a)
    e = pc.matrix(np.zeros((0, 2)))
    Y = pc.matrix(((e,), (pc.matrix(np.ones((2, 2))),)))
    np.testing.assert_array_equal(to_np(Y @ Y.T), np.full((2, 2), 2.0))
    W = pc.matrix(((t, z), (pc.matrix(np.zeros((0, 3))), pc.matrix(np.zeros((0, 0))))))  # empty last row and column
    assert W.shape == (2, 3)
    np.testing.assert_array_equal(to_np(W @ W.T), a @ a.T)
    np.testing.assert_array_equal(to_np(pc.matrix(a) @ W.T), a @ a.T)
    np.testing.assert_array_equal(to_np(W + W), 2 * a)
    with pytest.raises(ValueError, match="at least one row and one column"):
        pc.matrix(((e,),))




def test_every_function_refuses_a_block_matrix_alike():
    # svd, svdvals, solve and lstsq densified a BlockMatrix through np.asarray while the other
    # functions refuse it (it may be larger than RAM); outer, cross and vecdot flattened it.
    a, o = pc.matrix(np.eye(2) * 2), pc.matrix(np.zeros((2, 2)))
    B = pc.matrix(((a, o), (o, a)))
    I4, b = pc.matrix(np.eye(4)), pc.matrix(np.ones((4, 1)))
    for call in (lambda: pc.svd(B), lambda: pc.svdvals(B), lambda: pc.solve(B, b), lambda: pc.solve(I4, B),
                 lambda: pc.lstsq(B, b), lambda: pc.lstsq(I4, B)):
        with pytest.raises(TypeError, match="does not take a BlockMatrix"):
            call()
    for f in (pc.outer, pc.cross, pc.vecdot):
        with pytest.raises(TypeError, match="expected a vector"):
            f(B, B)




def test_load_checks_the_payload_against_its_checksum(tmp_path):
    # One flipped bit of a .pycauset payload loaded without error as another matrix (a causal
    # set: another, usually not transitive, order); only the header and metadata had CRCs.
    # save writes a checksum of the payload, load checks it; verify=False opens it unchecked.
    from pycauset._internal import persistence

    c = pc.causet(n=200, seed=4)
    p = tmp_path / "c.pycauset"
    c.save(p)
    ref = to_np(c.C)
    offset = persistence._read_active_slot_and_typed_metadata(p)[0]["payload_offset"]
    raw = bytearray(p.read_bytes())
    raw[offset + 5] ^= 0x10  # row 0's sixth byte: one relation of element 0
    p.write_bytes(bytes(raw))
    for load in (pc.load, pc.CausalSet.load):  # verify=True (off by default: the maintainer, 2026-12-11)
        with pytest.raises(ValueError, match="does not match its checksum"):
            load(p, verify=True)
    bad = pc.CausalSet.load(p)
    assert (to_np(bad.C) != ref).sum() == 1
    for obj in (pc.matrix(np.arange(12.0).reshape(3, 4)), pc.vector([1, 2, 3]), pc.IdentityMatrix(3),
                pc.TriangularMatrix(5, dtype="int16"), pc.matrix(np.ones((3, 3)) * (1 + 1j)).T):
        q = tmp_path / "m.pycauset"
        pc.save(obj, q)
        np.testing.assert_array_equal(to_np(pc.load(q)), to_np(obj))




def test_a_causal_set_is_not_exported_as_a_pickled_object(tmp_path):
    # pc.to_numpy(c), pc.save_npy(c, path), pc.save_npz and convert_file of a causal-set file to
    # .npy gave (or wrote) NumPy's 0-d object array, the pickled CausalSet, which np.load
    # refuses. They raise; np.asarray(c) stays NumPy's object array, as for any Python object,
    # so causal sets still fit in object arrays.
    c = pc.causet(n=20, seed=1)
    exports = (pc.to_numpy, lambda x: pc.save_npy(x, tmp_path / "c.npy"),
               lambda x: pc.save_npz(x, tmp_path / "c.npz"))
    for export in exports:
        with pytest.raises(TypeError, match=r"c\.C"):
            export(c)
    p = tmp_path / "c.pycauset"
    c.save(p)
    with pytest.raises(TypeError, match="holds a CausalSet"):
        pc.convert_file(p, tmp_path / "c2.npy")
    assert not any((tmp_path / f).exists() for f in ("c.npy", "c.npz", "c2.npy"))
    pc.convert_file(p, tmp_path / "c3.pycauset")  # .pycauset to .pycauset still copies it
    assert isinstance(pc.load(tmp_path / "c3.pycauset"), pc.CausalSet)
    ensemble = np.array([c, pc.causet(n=5, seed=2)], dtype=object)
    assert ensemble.shape == (2,) and ensemble[0] is c
    pc.save_npy(c.C, tmp_path / "C.npy")
    np.testing.assert_array_equal(np.load(tmp_path / "C.npy"), to_np(c.C))




def test_dir_lists_the_native_names_reached_through_getattr():
    # dir(pc) listed only the module's globals: set_num_threads / get_num_threads (and
    # MatrixBase, VectorBase), reached through the module's
    # __getattr__, were missing although __all__ names them, so tab completion hid them.
    names = dir(pc)
    assert {"set_num_threads", "get_num_threads", "MatrixBase", "VectorBase"} <= set(names)
    assert set(pc.__all__) <= set(names)
    assert names == sorted(names)
    assert "_native" in names  # private globals stay listed, as for any module




def test_links_of_an_order_that_is_not_transitive_raise():
    # links() kept a pair joined by a 2-chain when the matrix was not transitive (validate=False,
    # or writes into c.C): the kernel ORs only the links' futures, which is C & ~(C @ C > 0) for
    # a transitive order only. It now checks transitivity on the way and raises ValueError.
    M = np.zeros((4, 4), bool)
    M[0, 1] = M[0, 2] = M[0, 3] = M[1, 2] = M[2, 3] = True  # 1 -> 2 -> 3 without 1 -> 3
    with pytest.raises(ValueError, match="not transitive"):
        pc.CausalSet(matrix=pc.causal_matrix(M), validate=False).links()
    rng = np.random.default_rng(45)
    for n in (5, 63, 64, 65, 130):
        for _ in range(10):
            a = _closure(np.triu(rng.random((n, n)) < 4.0 / n, 1))
            ai = a.astype(np.int64)
            np.testing.assert_array_equal(to_np(pc.CausalSet(matrix=pc.causal_matrix(a)).links()),
                                          a & ~((ai @ ai) > 0))
            idx = np.argwhere(a)
            if len(idx) == 0:
                continue
            b = a.copy()
            b[tuple(idx[rng.integers(len(idx))])] = False  # one relation dropped: maybe not transitive
            bi = b.astype(np.int64)
            c = pc.CausalSet(matrix=pc.causal_matrix(b), validate=False)
            if (((bi @ bi) > 0) & ~b).any():
                with pytest.raises(ValueError, match="not transitive"):
                    c.links()
            else:
                np.testing.assert_array_equal(to_np(c.links()), b & ~((bi @ bi) > 0))
    c = pc.causet(n=100, seed=3)
    C = to_np(c.C)
    Ci = C.astype(np.int64)
    i, j = np.argwhere(C & ((Ci @ Ci) > 0))[0]  # a relation with an element between
    M = c.C.copy()  # (a set's own matrix is read-only)
    M[int(i), int(j)] = False
    with pytest.raises(ValueError, match="not transitive"):
        pc.CausalSet(matrix=M, validate=False).links()


@pytest.mark.parametrize("dt", ["float16", "float32", "complex64"])
@pytest.mark.parametrize("s", [1.3, -0.7, 1.3 + 0.4j])
def test_a_scaled_single_precision_view_has_one_value_by_every_route(dt, s):
    # VERIFY 38 (maintainer 2026-12-05: consistency first): the value of a lazily scaled
    # float16 / float32 / complex64 matrix is the product rounded to the matrix's precision, as
    # export and the eager result give it. Element reads, rows, max / min, comparisons and a cast
    # to a wider dtype used the unrounded double product.
    rng = np.random.default_rng(38)
    a = (rng.random((5, 5)) * 4 - 2).astype(dt)
    if dt == "complex64":
        a = (a + 1j * (rng.random((5, 5)) * 4 - 2)).astype(dt)
    want = a.astype(np.complex128) * s
    single = np.complex64 if (np.iscomplexobj(a) or isinstance(s, complex)) else np.dtype(dt)
    if dt == "float16" and isinstance(s, complex):
        part = lambda x: x.astype(np.float16).astype(np.float64)  # noqa: E731
        want = part(want.real) + 1j * part(want.imag)
    elif dt == "float32" and isinstance(s, complex):
        want = (a * s).astype(np.complex128)  # a complex product of float32 data: NumPy's own value
    elif not isinstance(s, complex) and dt != "complex64":
        want = (a.astype(np.float64) * s).astype(dt).astype(np.float64)  # the real product, rounded
    else:
        want = want.astype(single).astype(np.complex128)
    M = pc.matrix(a) * s
    np.testing.assert_array_equal(to_np(M).astype(want.dtype), want)  # export (already rounded)
    for i in range(5):
        np.testing.assert_array_equal(np.asarray(to_np(M[i])).astype(want.dtype), want[i])
        for j in range(5):
            assert complex(M[i, j]) == complex(want[i, j])
    np.testing.assert_array_equal(to_np(M.astype("complex128" if np.iscomplexobj(want) else "float64")), want)
    if not np.iscomplexobj(want):
        assert float(M.max()) == want.max() and float(M.min()) == want.min()
        t = float(want[2, 3])
        np.testing.assert_array_equal(to_np(M >= t), want >= t)
        np.testing.assert_array_equal(to_np(M < t), want < t)


def test_a_float16_matrix_times_a_float64_scalar_is_not_rounded_to_float16():
    # float16 with a wider float widens as NumPy (float64): its value is the float64 product,
    # whether it is computed now or read through a view of the float16 storage.
    a = np.array([[1.1, 2.2], [3.3, 0.5]], np.float16)
    want = a.astype(np.float64) * np.float64(1.3)
    M = pc.matrix(a) * np.float64(1.3)
    assert M.dtype == "float64"
    np.testing.assert_array_equal(to_np(M), want)
    assert [[float(M[i, j]) for j in range(2)] for i in range(2)] == want.tolist()
    assert float(M.max()) == want.max()




def test_pinv_cutoff_is_numpys_rtol_none_not_its_default():
    # pinv's page said "NumPy's default cutoff"; PyCauset's cutoff is max(m, n) * eps * max(s),
    # NumPy's pinv(a, rtol=None). NumPy 2.4's default (rcond=1e-15) keeps the round-off singular
    # values of this rank-2 float32 matrix and gives entries near 6e8.
    rng = np.random.default_rng(0)
    u = rng.standard_normal((6, 2)).astype(np.float32)
    a = (u @ u.T).astype(np.float32)
    p = to_np(pc.pinv(pc.matrix(a)))
    np.testing.assert_allclose(p, np.linalg.pinv(a, rtol=None), rtol=1e-2, atol=1e-3)
    assert np.abs(p).max() < 1.0


def test_qr_signs_real_as_numpy_complex_up_to_a_row_sign():
    # qr's page said "with NumPy's signs": true for real input; for complex input a row of R
    # (with Q's matching column) can be -1 times NumPy's (the last row of some 2 x 2 Hermitian
    # matrices); Q R = a always.
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 5))
        x = rng.standard_normal((n, n))
        for m in (x, x @ x.T):
            q, r = (to_np(t) for t in pc.qr(pc.matrix(m)))
            qn, rn = np.linalg.qr(m)
            np.testing.assert_allclose(r, rn, atol=1e-10)
            np.testing.assert_allclose(q, qn, atol=1e-10)
        z = x + 1j * rng.standard_normal((n, n))
        for m in (z, z @ z.conj().T):
            q, r = (to_np(t) for t in pc.qr(pc.matrix(m)))
            rn = np.linalg.qr(m)[1]
            s = np.diagonal(r) / np.diagonal(rn)
            np.testing.assert_allclose(np.abs(s), 1, atol=1e-10)
            np.testing.assert_allclose(s.imag, 0, atol=1e-10)
            np.testing.assert_allclose(s[:, None] * rn, r, atol=1e-9 * np.abs(rn).max())
            np.testing.assert_allclose(q @ r, m, atol=1e-9 * np.abs(m).max())




def test_eigvals_of_single_precision_input_is_solved_in_single_precision():
    # Accepted 2026-12-05: float32 input is solved in single precision (sgeev; NumPy solves in
    # double and rounds). The eig / eigvals pages now say so and name the cast for more digits.
    rng = np.random.default_rng(0)
    a = rng.standard_normal((120, 120)).astype(np.float32)
    ref = np.sort_complex(np.linalg.eigvals(a.astype(np.float64)))
    w32 = pc.eigvals(pc.matrix(a))
    w64 = pc.eigvals(pc.matrix(a).astype("float64"))
    assert w32.dtype == "complex_float32" and w64.dtype == "complex_float64"
    err32 = np.abs(np.sort_complex(to_np(w32).astype(complex)) - ref).max() / np.abs(ref).max()
    err64 = np.abs(np.sort_complex(to_np(w64)) - ref).max() / np.abs(ref).max()
    assert 1e-9 < err32 < 1e-4 and err64 < 1e-12




def test_skew_eigenvalues_order_and_pairs():
    # eigvals_skew / eig_skew promised "exact pairs, +i first": the pairs agree to rounding,
    # and a repeated pair comes out +i, +i, -i, -i (equal magnitudes, +i first).
    j = np.array([[0.0, 1.0], [-1.0, 0.0]])
    w = to_np(pc.eigvals_skew(pc.matrix(np.kron(np.eye(2), j)), 4))
    np.testing.assert_allclose(w, [1j, 1j, -1j, -1j], atol=1e-14)
    assert np.all(w.real == 0)
    x = np.random.default_rng(1).standard_normal((31, 31))
    w = to_np(pc.eigvals_skew(pc.matrix(x - x.T), 31))
    assert np.all(w.real == 0) and np.all(w.imag[0:30:2] > 0)
    np.testing.assert_allclose(w[0:30:2], -w[1:30:2], atol=1e-13 * np.abs(w).max())


@pytest.mark.parametrize("dt", [np.complex64, np.complex128])
def test_complex_x_minus_x_transpose_keeps_a_non_finite_diagonal(dt):
    # VERIFY 64: X - X.T of a complex matrix with inf / nan on the diagonal was packed as an
    # antisymmetric matrix with a 0 diagonal; NumPy has nan there (inf - inf). Real dtypes were
    # already written dense.
    for d in (complex(np.inf, 0), complex(np.nan, 0), complex(0, np.inf)):
        k = np.array([[d, 1], [2, 3]], dtype=dt)
        K = pc.matrix(k)
        with np.errstate(invalid="ignore"):
            want = k - k.T
        np.testing.assert_array_equal(to_np(K - K.T), want)
        with np.errstate(invalid="ignore"):
            want = 2 * k - (2 * k).T
        np.testing.assert_array_equal(to_np(2 * K - (2 * K).T), want)


def test_none_as_a_matrix_or_vector_operand_raises_instead_of_crashing():
    # VERIFY 74, 75: pybind11 passed None to the engine as a null pointer (a segfault).
    v = pc.vector([1.0, 2.0])
    for f in (lambda: v @ None, lambda: v.T @ None, lambda: pc.vector([1, 2]) @ None,
              lambda: pc.dot(v, None), lambda: v.dot(object())):
        with pytest.raises(TypeError):
            f()
    with pytest.raises(TypeError, match="dot: other must be"):
        v.dot(None)
    assert v.dot(np.array([1.0, 1.0])) == 3.0
    with pytest.raises((TypeError, ValueError)):
        pc.eigvals_arnoldi(None, 1)
    with pytest.raises((TypeError, ValueError)):
        pc.materialize(None)


def test_a_ragged_list_index_raises_numpys_error_instead_of_crashing():
    # VERIFY 76: array::ensure swallowed NumPy's error and returned a null array.
    v = pc.vector([1.0, 2.0])
    M = pc.matrix(np.eye(3))
    for f in (lambda: v[[0, [1]]], lambda: M[[[1, 2], [3]]], lambda: M[[[0], [1, 2]], 0],
              lambda: M[1, [[1, 2], [3]]], lambda: M.__setitem__(([[0, 1], [2]], 0), 5),
              lambda: v.__setitem__([[1, 2], [3]], 5),
              lambda: M.__setitem__(([0, 1], [0, 1]), [[1, 2], [3]])):
        with pytest.raises(ValueError, match="inhomogeneous"):
            f()
    assert np.array_equal(np.asarray(M), np.eye(3)) and np.array_equal(np.asarray(v), [1.0, 2.0])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork")
def test_a_forked_child_that_exits_leaves_the_parents_backing_files(tmp_path):
    # VERIFY 78: the child's exit destroyed its copies of the parent's objects, which deleted
    # the parent's live temporary files. (Since VERIFY 247 the name leaves the directory once
    # the file is mapped: the parent's storage stays live and readable after the child's exit.)
    import subprocess
    import sys
    import textwrap
    code = textwrap.dedent("""
        import os, sys, numpy as np, pycauset as pc
        pc.set_memory_threshold(1)
        D = pc.matrix(np.ones((2, 2))); f = D.backing_file
        pid = os.fork()
        if pid == 0:
            sys.exit(0)
        os.waitpid(pid, 0)
        assert f in pc._native._live_temp_files(), f
        assert np.array_equal(np.asarray(D), np.ones((2, 2)))
        del D
        assert f not in pc._native._live_temp_files() and not os.path.exists(f), f
        print("ok")
    """)
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(pc.__file__)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                         cwd=tmp_path)  # the backing files go to ./.pycauset
    assert out.stdout.strip() == "ok", out.stderr


def test_save_npy_refuses_a_non_path_before_writing(tmp_path):
    # VERIFY 79: open(True) is file descriptor 1: the bytes went to stdout, which was closed.
    M = pc.matrix(np.eye(2))
    for bad in (True, False, 1, 2.5, None):
        with pytest.raises(TypeError):
            pc.save_npy(M, bad)
        with pytest.raises(TypeError):
            pc.save_npz(M, bad)
    os.fstat(1)
    os.fstat(0)


def test_matrix_power_refuses_a_vector_and_one_dimensional_input():
    # VERIFY 80: a vector was squared through matmul into its dot product.
    for a in (pc.vector([1.0, 2.0, 3.0]), [2.0], np.array([1.0, 2.0]), 2.0):
        with pytest.raises(np.linalg.LinAlgError, match="at least two-dimensional"):
            pc.matrix_power(a, 2)
    M = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    for n in (float("nan"), np.array([2]), 2.0):
        with pytest.raises(TypeError, match="exponent must be an integer"):
            pc.matrix_power(M, n)


def test_diagonal_offsets_are_integers():
    # VERIFY 81: int() read "1" as 1, 1.7 as 1 and -0.5 as 0.
    M = pc.matrix(np.arange(9.0).reshape(3, 3))
    for bad in ("1", 1.7, -0.5, None):
        with pytest.raises(TypeError):
            pc.diagonal(M, bad)
        with pytest.raises(TypeError):
            M.diagonal(bad)
    with pytest.raises(OverflowError):
        M.diagonal(2**70)
    assert list(M.diagonal(np.int64(1))) == [1.0, 5.0] and list(pc.diagonal(M, True)) == [1.0, 5.0]


def test_none_in_a_vector_bitwise_operation_is_not_the_inversion():
    # VERIFY 85: None marked ~v inside the binding: v | None, v ^ None and None & v of an integer
    # vector returned ~v.
    v = pc.vector(np.array([1, 2, 3], dtype=np.int32))
    for f in (lambda: v & None, lambda: None & v, lambda: v | None, lambda: None | v,
              lambda: v ^ None, lambda: None ^ v):
        with pytest.raises(TypeError, match="unsupported operand"):
            f()
    assert np.array_equal(np.asarray(~v), [-2, -3, -4])


def test_tuples_and_pycauset_vectors_index_as_arrays():
    # VERIFY 85: NumPy takes a tuple inside a key, and any integer or bool array, as an index array.
    a = np.arange(12.0).reshape(3, 4)
    M = pc.matrix(a)
    assert np.array_equal(np.asarray(M[(0, 1), (1, 2)]), a[(0, 1), (1, 2)])
    assert np.array_equal(np.asarray(M[pc.vector([0, 2])]), a[[0, 2]])
    assert np.array_equal(np.asarray(M[pc.vector([True, False, True])]), a[[True, False, True]])
    w = pc.vector([10.0, 20.0, 30.0])
    assert np.array_equal(np.asarray(w[pc.vector([2, 0])]), [30.0, 10.0])
    with pytest.raises(IndexError):
        w[pc.vector([0.5])]
    with pytest.raises(IndexError, match="too many indices"):
        w[(0, 1)]


def test_bool_arguments_are_bools():
    # VERIFY 85: nan, 2.5 and 1+1j were taken as True; set_io_trace / last_io_trace took anything.
    for bad in (float("nan"), 2.5, 1 + 1j, "no", None):
        with pytest.raises(TypeError, match="has_diagonal must be a bool"):
            pc.TriangularMatrix(3, "float64", bad)
    assert pc.TriangularMatrix(3, "float64", np.True_).has_diagonal
    with pytest.raises(TypeError):
        pc.set_io_trace(2.5)
    with pytest.raises(TypeError):
        pc.last_io_trace(2.5)


@pytest.mark.parametrize("dt", ["complex128", "complex64"])
@pytest.mark.parametrize("skew", [False, True])
def test_a_hermitian_diagonal_stays_real_under_a_real_factor(dt, skew):
    # 24b (maintainer decision): a Hermitian diagonal is real (skew-Hermitian: imaginary); its
    # other part is a structural zero under any real factor, inf and nan included. The complex
    # product gave NumPy's inf + nan i for (inf + 0i) * 2.
    n = 5
    H = (pc.SkewHermitianMatrix if skew else pc.HermitianMatrix)(n, dt)
    H[0, 1] = 1 + 2j
    H[0, 0] = complex(0, np.inf) if skew else np.inf
    H[2, 2] = complex(0, np.nan) if skew else np.nan
    H[3, 3] = 3j if skew else 3.0
    other = (lambda z: np.real(z)) if skew else (lambda z: np.imag(z))
    for s in (2.0, -1.0, 0.5, np.inf, np.nan):
        V = H * s
        for got in (np.diagonal(np.asarray(V)), np.array([V[i, i] for i in range(n)]),
                    np.diagonal(np.asarray(V.T)), np.diagonal(np.asarray(V.conj())),
                    np.diagonal(np.asarray(V.copy())), np.asarray(pc.diagonal(V)),
                    np.diagonal(np.array([np.asarray(V[i]) for i in range(n)])),
                    np.diagonal(np.asarray(V + pc.matrix(np.zeros((n, n), dtype=dt))))):
            assert np.array_equal(other(got), np.zeros(n)), (s, got)
        if np.isfinite(s):  # (under inf the off-diagonal pair is inf * 2i + inf * -2i: nan, as NumPy)
            assert not np.isnan(other(pc.sum(V)))
        assert not np.isnan(other(pc.trace(V)))


def test_complex_sum_along_an_axis_adds_and_does_not_depend_on_threads():
    # It was ones @ a: (inf + 0i) * (1 + 0i) is inf + nan i, so a column holding inf summed to
    # nan + nan i (NumPy's a.sum(axis) adds: inf + 0i); its last bits followed the thread count
    # (VERIFY 67).
    a = np.array([[np.inf + 0j, 1 + 1j], [2 + 0j, 3 - 1j]])
    for dt in (np.complex128, np.complex64):
        M = pc.matrix(a.astype(dt))
        for ax in (0, 1):
            got = M.sum(axis=ax)
            assert got.dtype == ("complex_float64" if dt == np.complex128 else "complex_float32")
            assert np.array_equal(np.asarray(got), a.astype(dt).sum(axis=ax))
    rng = np.random.default_rng(67)
    b = rng.standard_normal((300, 257)) + 1j * rng.standard_normal((300, 257))
    B = pc.matrix(b)
    before = pc.get_num_threads()
    try:
        outs = []
        for t in (1, 2, 3, 4):
            pc.set_num_threads(t)
            outs.append([np.asarray(B.sum(axis=ax)) for ax in (0, 1)])
    finally:
        pc.set_num_threads(before)
    for o in outs[1:]:
        assert all(np.array_equal(o[k], outs[0][k]) for k in (0, 1))
    assert np.allclose(outs[0][0], b.sum(axis=0)) and np.allclose(outs[0][1], b.sum(axis=1))


def test_writes_into_a_transposed_vector_honour_the_row_selection():
    # VERIFY 87: v.T is (1, n); a row selection of no rows wrote the columns anyway.
    for key in ((slice(1, 2), 3), slice(2, None), (np.array([False]), 3), (slice(0, 0), slice(None))):
        vt = pc.vector(np.arange(6.0)).T
        ref = np.arange(6.0).reshape(1, 6)
        vt[key] = -1
        ref[key] = -1
        assert np.array_equal(np.asarray(vt), ref), key
    vt = pc.vector(np.arange(6.0)).T
    vt[0, 3] = -1
    vt[:, 1] = -2
    assert np.array_equal(np.asarray(vt), [[0.0, -2.0, 2.0, -1.0, 4.0, 5.0]])


def test_a_refused_vector_write_changes_nothing():
    # VERIFY 88: the loop stopped at the value that did not convert, with the earlier ones written.
    v = pc.vector(np.zeros(4, np.int8))
    with pytest.raises(OverflowError):
        v[:] = [1, 2, 300, 4]
    assert np.array_equal(np.asarray(v), np.zeros(4))
    w = pc.vector(np.zeros(4, np.int32))
    with pytest.raises(OverflowError):  # a list converts element by element (an array casts as NumPy's astype)
        w[:] = [1.5, 2, np.inf, 4]
    assert np.array_equal(np.asarray(w), np.zeros(4))
    u = pc.vector(np.arange(4, dtype=np.int32)) * 2
    with pytest.raises(OverflowError):
        u[[0, 1, 2]] = [7, 8, 2**40]
    assert np.array_equal(np.asarray(u), [0, 2, 4, 6])


def test_an_exactly_singular_matrix_is_factored_as_numpy_factors_it():
    # VERIFY 70: the LU ran on the row-major buffer, so it factored A^T; for this matrix that
    # LU's last pivot rounds to 1e-16 and inv returned a ~5.6e15 matrix where NumPy raises.
    a = np.array([[4.0, -1.0, -10.0], [-4.0, 2.0, 8.0], [-2.0, 3.0, 0.0]])
    m = pc.matrix(a)
    with pytest.raises(np.linalg.LinAlgError):
        pc.inv(m)
    with pytest.raises(np.linalg.LinAlgError):
        pc.solve(m, pc.vector([1.0, 1.0, 1.0]))
    assert pc.det(m) == np.linalg.det(a) == 0.0
    rng = np.random.default_rng(70)
    for dt in (np.float32, np.float64, np.complex64, np.complex128):
        for n in (1, 2, 5, 33, 130):
            b = rng.standard_normal((n, n)) + n * np.eye(n)
            b = b.astype(dt) if np.dtype(dt).kind == "f" else (b + 1j * rng.standard_normal((n, n))).astype(dt)
            rhs = rng.standard_normal((n, 3)).astype(dt)
            tol = 1e-4 if dt in (np.float32, np.complex64) else 1e-10
            x = np.asarray(pc.solve(pc.matrix(b), pc.matrix(rhs)))
            np.testing.assert_allclose(x, np.linalg.solve(b, rhs), rtol=tol, atol=tol)
            np.testing.assert_allclose(np.asarray(pc.inv(pc.matrix(b))), np.linalg.inv(b), rtol=tol, atol=tol)
            if n <= 5:  # det grows like n^n: n = 33 is past float32
                np.testing.assert_allclose(pc.det(pc.matrix(b)), np.linalg.det(b), rtol=tol)


def test_a_vector_compared_with_a_two_dimensional_operand_is_two_dimensional():
    # VERIFY 66: v < M with M of shape (1, n) gave shape (n,); NumPy gives (1, n).
    vals = np.array([1, 2, 3])
    rights = [pc.matrix(np.full((1, 3), 2)), np.full((1, 3), 2), np.full((2, 3), 2), np.full(3, 2), 2]
    for v, a in ((pc.vector(vals), vals), (pc.UnitVector(3, 1), np.array([0.0, 1.0, 0.0]))):
        for r in rights:
            want = a < (np.asarray(r) if isinstance(r, pc.MatrixBase) else r)
            for got in (v < r, v == r):
                assert tuple(got.shape) == want.shape, (type(r), got.shape)
            np.testing.assert_array_equal(np.asarray(v < r), want)


def test_an_empty_tuple_key_is_the_whole_matrix():
    # VERIFY 95: M[()] raised "too many indices"; NumPy reads and writes the whole array.
    for M in (pc.matrix(np.arange(6.0).reshape(2, 3)), pc.causal_matrix(4), pc.symmetric(np.eye(3))):
        want = np.asarray(M)
        got = M[()]
        assert type(got) is type(M) and tuple(got.shape) == want.shape
        np.testing.assert_array_equal(np.asarray(got), want)
        M[()] = 0
        assert not np.asarray(M).any()


@pytest.mark.parametrize("n", [5, 301, 4097])
def test_a_bit_matrix_times_int64_is_exact_when_only_a_partial_sum_leaves_int64(n):
    # VERIFY 65: C @ v raised OverflowError when a partial sum left int64 though the result fits.
    big = 2**63 - 1
    c = np.zeros((n, n), bool)
    c[0, 1:] = True
    v = np.zeros(n, np.int64)
    v[1:] = np.tile(np.array([big, big, -big, -big], np.int64), (n - 1) // 4)
    for A in (pc.causal_matrix(c), pc.matrix(c)):
        assert not np.asarray(A @ pc.vector(v)).any()
        assert not np.asarray(pc.vector(v) @ A.T).any()
    v[-4:] = big  # the sum of the last four is now 4 (2^63 - 1): past int64
    with pytest.raises(OverflowError):
        pc.causal_matrix(c) @ pc.vector(v)


def test_storage_past_the_backing_disk_raises_memory_error_at_once(tmp_path):
    # VERIFY 99 / 100: the backing file was sized sparse, so a file past the disk's free space died
    # with SIGBUS at the first write past it; causet(n=10**8) drew points for 68 s, then raised
    # RuntimeError. Both are MemoryError now, before any work, and the file is removed.
    import time

    old_dir = pc._storage_root()
    pc.set_backing_dir(str(tmp_path))
    try:
        for make in (lambda: pc.causet(n=10**8, seed=1), lambda: pc.ones((10**8, 10**8))):
            t = time.perf_counter()
            with pytest.raises(MemoryError, match="bytes"):
                make()
            assert time.perf_counter() - t < 20
            assert not [p for p in os.listdir(tmp_path) if p.endswith(".pycauset-tmp")]
    finally:
        pc.set_backing_dir(old_dir)


def test_causet_argument_checks_of_tester_d():
    # VERIFY 101: causal_matrix's seed went to pybind11 unchecked (a signature dump; True was 1).
    for bad, err in ((-1, ValueError), (2**64, ValueError), (1.0, TypeError), (True, TypeError)):
        with pytest.raises(err, match="seed"):
            pc.causal_matrix(4, seed=bad)
    a = np.asarray(pc.causal_matrix(40, seed=np.uint64(5)))
    np.testing.assert_array_equal(a, np.asarray(pc.causal_matrix(40, seed=5)))
    s1, s2 = pc.causal_matrix(40, seed="run A"), pc.causal_matrix(40, seed="run A")
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    # VERIFY 102: NumPy scalars as density were "not a positive finite number".
    assert pc.causet(density=np.float32(50.0), seed=1).n == pc.causet(density=50, seed=1).n
    assert pc.causet(density=np.int64(50), seed=1).n == pc.causet(density=50.0, seed=1).n
    for bad in (True, "5"):
        with pytest.raises(TypeError, match="density"):
            pc.causet(density=bad, seed=1)
    # VERIFY 104: points of the wrong length, string bounds, a non-square matrix.
    st3 = pc.spacetime.MinkowskiDiamond(3)
    with pytest.raises(ValueError, match="coordinates"):
        st3.is_causal(np.array([0.0, 0.0]), np.array([0.5, 0.1]))
    assert st3.is_causal([0.0, 0.0, 0.0], [0.5, 0.1, 0.0])
    c = pc.causet(n=100, seed=1)
    with pytest.raises(TypeError, match="dmin"):
        c.myrheim_meyer_dimension(dmin="1")
    with pytest.raises(ValueError, match="square"):
        pc.causet(matrix=pc.zeros((3, 4), dtype="bool"))
    # VERIFY 105: no pairs, no fraction.
    assert np.isnan(pc.synthetic.chain(1).relation_fraction()) and np.isnan(pc.synthetic.chain(0).relation_fraction())
    assert pc.synthetic.chain(2).relation_fraction() == 1.0


def test_a_triangular_inverse_has_no_negative_zeros_on_any_thread_count():
    # VERIFY 106: ?trtri wrote -0.0 for unrelated pairs of inv(I - C), a different number on 1 and 2
    # threads (n = 200: 18,120 / 11,910); NumPy's inverse has 0.0.
    threads = pc.get_num_threads()
    c = pc.causet(n=300, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=204)
    try:
        results = []
        for th in (1, 2):
            pc.set_num_threads(th)
            Z = np.asarray(pc.inv(pc.identity(300) - c.C))
            assert not (np.signbit(Z) & (Z == 0)).any()
            results.append(Z)
        np.testing.assert_array_equal(results[0], results[1])
        Z = np.asarray(pc.inv(pc.identity(2) - pc.synthetic.antichain(2).C))
        assert not np.signbit(Z).any()
    finally:
        pc.set_num_threads(threads)


def test_a_single_precision_determinant_is_in_float32_range():
    # VERIFY 98: det of a float32 matrix past float32's range was finite (1e60); NumPy's is inf.
    for dt in ("float32", "complex_float32"):
        m = pc.matrix(np.eye(3) * 1e20, dtype=dt)
        assert np.isinf(abs(pc.det(m)))
        assert pc.det(pc.matrix(np.eye(3) * 1e-20, dtype=dt)) == 0.0
        small = pc.matrix(np.eye(3) * 1e10, dtype=dt)
        assert abs(pc.det(small)) == pytest.approx(1e30, rel=1e-6)
        assert np.isinf(abs(pc.det(small * 1e5)))  # derived from the cached det(small): 1e45
    assert pc.det(pc.matrix(np.eye(3) * 1e20)) == pytest.approx(1e60)  # float64 keeps its range


def test_an_integer_factor_past_two_to_the_53_is_exact_or_materialised():
    # VERIFY 111: 2**53 + 1 converted to the double 2**53 passed the bound, so A * (2**53 + 1) was
    # A * 2**53 (a lazy view with a double factor).
    k = 2**53 + 1
    A = pc.matrix(np.array([[1, 3]], np.int64))
    assert np.asarray(A * k).tolist() == [[k, 3 * k]]
    assert np.asarray(pc.vector([True, False]) * k).tolist() == [k, 0]
    C = pc.causal_matrix(np.array([[0, 1], [0, 0]], bool))
    assert int((k * C)[0, 1]) == k
    assert np.asarray(A * -k).tolist() == [[-k, -3 * k]]
    assert np.asarray(A * 2**53).tolist() == [[2**53, 3 * 2**53]]


def test_axis_reductions_of_a_transposed_or_empty_vector_follow_numpy():
    # VERIFY 112, 114, 118: mean(axis=0) of an empty vector divided by zero; v.T's (1, n) shape was
    # ignored by sum / mean / any / all with an axis; all(axis=1.0) named sum.
    e = pc.vector(np.zeros(0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.isnan(e.mean(axis=0))
    v = pc.vector([1.0, 2.0, 3.0])
    a = np.array([1.0, 2.0, 3.0])[None, :]
    for axis in (0, 1, -1, -2):
        np.testing.assert_array_equal(np.asarray(pc.sum(v.T, axis=axis)).ravel(), a.sum(axis=axis))
        np.testing.assert_array_equal(np.asarray(v.T.mean(axis=axis)).ravel(), a.mean(axis=axis))
        np.testing.assert_array_equal(np.asarray(v.T.any(axis=axis)).ravel(), a.any(axis=axis))
    with pytest.raises(np.exceptions.AxisError):
        v.T.sum(axis=2)
    with pytest.raises(np.exceptions.AxisError):
        v.sum(axis=1)
    M = pc.matrix(np.eye(2))
    with pytest.raises(TypeError, match="all"):
        M.all(axis=1.0)


def test_zero_length_matrix_vector_products_print_nothing(capfd):
    # VERIFY 72: a gemv with leading dimension 0 made OpenBLAS print "On entry to DGEMV parameter
    # number 6 had an illegal value" (zero-length axis sums and products).
    for dt in ("float64", "float32", "complex128"):
        Z = pc.matrix(np.zeros((0, 0)), dtype=dt)
        assert np.asarray(Z.sum(axis=0)).shape == (0,)
        assert np.asarray(pc.vector(np.zeros(0), dtype=dt) @ Z).shape == (0,)
        assert np.asarray(Z @ pc.vector(np.zeros(0), dtype=dt)).shape == (0,)
        R = pc.matrix(np.zeros((3, 0)), dtype=dt)
        np.testing.assert_array_equal(np.asarray(R @ pc.vector(np.zeros(0), dtype=dt)), np.zeros(3))
        np.testing.assert_array_equal(np.asarray(R.sum(axis=1)), np.zeros(3))
    out, err = capfd.readouterr()
    assert "illegal value" not in out + err and "On entry" not in out + err


def test_cond_matrix_rank_and_norm_edges_of_tester_e():
    # VERIFY 123: cond of a non-square matrix returned inf for the orders that need the inverse.
    a = np.array([[1.0, 1.0, 2.0], [3.0, 5.0, 5.0]])
    for p in (1, -1, np.inf, -np.inf, "fro", "nuc"):
        for M in (pc.matrix(a), pc.matrix(a).T):
            with pytest.raises(np.linalg.LinAlgError, match="square"):
                pc.cond(M, p)
    assert pc.cond(pc.matrix(a)) == pytest.approx(np.linalg.cond(a))
    # VERIFY 125: a negative tol counts every singular value; 1-D inputs are vectors.
    assert pc.matrix_rank(pc.matrix(np.diag([1.0, 0.0])), tol=-1.0) == 2
    assert pc.matrix_rank(pc.vector([1.0, 2.0])) == 1
    assert pc.matrix_rank([0.0, 0.0]) == 0
    assert pc.norm([3.0, 4.0], 1) == 7.0
    assert pc.norm([[3.0, 4.0]], 1) == 4.0


@pytest.mark.parametrize("dt", ["complex_float16", "complex_float32", "complex_float64"])
def test_complex_axis_sums_add_so_inf_and_nan_stay_in_their_part(dt):
    # VERIFY 108, 122: an axis sum was a product with ones: 0 * inf made inf + 0i nan + nan i
    # (complex_float16 kept that route after 86 fixed the others).
    a = np.array([[np.inf + 0j, 1], [2, 3]])
    M = pc.matrix(a, dtype=dt)
    for axis in (0, 1):
        np.testing.assert_array_equal(np.asarray(M.sum(axis=axis)).astype(complex), a.sum(axis=axis))
    b = np.array([[complex(np.nan, 1)], [2]])
    np.testing.assert_array_equal(np.asarray(pc.matrix(b, dtype=dt).sum(axis=0)).astype(complex), b.sum(axis=0))
    assert str(M.sum(axis=0).dtype) == dt


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_a_half_precision_structured_matrix_keeps_its_class_under_a_complex_factor(dt):
    # VERIFY 124: a complex scalar times a float16 triangular / diagonal / symmetric / identity
    # matrix was a DenseMatrix (eigvals then took ?geev's order); every other dtype keeps the class.
    T = pc.TriangularMatrix(3, dtype=dt, has_diagonal=True)
    T[:, :] = np.triu([[1, 2, 3], [0, 5, 6], [0, 0, 9]])
    S = pc.SymmetricMatrix(2, dtype=dt)
    S[:, :] = [[1, 2], [2, 3]]
    D = pc.diag(pc.vector([1.0, 2.0], dtype=dt))
    I = pc.identity(2, dtype=dt)
    for X, cls in ((T, "TriangularMatrix"), (D, "DiagonalMatrix"), (S, "SymmetricMatrix"),
                   (I, "DiagonalMatrix" if dt == "float16" else "IdentityMatrix")):  # complex: its factor view
        for s in (1j, 2.5 + 1j):
            R = s * X
            assert type(R).__name__ == cls and str(R.dtype) == "complex_float16"
            want = np.asarray(X).astype(np.complex128) * s
            np.testing.assert_array_equal(np.asarray(R).astype(np.complex128),
                                          want.astype(np.complex64).astype(np.complex128))
    np.testing.assert_array_equal(np.asarray(pc.eigvals(1j * T.T)).astype(complex), [1j, 5j, 9j])


def test_tester_g_symmetry_with_nan_bitwise_uint64_and_vector_matrix_shapes():
    # VERIFY 129: a nan mirrored by a nan is symmetric (NumPy's array_equal(equal_nan=True)).
    nan = np.nan
    for a in (np.array([[nan, 2.0], [2.0, 1.0]]), np.array([[1.0, nan], [nan, 1.0]])):
        np.testing.assert_array_equal(np.asarray(pc.symmetric(a)), a)
    np.testing.assert_array_equal(np.asarray(pc.hermitian(np.array([[1.0, nan], [nan, 1.0]], complex))),
                                  np.array([[1.0, nan], [nan, 1.0]], complex))
    np.testing.assert_array_equal(np.asarray(pc.antisymmetric(np.array([[0.0, nan], [nan, 0.0]]))),
                                  np.array([[0.0, nan], [nan, 0.0]]))
    with pytest.raises(ValueError):
        pc.symmetric(np.array([[1.0, nan], [2.0, 1.0]]))
    # VERIFY 130: int64 with uint64 on the broadcast and scalar routes is NumPy's TypeError.
    M = pc.matrix(np.array([[1, 2]], np.int64))
    for other in (np.uint64(3), pc.matrix(np.array([[1]], np.uint64)), pc.matrix(np.array([[1, 2]], np.uint64))):
        with pytest.raises(TypeError, match="no common integer dtype"):
            M & other
    with pytest.raises(TypeError):
        pc.matrix(np.array([[1, 2], [3, 4]], np.int16)) & pc.vector(np.array([1, 2], np.uint64))
    # VERIFY 131: v & M with a one-row M is (1, n), as v + M and NumPy.
    v = pc.vector(np.array([3, 1], np.int64))
    for r in (v & M, v | M, v ^ M, pc.bitwise_nand(v, M), M & v):
        assert r.shape == (1, 2)
    np.testing.assert_array_equal(np.asarray(v & M), np.array([3, 1]) & np.array([[1, 2]]))
    assert (v & v).shape == (2,)


@pytest.mark.parametrize("dt", ["float16", "float32", "complex_float16", "complex_float32"])
def test_a_scaled_single_precision_view_does_not_derive_from_the_cached_unscaled_answer(dt):
    # VERIFY 121: det / eigvals / inv of 2.5 * D were derived in double from D's cached answers
    # once those existed; the view's values are rounded to the storage's precision, so the answer
    # depended on what had been computed before.
    d = np.array([3.371, 1.13])
    fresh = pc.diag(pc.vector(d, dtype=dt))
    want = (pc.det(2.5 * fresh), np.asarray(pc.eigvals(2.5 * fresh)), np.asarray(pc.inv(2.5 * fresh)))
    D = pc.diag(pc.vector(d, dtype=dt))
    pc.eigvals(D), pc.det(D), pc.inv(D)
    got = (pc.det(2.5 * D), np.asarray(pc.eigvals(2.5 * D)), np.asarray(pc.inv(2.5 * D)))
    assert got[0] == want[0]
    np.testing.assert_array_equal(got[1], want[1])
    np.testing.assert_array_equal(got[2], want[2])
    assert pc.det(-D) == pc.det(D)  # a negation still derives (exact)


def test_a_product_of_scaled_views_whose_factors_compose_out_of_range_uses_their_values():
    # VERIFY 119: s t (A @ B) with s t = 1e400 (inf) or 1e-400 (0) gave inf / nan / 0 where the
    # values (s A) @ (t B) are in range.
    A = pc.matrix(np.eye(2) * 1e-150)
    B = pc.matrix(np.eye(2) * 1e150)
    np.testing.assert_allclose(np.asarray((1e200 * A) @ (1e200 * A)), np.eye(2) * 1e100)
    np.testing.assert_allclose(np.asarray((1e-200 * B) @ (1e-200 * B)), np.eye(2) * 1e-100)
    np.testing.assert_allclose(np.asarray((1e-200 * B) @ (1e-200 * pc.vector([1e150, 1e150]))), [1e-100, 1e-100])
    np.testing.assert_allclose(np.asarray((1e-200 * pc.vector([1e150, 1e150])) @ (1e-200 * B)), [1e-100, 1e-100])
    Z = pc.matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))
    E = pc.matrix(np.array([[0.0, 0.0], [0.0, 1.0]]))
    np.testing.assert_array_equal(np.asarray((1e200 * Z) @ (1e200 * E)), np.zeros((2, 2)))
    assert pc.sum((1e-200 * B) @ (1e-200 * B)) == pytest.approx(2e-100)


def test_reductions_products_and_wider_operations_of_a_scaled_half_or_single_view_read_its_rounded_values():
    # VERIFY 109 / 120 (routes of 38): sum, mean, norm, axis sums, products and element-wise ops
    # with a wider operand used the unrounded product k * x.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        A = pc.matrix(np.array([[1.0, -2.0], [3.0, 4.0]], np.float32))
        V = 1e300 * A
        e = np.asarray(V)
        assert np.isnan(V.sum()) and np.isnan(e.sum())
        np.testing.assert_array_equal(np.asarray(V.sum(axis=0)), e.sum(axis=0))
        assert (1e-300 * A).sum() == 0.0
    S = pc.matrix(np.array([[16777215.0]], np.float32)) * 3
    assert S.sum() == 50331644.0 and S.mean() == 50331644.0 and pc.norm(S) == 50331644.0
    X = 2.5 * pc.matrix(np.array([[0.1, 0.7]], np.float32))
    assert pc.norm(X) == np.linalg.norm(np.asarray(X).astype(np.float64))
    assert pc.norm(1e-300 * pc.identity(3, dtype="float32")) == 0.0
    np.testing.assert_array_equal(np.asarray(X @ pc.matrix(np.ones((2, 1), np.float32))),
                                  np.asarray(X) @ np.ones((2, 1), np.float32))
    h = pc.vector(np.array([138.4], np.float16)) * 3
    assert h.sum() == 415.0 and h.mean() == 415.0
    assert np.asarray(h * pc.vector(np.ones(1)))[0] == 415.0
    H = pc.matrix(np.array([[138.4]], np.float16)) * 3
    assert np.asarray(H + pc.matrix(np.zeros((1, 1), np.float32)))[0, 0] == 415.0
    o = pc.vector(np.array([30000.0 + 0j], np.complex64), dtype="complex_float16") * 3
    assert np.isinf(np.asarray(o + pc.vector(np.zeros(1)))[0].real) and np.isinf(o.sum().real)


def test_tester_h_antisymmetric_from_triangular_diagonal_and_seed_and_size_checks():
    """VERIFY 146: AntiSymmetricMatrix.from_triangular dropped a non-zero diagonal (now ValueError,
    as pc.antisymmetric); 147: transitive_percolation took a bool or float seed, causet a bool n."""
    import pytest
    u = np.triu(np.arange(1.0, 10.0).reshape(3, 3))
    tri = pc.TriangularMatrix(3, has_diagonal=True)
    for i in range(3):
        for j in range(i, 3):
            tri[i, j] = u[i, j]
    with pytest.raises(ValueError, match="zero"):
        pc.AntiSymmetricMatrix.from_triangular(tri)
    for i in range(3):
        tri[i, i] = 0.0
    a = pc.AntiSymmetricMatrix.from_triangular(tri)
    u = np.triu(u, 1)
    np.testing.assert_array_equal(np.asarray(a), u - u.T)
    for seed in (True, 1.5):
        with pytest.raises(TypeError, match="seed"):
            pc.synthetic.transitive_percolation(0.5, 4, seed=seed)
    with pytest.raises(TypeError, match="bool"):
        pc.causet(n=True)


def test_tester_h_argument_errors_are_numpys_not_the_bindings():
    """VERIFY 149 / 150: solve / lstsq with a vector, eigen counts that are not integers or
    past a C int, sizes past 2**63, a bool byte ceiling and a bad max_points gave pybind11's
    "incompatible function arguments" or were taken as 1."""
    from pycauset import vis

    import pytest
    s = pc.matrix(np.triu(np.ones((4, 4)), 1) - np.tril(np.ones((4, 4)), -1))
    v = pc.vector([1.0, 2.0])
    for f in (pc.solve, pc.lstsq):
        with pytest.raises(np.linalg.LinAlgError, match="1-dimensional"):
            f(v, v)
    with pytest.raises(np.linalg.LinAlgError, match="1-dimensional"):
        pc.solve([], [1.0])
    for k in (None, "x", 1.5, True):
        for f in (pc.eig_skew, pc.eigvals_skew, pc.eigvals_arnoldi):
            with pytest.raises(TypeError, match="integer"):
                f(s, k)
    assert pc.eig_skew(s, 2**70)[0].size == 4 and pc.eigvals_skew(s, 2**70).size == 4
    with pytest.raises(ValueError, match="exceeds"):
        pc.eigvals_arnoldi(s, 2**70)
    for f in (lambda: pc.zeros(2**70), lambda: pc.ones((2, 2**70)), lambda: pc.empty(2**70),
              lambda: pc.identity(2**70), lambda: pc.identity([2, 2**70]), lambda: pc.causal_matrix(2**70)):
        with pytest.raises(ValueError, match="Maximum allowed dimension"):
            f()
    with pytest.raises(TypeError):
        pc.set_export_max_bytes(True)
    with pytest.raises(ValueError):
        vis._subset(10, -1, False, "plot_hasse")
    with pytest.raises(TypeError):
        vis._subset(10, 2.5, False, "plot_hasse")
    assert vis._subset(10, 20, False, "plot_hasse") == (None, "")


@pytest.mark.parametrize("make", [lambda: pc.symmetric(np.eye(3)), lambda: pc.hermitian(np.eye(3) + 0j),
                                  lambda: pc.antisymmetric(np.array([[0.0, 1.0], [-1.0, 0.0]]))])
def test_a_closed_symmetric_family_matrix_raises_instead_of_crashing(make):
    """VERIFY 55: element reads, writes and str() of a closed Symmetric / Hermitian /
    AntiSymmetric matrix read freed storage (an access violation)."""
    s = make()
    s.close()
    for f in (lambda: s[0, 1], lambda: s.__setitem__((0, 1), 1), lambda: str(s), lambda: s.T[0, 1]):
        with pytest.raises(ValueError, match="closed"):
            f()


@pytest.mark.parametrize("make", [lambda: pc.zeros((2**61,)), lambda: pc.zeros((2**60, 2)),
                                  lambda: pc.DiagonalMatrix(2**61), lambda: pc.zeros((2**32, 2**32), dtype="int8")])
def test_a_shape_past_two_to_the_63_bytes_is_refused(make):
    """VERIFY 54: the byte count wrapped past 2**64: pc.zeros((2**61,)) was accepted with no
    storage; reads were garbage and a write crashed. NumPy's ValueError now."""
    with pytest.raises(ValueError, match="too big"):
        make()


@pytest.mark.parametrize("view", [lambda a: a.T, lambda a: a.H])
def test_eigvals_after_the_transpose_is_a_fresh_answer(view):
    """VERIFY 152: once eigvals(A.T) was cached, eigvals(A) of a general matrix came back in A.T's
    order (LAPACK orders a matrix and its transpose differently); the other way round too."""
    a = np.random.default_rng(0).standard_normal((4, 4))
    A = pc.matrix(a)
    pc.eigvals(view(A))
    np.testing.assert_array_equal(np.asarray(pc.eigvals(A)), np.asarray(pc.eigvals(pc.matrix(a))))
    B = pc.matrix(a)
    pc.eigvals(B)
    np.testing.assert_array_equal(np.asarray(pc.eigvals(B.T)), np.asarray(pc.eigvals(pc.matrix(a.T.copy()))))


def test_read_only_properties_name_themselves():
    """VERIFY 155: assigning to A.T, A.shape or A.dtype said "property '' of ... has no setter"."""
    import sys
    A = pc.matrix([[1.0]])
    for name in ("T", "H", "shape", "dtype"):
        with pytest.raises(AttributeError) as e:
            setattr(A, name, 1)
        if sys.version_info >= (3, 13):
            assert f"'{name}'" in str(e.value)


def test_tester_j_export_ignores_the_reserve_and_settings_take_any_byte_count():
    """VERIFY 157: below the memory reserve, np.asarray of a 2 x 2 matrix raised "would not fit in
    free RAM" (the reserve was subtracted; it is for PyCauset's own objects). 162: an export
    ceiling from 2**63 was a raw pybind11 TypeError."""
    M = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    old = pc.get_memory_reserve()
    pc.set_memory_reserve(10**15)
    try:
        np.testing.assert_array_equal(np.asarray(M), [[1.0, 2.0], [3.0, 4.0]])
        assert M.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    finally:
        pc.set_memory_reserve(old)
    for ceiling in (2**63, 2**64 - 1):
        pc.set_export_max_bytes(ceiling)
        try:
            assert np.asarray(M).shape == (2, 2)
        finally:
            pc.set_export_max_bytes(None)


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_FSIZE is POSIX")
def test_save_that_cannot_write_raises_oserror_naming_the_file(tmp_path):
    """VERIFY 160: a save the disk refused raised RuntimeError "writing the payload failed"; NumPy
    raises OSError. A file-size limit stands in for a full disk."""
    import subprocess
    import textwrap
    target = tmp_path / "m.pycauset"
    code = textwrap.dedent(f"""
        import resource, signal
        import pycauset as pc
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, resource.RLIM_INFINITY))
        try:
            pc.save(pc.ones((1000, 1000)), {str(target)!r})
        except OSError as e:
            print("OSError", e.errno, e.filename)
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.stdout.split() == ["OSError", "27", str(target)], out.stderr
    assert list(tmp_path.iterdir()) == []


def test_a_small_object_stays_in_ram_below_the_reserve():
    """VERIFY 156: with the free RAM below the reserve, every new object went to a file, even a
    2 x 2 result or a row read (milliseconds each; a loop of row reads took seconds). Below 1 MiB
    an object stays in RAM; a larger one still goes to a file."""
    M = pc.matrix(np.ones((300, 300)))
    old = pc.get_memory_reserve()
    pc.set_memory_reserve(10**15)
    try:
        assert pc.vector([1.0, 2.0, 3.0]).backing_file == ":memory:"
        assert M[3].backing_file == ":memory:" and (M[0:2, 0:2] @ M[0:2, 0:2]).backing_file == ":memory:"
        assert pc.ones((400, 400)).backing_file.endswith(".pycauset-tmp")
    finally:
        pc.set_memory_reserve(old)


def _astype_sources():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
    t = pc.TriangularMatrix(5, dtype="complex_float64", has_diagonal=True)
    for i in range(5):
        for j in range(i, 5):
            t[i, j] = a[i, j]
    s = pc.symmetric(np.round(4 * (a.real + a.real.T)))
    return {"T": t, "T.T": t.T, "3T": 3 * t, "D": pc.diag(pc.vector(a[0])), "S": s, "-S": -s,
            "Sc": pc.symmetric(a + a.T), "H": pc.hermitian(a + a.conj().T), "K": pc.antisymmetric(a.real - a.real.T),
            "Kc": pc.antisymmetric(a - a.T), "SH": pc.matrix(a - a.conj().T) * 1}


@pytest.mark.parametrize("target", ["bool", "int8", "int16", "int64", "uint8", "float16", "float32", "float64",
                                    "complex_float16", "complex_float32", "complex_float64"])
def test_astype_keeps_the_class_where_the_target_dtype_has_it(target):
    """VERIFY 127: astype dropped the class where the target dtype has it (complex triangle /
    diagonal / symmetric to a real dtype, symmetric to bool, a transposed triangle to bool or
    float16, scaled views to half precision: ~1,900 of 2,700 casts were dense)."""
    import warnings
    expected = {"T": "Triangular", "T.T": "Triangular", "3T": "Triangular", "D": "Diagonal", "S": "Symmetric",
                "-S": "Symmetric", "Sc": "Symmetric", "H": "Hermitian", "K": "AntiSymmetric", "Kc": "AntiSymmetric"}
    real = not target.startswith("complex")
    for name, m in _astype_sources().items():
        if name not in expected:
            continue
        cls = expected[name]
        if real and cls == "Hermitian":
            cls = "Symmetric"
        if cls == "AntiSymmetric" and target in ("int8", "int16", "int64", "uint8", "bool"):
            cls = None  # an integer cast can break a negated pair (-128); bool's pattern is symmetric
            if target == "bool":
                cls = "Symmetric"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = m.astype(target)
            ref = np.asarray(m).astype(np.complex128 if not real else np.float64)
            want = ref != 0 if target == "bool" else np.asarray(pc.matrix(ref).astype(target))
        if cls is not None:
            assert type(r).__name__ == cls + "Matrix", (name, target, type(r).__name__)
        assert str(r.dtype) == target
        np.testing.assert_array_equal(np.asarray(r), want, err_msg=f"{name} -> {target}")


def test_a_zero_dimensional_array_is_a_scalar_operand():
    """VERIFY 113: a 0-d array was refused by vector arithmetic (TypeError) and by every
    comparison ("Unsupported array rank"); matrix arithmetic took it. NumPy: a scalar."""
    v, M, z = pc.vector([1.0, 2.0]), pc.matrix([[1.0, 2.0], [3.0, 4.0]]), np.array(2.0)
    vn, Mn = np.array([1.0, 2.0]), np.array([[1.0, 2.0], [3.0, 4.0]])
    for got, want in ((v * z, vn * z), (z * v, z * vn), (v - z, vn - z), (v < z, vn < z), (v == z, vn == z),
                      (M < z, Mn < z), (z < M, z < Mn), (M != z, Mn != z)):
        assert to_np(got).dtype == want.dtype
        np.testing.assert_array_equal(to_np(got), want)
    i8 = pc.vector([1, 2], dtype="int8") * np.array(2, dtype=np.int8)
    assert i8.dtype == "int8" and i8.tolist() == [2, 4]


def test_astype_uint64_keeps_values_from_two_to_the_63():
    """VERIFY 164: astype("uint64") of float and complex values in [2^63, 2^64) gave 2^63 (the
    integer kernels compute uint64 in int64, which saturates). Values in range only: NumPy's own
    out-of-range results differ between platforms."""
    # (2^64 - 2^41: below 2^64 in float32 too, whose spacing there is 2^40; 2^64 - 4096 rounded to
    # 2^64, out of range, where NumPy gives 0 on Linux and 2^63 on Windows.)
    v = np.array([1e19, 2.0**63 + 2048, 1.8e19, 2.0**63, 5.0, 0.0, 3.75, 2.0**64 - 2.0**41])
    a = np.zeros((4, 4))
    a[np.triu_indices(4)] = np.concatenate([v, v[:2]])
    want = a.astype(np.uint64)
    for m in (pc.matrix(a), pc.matrix(a.astype(np.float32)), pc.matrix(a + 0.5j)):
        np.testing.assert_array_equal(np.asarray(m.astype("uint64")), m_want := np.asarray(m).real.astype(np.uint64))
        assert m_want.max() >= 2**63
    np.testing.assert_array_equal(np.asarray(pc.vector(v).astype("uint64")), v.astype(np.uint64))
    t = pc.TriangularMatrix(4, has_diagonal=True)
    for i, j in zip(*np.triu_indices(4)):
        t[int(i), int(j)] = a[i, j]
    r = t.astype("uint64")
    assert type(r).__name__ == "TriangularMatrix"
    np.testing.assert_array_equal(np.asarray(r), want)


def test_a_scaled_half_view_sums_its_rounded_values_and_means_add_in_float32():
    # VERIFY 172: (2 M) of float16 holds inf / -inf (2 * 40000); its axis sums and means read the
    # unrounded products (sum [2.], NumPy nan). NumPy's float16 mean adds in float32.
    a = np.array([[40000, -40000, 1], [1, 2, 3], [30000, 30000, -1]], dtype="float16")
    for M, A in ((pc.matrix(a), a), (pc.matrix(np.triu(a)), np.triu(a))):
        for k in (2.0, -3.0, 0.5, 1.0):
            V, R = k * M, (np.float16(k) * A).astype("float16")
            with np.errstate(all="ignore"):
                for ax in (0, 1):
                    for f in ("sum", "mean"):
                        got, exp = np.asarray(getattr(V, f)(axis=ax)), getattr(R, f)(axis=ax)
                        assert got.dtype == exp.dtype, (k, f, ax)
                        np.testing.assert_allclose(got.astype(float), exp.astype(float), rtol=2e-3,
                                                   err_msg=f"{k} {f} {ax}")


def test_a_false_entry_times_inf_or_nan_is_nan_in_a_dense_bool_product():
    # VERIFY 169: the bit kernel added the x_j of the set bits only; a dense bool matrix has no
    # structural zeros, so False * inf is nan (NumPy). A triangle's zeros stay skipped.
    rng = np.random.default_rng(169)
    for n in (2, 3, 17, 64, 65, 200):
        B = rng.random((n, n)) < 0.5
        for bad in (np.inf, -np.inf, np.nan):
            for dt in ("float64", "float32"):
                x = rng.random(n).astype(dt)
                x[rng.integers(n)] = bad
                with np.errstate(all="ignore"):
                    np.testing.assert_array_equal(np.asarray(pc.matrix(B) @ pc.vector(x)), B @ x)
                    np.testing.assert_array_equal(np.asarray(pc.vector(x) @ pc.matrix(B)), x @ B)
                    np.testing.assert_array_equal(np.asarray(pc.matrix(B) @ x), B @ x)
    S = np.array([[True, False], [False, True]])
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(np.asarray(pc.matrix(S) @ np.array([1.0, np.inf])), S @ np.array([1.0, np.inf]))
    for n, p in ((3, 4), (17, 5), (70, 70)):  # bool @ float matrices, either operand transposed
        B = rng.random((n, p)) < 0.5
        F = rng.random((p, n))
        F[rng.integers(p), rng.integers(n)] = np.inf
        F[rng.integers(p), rng.integers(n)] = np.nan
        for dt in ("float64", "float32"):
            Fd = F.astype(dt)
            with np.errstate(all="ignore"):
                want = B @ Fd
                pb, pf = pc.matrix(B), pc.matrix(Fd)
                for got in (pb @ pf, pc.matrix(B.T).T @ pf, pb @ pc.matrix(Fd.T).T):
                    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5)  # nan and inf where NumPy's are


def test_comparison_with_a_list_raises_instead_of_testing_identity():
    # VERIFY 170: `v == [1, 2, 3]` was Python's identity test (False).
    v, M = pc.vector([1.0, 2.0, 3.0]), pc.matrix(np.array([[1, 2], [3, 4]]))
    for f in (lambda: v == [1.0, 2.0, 3.0], lambda: v != (1.0, 2.0, 3.0), lambda: M == [[1, 2], [3, 4]],
              lambda: [1.0, 2.0, 3.0] == v, lambda: M < [[1, 2], [3, 4]]):
        with pytest.raises(TypeError):
            f()
    assert list(v == np.array([1.0, 2.0, 3.0])) == [True, True, True]


def test_a_complex_factor_with_one_infinite_part_multiplies_as_numpy():
    # VERIFY 171: 1 * (inf + 1j) composed by std::complex was inf + nan j: every element nan + nan j.
    a = np.array([[2 + 0j, 1 + 1j, 0j, 3j]])
    for s in (complex(np.inf, 1), complex(0, np.inf), complex(-np.inf, 2), complex(1, -np.inf)):
        with np.errstate(all="ignore"):
            np.testing.assert_array_equal(np.asarray(pc.matrix(a) * s), a * s)
            np.testing.assert_array_equal(np.asarray(s * pc.vector(a[0])), s * a[0])
            np.testing.assert_array_equal(np.asarray(pc.matrix(a.astype(np.complex64)) * np.complex64(s)),
                                          a.astype(np.complex64) * np.complex64(s))


def test_asarray_of_a_list_with_a_dtype_checks_the_values_as_numpy():
    # VERIFY 175: 300 into int8 wrapped to 44, nan into int32 and a complex into float64 were silent.
    with pytest.raises(OverflowError):
        pc.asarray([[300, -1]], dtype="int8")
    with pytest.raises(ValueError):
        pc.asarray([[np.nan, 1.0]], dtype="int32")
    with pytest.raises(TypeError):
        pc.asarray([[1 + 2j, 1.0]], dtype="float64")
    assert np.asarray(pc.asarray(np.array([300]), dtype="int8")).tolist() == [44]  # an array: astype's rule
    assert pc.asarray([[1, 2]], dtype="complex_float16").dtype == "complex_float16"


def test_pickling_an_identity_keeps_its_factor_not_its_rounded_value():
    # VERIFY 165: (1e40 * I) of complex64 holds inf + 0j; the pickle multiplied that value in as
    # the factor again, and inf + 0j times the unit 1 + 0j came back inf + nan j.
    import copy
    import pickle

    cases = (1e40 * pc.identity(2, dtype="complex_float32"),
             (pc.identity(3, dtype="complex_float32") * (1 + 2j)).conj(),
             pc.identity([2, 3]) * 2.5, pc.identity(2, dtype="float16") * 1e10,
             pc.UnitVector(4, 2, dtype="complex_float64").conj(),
             pc.identity(2, dtype="complex_float64") * float("inf"))
    for X in cases:
        for Y in (pickle.loads(pickle.dumps(X)), copy.deepcopy(X)):
            assert type(Y) is type(X) and Y.dtype == X.dtype
            np.testing.assert_array_equal(np.asarray(Y), np.asarray(X))


def test_block_matrix_results_pickle_and_deep_copy():
    # VERIFY 166: a result grid's blocks are thunks (a closure and a lock): pickle and deepcopy raised.
    import copy
    import pickle

    A = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    BM = pc.matrix(((A, A), (A, A)))
    for P in (BM @ BM, BM + BM, 2 * BM, BM.T, -BM):
        for R in (pickle.loads(pickle.dumps(P)), copy.deepcopy(P)):
            assert type(R) is type(P)
            np.testing.assert_array_equal(np.asarray(R), np.asarray(P))


def test_matrix_takes_rows_of_one_dimensional_arrays_vectors_and_ranges():
    # VERIFY 173: they raised "vector(...) expects 1D input; use matrix(...)" (in a call to matrix).
    a = np.array([1, -2, 3], np.int8)
    for M in (pc.matrix([a, a]), pc.array([a, a]), pc.matrix([pc.vector(a), pc.vector(a)])):
        assert M.dtype == "int8" and np.asarray(M).tolist() == [[1, -2, 3], [1, -2, 3]]
    assert pc.matrix([range(3), range(3)]).dtype == "int32"  # Python integers, as lists of them
    assert pc.matrix([a, a], dtype="float32").dtype == "float32"
    with pytest.raises(ValueError):
        pc.matrix([a, np.ones(2)])
    with pytest.raises(TypeError):
        pc.matrix([np.ones((2, 2))])


def test_transpose_takes_numpys_axes():
    # VERIFY 177: M.transpose(1, 0), np.moveaxis and np.rollaxis gave a raw signature dump.
    A = np.arange(6.0).reshape(2, 3)
    M = pc.matrix(A)
    for f in (lambda X: X.transpose(), lambda X: X.transpose(1, 0), lambda X: X.transpose((1, 0)),
              lambda X: X.transpose(0, 1), lambda X: X.transpose(None), lambda X: X.transpose(-1, 0),
              lambda X: np.moveaxis(X, 0, 1), lambda X: np.rollaxis(X, 1), lambda X: np.transpose(X)):
        np.testing.assert_array_equal(np.asarray(f(M)), f(A))
    with pytest.raises(np.exceptions.AxisError):
        M.transpose(2, 0)
    with pytest.raises(ValueError):
        M.transpose(0, 0)
    with pytest.raises(ValueError):
        M.transpose(1)
    with pytest.raises(TypeError):
        M.transpose(1.0, 0)


def test_tester_l_and_k_argument_errors_and_messages():
    # VERIFY 168 / 179: astype(None) and get(2**64, 0) gave signature dumps, bool(empty) named the
    # wrong case, a datetime64 operand raised ValueError (every other unsupported dtype TypeError).
    v, M = pc.vector([1.5, 2.0]), pc.matrix([[1, 2], [3, 4]])
    assert v.astype(None).dtype == "float64"
    with pytest.raises(IndexError):
        M[2**64, 0]
    with pytest.raises(IndexError):
        v[-(2**70)]
    with pytest.raises(ValueError, match="empty"):
        bool(pc.vector(np.zeros(0)))
    with pytest.raises(ValueError, match="empty"):
        bool(pc.matrix(np.zeros((0, 2))))
    with pytest.raises(TypeError, match="Unsupported NumPy dtype"):
        M + np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[D]")


def test_buffers_keep_their_dtype():
    # VERIFY 174: memoryview / array.array / bytearray were read as Python values (int8 -> int32,
    # float32 -> float64, uint64 overflowed).
    import array

    cases = ((memoryview(np.array([1, -2, 3], np.int8)), "int8"), (memoryview(np.array([1, 2], np.float32)), "float32"),
             (array.array("f", [1, 2]), "float32"), (bytearray(b"\x01\xff"), "uint8"),
             (memoryview(np.array([2**64 - 1], np.uint64)), "uint64"), (array.array("h", [1, 2]), "int16"))
    for src, dt in cases:
        v = pc.vector(src)
        assert v.dtype == dt and np.asarray(v).tolist() == np.asarray(src).tolist()
        assert pc.array(src).dtype == dt
    assert pc.matrix(memoryview(np.ones((2, 2), np.float32))).dtype == "float32"


def test_export_to_a_numpy_only_dtype_is_numpys_astype():
    # VERIFY 178: object / longdouble / string / datetime / structured targets raised "unsupported dtype".
    M = pc.matrix(np.arange(6.0).reshape(2, 3))
    A = np.asarray(M)
    for d in (object, np.longdouble, "U10", "S5", "datetime64[s]", [("a", "f8")]):
        r = np.asarray(M, dtype=d)
        assert r.dtype == np.dtype(d) and r.tolist() == A.astype(d).tolist()
    assert pc.to_numpy(M, dtype=object).dtype == object
    with pytest.raises(TypeError):
        np.asarray(M, dtype="nonsense")


def test_python_integer_lists_widen_when_a_value_needs_it():
    # VERIFY 8: lists of Python ints were int32 and raised OverflowError from 2**31.
    assert pc.matrix([[1, 2]]).dtype == "int32" and pc.vector([1, 2]).dtype == "int32"
    for data, dt in (([2**40, 1], "int64"), ([-(2**63), 1], "int64"), ([2**63, 1], "uint64"), ([True, 2**33], "int64")):
        for X in (pc.matrix([data]), pc.vector(data), pc.diag(data)):
            assert X.dtype == dt
        assert np.asarray(pc.vector(data)).tolist() == [int(v) for v in data]
    with pytest.raises(OverflowError):
        pc.matrix([[2**64, 1]])


def test_a_scaled_hermitian_with_inf_on_the_diagonal_reads_one_way_by_every_route():
    # VERIFY 110: the scalar and packed element-wise kernels and the bulk sum multiplied the
    # diagonal as a complex product (inf + nan i; 0 * inf = nan) where the export applies the
    # Hermitian rule (real diagonal; a zero part of the factor gives a zero part).
    a = np.array([[np.inf, 1 + 1j, 0], [1 - 1j, 2, 0], [0, 0, 1]])
    with np.errstate(all="ignore"):
        for H in (pc.hermitian(a), pc.hermitian(a.astype(np.complex64))):
            for k in (2.0, 0.0, -1.5):
                V = k * H
                E = np.asarray(V)
                for R in (V + 0, V.copy(), pc.materialize(V), 2 + V - 2):
                    np.testing.assert_array_equal(np.asarray(R), E)
                np.testing.assert_array_equal(np.asarray(V + V), E + E)
                assert V.sum() == E.sum() or (np.isnan(V.sum()) and np.isnan(E.sum()))


def test_vector_writes_take_the_matrix_path_and_keep_copies_apart():
    # VERIFY 180-182: vector writes went element by element (5-9x slower than now), a transposed
    # vector's fancy write with index arrays of mismatched lengths wrote some values before
    # raising, and `v.T[[0], j] = [False]` on bool stored True.
    vt = pc.vector([1.0, 2.0, 3.0, 4.0]).T
    with pytest.raises((IndexError, ValueError)):
        vt[np.array([0, 0, 0]), np.array([1, 3])] = -1.0
    assert np.asarray(vt).tolist() == [[1.0, 2.0, 3.0, 4.0]]
    for key, rhs in ((([0], 2), [False]), (([0, 0], 2), [False, False]), ((np.array([0]), 2), np.array([False]))):
        bt = pc.vector([True, True, True]).T
        bt[key] = rhs
        assert np.asarray(bt).tolist() == [[True, True, False]]
    it = pc.vector(np.zeros(3, np.int8)).T
    it[[0, 0], 2] = [5, 7]
    assert np.asarray(it).tolist() == [[0, 0, 7]]
    rng = np.random.default_rng(5)
    for dt in ("float64", "int32", "bool", "complex_float64", "float16"):
        npdt = {"complex_float64": "complex128"}.get(dt, dt)
        a = rng.integers(0, 9, 37).astype(npdt)
        v = pc.vector(a.copy(), dtype=dt)
        keep, T, s = v.copy(), v.T, 2 * v
        before = np.asarray(keep).copy()
        for key, val in ((slice(3, 30, 4), 1), (np.array([5, -1, 5]), [2, 3, 4]), (a > 4, 0),
                         ((Ellipsis, slice(None, 6)), np.arange(6) % 2), (slice(None, None, -3), 7)):
            a[key] = val
            v[key] = val
            np.testing.assert_array_equal(np.asarray(v), a)
        for X, E in ((keep, before), (T, before.reshape(1, -1)), (s, 2 * before)):
            np.testing.assert_array_equal(np.asarray(X), E)
    w = 2.5 * pc.vector([1.0, 2.0, 3.0])
    w[0:2] = 1.0
    assert np.asarray(w).tolist() == [1.0, 1.0, 7.5]
    c = pc.vector([1 + 1j, 2]).conj()
    c[1:] = [3j]
    assert np.asarray(c).tolist() == [1 - 1j, 3j]
    t = pc.vector([1.0, 2.0, 3.0]).T
    t[0, 1:] = [8.0, 9.0]
    assert np.asarray(t).tolist() == [[1.0, 8.0, 9.0]] and t.shape == (1, 3)


def test_a_view_whose_values_overflow_does_not_derive_from_the_cached_unscaled_answer():
    # VERIFY 186: with sum(A) = 0 cached, sum(1e308 * A) (values inf, -inf) answered 0 (NumPy on
    # the values: nan); slogdet, rank, norm 2 and inv likewise, and 5e-324 * A (subnormal values).
    def run(f, x):
        try:
            r = f(x)
        except Exception as e:  # noqa: BLE001 - the fresh call's error is the answer to match
            return type(e).__name__
        r = np.asarray(r) if isinstance(r, (pc.MatrixBase, pc.VectorBase)) else np.asarray(r, dtype=complex)
        return repr(np.round(r.astype(complex), 9).tolist())  # (nan == nan is False)

    def upper(a):
        T = pc.TriangularMatrix(2, dtype="float64", has_diagonal=True)
        for i, j in ((0, 0), (0, 1), (1, 1)):
            T[i, j] = a[i][j]
        return T

    fs = (pc.sum, pc.trace, pc.slogdet, pc.matrix_rank, lambda x: pc.norm(x, 2), pc.inv, pc.svdvals, pc.det)
    makers = (pc.matrix, lambda a: pc.matrix(np.asarray(a, complex)),
              lambda a: pc.hermitian(np.asarray(a) + np.asarray(a).T),
              lambda a: pc.diag(np.diag(a)), upper)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a in ([[3.0, 2.0], [0.0, -5.0]], [[0.3, 0.7], [0.2, 0.9]]):
            for make in makers:
                for k in (1e308, 5e-324, 1e308j, 1e-310):
                    for f in fs:
                        if isinstance(k, complex) and make is pc.matrix:
                            continue
                        fresh = run(f, k * make(a))
                        A = make(a)
                        run(f, A)
                        assert run(f, k * A) == fresh, (f, k, a)
                        B = make(a)
                        run(f, k * B)  # the overflowed view's answer must not answer B
                        assert run(f, B) == run(f, make(a)), (f, k, a)


def test_a_transposed_vector_is_a_row_in_solve_lstsq_dot_and_cross():
    # VERIFY 187: solve / lstsq / solve_triangular read v.T as a column and returned a vector
    # (NumPy and `A @ v.T` raise); dot(v, w.T) and v.dot(w.T) were the inner product (`v @ w.T`
    # is the outer one); v.T @ w.T was the inner product (NumPy raises); cross(v.T, w) was (3,).
    A = pc.matrix(np.diag([2.0, 4.0, 8.0]))
    v, w = pc.vector([2.0, 4.0, 8.0]), pc.vector([1.0, 2.0, 3.0])
    for f in (lambda: pc.solve(A, v.T), lambda: pc.lstsq(A, v.T), lambda: pc.solve_triangular(pc.diag(v), v.T),
              lambda: v.T @ w.T, lambda: pc.dot(v.T, w.T)):
        with pytest.raises(ValueError):
            f()
    outer = np.outer([2.0, 4.0, 8.0], [1.0, 2.0, 3.0])
    for r in (pc.dot(v, w.T), v.dot(w.T), v @ w.T):
        np.testing.assert_array_equal(np.asarray(r), outer)
    assert pc.dot(v.T, w) == v.T @ w == pc.dot(v, w) == 34.0
    c = pc.cross(v.T, w)
    assert c.shape == (1, 3)
    assert np.asarray(c).tolist() == [[-4.0, 2.0, 0.0]] == np.cross([[2, 4, 8]], [1, 2, 3]).tolist()
    assert pc.cross(v, w).shape == (3,)
    one = pc.vector([3.0])
    assert one.T @ pc.vector([2.0]).T == 6.0  # (1, 1) by (1, 1)
    x = pc.solve(pc.matrix([[2.0]]), pc.vector([4.0, 6.0]).T)  # b a (1, 2) row: X is (1, 2)
    assert np.asarray(x).tolist() == [[2.0, 3.0]]
    # VERIFY 191: a scalar operand scales, as NumPy's dot of a 0-d array.
    assert np.asarray(pc.dot(2.0, v)).tolist() == [4.0, 8.0, 16.0] == np.asarray(pc.dot(v, 2)).tolist()


def test_norms_of_rounding_and_infinite_views_read_the_values_the_view_exports():
    # VERIFY 197: norms of a lazily scaled half / single vector used the unrounded products, and
    # an inf factor gave nan (|f| * structural 0, and a real inf times a complex 0 part).
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        views = [pc.vector([2.0, 3.0], dtype="float16") * 65504.0, 1e-10 * pc.vector([3.0], dtype="float16"),
                 pc.vector([1 + 2j, 3 - 1j], dtype="complex_float32") * 2.7,
                 pc.vector([-np.inf, 1.0, -2.0], dtype="float16") * np.inf,
                 pc.AntiSymmetricMatrix(1, dtype="float64") * np.inf]
        views += [pc.identity(2, dtype=dt) * np.inf for dt in ("float16", "float32", "float64", "complex_float64")]
        for V in views:
            e = np.asarray(V)
            want = np.linalg.norm(e.astype(np.complex128 if np.iscomplexobj(e) else np.float64))
            got = pc.norm(V)
            assert got == pytest.approx(want, rel=1e-6, nan_ok=True), (V, got, want)
            if isinstance(V, pc.VectorBase):
                for p in (1, np.inf):
                    assert pc.norm(V, p) == pytest.approx(np.linalg.norm(e.astype(complex), p), rel=1e-6, nan_ok=True)


def test_a_complex_half_mean_along_an_axis_adds_in_single_precision():
    # VERIFY 199: summed in complex_float16, a row of 66 values of 1000 was inf + nan j.
    a = np.full((2, 66), 1000.0)
    M = pc.matrix(a + 0j, dtype="complex_float16")
    for axis in (0, 1):
        r = M.mean(axis=axis)
        assert r.dtype == "complex_float16" and np.asarray(r).tolist() == [1000.0 + 0j] * a.shape[1 - axis]


def test_an_integer_identity_product_follows_the_value_bounds():
    # VERIFY 200: (2^40 I) @ (2^40 I) of int64 was an int64 identity of factor 2^80 (INT64_MIN).
    V = 2**40 * pc.identity(2, dtype="int64")
    with pytest.raises(OverflowError):
        V @ V
    W = 100 * pc.identity(2, dtype="int8")
    P = W @ W
    assert P.dtype == "int16" and np.asarray(P).tolist() == [[10000, 0], [0, 10000]]
    assert (pc.identity(3, dtype="int32") @ pc.identity(3, dtype="int32")).dtype == "int32"


def test_an_antisymmetric_matrix_times_inf_or_nan_keeps_a_zero_diagonal_whatever_its_dtype():
    # VERIFY 193: an integer antisymmetric (C - C.T included) times inf or nan became dense with
    # a nan diagonal; a real one times complex(inf, 0) too. The class page promises a 0 diagonal.
    C = pc.causal_matrix(np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]], bool))
    A = pc.AntiSymmetricMatrix(3, dtype="int32")
    A[0, 1], A[1, 2] = 1, -2
    F = pc.AntiSymmetricMatrix(3, dtype="float64")
    F[0, 2] = 1.5
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for X in (C - C.T, A, A.astype("int8"), F):
            for k in (np.inf, -np.inf, np.nan, np.float32(np.inf), complex(np.inf, 0)):
                for R in (X * k, k * X):
                    assert np.all(np.asarray(R).diagonal() == 0), (X, k)


def test_a_vector_with_inf_or_nan_meets_every_matrix_by_numpys_rule_and_the_structural_zero():
    # VERIFY 194 / 192 / 195 (matrix-vector products): the bit kernels added the set bits' x_j
    # only (a causal matrix's False bits skipped inf / nan), dense bool times float16 too, a
    # scaled causal view took a third route, `0 * A @ v` and `(0 * v) @ A` applied the factor
    # after BLAS (0 for nan). Now: NumPy's value on the export, a structural zero's terms skipped.
    rng = np.random.default_rng(194)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in (1, 3, 17, 65):
            c = np.triu(rng.random((n, n)) < 0.5, 1)
            C = pc.causal_matrix(c)
            Sc = ~np.triu(np.ones((n, n), bool), 1)
            D = pc.diag(rng.integers(-2, 3, n).astype(float))
            Sd = ~np.eye(n, dtype=bool)
            Bd = rng.random((n, n)) < 0.5
            cases = [(C, Sc), (1.0 * C, Sc), (3 * C, Sc), (C - C.T, np.eye(n, dtype=bool)), (C.T, Sc.T),
                     (D, Sd),
                     (pc.matrix(Bd), np.zeros((n, n), bool)),
                     (0.0 * pc.matrix(rng.random((n, n))), np.zeros((n, n), bool))]
            for M, S in cases:
                for vdt in ("float64", "float32", "float16"):
                    x = rng.integers(-3, 4, n).astype(float)
                    x[rng.choice(n, max(1, n // 4), replace=False)] = rng.choice([np.inf, -np.inf, np.nan])
                    for g in (1, 0):
                        v = pc.vector(x.astype(vdt), dtype=vdt)
                        v = v if g == 1 else g * v
                        E, xv = np.asarray(M).astype(float), np.asarray(v).astype(float)
                        for got, want in ((M @ v, np.where(S, 0.0, E * xv).sum(axis=1)),
                                          (v @ M, np.where(S, 0.0, xv[:, None] * E).sum(axis=0))):
                            np.testing.assert_allclose(np.asarray(got).astype(float), want, rtol=1e-2, atol=1e-2)


def test_linear_algebra_of_one_dimensional_input_raises_numpys_linalg_error():
    # VERIFY 188: a vector or 1-D list raised "matrix() expects 2-D input, got 1-D" (ValueError).
    v = pc.vector([1.0, 2.0])
    fs = (pc.det, pc.inv, pc.slogdet, pc.eigvals, pc.eigvalsh, pc.svdvals, pc.cholesky, pc.qr, pc.pinv, pc.cond,
          pc.svd, pc.eig, pc.eigh, lambda x: pc.eigvals_arnoldi(x, 1))
    for f in fs:
        for x in (v, [1.0, 2.0], np.array([1.0, 2.0])):
            with pytest.raises(np.linalg.LinAlgError, match="1-dimensional array given"):
                f(x)
    with pytest.raises(np.linalg.LinAlgError):
        pc.lstsq(pc.matrix(np.ones((3, 2))), pc.vector([1.0, 2.0]))
    assert pc.det(pc.matrix([[1.0, 2.0], [3.0, 4.0]])) == pytest.approx(-2.0)


def test_membership_is_numpys_any_of_equal():
    # VERIFY 183: `x in v` compared Python numbers (2.0**53 not in an int64 [2**53 + 1]); `x in M`
    # raised past one column. NumPy: (a == x).any().
    cases = [(pc.vector(np.array([2**53 + 1, 3], np.int64)), [2.0**53, 3, 4, np.nan]),
             (pc.vector(np.array([2**64 - 1], np.uint64)), [2.0**64, 1]),
             (pc.matrix([[1.0, 2.0], [3.0, np.nan]]), [4.0, 3, np.nan, True]),
             (pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1)), [True, 0, 2]),
             (pc.identity(3), [0, 1, 2]), (pc.vector(np.zeros(0)), [0.0])]
    for X, xs in cases:
        a = np.asarray(X)
        for x in xs:
            assert (x in X) == (x in a), (X, x)
    assert "a" not in pc.vector([1, 2])


def test_an_ellipsis_in_a_matrix_key_stands_for_the_missing_axes():
    # VERIFY 184: M[1, ..., 2], M[..., 1, 2], M[1, 2, ...] raised "too many indices"; M[..., ...]
    # was accepted (NumPy: a single ellipsis).
    a = np.arange(12.0).reshape(3, 4)
    M = pc.matrix(a)
    keys = [(1, ..., 2), (..., 1, 2), (1, 2, ...), (..., 1), (1, ...), (...,), (), (..., slice(1, 3)),
            (slice(None), ..., 0), (..., 1, ...), (..., ...), (1, 2, 3), (1, ..., 2, 3)]
    for k in keys:
        try:
            want = ("ok", np.asarray(a[k]).tolist())
        except IndexError:
            want = ("IndexError",)
        try:
            got = ("ok", np.asarray(M[k]).tolist())
        except IndexError:
            got = ("IndexError",)
        assert got == want, k
    M[1, ..., 2] = -1.0
    assert M[1, 2] == -1.0


def test_structural_zeros_of_identity_and_antisymmetric_stay_zero_against_inf_elementwise():
    # VERIFY 192: a float16 identity became dense on its way through float32 (0 * inf = nan off
    # the diagonal); an antisymmetric diagonal times inf was nan. 0 x anything is 0 there.
    X = np.full((4, 4), np.inf)
    for dt in ("float16", "complex_float16"):
        I = pc.IdentityMatrix(4, dtype=dt)
        g = np.asarray(I * pc.matrix(X).astype(dt))
        assert not np.isnan(g[~np.eye(4, dtype=bool)]).any(), dt
        assert np.all(g[~np.eye(4, dtype=bool)] == 0), dt
    u = np.triu(np.arange(1.0, 17.0).reshape(4, 4), 1)
    for dt in ("float64", "float32", "float16", "complex_float64"):
        A = pc.antisymmetric(u - u.T).astype(dt)
        M = pc.matrix(X).astype(dt)
        for r in (A * M, M * A, (2.0 * A) * M):
            assert np.all(np.diag(np.asarray(r)) == 0), dt
    # A triangular or diagonal partner with inf on its diagonal: the same rule (tester Q, item 5).
    A = pc.antisymmetric(np.array([[0.0, 1.0], [-1.0, 0.0]]))
    T = pc.TriangularMatrix(2, dtype="float64", has_diagonal=True)
    T[0, 0] = T[1, 1] = np.inf
    T[0, 1] = 1.0
    assert np.asarray(A * T).tolist() == [[0.0, 1.0], [0.0, 0.0]]
    assert np.all(np.asarray(A * pc.diag(pc.vector([np.inf, np.inf]))) == 0)


def test_a_python_scalar_in_a_comparison_takes_the_operands_precision_first():
    # VERIFY 210: NumPy 2 rounds a Python float / int / complex to a float32 / float16 /
    # complex64 operand's precision before comparing (NEP 50); it was compared unrounded.
    a = np.array([0.1, 1.0], np.float32)
    A = pc.vector(a)
    assert np.array_equal(np.asarray(A == 0.1), a == 0.1)
    assert np.array_equal(np.asarray(A > 0.1), a > 0.1)
    assert np.array_equal(np.asarray(0.1 < A), 0.1 < a)
    assert np.asarray(pc.matrix(a.reshape(1, 2)) == 0.1).tolist() == [[True, False]]
    assert np.asarray(pc.vector(np.array([0.0], np.float16)) == 5e-324).tolist() == [True]
    assert np.asarray(pc.vector(np.array([0.1 + 0.2j], np.complex64)) == (0.1 + 0.2j)).tolist() == [True]
    assert np.asarray(pc.vector(np.array([16777216.0], np.float32)) == 16777217).tolist() == [True]
    assert np.asarray(pc.vector(np.array([np.inf], np.float16)) == 2**64 - 1).tolist() == [True]
    # float64 and integer operands: the scalar as it is.
    assert np.asarray(pc.vector(np.array([0.1], np.float32)).astype("float64") == 0.1).tolist() == [False]
    assert np.asarray(pc.vector(np.array([3], np.int32)) == 3.5).tolist() == [False]


def test_a_float_operand_with_any_python_int_in_a_bitwise_op_is_a_type_error():
    # VERIFY 216: past int64 it raised OverflowError (NumPy: TypeError, as for a small int).
    F = pc.matrix(np.array([[1.5]]))
    for k in (3, 2**63, 2**70):
        with pytest.raises(TypeError):
            F & k
        with pytest.raises(TypeError):
            k | F


def test_a_folded_factor_that_would_overflow_writes_the_view_out_first():
    # VERIFY 212: 1e300 * M then * 1e10 folded into the factor inf (0 read nan, 1e-300 inf).
    M = pc.matrix(np.array([[0.0, 1e-300, -2e-300]]))
    V = 1e300 * M
    with np.errstate(all="ignore"):
        for r, k in ((V * 1e10, 1e10), (V * 2.0**64, 2.0**64), (V / 2.0**-40, 2.0**40)):
            assert np.asarray(r).tolist() == (np.asarray(V) * k).tolist()
    T = pc.TriangularMatrix(2, has_diagonal=True)
    T[0, 0] = 1e-300
    r = (1e300 * T) * 1e10
    assert isinstance(r, pc.TriangularMatrix) and np.asarray(r)[0, 0] == 1e10
    # A view that reads inf is written out before the next factor (VERIFY 297): NumPy's inf.
    with np.errstate(all="ignore"):
        assert np.asarray((pc.matrix(np.array([[1e300]])) * 1e10) * 1e-20)[0, 0] == np.inf
    # One that stays in range keeps the fold.
    assert np.isclose(np.asarray((pc.matrix(np.array([[1e280]])) * 1e10) * 1e-20)[0, 0], 1e270)


def test_a_python_scalar_a_half_or_single_dtype_cannot_hold_is_numpys_rounded_value():
    # VERIFY 213: NumPy 2 rounds a Python scalar to float32 / float16 first; one past the range
    # is inf, one below it 0 (float32 [0, inf] * 1e-50: [0, nan]; it was [0, inf]).
    a = np.array([1e30, 0.0, np.inf], np.float32)
    h = np.array([0.0, 1.0], np.float16)
    c = np.array([1 + 1j, np.inf], np.complex64)
    with np.errstate(all="ignore"):
        for k in (1e-50, 1e39, 5e-324, 1e-30, 3.0):
            for got, want in ((pc.vector(a) * k, a * k), (pc.vector(a) / k, a / k), (k * pc.vector(a), k * a)):
                assert np.array_equal(np.asarray(got), want, equal_nan=True), k
        for got, want in ((pc.vector(h) / 1e-8, h / 1e-8), (pc.vector(h) * 1e5, h * 1e5),
                          (pc.vector(h) * 70000, h * 70000), (pc.vector(c) * (1e300 + 1e300j), c * (1e300 + 1e300j))):
            assert np.array_equal(np.asarray(got), want, equal_nan=True)
        assert np.asarray(pc.matrix(np.array([[0.0, np.inf]], np.float32)) * 1e-50)[0, 0] == 0
        assert np.isnan(np.asarray(pc.matrix(np.array([[0.0, np.inf]], np.float32)) * 1e-50)[0, 1])


def test_two_scaled_float32_symmetric_matrices_compare_their_rounded_values():
    # VERIFY 211: the symmetric-pair kernel compared double(x) * f, not the float32 value the
    # view holds (S * 1.3 == its own export was False at three of four places).
    S = pc.symmetric(np.array([[0.1, 0.2], [0.2, 0.3]], np.float32))
    V = S * 1.3
    X = pc.symmetric(np.asarray(V))
    assert np.asarray(X == V).all() and np.asarray(V == X).all()
    assert not np.asarray(X != V).any()
    W = pc.symmetric(np.array([[-3.0, -1.0], [-1.0, 2.0]], np.float32)) * 1e-300
    assert np.asarray(pc.symmetric(np.zeros((2, 2), np.int8)) == W).all()


def test_value_bounds_of_a_closure_with_a_nan_diagonal_are_none():
    # VERIFY 215: (C + C.T) * inf holds nan on its diagonal (0 * inf); its bounds were (inf, inf).
    C = pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1))
    with np.errstate(all="ignore"):
        for k in (np.inf, -np.inf):
            R = (C + C.T) * k
            assert np.isnan(np.asarray(R)).any()
            assert R.value_bounds is None
            assert np.isnan(pc.max(R)) and np.isnan(pc.min(R))


def test_a_view_whose_factor_leaves_the_range_reduces_and_multiplies_its_values():
    # VERIFY 195: the factor was applied once to a sum or product of the stored values (a BLAS
    # alpha): column sums of 1e10 * [[-1e300], [1e300]] were 0 (values -inf + inf: nan),
    # (0 * M) @ (0 * M) nan, 1e-300 * M @ B inf, max of M * 0 with -inf 0, T * inf sums inf.
    with np.errstate(all="ignore"):
        V = pc.matrix(np.array([[-1e300, 1.0], [1e300, 2.0]])) * 1e10
        e = np.asarray(V)
        for ax in (0, 1):
            assert np.array_equal(np.asarray(V.sum(axis=ax)), e.sum(axis=ax), equal_nan=True)
        Z = pc.matrix(np.array([[-np.inf, 1.0], [2.0, 3.0]])) * 0.0
        assert np.isnan(pc.max(Z)) and np.isnan(pc.min(Z))
        B = pc.matrix(np.full((2, 2), 1e300))
        assert np.asarray((0 * B) @ (0 * B)).tolist() == [[0.0, 0.0], [0.0, 0.0]]
        W, D = 1e-300 * B, pc.matrix(np.array([[1e10, 0.0], [0.0, 1.0]]))
        assert np.allclose(np.asarray(W @ D), np.asarray(W) @ np.asarray(D))
        T = pc.TriangularMatrix(3, has_diagonal=True)
        T[0, 0], T[0, 1], T[1, 1] = 1.0, 2.0, -1.0
        R = T * np.inf
        for ax in (0, 1):
            assert np.array_equal(np.asarray(R.sum(axis=ax)), np.asarray(R).sum(axis=ax), equal_nan=True)


def test_pickle_and_copy_keep_a_scaled_integer_identitys_dtype():
    # VERIFY 222: the factor was pickled as a float; 3 * I of int32 came back a float64 diagonal.
    import copy
    import pickle
    for dt in ("int8", "int32", "int64", "uint16"):
        for V in (3 * pc.identity(2, dtype=dt), (pc.identity(2, dtype=dt).T * 3).conj()):
            for r in (pickle.loads(pickle.dumps(V)), copy.copy(V), copy.deepcopy(V)):
                assert type(r) is type(V) and r.dtype == V.dtype, dt
                assert np.array_equal(np.asarray(r), np.asarray(V))
    R = -pc.IdentityMatrix(2, 4, dtype="int32")
    assert pickle.loads(pickle.dumps(R)).dtype == "int32"


@pytest.mark.parametrize("dt", ["complex128", "complex64"])
def test_a_hermitian_diagonal_times_zero_follows_the_stored_value_rule(dt):
    # VERIFY 217 (maintainer: one standard): a structural zero times anything is 0, a stored value
    # follows NumPy. A Hermitian diagonal's real part is stored: inf * 0 is nan, as `H * nan` and
    # `M * 0` of every other class; its imaginary part is the structural zero (24b). It read 0.
    H = pc.HermitianMatrix(2, dt)
    H[0, 0] = np.inf
    H[0, 1] = 1 + 1j
    S = pc.SkewHermitianMatrix(2, dt)
    S[0, 0] = complex(0, np.inf)
    with np.errstate(all="ignore"):
        for k in (0, 0.0, -0.0, False):
            V = H * k
            for z in (np.asarray(V)[0, 0], V[0, 0], np.asarray(V.copy())[0, 0], np.asarray(pc.diagonal(V))[0]):
                assert np.isnan(z.real) and z.imag == 0, (k, z)
            assert np.asarray(V)[1, 1] == 0 and np.asarray(V)[0, 1] == 0
            W = k * S
            for z in (np.asarray(W)[0, 0], W[0, 0]):
                assert z.real == 0 and np.isnan(z.imag), (k, z)


def test_a_matrix_product_with_inf_or_nan_skips_structural_zeros_on_every_route():
    # VERIFY 192 (matrix-matrix products; R1.md §8: a structural zero times anything is 0, a stored
    # value follows NumPy): D @ X and X @ D with X dense, the bit kernels against a dense float
    # operand, triangular / antisymmetric @ dense and T @ T from n = 128 (the BLAS route) read the
    # structural zeros as stored 0 (0 * inf = nan); D @ v kept the rule.
    rng = np.random.default_rng(192)

    def filled(cls, n, dt, values, mask, **kw):
        M = cls(n, dtype=dt, **kw)
        for i, j in zip(*np.nonzero(~mask)):
            if cls is not pc.AntiSymmetricMatrix or i < j:
                M[int(i), int(j)] = values[i, j]
        return M

    def with_nonfinite(E, keep, count):
        E = E.copy()
        cells = np.argwhere(keep)
        for i, j in cells[rng.choice(len(cells), min(count, len(cells)), replace=False)]:
            E[i, j] = rng.choice([np.inf, -np.inf, np.nan])
        return E

    def expected(EA, SA, EB, SB):
        terms = EA[:, :, None] * EB[None, :, :]
        return np.where(SA[:, :, None] | SB[None, :, :], 0.0, terms).sum(axis=1)

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in (5, 33, 130):
            upper = np.triu(np.ones((n, n), bool), 1)
            St, Sd, Sa = ~upper, ~np.eye(n, dtype=bool), np.eye(n, dtype=bool)
            ints = rng.integers(-2, 3, (n, n)).astype(float)
            C = pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1))
            for dt in ("float64", "float32", "float16"):
                T = filled(pc.TriangularMatrix, n, dt, with_nonfinite(ints, upper, 3), St)
                D = pc.diag(pc.vector(with_nonfinite(ints, np.eye(n, dtype=bool), 2).diagonal().astype(dt)))
                A = filled(pc.AntiSymmetricMatrix, n, dt, with_nonfinite(ints - ints.T, upper, 2), Sa)
                X = pc.matrix(with_nonfinite(ints, np.ones((n, n), bool), 4).astype(dt))
                Y = pc.matrix(ints.astype(dt))
                none = np.zeros((n, n), bool)
                cases = [(C, St, X, none), (X, none, C, St), (C.T, St.T, X, none),
                         (T, St, T, St), (T, St, X, none), (X, none, T, St), (T, St, Y, none),
                         (D, Sd, X, none), (X, none, D, Sd), (D, Sd, Y, none), (D, Sd, T, St),
                         (A, Sa, X, none), (X, none, A, Sa), (A, Sa, Y, none), (T.T, St.T, X, none)]
                for P, SP, Q, SQ in cases:
                    EP, EQ = np.asarray(P).astype(float), np.asarray(Q).astype(float)
                    np.testing.assert_allclose(np.asarray(P @ Q).astype(float), expected(EP, SP, EQ, SQ),
                                               rtol=1e-3, atol=1e-3, err_msg=f"{n} {dt} {type(P)} {type(Q)}")
                # NumPy's order: T @ (T @ T) (with inf the grouping matters), T @ T's zeros
                # structural where its class has them (float16 products are dense).
                ET = np.asarray(T).astype(float)
                T2 = expected(ET, St, ET, St)
                S2 = St if isinstance(T @ T, pc.TriangularMatrix) else none
                np.testing.assert_allclose(np.asarray(pc.matrix_power(T, 3)).astype(float), expected(ET, St, T2, S2),
                                           rtol=1e-3, atol=1e-3, err_msg=f"{n} {dt} matrix_power")


def test_load_during_a_save_of_the_same_path_gives_the_old_file_or_the_new(tmp_path):
    # VERIFY 221: load opened the path for the header and again for the payload; a save renaming
    # another file over it in between made ~2% of loads fail (checksum mismatch, "File smaller
    # than expected", "no valid header slot"). Now the old file or the new one, never an error.
    import threading

    path = tmp_path / "m.pycauset"
    a = np.arange(64 * 64, dtype=np.float64).reshape(64, 64)
    versions = [pc.matrix(a), pc.matrix(-a[:32, :48])]
    pc.save(versions[0], path)
    stop = threading.Event()
    errors = []

    def saver():
        k = 0
        while not stop.is_set():
            k += 1
            try:
                pc.save(versions[k % 2], path)
            except Exception as e:  # noqa: BLE001 - reported below
                errors.append(e)
                return

    t = threading.Thread(target=saver)
    t.start()
    try:
        for _ in range(400):
            got = np.asarray(pc.load(path))
            assert any(got.shape == v.shape and np.array_equal(got, np.asarray(v)) for v in versions)
    finally:
        stop.set()
        t.join()
    assert not errors, errors


def test_a_symmetric_closures_zero_diagonal_is_a_stored_value_in_products():
    # VERIFY 214: (C + C.T) * T was a strict triangle (0 on the diagonal) where NumPy's 0 * inf is
    # nan: the resolver read the closure's packed triangle (no diagonal stored) as a structural
    # zero there. C + C.T's diagonal holds values (R1.md §8: a stored value follows NumPy); C - C.T's
    # is the antisymmetric structural zero.
    n = 5
    C = pc.causal_matrix(np.triu(np.random.default_rng(214).random((n, n)) < 0.5, 1))
    T = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True)
    for i in range(n):
        T[i, i] = np.inf
    T[0, n - 1] = -np.inf
    ET = np.asarray(T)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for S in (C + C.T, (C + C.T) * 1.0, (C + C.T).copy()):
            got = np.asarray(S * T)
            np.testing.assert_array_equal(got, np.asarray(S).astype(float) * ET)
            np.testing.assert_array_equal(np.asarray(T * S), got)
        A = C - C.T
        want = np.asarray(A).astype(float) * ET
        np.fill_diagonal(want, 0.0)
        np.testing.assert_array_equal(np.asarray(A * T), want)


def test_a_scalar_that_changes_the_dtype_keeps_the_class():
    # VERIFY 198: int32 T * inf, causal C * inf, float64 T * np.float32(inf), bool D * np.float16(2),
    # int8 T / np.float16(-7), float16 T * np.float32(2) were dense (the dtype-keeping float views
    # stayed triangular): the kernels kept the class only where 0 op s is 0, and a structural zero
    # times anything is 0 (R1.md §8). Values: NumPy's, the structural zeros 0.
    n = 4
    c = np.triu(np.ones((n, n), bool), 1)
    c[0, 3] = False  # a stored False: False * inf is nan
    C = pc.causal_matrix(c)

    def tri(dt):
        T = pc.TriangularMatrix(n, dtype=dt)
        T[0, 1], T[1, 3] = 3, -2  # T[0, 2] a stored 0
        return T

    Di = pc.diag(pc.vector(np.array([1, 0, 2, -3], np.int32)))
    Db = pc.diag(pc.vector(np.array([True, False, True, True])))
    S_upper, S_diag = ~np.triu(np.ones((n, n), bool), 1), ~np.eye(n, dtype=bool)
    cases = [(C, S_upper, np.inf, "*"), (C, S_upper, np.nan, "*"), (tri("int32"), S_upper, np.inf, "*"),
             (tri("float64"), S_upper, np.float32(np.inf), "*"), (tri("int8"), S_upper, np.float16(-7), "/"),
             (tri("float16"), S_upper, np.float32(2), "*"), (Db, S_diag, np.float16(2), "*"),
             (Di, S_diag, np.inf, "*"), (tri("int64"), S_upper, np.nan, "*")]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for M, S, k, op in cases:
            R = M * k if op == "*" else M / k
            assert type(R) is type(M), (M.dtype, k, op, type(R))
            E = np.asarray(M)
            want = np.where(S, 0.0, (E * k if op == "*" else E / k).astype(float))
            np.testing.assert_array_equal(np.asarray(R).astype(float), want, err_msg=f"{M.dtype} {k} {op}")


def test_a_written_into_closure_keeps_its_class_under_scalars():
    # VERIFY 196: a C + C.T / C - C.T closure after a write became DenseMatrix under S - 1, S / 7.0,
    # 2.5 * S, A / -1.0, A * 2.5, A / (1+1j) (the kernels read no closure class), where the eager
    # matrix of the same values keeps its class.
    c = np.triu(np.random.default_rng(196).random((6, 6)) < 0.5, 1)
    C = pc.causal_matrix(c)
    S, A = C + C.T, C - C.T
    S[0, 1] = 5
    A[0, 1] = 5
    ES, EA = pc.symmetric(np.asarray(S)), pc.antisymmetric(np.asarray(A))
    ops = [lambda X: X - 1, lambda X: X / 7.0, lambda X: 2.5 * X, lambda X: X / -1.0, lambda X: X * 2.5,
           lambda X: X / (1 + 1j), lambda X: X + 1, lambda X: X * 2]
    for X, E in ((S, ES), (A, EA)):
        for f in ops:
            got, want = f(X), f(E)
            assert type(got) is type(want) and got.dtype == want.dtype, (type(X), type(got), type(want))
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_causet_arguments_myrheim_meyer_bounds_compute_k_and_diamond_equality():
    # VERIFY 203: dmax >= 115 raised OverflowError (gamma(3d/2)), dmax=inf "fraction nan".
    # 206: compute_k(C, "2") / compute_k(C, True) were taken as 2.0 / 1.0. 208: two equal diamonds
    # compared unequal, so a loaded set's spacetime never equalled the original's.
    c = pc.causet(200, seed=203)
    assert c.myrheim_meyer_dimension(dmax=200) == pytest.approx(c.myrheim_meyer_dimension(), abs=1e-6)
    with pytest.raises(ValueError, match="finite"):
        c.myrheim_meyer_dimension(dmax=float("inf"))
    for a in ("2", True, None):
        with pytest.raises(TypeError, match="real number"):
            pc.compute_k(c.C, a)
    assert pc.compute_k(c.C, np.float64(2.0)) is not None
    from pycauset.spacetime import MinkowskiDiamond
    assert MinkowskiDiamond(3) == MinkowskiDiamond(3) and MinkowskiDiamond(2) != MinkowskiDiamond(3)
    assert len({MinkowskiDiamond(4), MinkowskiDiamond(4)}) == 1


def test_a_plot_past_the_export_ceiling_gives_a_plots_advice():
    # VERIFY 207: the plotters raised the export guard's MemoryError, advising allow_huge through
    # to_numpy, which a plot cannot take. Now: max_points or the ceiling.
    pytest.importorskip("plotly")
    c = pc.causet(300, seed=207)
    pc.set_export_max_bytes(1000)  # (the default is no ceiling)
    try:
        with pytest.raises(MemoryError, match="max_points") as e:
            pc.plot_causal_matrix(c, max_points=None)
        assert "allow_huge" not in str(e.value)
    finally:
        pc.set_export_max_bytes(None)


def test_plot_embedding_checks_max_relations():
    # VERIFY 204: max_relations=-1, 2.5 and True reached NumPy's errors, None a comparison
    # TypeError (max_points=None means all; max_relations=None now too).
    pytest.importorskip("plotly")
    c = pc.causet(40, seed=204)
    for bad, err in ((-1, ValueError), (2.5, TypeError), (True, TypeError), ("3", TypeError)):
        with pytest.raises(err, match="max_relations"):
            pc.plot_embedding(c, show_relations=True, max_relations=bad)
    assert pc.plot_embedding(c, show_relations=True, max_relations=None) is not None
    assert pc.plot_embedding(c, show_relations=True, max_relations=np.int64(5)) is not None


def test_raw_messages_of_the_causet_api_are_its_own():
    # VERIFY 205: MinkowskiDiamond(2**70) gave pybind11's signature dump, causet(spacetime=the
    # class) "missing 'self'", plot_* of a matrix "no attribute 'n'", is_causal of 2-D arrays
    # "only 0-dimensional arrays", poset of malformed relations "'int' object is not iterable".
    from pycauset import synthetic
    from pycauset.spacetime import MinkowskiDiamond
    with pytest.raises(ValueError, match="too large"):
        MinkowskiDiamond(2**70)
    with pytest.raises(TypeError, match="not the class"):
        pc.causet(10, spacetime=MinkowskiDiamond)
    with pytest.raises(ValueError, match="1-D"):
        MinkowskiDiamond(2).is_causal(np.zeros((2, 2)), np.zeros((2, 2)))
    assert MinkowskiDiamond(2).is_causal(np.array([0.1, 0.0]), [0.9, 0.0])
    with pytest.raises(TypeError, match="pairs"):
        synthetic.poset(3)
    with pytest.raises(ValueError, match="pair"):
        synthetic.poset([(0, 1, 2)])
    if __import__("importlib").util.find_spec("plotly"):
        for f in (pc.plot_causal_matrix, pc.plot_embedding, pc.plot_hasse):
            with pytest.raises(TypeError, match="takes a CausalSet"):
                f(pc.causal_matrix(4))


def test_save_and_load_path_and_verify_errors_are_numpys(tmp_path):
    # VERIFY 224: pc.save(A, "") raised OSError EBUSY (Path("") is "."), pc.load(directory)
    # "unsupported file format", load(verify="no") was accepted and verified.
    A = pc.matrix([[1.0, 2.0]])
    with pytest.raises(FileNotFoundError):
        pc.save(A, "")
    with pytest.raises(IsADirectoryError):
        pc.load(tmp_path)
    pc.save(A, tmp_path / "a.pycauset")
    for bad in ("no", 0, None):
        with pytest.raises(TypeError, match="verify"):
            pc.load(tmp_path / "a.pycauset", verify=bad)
    assert np.array_equal(np.asarray(pc.load(tmp_path / "a.pycauset", verify=np.False_)), [[1.0, 2.0]])


def test_the_function_forms_take_a_zero_dimensional_array_as_the_operators_do():
    # VERIFY 219 (route of 113): pc.add / subtract / multiply / divide / bitwise_* imported a 0-d
    # ndarray as a matrix ("expects 2-D input, got 0-D"); the operators take it as a scalar.
    M, Mi = pc.matrix([[1.0, 2.0]]), pc.matrix([[1, 6]])
    k, ki = np.array(2.0), np.array(3)
    for f, op in ((pc.add, operator.add), (pc.subtract, operator.sub), (pc.multiply, operator.mul),
                  (pc.divide, operator.truediv)):
        assert np.array_equal(np.asarray(f(M, k)), np.asarray(op(M, k)))
        assert np.array_equal(np.asarray(f(k, M)), np.asarray(op(k, M)))
    for f, op in ((pc.bitwise_and, operator.and_), (pc.bitwise_or, operator.or_), (pc.bitwise_xor, operator.xor)):
        assert np.array_equal(np.asarray(f(Mi, ki)), np.asarray(op(Mi, ki)))
    with pytest.raises(TypeError, match="at least one operand"):
        pc.add(k, k)


def test_a_row_vector_with_a_plain_one_broadcasts_to_a_row():
    # VERIFY 219 (route of 116 / 179): `v + w.T`, `w - v.T` and `ndarray + v.T` were (n,): the
    # orientation came from the first operand. NumPy: (n,) with (1, n) is (1, n).
    v, w = pc.vector([1.0, 2.0, 3.0]), pc.vector([1.0, 0.5, 2.0])
    a = np.array([1.0, 1.0, 1.0])
    pairs = [(v, w.T), (v.T, w), (v.T, w.T), (a, v.T), (v.T, a), (v, w)]
    for x, y in pairs:
        X, Y = np.asarray(x), np.asarray(y)
        for op in (operator.add, operator.sub, operator.mul, operator.truediv, operator.lt, operator.eq):
            got, want = np.asarray(op(x, y)), op(X, Y)
            assert got.shape == want.shape, (op, X.shape, Y.shape, got.shape)
            np.testing.assert_array_equal(got, want)
    vi, wi = pc.vector(np.array([1, 6, 3], np.int32)), pc.vector(np.array([3, 2, 1], np.int32))
    for x, y in ((vi, wi.T), (vi.T, wi), (vi, wi)):
        for op in (operator.and_, operator.or_, operator.xor):
            got, want = np.asarray(op(x, y)), op(np.asarray(x), np.asarray(y))
            assert got.shape == want.shape and np.array_equal(got, want), (op, got.shape, want.shape)
    u = pc.unit_vector(6, 2) if hasattr(pc, "unit_vector") else None
    if u is not None:
        assert np.asarray(u + u.T).shape == (1, 6)


def test_dir_of_the_package_lists_no_imported_helpers():
    # VERIFY 191: dir(pc) listed `annotations` (the __future__ feature) and `os`.
    names = dir(pc)
    assert "annotations" not in names and "os" not in names
    assert "set_num_threads" in names and "matrix" in names


def test_a_range_key_is_an_integer_array_and_a_float_slice_a_type_error():
    # VERIFY 185: v[range(3)] raised IndexError (NumPy: an integer array), v[slice(1.0, 3)]
    # ValueError "Invalid slice" (NumPy: TypeError).
    a = np.arange(12.0).reshape(3, 4)
    M, v = pc.matrix(a), pc.vector(a[0])
    assert np.array_equal(np.asarray(v[range(3)]), a[0][range(3)])
    assert np.array_equal(np.asarray(M[range(2)]), a[range(2)])
    assert np.array_equal(np.asarray(M[:, range(1, 4, 2)]), a[:, range(1, 4, 2)])
    assert np.asarray(v[range(0)]).shape == (0,)
    for X in (v, M):
        with pytest.raises(TypeError):
            X[slice(1.0, 3)]


def test_round16_products_with_inf_skip_structural_zeros_and_keep_inf_times_inf():
    # VERIFY 229: a matrix-vector term inf x inf was nan (the matrix's stored inf met the
    # vector's zeroed entry): diag([inf, 1]) @ [inf, 1], (2 * M) @ v. 230: an inf factor view of a
    # structured matrix entered products dense: (inf * D) @ (inf * D), matrix_power(inf * T, k).
    # 231: float32 packed classes under an inf factor applied it after the sum. 232: element-wise,
    # a strict triangle's diagonal against a diagonal holding inf / nan, and upper * lower.
    inf, nan = np.inf, np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 229
        D = pc.diag(pc.vector([inf, 1.0]))
        v = pc.vector([inf, 1.0])
        assert np.array_equal(np.asarray(D @ v), [inf, 1.0]) and np.array_equal(np.asarray(v @ D), [inf, 1.0])
        M = pc.matrix(np.array([[inf, 1.0], [1.0, 1.0]]))
        assert np.array_equal(np.asarray((2 * M) @ v), [inf, inf])
        assert np.array_equal(np.asarray((-M) @ v), [-inf, -inf])
        assert np.array_equal(np.asarray(M @ (2 * v)), [inf, inf])
        S = pc.symmetric(np.array([[inf, 1.0], [1.0, 1.0]]))
        assert np.array_equal(np.asarray(S @ v), [inf, inf]) and np.array_equal(np.asarray(v @ S), [inf, inf])
        # 230
        D2 = pc.diag(pc.vector([1.0, -2.0]))
        R = (inf * D2) @ (inf * D2)
        assert type(R) is pc.DiagonalMatrix and np.array_equal(np.asarray(R), [[inf, 0.0], [0.0, inf]])
        assert np.array_equal(np.asarray(pc.matrix_power(inf * D2, 3)), [[inf, 0.0], [0.0, -inf]])
        T = pc.TriangularMatrix(2, dtype="float64", has_diagonal=False)
        T[0, 1] = 1.0
        R = (inf * T) @ (inf * T)
        assert type(R) is pc.TriangularMatrix and np.array_equal(np.asarray(R), np.zeros((2, 2)))
        Xi = pc.matrix(np.array([[1.0, 2.0], [inf, 4.0]]))
        assert np.array_equal(np.asarray((inf * pc.diag(pc.vector([1.0, 2.0]))) @ Xi), [[inf, inf], [inf, inf]])
        assert np.array_equal(np.asarray((inf * pc.identity(2)) @ Xi), [[inf, inf], [inf, inf]])
        # 231
        for dt in ("float32", "float64"):
            U = pc.TriangularMatrix(2, dtype=dt, has_diagonal=True)
            U[0, 0], U[0, 1], U[1, 1] = 1, -1, 1
            w = pc.vector([1.0, 2.0])
            np.testing.assert_array_equal(np.asarray((inf * U) @ w), [nan, inf])
            np.testing.assert_array_equal(np.asarray(w @ (inf * U)), [inf, nan])
            Sy = pc.symmetric(np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=dt))
            np.testing.assert_array_equal(np.asarray((inf * Sy) @ w), [nan, nan])
        # 232
        T3 = pc.TriangularMatrix(2, dtype="float64", has_diagonal=False)
        T3[0, 1] = 3.0
        C = pc.causal_matrix(np.array([[False, True], [False, False]]))
        for X in (T3, C):
            for Y in (pc.diag(pc.vector([inf, nan])), nan * pc.identity(2)):
                assert np.array_equal(np.asarray(X * Y), np.zeros((2, 2))), (type(X), type(Y))
                assert np.array_equal(np.asarray(Y * X), np.zeros((2, 2)))
        U = pc.TriangularMatrix(2, dtype="float64", has_diagonal=True)
        U[0, 0], U[0, 1], U[1, 1] = inf, inf, nan
        assert np.array_equal(np.asarray(U * T3.T), np.zeros((2, 2)))
        Xd = pc.matrix(np.array([[inf, 1.0], [2.0, nan]]))
        np.testing.assert_array_equal(np.asarray(T3 * Xd), [[0.0, 3.0], [0.0, 0.0]])


def test_round16b_overflowing_views_rectangular_identities_and_vector_none():
    # VERIFY 229 (rest): (2 * [[1e308]]) @ [inf] was nan (the scan trusted the stored magnitudes;
    # the view's value is inf). 235: a rectangular identity's zeros were stored ones in products
    # and element-wise (nan where inf met them). 236: pc.vector(None) "'NoneType' object is not
    # iterable".
    inf, nan = np.inf, np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.array_equal(np.asarray((2 * pc.matrix([[1e308]])) @ pc.vector([inf])), [inf])
        assert np.array_equal(np.asarray((2 * pc.vector([-inf])) @ pc.matrix([[inf]])), [-inf])
        X = pc.matrix(np.array([[1.0, inf, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]))
        np.testing.assert_array_equal(np.asarray(X @ pc.identity([3, 5]))[0], [1.0, inf, 2.0, 0.0, 0.0])
        np.testing.assert_array_equal(np.asarray(pc.identity([5, 3]) @ X)[:, 1], [inf, 4.0, 7.0, 0.0, 0.0])
        Y = pc.matrix(np.array([[1.0, nan, 2.0], [inf, 1.0, 1.0]]))
        np.testing.assert_array_equal(np.asarray(Y * pc.identity([2, 3])), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        np.testing.assert_array_equal(np.asarray(pc.identity([2, 3]) * Y), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        L = pc.TriangularMatrix(2, dtype="float64", has_diagonal=True)
        L[0, 0], L[0, 1], L[1, 1] = 1.0, 2.0, 3.0
        Z = pc.matrix(np.array([[inf, inf], [inf, inf]]))
        np.testing.assert_array_equal(np.asarray(L.T * Z), [[inf, 0.0], [inf, inf]])
    with pytest.raises(TypeError, match="got None"):
        pc.vector(None)


def test_a_scaled_rectangular_identity_keeps_its_structural_zeros():
    # VERIFY 237: (identity([2, 3]) * inf) @ X counted the identity's zeros (nan where X's inf met
    # them; a finite factor against a subnormal too), matrix @ vector and vector @ matrix as well.
    # 238: sum(axis) / mean(axis) of such a view were nan everywhere. 245: a rectangular integer
    # identity times a dtype-changing scalar was dense.
    inf = np.inf
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = pc.identity([2, 3]) * inf
        assert np.array_equal(np.asarray(X @ pc.matrix(np.array([[1.0], [1.0], [inf]]))).ravel(), [inf, inf])
        assert np.array_equal(np.asarray(X @ pc.vector([1.0, 1.0, inf])), [inf, inf])
        assert np.array_equal(np.asarray(pc.matrix(np.array([[1.0, inf, 1.0]])) @ (pc.identity([3, 2]) * inf)),
                              [[inf, inf]])
        assert np.array_equal(np.asarray(pc.vector([1.0, inf, 1.0]) @ (pc.identity([3, 2]) * inf)), [inf, inf])
        sub = pc.matrix(np.array([[1.0], [1e-310], [1.0], [inf]]))
        assert np.array_equal(np.asarray((pc.identity([1, 4]) * 0.5) @ sub), [[0.5]])
        assert np.array_equal(np.asarray(pc.sum(X, axis=0)), [inf, inf, 0.0])
        assert np.array_equal(np.asarray(pc.sum(X, axis=1)), [inf, inf])
        np.testing.assert_array_equal(np.asarray(X.mean(axis=0)), np.asarray(X).mean(axis=0))
        for dt in ("int8", "int32", "bool"):
            R = pc.identity([2, 3], dtype=dt) * 0.5
            assert type(R) is pc.IdentityMatrix and np.array_equal(np.asarray(R), [[0.5, 0, 0], [0, 0.5, 0]]), dt
            Z = R * pc.matrix(np.full((2, 3), inf))
            assert np.array_equal(np.asarray(Z), [[inf, 0, 0], [0, inf, 0]]), dt
        assert type(pc.identity(3, dtype="int8") * 0.5) is pc.DiagonalMatrix


def test_a_single_precision_product_rounds_its_double_operand_first_on_every_route():
    # VERIFY 239, 240: float32 with float64 is computed in float32 (Differences from NumPy); the
    # dense route rounded the float64 operand first, the structured kernels read it in double:
    # [[1e39, 1e39]] @ diag(float32 [1, 1]) was nan (1e39 met the structural zeros as inf),
    # diag([1e39, 1]) @ diag(float32 [1e-10, 1]) 1e29 where dense gives inf.
    inf, nan = np.inf, np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D32 = pc.diag(np.array([1.0, 1.0], dtype=np.float32))
        A = pc.matrix(np.array([[1e39, 1e39]]))
        R = A @ D32
        assert R.dtype == "float32" and np.array_equal(np.asarray(R), [[inf, inf]])
        assert np.array_equal(np.asarray(pc.vector([1e39, 1e39]) @ D32), [inf, inf])
        assert np.array_equal(np.asarray(D32 @ pc.vector([1e39, 1e39])), [inf, inf])
        T = pc.TriangularMatrix(2, dtype="float32", has_diagonal=False)
        T[0, 1] = 1.0
        np.testing.assert_array_equal(np.asarray(pc.matrix(np.array([[1e39, 1e39], [1.0, 1.0]])) @ T),
                                      [[0.0, inf], [0.0, 1.0]])
        R = pc.diag(np.array([1e39, 1.0])) @ pc.diag(np.array([1e-10, 1.0], np.float32))
        assert np.array_equal(np.asarray(R), [[inf, 0.0], [0.0, 1.0]])
        Bf = pc.matrix(np.array([[inf, 1.0], [1.0, 1.0]], dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(pc.diag(np.array([1e-310, 1.0])) @ Bf), [[nan, 0.0], [1.0, 1.0]])


def test_the_norm_of_a_scaled_identity_is_the_sum_of_squares_as_numpy():
    # VERIFY 242: norm(identity(2) * 1e300) was 1.414e300 (|f| sqrt(k)) where NumPy and the equal
    # diagonal give inf (f^2 overflows); * 1e-300 gave 1.414e-300, NumPy 0.
    with np.errstate(all="ignore"):
        for f in (1e300, 1e-300, 3.0, -2.0):
            for X in (pc.identity(2) * f, pc.identity([2, 3]) * f):
                assert pc.norm(X) == np.linalg.norm(np.asarray(X)), (f, X.shape)
            assert pc.norm(pc.identity(2) * f) == pc.norm(pc.diag(pc.vector([1.0, 1.0])) * f)


def test_a_killed_process_leaves_no_temporary_file(tmp_path):
    # VERIFY 247: a killed run left its *.pycauset-tmp files (40-60 GB) in the backing directory.
    # A temporary file's name is removed once it is mapped (POSIX unlink; Windows a POSIX-semantics
    # delete), so the space is freed with the process however it ends (SIGKILL, TerminateProcess);
    # the data stays readable through the mapping.
    import subprocess

    code = (
        "import sys, numpy as np, pycauset as pc\n"
        f"pc.set_backing_dir({str(tmp_path)!r})\n"
        "pc.set_memory_threshold(1)\n"
        "a = pc.matrix(np.arange(64.0 * 64).reshape(64, 64), storage='disk')\n"
        "b = a + a\n"
        "assert a.backing_file.endswith('.pycauset-tmp') and len(pc._native._live_temp_files()) == 2\n"
        "assert float(np.asarray(b)[63, 63]) == 2 * 4095.0\n"
        "print('ready', flush=True)\n"
        "sys.stdin.readline()\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env)
    try:
        line = p.stdout.readline()
        assert line.strip() == "ready", p.stderr.read()
        assert not [f for f in os.listdir(tmp_path) if f.endswith(".pycauset-tmp")]
        p.kill()  # SIGKILL; TerminateProcess on Windows
        p.wait(timeout=60)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=60)
        for s in (p.stdin, p.stdout, p.stderr):
            s.close()
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".pycauset-tmp")]


_BLAS_IN_A_THREAD = """
import os, sys, threading, time
import numpy as np
import pycauset as pc
A = pc.matrix(np.random.default_rng(0).standard_normal((600, 600)) + 600 * np.eye(600))
b = pc.matrix(np.ones((600, 1)))
stop = False
def loop(solve):
    while not stop:
        pc.solve(A, b) if solve else A @ A
threads = [threading.Thread(target=loop, args=(i % 2 == 0,), daemon=True) for i in range(3)]
for t in threads:
    t.start()
time.sleep(0.2)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork")
def test_a_fork_while_another_thread_is_in_blas_does_not_stall_that_thread():
    # VERIFY 220: OpenBLAS's fork handler stops its worker threads; a BLAS call in flight in
    # another thread (pc.solve, A @ A) then waited for them forever (NumPy's OpenBLAS does the
    # same). The engine's calls hold the fork until they are done.
    import subprocess

    code = _BLAS_IN_A_THREAD + (
        "for i in range(20):\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        "        os._exit(0)\n"
        "    os.waitpid(pid, 0)\n"
        "    time.sleep(0.01)\n"
        "stop = True\n"
        "for t in threads:\n"
        "    t.join()\n"
        "print('ok', flush=True)\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=120,
                         env=env)
    assert out.stdout.strip() == "ok", out.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends the other threads before unloading OpenBLAS")
@pytest.mark.skipif("libubsan" in os.environ.get("LD_PRELOAD", ""),
                    reason="UBSan flags pybind11's rethrow of the forced unwind that ends a daemon "
                           "thread at exit (a null exception object): a false positive; the plain Linux "
                           "job runs this test")
def test_the_interpreter_exits_while_daemon_threads_are_in_blas():
    # VERIFY 220: at exit OpenBLAS's destructor joined a worker thread still serving a daemon
    # thread's dgemm, and the process never ended (1 run in 3). The engine waits for its calls
    # in flight first, and holds new ones.
    import subprocess

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    for _ in range(8):
        out = subprocess.run([sys.executable, "-c", _BLAS_IN_A_THREAD + "print('exiting', flush=True)\n"],
                             capture_output=True, text=True, timeout=60, env=env)
        assert out.returncode == 0 and out.stdout.strip() == "exiting", out.stderr


def test_eigvals_arnoldi_raises_for_an_inf_or_nan_element_on_every_route():
    # VERIFY 191 (part): the dense route of a small problem returned nan values silently (an
    # antisymmetric or general 3 x 3 with inf), and Arnoldi on a general 300 x 300 one raised
    # "UpperHessenbergSchur: Schur decomposition failed". The symmetric and antisymmetric
    # iterative routes already raised: one message family everywhere now.
    a = np.array([[0, 1.0, 2], [-1, 0, np.inf], [-2, -np.inf, 0]])
    b = np.random.default_rng(0).standard_normal((300, 300))
    b = b - b.T
    b[3, 7], b[7, 3] = np.inf, -np.inf
    for m in (a, np.triu(np.abs(a)) + np.eye(3), b, np.abs(b) + np.triu(np.ones((300, 300))), np.abs(b)):
        with pytest.raises(RuntimeError, match="inf or nan"):
            pc.eigvals_arnoldi(pc.matrix(m), 2)
    c = np.zeros((300, 300))
    c[0, 1] = np.nan
    with pytest.raises(RuntimeError, match="inf or nan"):
        pc.eigvals_arnoldi(pc.matrix(c + np.diag(np.arange(300.0))), 2)


@pytest.mark.timed
def test_the_one_and_inf_norms_read_the_matrix_once_in_parallel():
    # VERIFY 189: norm(M, 1 / -1 / inf / -inf) made a float64 (or complex128) copy of the matrix
    # and a second one of |M|, then summed on one thread: n = 4097 float64 120 ms (NumPy 48),
    # complex64 300 ms (NumPy 25). The rows are read in blocks on the pool now, each sum in the
    # same order (the same values).
    import time

    pc._native._set_derived_cache(False)
    try:
        a = np.random.default_rng(3).standard_normal((3001, 3001))
        M = pc.matrix(a)
        best = {}
        for o in (1, np.inf):
            ts = []
            for _ in range(3):
                t = time.perf_counter()
                r = pc.norm(M, o)
                ts.append(time.perf_counter() - t)
            best[o] = min(ts)
            assert r == pytest.approx(np.linalg.norm(a, o), rel=1e-14)
        t = time.perf_counter()
        np.linalg.norm(a, 1)
        ref = time.perf_counter() - t
        assert max(best.values()) < max(1.5 * ref, 0.02), (best, ref)
    finally:
        pc._native._set_derived_cache(True)


@pytest.mark.timed
def test_the_spectral_functions_of_a_diagonal_matrix_read_its_diagonal():
    # VERIFY 190: svdvals, eigvalsh, pinv, cond, matrix_rank and norm(M, 2 / -2 / 'nuc') of a
    # DiagonalMatrix or IdentityMatrix wrote it out and ran dense O(n^3) LAPACK: n = 2049 took
    # 0.8-3.1 s. Its diagonal answers them (|d| sorted, d sorted, 1 / d above the cutoff).
    import time

    pc._native._set_derived_cache(False)
    try:
        n = 2049
        d = np.random.default_rng(4).standard_normal(n)
        d[7] = 0.0
        D = pc.DiagonalMatrix(n)
        for i, x in enumerate(d):
            D[i, i] = x
        cases = [
            (lambda: pc.svdvals(D), np.sort(np.abs(d))[::-1]),
            (lambda: pc.eigvalsh(D), np.sort(d)),
            (lambda: pc.matrix_rank(D), n - 1),
            (lambda: pc.norm(D, "nuc"), np.abs(d).sum()),
            (lambda: pc.matrix_rank(pc.IdentityMatrix(n) * 3), n),
            (lambda: pc.cond(pc.IdentityMatrix(n) * 3), 1.0),
        ]
        for f, want in cases:
            t = time.perf_counter()
            r = f()
            took = time.perf_counter() - t
            r = r if np.isscalar(r) else pc.to_numpy(r)
            np.testing.assert_allclose(r, want, rtol=1e-13)
            assert took < 0.1, took
        t = time.perf_counter()
        P = pc.pinv(D)
        assert time.perf_counter() - t < 0.1
        assert isinstance(P, pc.DiagonalMatrix)
        want = np.where(d == 0, 0.0, 1.0 / np.where(d == 0, 1.0, d))
        np.testing.assert_allclose(np.diagonal(pc.to_numpy(P)), want, rtol=1e-15)
    finally:
        pc._native._set_derived_cache(True)


def test_eigvals_skew_and_eig_skew_raise_for_an_infinite_element():
    # VERIFY 191: an exactly skew-symmetric matrix with inf (A[0, 1] = inf, A[1, 0] = -inf) gave nan
    # eigenvalues without an error (?heevd returns info 0). NumPy's eigvalsh / eigh raise there.
    a = np.zeros((4, 4))
    a[0, 1], a[1, 0] = np.inf, -np.inf
    a[2, 3], a[3, 2] = 1.0, -1.0
    M = pc.matrix(a)
    with pytest.raises(np.linalg.LinAlgError, match="did not converge"):
        pc.eigvals_skew(M, 2)
    with pytest.raises(np.linalg.LinAlgError, match="did not converge"):
        pc.eig_skew(M, 2)


@pytest.mark.timed
@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_bool_plus_and_minus_bool_count_eight_elements_at_a_time():
    # VERIFY 218: bool + bool and bool - bool (int8 counts) took each bit out of its word one at
    # a time: n = 4000 17.4 ms on one thread, 3x NumPy's np.add(a, b, dtype=int8) on four. Now 8
    # bits become 8 bytes per table lookup. Values on every tail length and a transposed view.
    import time

    rng = np.random.default_rng(5)
    for shape in ((3, 1), (5, 63), (7, 64), (9, 65), (4, 131)):
        a, b = rng.integers(0, 2, shape).astype(bool), rng.integers(0, 2, shape).astype(bool)
        A, B = pc.matrix(a), pc.matrix(b)
        np.testing.assert_array_equal(pc.to_numpy(A + B), np.add(a, b, dtype=np.int8))
        np.testing.assert_array_equal(pc.to_numpy(A - B), np.subtract(a, b, dtype=np.int8))
        np.testing.assert_array_equal(pc.to_numpy(A.T - B.T), np.subtract(a.T, b.T, dtype=np.int8))
    pc._native._set_derived_cache(False)
    try:
        a, b = rng.integers(0, 2, (4000, 4000)).astype(bool), rng.integers(0, 2, (4000, 4000)).astype(bool)
        A, B = pc.matrix(a), pc.matrix(b)
        best = []
        for _ in range(3):
            t = time.perf_counter()
            A + B
            A - B
            best.append(time.perf_counter() - t)
        ref = []
        for _ in range(3):
            t = time.perf_counter()
            np.add(a, b, dtype=np.int8)
            np.subtract(a, b, dtype=np.int8)
            ref.append(time.perf_counter() - t)
        # (1.5x: CI's shared runners measured 5.6 ms against NumPy's 5.1; the defect was 3x.)
        assert min(best) < max(1.5 * min(ref), 0.004), (best, ref)
    finally:
        pc._native._set_derived_cache(True)


def test_a_complex_closure_times_a_single_precision_vector_is_complex64():
    # VERIFY 233: 3j * (C + C.T) @ v (and v @ it) with v float32 (or complex64) gave complex128;
    # the product rule (DType System §4.3) gives complex64, as for the same matrix written out.
    # (Fixed with 239 / 240: the single-precision product rounds the double operand first.)
    a = (np.random.default_rng(6).random((70, 70)) < 0.3)
    C = pc.causal_matrix(np.triu(a, 1))
    M = 3j * (C + C.T)
    dense = pc.matrix(pc.to_numpy(M))
    for dt in ("float32", "complex64", "float64"):
        v = pc.vector(np.random.default_rng(7).standard_normal(70).astype(dt))
        for got, want in ((M @ v, dense @ v), (v @ M, v @ dense)):
            assert got.dtype == want.dtype, (dt, got.dtype, want.dtype)
            g, w = pc.to_numpy(got), pc.to_numpy(want)
            np.testing.assert_allclose(g, w, rtol=0, atol=1e-6 * np.abs(w).max())


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_a_complex_diagonal_keeps_its_class_under_a_narrowing_scalar_and_division():
    # VERIFY 234: np.float32(2) * a complex128 DiagonalMatrix / IdentityMatrix (complex64 by the
    # narrower-precision rule) was a DenseMatrix, as were scaled or conjugated complex128
    # triangles and symmetric matrices; and a complex diagonal or identity divided by a scalar
    # (any complex dtype: Smith's division is not a view). The values are the dense route's.
    n = 5
    rng = np.random.default_rng(8)
    D = pc.DiagonalMatrix(n, dtype="complex128")
    T = pc.TriangularMatrix(n, dtype="complex128", has_diagonal=True)
    S = pc.SymmetricMatrix(n, dtype="complex128")
    for i in range(n):
        D[i, i] = complex(*rng.standard_normal(2))
        for j in range(i, n):
            T[i, j] = complex(*rng.standard_normal(2))
            S[i, j] = complex(*rng.standard_normal(2))
    I = pc.IdentityMatrix(n, dtype="complex128")
    cases = [
        (lambda: np.float32(2) * D, pc.DiagonalMatrix), (lambda: np.complex64(1j) * D, pc.DiagonalMatrix),
        (lambda: np.float32(2) * I, pc.IdentityMatrix), (lambda: (2 * D) * np.float32(3), pc.DiagonalMatrix),
        (lambda: D.conj() * np.float32(3), pc.DiagonalMatrix), (lambda: (2 * T) * np.float32(3), pc.TriangularMatrix),
        (lambda: S.conj() * np.float32(3), pc.SymmetricMatrix), (lambda: D / 3, pc.DiagonalMatrix),
        (lambda: I / 3, pc.DiagonalMatrix), (lambda: (2 * D) / 3, pc.DiagonalMatrix),
        (lambda: D.conj() / np.float32(3), pc.DiagonalMatrix), (lambda: (2 * I) / 3, pc.DiagonalMatrix),
    ]
    for f, cls in cases:
        r = f()
        assert isinstance(r, cls), (type(r).__name__, cls.__name__)
    # The same values, bit for bit, as the operand written out dense.
    for X in (D, 2 * D, D.conj(), I, 2 * I, 2 * T, S.conj()):
        W = pc.matrix(pc.to_numpy(X))
        for s in (np.float32(3), np.float32(0.1), np.complex64(1j)):
            for op in (lambda a, b: a * b, lambda a, b: a / b):
                np.testing.assert_array_equal(pc.to_numpy(op(X, s)), pc.to_numpy(op(W, s)))
        np.testing.assert_array_equal(pc.to_numpy(X / 3), pc.to_numpy(W / 3))


@pytest.mark.filterwarnings("ignore::pycauset.PyCausetDTypeWarning")
def test_structured_classes_cast_an_array_right_hand_side_as_dense_does():
    # VERIFY 90 / 185: the structured classes converted an array right-hand side element by
    # element (a complex array into a real class raised TypeError, uint8 from an int64 array
    # raised OverflowError); dense casts it as NumPy's astype (the real part with ComplexWarning,
    # wrapping). Python lists keep the element rules in both.
    import warnings

    def targets(dtype):
        return {
            "dense": pc.matrix(np.zeros((3, 3), dtype=dtype)),
            "symmetric": pc.SymmetricMatrix(3, dtype=dtype),
            "triangular": pc.TriangularMatrix(3, dtype=dtype, has_diagonal=True),
        }

    for name, M in targets("float64").items():
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            M[0, :] = np.array([1 + 2j, 2, 3])
        assert pc.to_numpy(M)[0].tolist() == [1.0, 2.0, 3.0], name
        assert any(issubclass(x.category, np.exceptions.ComplexWarning) for x in w), name
        with pytest.raises(TypeError):
            M[0, :] = [1 + 2j, 2, 3]
    for name, M in targets("uint8").items():
        M[0, :] = np.array([-1, 256, 7])
        assert pc.to_numpy(M)[0].tolist() == [255, 0, 7], name
        with pytest.raises(OverflowError):
            M[0, :] = [-1, 256, 7]
    D = pc.DiagonalMatrix(3)
    D[[0, 1], [0, 1]] = np.array([1 + 1j, 2 - 1j])
    assert pc.to_numpy(D).diagonal().tolist() == [1.0, 2.0, 0.0]


def test_an_element_write_casts_a_numpy_scalar_as_numpy_does():
    # VERIFY 90: a NumPy scalar or 0-d array on an element write was read as a Python number
    # (uint8 M[0, 0] = np.array(-1) raised OverflowError, a complex one into a real matrix
    # TypeError). NumPy casts it unsafely: 255, the real part with ComplexWarning. Python
    # numbers keep NumPy's rules: -1 raises, a complex raises.
    import warnings

    for M in (pc.matrix(np.zeros((2, 2), dtype=np.uint8)), pc.SymmetricMatrix(2, dtype="uint8"),
              pc.TriangularMatrix(2, dtype="uint8", has_diagonal=True)):
        for v, want in ((np.array(-1), 255), (np.int64(-1), 255), (np.array(300), 44), (np.int16(7), 7)):
            M[0, 1] = v
            assert pc.to_numpy(M)[0, 1] == want, (type(M).__name__, v)
        with pytest.raises(OverflowError):
            M[0, 1] = -1
    F = pc.matrix(np.zeros((2, 2)))
    for v in (np.complex128(1 + 2j), np.array(1 + 2j)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            F[0, 0] = v
        assert pc.to_numpy(F)[0, 0] == 1.0
        assert any(issubclass(x.category, np.exceptions.ComplexWarning) for x in w)
    with pytest.raises(TypeError):
        F[0, 0] = 1 + 2j
    v = pc.vector(np.zeros(3, dtype=np.uint8))
    v[0] = np.int64(-1)
    assert v[0] == 255
    with pytest.raises(OverflowError):
        v[0] = -1
    f = pc.vector(np.zeros(3))
    with pytest.warns(np.exceptions.ComplexWarning):
        f[1] = np.complex128(1 + 2j)
    assert f[1] == 1.0


def test_a_float_bit_view_into_uint64_keeps_its_class():
    # VERIFY 201: (C * 0.5).astype("uint64") (and 0.5 * (C + C.T), a transposed view) was a
    # DenseMatrix while every other dtype kept the class: the float -> uint64 route (164) writes
    # dense, and the packing back skipped views over causal bits.
    C = pc.causal_matrix(9, seed=3)
    for M, cls in (((C * 0.5), pc.TriangularMatrix), ((C * 0.5).T, pc.TriangularMatrix),
                   (3.0 * C, pc.TriangularMatrix), (0.5 * (C + C.T), pc.SymmetricMatrix)):
        r = M.astype("uint64")
        assert isinstance(r, cls), type(r).__name__
        assert r.dtype == "uint64"
        np.testing.assert_array_equal(pc.to_numpy(r), pc.to_numpy(M).astype(np.uint64))


def test_a_scaled_skew_hermitian_view_casts_to_a_real_dtype():
    # VERIFY 201: (inf * S).astype("float32") of a skew-Hermitian S raised "Diagonal of an
    # antisymmetric matrix must be zero": the direct cast read the diagonal's real part as
    # 0 * inf = nan. That real part is a structural zero (24b), as .copy().astype gives.
    S = pc.SkewHermitianMatrix(3)
    S[0, 1], S[1, 2], S[0, 0], S[2, 2] = 2 + 1j, 3, 1j, -2j
    for V in (np.inf * S, S * np.inf, 2.5 * S, S.conj(), -S):
        want = V.copy()
        for dt in ("float32", "float64", "float16"):
            r = V.astype(dt)
            assert isinstance(r, pc.AntiSymmetricMatrix), type(r).__name__
            np.testing.assert_array_equal(pc.to_numpy(r), pc.to_numpy(want.astype(dt)))
            assert (np.diagonal(pc.to_numpy(r)) == 0).all()


def test_a_hermitian_matrix_keeps_its_kind_under_a_finite_real_scalar():
    # VERIFY 234 (rest): H / 3 of a HermitianMatrix (and a skew-Hermitian one) was a DenseMatrix:
    # complex division is not a view, and the kernels kept the symmetric family's class for real
    # sources only. A finite real scalar keeps the kind (+ and - too for a Hermitian); a complex
    # or infinite one does not. Values bit for bit the dense route's.
    rng = np.random.default_rng(9)
    for dt in ("complex128", "complex64"):
        H = pc.HermitianMatrix(4, dtype=dt)
        K = pc.SkewHermitianMatrix(4, dtype=dt)
        for i in range(4):
            for j in range(i, 4):
                z = complex(*rng.standard_normal(2))
                H[i, j] = z.real if i == j else z
                K[i, j] = 1j * z.imag if i == j else z
        cases = [(H, lambda X: X / 3, pc.HermitianMatrix), (H, lambda X: X / np.float32(0.1), pc.HermitianMatrix),
                 (H, lambda X: X + 1, pc.HermitianMatrix), (H, lambda X: 1 - X, pc.HermitianMatrix),
                 (K, lambda X: X / 3, pc.SkewHermitianMatrix), (H, lambda X: X / 1j, pc.DenseMatrix),
                 (H, lambda X: X / np.inf, pc.DenseMatrix), (K, lambda X: X + 1, pc.DenseMatrix)]
        for M, f, cls in cases:
            r = f(M)
            assert type(r) is cls, (dt, type(r).__name__, cls.__name__)
            np.testing.assert_array_equal(pc.to_numpy(r), pc.to_numpy(f(pc.matrix(pc.to_numpy(M)))))


def test_a_conjugated_unit_vector_reads_numpys_signed_zeros():
    # VERIFY 185: u.conj() keeps the UnitVector class and read +0.0 imaginary parts at its
    # zeros; NumPy's conjugate of a stored 0 is 0 - 0j (the matrix classes' views agree).
    import math
    u = pc.UnitVector(4, 1, "complex128")
    expected = np.conj(np.eye(4, dtype=np.complex128)[1])
    c = u.conj()
    got = pc.to_numpy(c)
    assert np.array_equal(np.signbit(got.imag), np.signbit(expected.imag))
    assert [math.copysign(1.0, c[i].imag) for i in range(4)] == [
        math.copysign(1.0, x) for x in expected.imag
    ]
    assert np.array_equal(pc.to_numpy(c.conj()), np.eye(4, dtype=np.complex128)[1])
    assert not np.signbit(pc.to_numpy(c.conj()).imag).any()
    for got, want in ((c.copy(), expected), (-c, -expected), (c + u, expected + np.eye(4)[1])):
        g = pc.to_numpy(got)
        assert np.array_equal(np.signbit(g.real), np.signbit(want.real))
        assert np.array_equal(np.signbit(g.imag), np.signbit(want.imag))


def test_a_scaled_identity_power_keeps_its_class_past_the_factor_range():
    # VERIFY 191: matrix_power(s * I, k) became a DenseMatrix once s**k left the double range
    # (2**600 squared: inf; 2**-600 squared: 0); the values were right. The identity rule's
    # composed factor is NumPy's diagonal product; the zeros are structural (0 where NumPy's
    # third power has inf * 0 = nan: the structural-zero rule). Complex only to k = 2: complex
    # infinities are not R1.
    for dtype, powers in (("float64", (2, 3, 4)), ("complex128", (2,))):
        for s in (2.0**600, 2.0**-600, 1e308, -(2.0**600)):
            I = pc.identity(3, dtype) * s
            ref = np.eye(3, dtype=dtype) * s
            with np.errstate(all="ignore"):
                for k in powers:
                    r = pc.matrix_power(I, k)
                    assert type(r).__name__ == "IdentityMatrix", (dtype, s, k)
                    got, want = pc.to_numpy(r), np.linalg.matrix_power(ref, k)
                    assert np.array_equal(np.diagonal(got), np.diagonal(want), equal_nan=True), (dtype, s, k)
                    assert np.all(got[~np.eye(3, dtype=bool)] == 0), (dtype, s, k)
                p = I @ I
                assert type(p).__name__ == "IdentityMatrix"
                assert np.array_equal(pc.to_numpy(p), ref @ ref, equal_nan=True)


def test_float16_axis_sums_and_products_of_a_non_finite_factor_view_read_its_values():
    # VERIFY 243: (M16 * inf).sum(axis=0) was [inf, -inf] (the factor applied after the sum;
    # NumPy [inf, nan]); the float16 matrix-vector route carried the factor through the sum.
    import warnings
    a = np.array([[1, -1, 0], [2, 0, 3], [-4, 5, 0]], dtype=np.float16)
    M = pc.matrix(a)
    v = np.array([1, 2, 0], dtype=np.float16)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in (np.inf, -np.inf, np.nan):
            ref = a * np.float16(s)
            for axis in (0, 1):
                got = pc.to_numpy((M * s).sum(axis=axis))
                assert np.array_equal(got, ref.sum(axis=axis), equal_nan=True), (s, axis)
            got = pc.to_numpy((M * s) @ pc.vector(v))
            assert np.array_equal(got, ref @ v, equal_nan=True), s
            # A structured float16 view keeps its structural zeros (0, the float32 route's).
            T16 = pc.TriangularMatrix(3, "float16", has_diagonal=True)
            T32 = pc.TriangularMatrix(3, "float32", has_diagonal=True)
            for i in range(3):
                for j in range(i, 3):
                    T16[i, j] = T32[i, j] = float(a[i, j])
            want = pc.to_numpy((T32 * s) @ pc.vector(v.astype(np.float32))).astype(np.float16)
            assert np.array_equal(pc.to_numpy((T16 * s) @ pc.vector(v)), want, equal_nan=True), s


def test_a_scaled_float16_identity_keeps_its_structural_zeros_in_a_product():
    # VERIFY 244: (identity(2, "float16") * 2) @ B16 with inf in B had nan off the diagonal (the
    # rounding guard wrote the identity out dense); float32 and factor -1 gave 2 * B, the identity
    # rule (a scaling, B * s: its zeros are structural). s is the identity's value as it reads,
    # rounded to float16 (0.1 -> 0.0999755859375; VERIFY 38, 266).
    b = np.array([[np.inf, 1], [2, 3]], dtype=np.float16)
    B = pc.matrix(b)
    with np.errstate(all="ignore"):
        for s in (2.0, 0.1, -3.0):
            I = pc.identity(2, "float16") * s
            want = pc.to_numpy(B * float(pc.to_numpy(I)[0, 0]))
            assert not np.isnan(want).any()
            assert np.array_equal(pc.to_numpy(I @ B), want, equal_nan=True), s
            assert np.array_equal(pc.to_numpy(B @ I), want, equal_nan=True), s


def test_a_float16_triangle_product_stays_triangular():
    # VERIFY 225: float16 T @ T was a DenseMatrix (float32 / float64 stay triangular), so
    # matrix_power of a float16 triangle stored its zeros, and an inf met them as nan in the next
    # product. It is the float32 triangular product rounded once, as the dense half product.
    rng = np.random.default_rng(7)
    for has_diagonal in (True, False):
        for with_inf in (False, True):
            T16 = pc.TriangularMatrix(5, "float16", has_diagonal=has_diagonal)
            T32 = pc.TriangularMatrix(5, "float32", has_diagonal=has_diagonal)
            for i in range(5):
                for j in range(i if has_diagonal else i + 1, 5):
                    x = float(rng.integers(-3, 4))
                    T16[i, j] = T32[i, j] = x
            if with_inf:
                T16[0, 4] = T32[0, 4] = float("inf")
            with np.errstate(all="ignore"):
                for got, ref in ((T16 @ T16, T32 @ T32), (pc.matrix_power(T16, 3), pc.matrix_power(T32, 3))):
                    assert type(got).__name__ == "TriangularMatrix", (has_diagonal, with_inf)
                    assert got.dtype == "float16"
                    want = pc.to_numpy(ref).astype(np.float16)
                    assert np.array_equal(pc.to_numpy(got), want, equal_nan=True), (has_diagonal, with_inf)


def test_float_axis_sums_are_the_same_for_any_thread_count():
    # VERIFY 107: real float sum(axis) / mean(axis) went to BLAS gemv (a product with ones), whose
    # last bits depended on the thread count (sum's docs promise the same result for any).
    rng = np.random.default_rng(5)
    saved = pc.get_num_threads()
    try:
        for dtype, n in (("float64", 700), ("float32", 1000), ("float16", 300), ("complex128", 300)):
            e = 2 if dtype == "float16" else 6
            a = rng.standard_normal((n, n)) * 10.0 ** rng.integers(-e, e, (n, n))
            if dtype == "complex128":
                a = a + 1j * rng.standard_normal((n, n))
            a = a.astype(dtype)
            M = pc.matrix(a)
            runs = {}
            for t in (1, 2, 4):
                pc.set_num_threads(t)
                runs[t] = [pc.to_numpy(M.sum(axis=ax)) for ax in (0, 1)] + [
                    pc.to_numpy(M.mean(axis=ax)) for ax in (0, 1)]
            for t in (2, 4):
                for got, want in zip(runs[t], runs[1]):
                    assert np.array_equal(got, want, equal_nan=True), (dtype, t)
            with np.errstate(all="ignore"):
                ref = a.astype(np.complex128 if dtype.startswith("complex") else np.float64)
                for ax in (0, 1):
                    tol = {"float64": 1e-12, "float32": 1e-5, "float16": 2e-3, "complex128": 1e-12}[dtype]
                    want = ref.sum(axis=ax)
                    got = runs[1][ax].astype(want.dtype)
                    scale = np.abs(ref).sum(axis=ax)
                    assert np.all(np.abs(got - want) <= tol * scale + 1e-300), (dtype, ax)
    finally:
        pc.set_num_threads(saved)
    # Zero signs as NumPy's (its sums start at +0.0: a column of -0.0 sums to +0.0), and the sum
    # of nothing.
    for z in (-np.zeros((3, 2)), np.zeros((3, 2))):
        for ax in (0, 1):
            got = pc.to_numpy(pc.matrix(z).sum(axis=ax))
            assert np.array_equal(np.signbit(got), np.signbit(z.sum(axis=ax)))
    for shape in ((0, 3), (3, 0)):
        e = pc.matrix(np.zeros(shape))
        for ax in (0, 1):
            got = pc.to_numpy(e.sum(axis=ax))
            assert got.shape == np.zeros(shape).sum(axis=ax).shape and not np.signbit(got).any()


def test_an_integer_axis_sum_past_64_bits_names_the_sum():
    # VERIFY 73: the documented OverflowError of int64 sum(axis) said "Integer matmul overflow".
    M = pc.matrix(np.full((5, 5), 2**62, dtype=np.int64))  # sums of 5 * 2^62: past uint64 too
    for axis, part in ((0, "column"), (1, "row")):
        with pytest.raises(OverflowError, match=f"sum: a {part} sum does not fit int64"):
            M.sum(axis=axis)
    # mean(axis) still gives NumPy's float64 means.
    assert np.array_equal(pc.to_numpy(M.mean(axis=0)), np.full((5, 5), 2.0**62).mean(axis=0))
    # A sum past int64 within uint64 is exact in uint64 (VERIFY 58).
    S = pc.matrix(np.full((3, 2), 2**62, dtype=np.int64)).sum(axis=0)
    assert S.dtype == "uint64" and pc.to_numpy(S).tolist() == [3 * 2**62, 3 * 2**62]


def test_uint64_with_a_signed_integer_in_vector_products_uses_the_value_bounds():
    # VERIFY 57: int8 matrix @ uint64 vector (and v @ M, dot) raised "no integer dtype holds both
    # int8 and uint64", though matrix @ matrix, + and * pick int64 / uint64 from the value bounds.
    a = np.array([[1, -2], [3, 4]], dtype=np.int8)
    u = np.array([5, 6], dtype=np.uint64)
    A, U = pc.matrix(a), pc.vector(u)
    exact = a.astype(object)
    for got, want in ((A @ U, exact @ u.astype(object)), (U @ A, u.astype(object) @ exact),
                      (pc.matrix(u.reshape(1, 2).repeat(2, 0)) @ pc.vector(np.array([1, -1], dtype=np.int8)),
                       np.array([[5, 6], [5, 6]], dtype=object) @ np.array([1, -1], dtype=object))):
        assert got.dtype in ("int64", "uint64")
        assert pc.to_numpy(got).tolist() == list(want)
    d = pc.dot(pc.vector(np.array([1, -2], dtype=np.int8)), U)
    assert int(np.asarray(d).ravel()[0]) == 5 - 12
    # Past both int64 and uint64: OverflowError, as the matrix product.
    big = pc.vector(np.array([2**63, 2**63], dtype=np.uint64))
    with pytest.raises(OverflowError):
        pc.matrix(np.array([[2, 2]], dtype=np.int8)) @ big


def test_structured_slice_writes_broadcast_as_numpy():
    # VERIFY 89 / 91: the structured classes did not broadcast a right-hand side (T[0:2, :] =
    # np.zeros(4), S[:, :] = np.full(4, 2.0)) nor pair a length-1 index array (T[[0, 1], [3]] =
    # 0.0), refused an empty selection's valid value (T[0:0, :] = np.zeros(4)) and accepted an
    # invalid one (int T[[], []] = inf; NumPy OverflowError).
    def tri(dtype="float64"):
        T = pc.TriangularMatrix(4, dtype, has_diagonal=True)
        for i in range(4):
            for j in range(i, 4):
                T[i, j] = 1 + i + j
        return T

    T = tri()
    ref = pc.to_numpy(T)
    T[0:2, :] = np.array([0.0, 5.0, 6.0, 7.0])  # each row; (1, 0) is a structural zero
    ref[0:2, :] = np.array([0.0, 5.0, 6.0, 7.0])
    assert np.array_equal(pc.to_numpy(T), ref)
    T = tri()
    T[[0, 1], [3]] = 0.0
    assert T[0, 3] == 0.0 and T[1, 3] == 0.0 and T[2, 3] == 6.0
    S = pc.SymmetricMatrix(4)
    S[:, :] = np.full(4, 2.0)
    assert np.array_equal(pc.to_numpy(S), np.full((4, 4), 2.0))
    T = tri()
    before = pc.to_numpy(T)
    T[0:0, :] = np.zeros(4)
    assert np.array_equal(pc.to_numpy(T), before)
    with pytest.raises(ValueError):
        T[0:0, :] = np.zeros(3)  # NumPy: (0, 4) from (3,) does not broadcast
    with pytest.raises(ValueError):
        T[0:2, :] = np.zeros(3)
    with pytest.raises(OverflowError):
        tri("int32")[[], []] = np.inf
    # VERIFY 96: an integer element took inf and nan as one ValueError; NumPy's errors differ.
    M = pc.zeros((2, 2), dtype="int8")
    # A NumPy float scalar raises too, into unsigned dtypes as well (NumPy stores a
    # platform-dependent value there); a 0-d array keeps NumPy's unsafe cast.
    for M in (pc.zeros((2, 2), dtype="int8"), pc.zeros((2, 2), dtype="uint8"),
              pc.TriangularMatrix(2, "uint64", has_diagonal=True), pc.vector([0, 0], dtype="int32")):
        key = 0 if isinstance(M, pc.VectorBase) else (0, 0)
        for value in (float("inf"), -np.inf, np.float32("inf"), np.float16("-inf"), np.longdouble("inf")):
            with pytest.raises(OverflowError, match="infinity"):
                M[key] = value
        for value in (float("nan"), np.float32("nan")):
            with pytest.raises(ValueError, match="NaN"):
                M[key] = value
    M = pc.zeros((2, 2), dtype="int8")
    with np.errstate(invalid="ignore"):
        M[0, 0] = np.array(np.inf)
        assert M[0, 0] == np.array(np.inf).astype(np.int8)
    # NumPy range-checks a NumPy scalar into a signed dtype (after truncation; a complex one by
    # its real part) and raises; an unsigned dtype and a 0-d array cast unsafely (VERIFY 90).
    for M in (pc.zeros((2, 2), dtype="int8"), pc.SymmetricMatrix(2, dtype="int8"), pc.vector([0, 0], dtype="int8")):
        key = 0 if isinstance(M, pc.VectorBase) else (0, 0)
        for value in (np.int64(300), np.uint8(200), np.int16(-129), np.float64(128.0), np.complex64(300)):
            with pytest.raises(OverflowError):
                M[key] = value
        M[key] = np.float64(-128.9)
        assert M[key] == -128
        with pytest.warns(np.exceptions.ComplexWarning):
            M[key] = np.complex128(5 + 1j)
        assert M[key] == 5
        M[key] = np.array(300)
        assert M[key] == 44
    U = pc.zeros((2, 2), dtype="uint8")
    U[0, 0] = np.int64(300)
    assert U[0, 0] == 44
    with pytest.raises(OverflowError):
        pc.zeros((2, 2), dtype="int64")[0, 0] = np.uint64(2**63)


def test_indexing_errors_have_numpys_types():
    # VERIFY 96: mismatched index arrays raised ValueError (NumPy IndexError "shape mismatch"),
    # a 2-D index array TypeError (an unsupported index: IndexError, as None and bool scalars),
    # M[np.True_, 1] the generic message where M[True, 1] names bool scalars, and a vector or
    # list for one element float()'s TypeError (NumPy: ValueError "setting an array element
    # with a sequence"; a bool element took the list's truth value).
    a = np.arange(16.0).reshape(4, 4)
    for M in (pc.matrix(a), pc.TriangularMatrix(4, "float64", has_diagonal=True), pc.SymmetricMatrix(4)):
        with pytest.raises(IndexError, match="shape mismatch"):
            M[[0, 1], [0, 1, 2]]
        with pytest.raises(IndexError, match="shape mismatch"):
            M[[0, 1], [0, 1, 2]] = 1.0
        for key in (np.array([[0, 1], [2, 3]]), (np.array([[0, 1]]), 0), (np.ones((4, 1), bool), 0)):
            with pytest.raises(IndexError, match="1-D"):
                M[key]
        with pytest.raises(IndexError, match="boolean scalar"):
            M[np.True_, 1]
        for value in (pc.vector([1.0, 2.0]), pc.vector([1.0]), [1.0], (1.0,), np.array([1.0]), pc.matrix([[1.0]])):
            with pytest.raises(ValueError, match="sequence"):
                M[0, 0] = value
    B = pc.zeros((2, 2), dtype="bool")
    with pytest.raises(ValueError, match="sequence"):
        B[0, 0] = [1]
    v = pc.vector([1.0, 2.0])
    with pytest.raises(ValueError, match="sequence"):
        v[0] = [1.0]
    with pytest.raises(IndexError, match="1-D"):
        v[np.array([[0, 1]])]


def test_a_matrix_with_a_spacetime_and_seed_must_be_their_sprinkle():
    # VERIFY 103: causet(matrix=M, spacetime=st, seed=s) took a seed that did not make M, and
    # coordinates() (regenerated from st and s) contradicted the order. With validate it must be
    # their sprinkle; that compare (O(n^2)) also stands in for the O(n^3) order check.
    st = pc.spacetime.MinkowskiDiamond(2)
    M = pc.causet(n=100, spacetime=st, seed=7).causal_matrix
    c = pc.causet(matrix=M, spacetime=st, seed=7)
    sprinkled = pc.causet(n=100, spacetime=st, seed=7)
    assert np.array_equal(pc.to_numpy(c.coordinates()), pc.to_numpy(sprinkled.coordinates()))
    with pytest.raises(ValueError, match="not the sprinkle"):
        pc.causet(matrix=M, spacetime=st, seed=8)
    with pytest.raises(ValueError, match="not the sprinkle"):
        pc.causet(matrix=M, spacetime=pc.spacetime.MinkowskiDiamond(3), seed=7)
    pc.causet(matrix=M, spacetime=st, seed=8, validate=False)  # trusted, as documented


def test_a_non_negative_integer_result_past_int64_is_uint64():
    # VERIFY 58: results between 2^63 and 2^64 of signed operands raised OverflowError (int64
    # [5, 7] + 2**63, an int64 dot / outer / product of 2^63) though Value Bounds says past 64
    # bits a result is int64 or uint64 and only an element that fits neither raises. A
    # non-negative range past int64 is uint64 now; a range that needs a sign stays int64.
    i64 = lambda *x: pc.vector(np.array(x, dtype=np.int64))  # noqa: E731
    for r, want in ((i64(5, 7) + 2**63, [2**63 + 5, 2**63 + 7]), (2**63 + i64(5, 7), [2**63 + 5, 2**63 + 7]),
                    (i64(2**62, 1) * 3, [3 * 2**62, 3]), (i64(5, 7) - (-(2**63)), [2**63 + 5, 2**63 + 7]),
                    (pc.outer(i64(2**32, 1), i64(2**31 + 5, 1))[0], [2**32 * (2**31 + 5), 2**32]),
                    (pc.matrix(np.array([[2**62, 2**62], [1, 1]], np.int64)) @ i64(1, 1), [2**63, 2])):
        assert r.dtype == "uint64" and pc.to_numpy(r).astype(object).tolist() == want
    assert pc.dot(i64(2**62, 2**62), i64(1, 1)) == 2**63
    assert pc.dot(i64(-(2**62), -(2**62)), i64(-1, -1)) == 2**63
    with pytest.raises(OverflowError):
        i64(2**62, 1) * -3  # [-3 * 2^62, ...]: int64, and -3 * 2^62 does not fit it
    with pytest.raises(OverflowError):
        i64(2**63 - 1) + 2**63 + 2**63  # past uint64


def test_a_float_block_grid_reads_its_leaves_in_its_dtype():
    # VERIFY 126: a grid of float64 and float32 leaves is float32 (the engine's promotion) and
    # exported so, but element reads, comparisons and a slice of float64 leaves used each leaf's
    # own values (BM[0, 0] 0.1 where the grid has 0.10000000149). The leaves are cast on
    # construction.
    import warnings

    from pycauset._internal.blockmatrix import BlockMatrix

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = np.full((2, 2), 0.1), np.full((2, 2), 0.1, np.float32)
        BM = BlockMatrix([[pc.matrix(a), pc.matrix(b)], [pc.matrix(b), pc.matrix(a)]])
        X = np.asarray(BM)
        assert BM.dtype == "float32" and X.dtype == np.float32
        assert BM[0, 0] == float(np.float32(0.1))
        assert np.asarray(BM == pc.matrix(X)).all()
        assert BM[0:2, 0:2].dtype == "float32"
        C = BlockMatrix([[pc.matrix(a.astype(np.complex128)), pc.matrix(b.astype(np.complex64))]])
        assert C.dtype == "complex_float32" and C[0, 0] == complex(np.complex64(0.1))


def test_save_keeps_a_plain_view_and_saves_a_closure_view_or_slice_as_its_values(tmp_path):
    # VERIFY 133: the save / load pages said the view is saved; a closure view ((C - C.T).T) and
    # a slice of a transposed view are saved as their values (class kept, factor 1, not
    # transposed). The pages say so now; a plain view (factor, transpose) is kept.
    C = pc.causal_matrix(6, seed=1)
    A = pc.matrix(np.arange(16.0).reshape(4, 4))
    p = tmp_path / "x.pycauset"
    closure = (C - C.T).T  # computed at once under PYCAUSET_LAZY=0: then a plain view, kept
    for M, kept in ((closure, not pc._native._debug_is_closure(closure)), (A.T[0:2, 0:2], False), (2 * A.T, True)):
        pc.save(M, p)
        L = pc.load(p)
        assert type(L) is type(M) and np.array_equal(pc.to_numpy(L), pc.to_numpy(M))
        assert (L.scalar == M.scalar and L.is_transposed() == M.is_transposed()) == kept
        p.unlink()


def test_dot_and_matmul_import_an_array_like_beside_a_vector():
    # VERIFY 179: pc.dot(list, v) and pc.dot(v, list) raised TypeError from `@` (np.dot takes
    # them); the public functions import array-likes (`_import_operand`).
    u = pc.vector([1.0, 2.0])
    assert pc.dot([1.0, 2.0], u) == 5.0 and pc.dot(u, [1.0, 2.0]) == 5.0
    r = pc.matmul([[1.0, 0.0], [0.0, 2.0]], u)
    assert np.array_equal(np.asarray(r), [1.0, 4.0])
    # Documented differences: a masked array is read as its data, an np.matrix as an array.
    m = np.ma.array([[1.0, 2.0]], mask=[[0, 1]])
    assert np.array_equal(pc.to_numpy(pc.matrix(m)), [[1.0, 2.0]])
    P = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    assert np.array_equal(pc.to_numpy(P * np.matrix([[1.0, 2.0], [3.0, 4.0]])), [[1.0, 4.0], [9.0, 16.0]])


@pytest.mark.parametrize("scalar", [np.uint16(2), np.uint8(3), np.int32(2), np.int8(-2)])
def test_a_scalar_over_a_negated_float16_structured_view_is_minus_inf_at_its_zeros(scalar):
    # VERIFY 179: a dtype-changing scalar over a negated float16 diagonal / triangle had +inf at
    # the structural zeros (NumPy -inf: they read -0.0): the half operand was widened with its
    # factor folded into a +0.0 empty part. A negative factor now stays a view of the widened copy.
    n = 4
    D = pc.DiagonalMatrix(n, dtype="float16")
    T = pc.TriangularMatrix(n, "float16", has_diagonal=True)
    for i in range(n):
        D[i, i] = 0.1 * (i + 1)
        for j in range(i, n):
            T[i, j] = 0.3 + i + j
    for M in (D, T):
        for f in (-1.0, -2.5):
            V = f * M
            with np.errstate(divide="ignore"):
                want = scalar / pc.to_numpy(V)
            got = pc.to_numpy(scalar / V)
            assert got.dtype == want.dtype and np.array_equal(got, want), (type(M).__name__, f)


def test_float16_values_are_rounded_once_from_double():
    # VERIFY 128: double -> float16 went through float32 (two roundings): 1 + 2^-11 + 2^-40 gave
    # 1.0 where NumPy's single rounding gives 1.001 (astype, element writes, fill, scalar
    # products). Now rounded to odd into float32 first, then to half: one correct rounding.
    x = 1 + 2**-11 + 2**-40
    want = np.float16(x)
    assert want != np.float16(np.float32(x))  # the case double rounding gets wrong
    M = pc.matrix(np.array([[x, -x, 65519.99, 2**-25 + 2**-70]]))
    for dt in ("float16", "complex_float16"):
        got = pc.to_numpy(M.astype(dt)).real
        assert np.array_equal(got, np.array([[x, -x, 65519.99, 2**-25 + 2**-70]]).astype(np.float16))
    H = pc.zeros((2, 2), dtype="float16")
    H[0, 0] = x
    assert H[0, 0] == float(want)
    H.fill(x)
    assert pc.to_numpy(H)[1, 1] == want
    D = pc.DiagonalMatrix(2)
    D[0, 0] = x
    assert pc.to_numpy(D.astype("float16"))[0, 0] == want
    rng = np.random.default_rng(5)
    vals = rng.standard_normal(4000) * 10.0 ** rng.integers(-8, 6, 4000)
    assert np.array_equal(pc.to_numpy(pc.matrix(vals.reshape(1, -1)).astype("float16"))[0], vals.astype(np.float16))
    # The complex_float16 import of double input (VERIFY 168, route of 128: through complex64).
    z = np.array([[x + 1j * x]])
    for f in (lambda: pc.matrix(z, dtype="complex_float16"), lambda: pc.asarray(z, dtype="complex_float16"),
              lambda: pc.vector(z[0], dtype="complex_float16")):
        assert pc.to_numpy(f()).ravel()[0] == complex(want, want)


@pytest.mark.parametrize("src", ["complex128", "complex64", "float64"])
def test_a_float_or_complex_cast_to_a_signed_integer_reads_its_real_part_by_every_route(src):
    # Route of 6 (VERIFY 168): a complex operand went to int8 / int16 / int32 through int64 and
    # wrapped (nan, inf and 3e9 into int32 read 0 and -1294967296; the float path and NumPy give
    # -2^31). Out-of-range values are NumPy's x86 values; NumPy agrees with itself there for the
    # signed dtypes (not for uint32, whose value depends on the array's length).
    import warnings
    v = np.array([[np.inf, 3e9, -np.inf], [0.0, np.nan, -3e9], [0.0, 0.0, 70000.5]]).astype(src)
    d = pc.matrix(v)
    t = pc.TriangularMatrix(3, dtype=src, has_diagonal=True)
    for i in range(3):
        for j in range(i, 3):
            t[i, j] = v[i, j]
    for dt in ("int8", "int16", "int32", "int64", "uint8", "uint16"):
        for m in (d, (2 * d) * 0.5, t, -t, d.T, d[0:3, 1:3], t[0:2, 0:3]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                want = np.repeat(pc.to_numpy(m).ravel(), 16).astype(dt)[::16]
            assert pc.to_numpy(m.astype(dt)).ravel().tolist() == want.tolist(), (dt, m)


def test_a_closed_matrix_or_vector_refuses_element_reads_at_its_structural_zeros():
    # VERIFY 168: after close() a triangle's empty part, a diagonal's off-diagonal and an
    # identity's elements still read 0 (they read no storage); a stored element raised.
    ms = [pc.TriangularMatrix(3, dtype="float64", has_diagonal=True), pc.diag(pc.vector([1.0, 2.0, 3.0])),
          pc.identity(3), pc.identity(3, dtype="int32"), pc.matrix(np.ones((3, 3)))]
    for m in ms:
        m.close()
        for read in (lambda: m[1, 0], lambda: m[0, 0]):
            with pytest.raises(ValueError, match="closed"):
                read()
    u = pc.UnitVector(3, 1)
    u.close()
    for read in (lambda: u[0], lambda: u[1]):
        with pytest.raises(ValueError, match="closed"):
            read()


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_a_half_precision_row_or_column_takes_a_vector_of_its_dtype(dt):
    # VERIFY 63 (with 30): a row / column assignment from a same-dtype float16 vector raised.
    for key, n in ((1, 3), ((slice(None), 1), 3), ((1, slice(0, 2)), 2), ((slice(0, 2), 2), 2)):
        m = pc.matrix(np.zeros((3, 3)), dtype=dt)
        v = pc.vector(np.arange(1.0, n + 1), dtype=dt)
        want = pc.to_numpy(m).copy()
        m[key] = v
        want[key] = pc.to_numpy(v)
        assert np.array_equal(pc.to_numpy(m), want), key
    t = pc.TriangularMatrix(3, dtype=dt, has_diagonal=True)
    t[0] = pc.vector([1.0, 2.0, 3.0], dtype=dt)
    assert pc.to_numpy(t)[0].tolist() == [1, 2, 3]


def test_a_bool_matrix_pickles_as_bits():
    # VERIFY 83: a causal matrix (and a CausalSet) pickled its dense bool export, one byte an
    # element: 16x the saved file.
    import pickle
    c = pc.causet(n=800, seed=3)
    b = pickle.dumps(c.C)
    assert len(b) < 800 * 800 / 8 + 4096
    back = pickle.loads(b)
    assert type(back) is type(c.C) and np.array_equal(pc.to_numpy(back), pc.to_numpy(c.C))
    assert len(pickle.dumps(c)) < 800 * 800 / 8 + 8192
    rng = np.random.default_rng(1)
    for x in (c.C.T, pc.matrix(rng.random((5, 7)) > 0.5), pc.vector(rng.random(9) > 0.5),
              pc.vector(rng.random(9) > 0.5).T, pc.matrix(np.zeros((0, 3), bool))):
        y = pickle.loads(pickle.dumps(x))
        assert y.shape == x.shape and str(y.dtype) == "bool"
        assert np.array_equal(pc.to_numpy(y), pc.to_numpy(x))


def test_a_diagonal_times_a_dense_matrix_scales_its_rows_or_columns():
    # VERIFY 61: D @ A and A @ D wrote D out n x n and ran a GEMM (n = 4000: 0.47 s, NumPy's
    # broadcast 0.026); a rectangular identity likewise. Now a row / column scaling with R5's
    # values (operands rounded to the kernel dtype, one product).
    rng = np.random.default_rng(5)
    for dt in ("float64", "float32", "float16", "complex128", "complex64", "int32", "int64", "int8"):
        if dt.startswith("int"):
            a = rng.integers(-5, 6, (6, 4)).astype(dt)
            d = rng.integers(-5, 6, 6).astype(dt)
        else:
            im = 1j if dt.startswith("complex") else 0
            a = (rng.standard_normal((6, 4)) + im * rng.standard_normal((6, 4))).astype(dt)
            d = (rng.standard_normal(6) + im * rng.standard_normal(6)).astype(dt)
        D = pc.diag(pc.vector(d))
        A = pc.matrix(a)
        work = "float32" if dt == "float16" else dt
        for got, want in (((D @ A), (np.diag(d).astype(work) @ a.astype(work)).astype(dt)),
                          ((A.T @ D), (a.T.astype(work) @ np.diag(d).astype(work)).astype(dt)),
                          ((2 * D) @ A[0:6, 1:4], (np.diag(2 * d).astype(work) @ a[:, 1:4].astype(work)).astype(dt))):
            g = pc.to_numpy(got)
            # (An integer result's dtype follows the value bounds: int8 values may widen.)
            assert (got.dtype == dt or dt.startswith("int")) and g.shape == want.shape
            if dt.startswith("complex"):
                assert np.allclose(g, want, rtol=1e-6, atol=0)
            else:
                assert np.array_equal(g, want), dt
    pc._native._debug_kernel_log_start()
    try:
        D = pc.diag(pc.vector(rng.standard_normal(5)))
        pc.to_numpy(D @ pc.matrix(rng.standard_normal((5, 3))))
    finally:
        log = pc._native._debug_kernel_log_stop()
    assert "cpu.matmul.diagonal_dense" in log, log
    # A rectangular identity (rows / columns past its diagonal are 0).
    a = rng.standard_normal((5, 5))
    for I in (pc.IdentityMatrix(5, 7), pc.IdentityMatrix(7, 5)):
        assert np.array_equal(pc.to_numpy(pc.matmul(pc.matrix(a), I) if I.rows() == 5 else pc.matmul(I, pc.matrix(a))),
                              a @ np.eye(5, 7) if I.rows() == 5 else np.eye(7, 5) @ a)
    # Integer products past the result dtype raise, as the other exact integer products.
    D8 = pc.diag(pc.vector(np.array([100, 2], dtype=np.int64)))
    with pytest.raises(OverflowError):
        pc.to_numpy(D8 @ pc.matrix(np.array([[2**62, 1], [1, 1]], dtype=np.int64)))


@pytest.mark.parametrize("dt", ["float64", "float32", "float16", "complex128", "complex64", "complex_float16", "int32",
                                "int8", "uint16", "bool"])
def test_a_row_or_column_slice_and_a_vector_slice_read_by_one_strided_copy(dt):
    # VERIFY 62: `v[1:]` of 3e7 float64 took 0.37 s (9x NumPy's copy): a position list and a
    # copy element by element; `A[0, 1:]` built a position list too. Now one strided copy.
    rng = np.random.default_rng(3)
    base = rng.integers(-3, 4, (7, 9))
    if dt == "bool":
        a = base > 0
    elif dt.startswith("complex"):
        a = base + 1j * rng.integers(-3, 4, (7, 9))
    else:
        a = base
    np_dt = {"complex_float16": "complex64"}.get(dt, dt)
    a = a.astype(np_dt)
    M = pc.matrix(a, dtype=dt)
    keys = [slice(None), slice(1, None), slice(None, None, -1), slice(7, 1, -2), slice(2, 3), slice(5, 2),
            slice(0, 9, 4)]
    views = [M, M.T, M[1:6, 2:8], M.T[1:8, 0:5]]
    if dt != "bool":
        views += [2 * M, -(M.T)]
    if dt.startswith("complex"):
        views += [M.conj()]
    assert np.array_equal(pc.to_numpy(views[1]), a.T)
    for m in views:
        ref = pc.to_numpy(m)  # each view against its own export
        for k in keys:
            for key in ((1, k), (k, 2), (-1, k), (k, -1)):
                got = m[key]
                want = ref[key]
                assert got.shape == want.shape and np.array_equal(pc.to_numpy(got), want), (key, dt)
    v = pc.vector(a[2], dtype=dt)
    for k in keys:
        assert np.array_equal(pc.to_numpy(v[k]), a[2][k]), k
    if dt != "bool":
        assert np.array_equal(pc.to_numpy((3 * v)[1::2]), pc.to_numpy(3 * v)[1::2])
    if dt != "bool":  # (bits: the packed gather)
        pc._native._debug_kernel_log_start()
        try:
            v[1:], M[0, ::-1], M.T[1:, 2]
        finally:
            log = pc._native._debug_kernel_log_stop()
        assert log.count("gather_dense_line") == 3, log
    w = v[1:]
    w[0] = a[2][0]  # a copy: the vector keeps its values
    assert np.array_equal(pc.to_numpy(v), a[2])



def test_an_integer_matmul_past_one_dgemms_exact_range_splits_its_operands_into_exact_dgemms():
    # VERIFY 60: values from 2^22 at n = 1000 (k 2^44 past 2^53) took the 128-bit loop, 7.1 s;
    # int64 at n = 1537 52 s. Now balanced base-2^w digits, one exact dgemm per digit pair.
    rng = np.random.default_rng(7)

    def exact(a, b):
        return np.array(a.astype(object).dot(b.astype(object)).tolist(), dtype=object)

    cases = [
        ("int32", rng.integers(-2**25, 2**25, (40, 300)), rng.integers(-2**25, 2**25, (300, 30))),
        ("int64", rng.integers(-2**40, 2**40, (30, 200)), rng.integers(-2**12, 2**12, (200, 20))),
        ("int64", rng.integers(-2**60, 2**60, (8, 3)), rng.integers(-2, 3, (3, 9))),
        ("int64", np.array([[2**62, -2**62, 1]] * 4), np.array([[1], [1], [2**61]])),
        ("uint64", rng.integers(2**63, 2**64 - 1, (6, 4), dtype=np.uint64), np.eye(4, 5, dtype=np.uint64)),
    ]
    for dt, a, b in cases:
        a, b = a.astype(dt), b.astype(dt)
        want = exact(a, b)
        pc._native._debug_kernel_log_start()
        try:
            got = pc.to_numpy(pc.matrix(a) @ pc.matrix(b))
        finally:
            log = pc._native._debug_kernel_log_stop()
        assert "cpu.matmul.int_split_dgemm" in log, (dt, log)
        assert np.array_equal(np.array(got.tolist(), dtype=object), want), dt
    # A result past 64 bits raises, as the 128-bit loop does.
    big = np.full((3, 3), 2**62, dtype=np.int64)
    with pytest.raises(OverflowError):
        pc.to_numpy(pc.matrix(big) @ pc.matrix(big))


def test_slogdet_of_a_scaled_complex_float16_skew_hermitian_matrix_is_its_exports():
    # VERIFY 151 (route of 120 / 121): n = 2, 2.5 * K was off by 2e-3; checked since at float32
    # precision (the half values are computed in complex64).
    for seed in range(4):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        K = pc._native._pack_as(pc.matrix(z - z.conj().T, dtype="complex_float16"), "skew_hermitian", True)
        V = 2.5 * K
        sign, logdet = pc.slogdet(V)
        want = np.linalg.slogdet(np.asarray(pc.to_numpy(V), dtype=np.complex128))
        assert abs(logdet - want.logabsdet) < 1e-6 and abs(sign - want.sign) < 1e-6


def test_openblas_never_gets_more_threads_than_physical_cores():
    # VERIFY 59: an explicit count went to OpenBLAS as given; past the physical cores its workers
    # oversubscribe the CPUs (qr n = 1500: 0.27 s on 4 threads of a 4-core VM, 3.2 s on 8; 5.6 s
    # on 19-20 threads of a 10-core / 20-thread CPU), so `set_num_threads(get_num_threads())` fell
    # off a cliff there. PyCauset's own pool still takes the count.
    import warnings
    before = pc.get_num_threads()
    cores = pc._native._physical_cores()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pc.set_num_threads(4 * cores)
        assert pc.get_num_threads() == 4 * cores
        assert pc._native._blas_threads() == cores
        pc.set_num_threads(1)
        assert pc._native._blas_threads() == 1
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pc.set_num_threads(before)


def test_an_integer_cast_reaching_the_most_negative_value_leaves_the_antisymmetric_class():
    # VERIFY 22 / 201: an integer cast keeps antisymmetry except where it reaches the dtype's most
    # negative value, which has no mirror: the result is dense with NumPy's values, and its
    # negation reads them (the class kept -128 on both sides and -r read the mirror as +2^31).
    cases = [
        (np.array([[0, -128, 3], [128, 0, -5], [-3, 5, 0]], dtype=np.int16), "int8"),
        (np.array([[0, 384], [-384, 0]], dtype=np.int16), "int8"),
        (np.array([[0, -2**31], [2**31, 0]], dtype=np.int64), "int32"),
        (np.array([[0, 128.0], [-128.0, 0]]), "int8"),
    ]
    for src, dt in cases:
        r = pc.antisymmetric(src).astype(dt)
        want = src.astype(dt)
        assert type(r).__name__ == "DenseMatrix", (src.dtype, dt)
        assert np.array_equal(np.asarray(r), want)
        assert np.array_equal(np.asarray(-r), -want.astype(np.int64))
    # A cast that stays clear of it keeps the class.
    kept = pc.antisymmetric(np.array([[0, 127], [-127, 0]], dtype=np.int16)).astype("int8")
    assert type(kept).__name__ == "AntiSymmetricMatrix"
    assert np.array_equal(np.asarray(kept), [[0, 127], [-127, 0]])


def test_an_integer_matmul_by_split_dgemms_is_exact_at_its_digit_bounds():
    # R1 9(c): one-line defects in the split (a digit wider than k 2^(2w - 2) < 2^53 allows, one
    # digit fewer than the balanced carry needs, the 128-bit sum unchecked) passed the suite;
    # these operands are where each one shows.
    rng = np.random.default_rng(3)

    def check(a, b):
        want = np.array(a.astype(object).dot(b.astype(object)).tolist(), dtype=object)
        pc._native._debug_kernel_log_start()
        try:
            got = pc.to_numpy(pc.matrix(a) @ pc.matrix(b))
        finally:
            log = pc._native._debug_kernel_log_stop()
        assert "cpu.matmul.int_split_dgemm" in log, (a.shape, log)
        assert np.array_equal(np.array(got.tolist(), dtype=object), want), a.shape

    # Digits at the edge of the exact range: k = 2^kb - 1 products of 2^j, one of them odd.
    for kb in (9, 10, 11, 12):
        k = (1 << kb) - 1
        for j in range(14, 32):
            if not 53 < 2 * j + kb < 63:
                continue
            a = np.full((1, k), -(1 << j), dtype=np.int64)
            a[0, 0] = (1 << j) - 1
            check(a, a.T.copy())
    # Magnitudes at every power of two: the top balanced digit carries into one more digit.
    for k in (1, 2, 3, 5, 8, 100, 1000):
        for j in range(30, 62):
            if k * (1 << j) * 3 < 2**53:
                continue
            a = np.zeros((4, k), dtype=np.int64)
            a[:, 0] = [1 << j, -(1 << j), (1 << j) - 1, 1 - (1 << j)]
            b = rng.integers(-1, 2, (k, 3)).astype(np.int64)
            b[0, :] = [1, -1, 3]
            check(a, b)
    # A sum past 2^128 whose every term fits 128 bits: unchecked, it wrapped to -12796434802968016.
    k, x, y, z = 524287, -26120877838748876, 24847541005821883, 272434
    a = np.full((1, k), x, dtype=np.int64)
    b = np.full((k, 1), y, dtype=np.int64)
    b[-1, 0] = z
    with pytest.raises(OverflowError):
        pc.to_numpy(pc.matrix(a) @ pc.matrix(b))


def test_a_diagonal_times_a_wide_matrix_reads_it_in_several_row_blocks():
    # R1 9(c): the diagonal product reads its dense operand 2^18 / cols rows at a time; an offset
    # defect past the first block passed the suite (every test had one block).
    rng = np.random.default_rng(5)
    for dt in (np.float64, np.int64):
        d = rng.integers(-9, 10, 9).astype(dt)
        x = rng.integers(-9, 10, (9, 70000)).astype(dt)
        d2 = rng.integers(-9, 10, 70000).astype(dt)
        for left, (p, q, want) in (
            (True, (pc.diag(d), pc.matrix(x), d[:, None] * x)),
            (False, (pc.matrix(x), pc.diag(d2), x * d2[None, :])),
        ):
            pc._native._debug_kernel_log_start()
            try:
                got = pc.to_numpy(p @ q)
            finally:
                log = pc._native._debug_kernel_log_stop()
            assert "cpu.matmul.diagonal_dense" in log, (dt, left, log)
            assert np.array_equal(got, want), (dt, left)


def test_the_eigensolvers_fresh_residual_check_raises_when_it_fails():
    # R1 9(c): every value eigvals_arnoldi returns for a symmetric or antisymmetric matrix is
    # checked with a fresh product; with the check disabled the suite passed. The test hook
    # multiplies by A + offset I in the check only, so the check must raise. (A fresh matrix
    # each call: the derived-value cache keeps a result.)
    rng = np.random.default_rng(11)
    g = rng.standard_normal((300, 300))
    for sym in (g + g.T, g - g.T):
        assert len(pc.eigvals_arnoldi(pc.matrix(sym), 4)) == 4
        old = pc._native._set_eigen_check_offset(1e-3)
        try:
            with pytest.raises(RuntimeError, match="failed its residual check"):
                pc.eigvals_arnoldi(pc.matrix(sym), 4)
        finally:
            pc._native._set_eigen_check_offset(old)
        assert len(pc.eigvals_arnoldi(pc.matrix(sym), 4)) == 4


def test_an_integer_product_range_takes_the_product_of_two_negative_lows():
    # R1 9(c): the value-bounds product without lo * lo passed the suite (every case had a
    # non-negative or symmetric range). Both operands in [-3.5 2^30, -2^30]: the products reach
    # 1.53 2^63, so the result is uint64 (int64 would wrap or raise).
    a = np.array([[-3758096384, -1073741824]], dtype=np.int64)
    want = [int(x) ** 2 for x in a[0]]
    for got in (pc.matrix(a) * pc.matrix(a), pc.vector(a[0]) * pc.vector(a[0])):
        assert got.dtype == "uint64"
        assert [int(x) for x in np.asarray(got).ravel()] == want
    assert int(pc.dot(pc.vector(a[0]), pc.vector(a[0]))) == sum(want)


def test_a_bit_column_broadcast_against_a_wide_bit_matrix_keeps_its_padding_clear():
    # R1 9(c): a column of bits repeated across 70 columns fills whole words; without clearing
    # the last word's padding the suite passed: the element readers mask it, a product of two
    # bit matrices (a popcount over whole words) does not.
    rng = np.random.default_rng(2)
    b = rng.random((5, 70)) < 0.3
    for col in (np.ones((5, 1), bool), np.array([[True], [False], [True], [True], [False]])):
        for op in ("__or__", "__and__", "__xor__"):
            want = getattr(b, op)(col)
            got = getattr(pc.matrix(b), op)(pc.matrix(col))
            assert np.array_equal(np.asarray(got), want), op
            assert int(got.sum()) == int(want.sum()), op
            assert int((~got).sum()) == int((~want).sum()), op
            assert bool(got.all()) == bool(want.all()) and bool(got.any()) == bool(want.any()), op
            assert np.array_equal(np.asarray(got.sum(axis=1)), want.sum(axis=1)), op
            ones = np.ones((70, 1))
            assert np.array_equal(np.asarray(got @ pc.matrix(ones)), want @ ones), op
            # Bits times bits counts whole words: padding bits counted as set.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", pc.PyCausetDTypeWarning)
                gram = np.asarray(got @ got.T)
            assert np.array_equal(gram, want.astype(np.int64) @ want.T.astype(np.int64)), op


def test_a_scaled_float32_view_sums_its_rounded_values_along_an_axis():
    # R1 9(c): the column sums of a scaled float32 view added x * k unrounded with the defect
    # and passed the suite; the view's values are x * k rounded to float32 (ViewValue.hpp), so
    # its sums are its copy's, bit for bit, on both axes.
    rng = np.random.default_rng(4)
    a = rng.standard_normal((300, 700)).astype(np.float32)
    for k in (0.1, -3.7, 1.0 / 3.0):
        v = k * pc.matrix(a)
        c = v.copy()
        for axis in (0, 1):
            assert np.array_equal(np.asarray(v.sum(axis=axis)), np.asarray(c.sum(axis=axis))), (k, axis)


def test_a_dot_of_scaled_vectors_multiplies_each_viewed_value():
    # R1 9(c): defects in a scaled branch of the dense dot passed the suite: the branch was
    # unreachable (scaled vectors go through dot_views; removed). The views' dot multiplies the
    # viewed values (fa x)(fb y): integer values make every length exact (any order), one element
    # pins the product's rounding.
    rng = np.random.default_rng(0)
    for n in range(1, 14):
        x = rng.integers(-9, 10, n).astype(float)
        y = rng.integers(-9, 10, n).astype(float)
        assert pc.dot(2.0 * pc.vector(x), 3.0 * pc.vector(y)) == np.dot(2 * x, 3 * y), n
    for _ in range(200):
        x, y = rng.standard_normal(1), rng.standard_normal(1)
        assert pc.dot(0.1 * pc.vector(x), (1 / 3) * pc.vector(y)) == np.dot(0.1 * x, (1 / 3) * y)


def test_the_payload_checksum_covers_every_byte(tmp_path):
    # R1 9(c): a checksum ignoring the fourth 8-byte lane of each 32-byte block passed the suite
    # (its test flipped one byte). A flipped bit anywhere in a payload fails the load: blocks of
    # 32, the 8-byte tail and the single bytes after it.
    from pycauset._internal import persistence

    for obj in (pc.matrix(np.arange(16.0).reshape(4, 4)), pc.vector(np.arange(45, dtype=np.int8))):
        p = tmp_path / "m.pycauset"
        pc.save(obj, p)
        slot = persistence._read_active_slot_and_typed_metadata(p)[0]
        good = p.read_bytes()
        for k in range(slot["payload_length"]):
            raw = bytearray(good)
            raw[slot["payload_offset"] + k] ^= 0x01
            p.write_bytes(bytes(raw))
            with pytest.raises(ValueError, match="does not match its checksum"):
                pc.load(p, verify=True)


def test_python_integers_and_sizes_at_their_exact_edges():
    # R1 9(c): the int32 bound taking 2**31, a size of exactly 2**63 reaching the engine, and 0
    # with 2**63 refused as uint64 passed the suite (its values were far from the edges). The
    # dtypes are NumPy's for each list; a size of 2**63 is NumPy's ValueError.
    cases = [([2**31 - 1], "int32"), ([2**31], "int64"), ([-(2**31)], "int32"), ([-(2**31) - 1], "int64"),
             ([2**63 - 1], "int64"), ([0, 2**63], "uint64"), ([2**64 - 1], "uint64")]
    for values, dt in cases:
        for obj in (pc.vector(values), pc.matrix([values])):
            assert obj.dtype == dt, (values, obj.dtype)
            assert [int(x) for x in np.asarray(obj).ravel()] == values
    with pytest.raises(OverflowError):
        pc.vector([2**64])
    for f in (lambda: pc.zeros(2**63), lambda: pc.ones((2, 2**63)), lambda: pc.identity(2**63)):
        with pytest.raises(ValueError, match="Maximum allowed dimension"):
            f()


def test_a_bit_compare_keeps_its_padding_clear():
    # R1 9(c): a bool matrix compared with a scalar complements its words (B == False); without
    # clearing the last word's padding the suite passed. bits @ bits counts whole words.
    rng = np.random.default_rng(2)
    b = rng.random((5, 70)) < 0.3
    for f in (lambda m: m == False, lambda m: m != True, lambda m: m < 1, lambda m: m >= 0):  # noqa: E712
        got, want = f(pc.matrix(b)), f(b)
        assert np.array_equal(np.asarray(got), want)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pc.PyCausetDTypeWarning)
            gram = np.asarray(got @ got.T)
        assert np.array_equal(gram, want.astype(np.int64) @ want.T.astype(np.int64))


def test_a_closure_compared_with_an_integer_past_two_to_the_53_is_numpys():
    # NumPy compares a float64 array with an int64 scalar in float64 (10**16 + 1 is 1e16 there);
    # the closure's word kernel and the general one give that, on both sides of the value.
    C = pc.causal_matrix(130, populate=True, seed=1)
    c = np.asarray(pc.to_numpy(C)).astype(float)
    for x, xn in ((1e16 * (C - C.T), 1e16 * (c - c.T)), ((C + C.T) * 1e16, 1e16 * (c + c.T))):
        for k in (np.int64(10**16 + 1), np.int64(-(10**16) - 1), np.int64(10**16), np.int64(2**60 + 1)):
            for op in (operator.lt, operator.le, operator.eq, operator.gt, operator.ne):
                assert np.array_equal(np.asarray(op(x, k)), op(xn, k)), (op, k)


def test_every_bit_result_keeps_its_padding_clear():
    # R1 9(c): two routes (a broadcast bit column, B == False) left the last word's padding set,
    # which every element reader masks and bits @ bits counts. Every route that makes a bool
    # matrix 70 wide: its values, its count, and its product with its transpose.
    rng = np.random.default_rng(5)
    n, m = 6, 70
    b = rng.random((n, m)) < 0.4
    c = rng.random((n, m)) < 0.4
    x = rng.standard_normal((n, m))
    i8 = rng.integers(-3, 4, (n, m)).astype(np.int8)
    B, Cm, X, I8 = pc.matrix(b), pc.matrix(c), pc.matrix(x), pc.matrix(i8)
    col = rng.random((n, 1)) < 0.5
    row = rng.random((1, m)) < 0.5
    cases = {
        "~B": (lambda: ~B, ~b),
        "B&C": (lambda: B & Cm, b & c),
        "B|C": (lambda: B | Cm, b | c),
        "B^C": (lambda: B ^ Cm, b ^ c),
        "B==C": (lambda: B == Cm, b == c),
        "B!=C": (lambda: B != Cm, b != c),
        "B<=C": (lambda: B <= Cm, b <= c),
        "B==F": (lambda: B == False, b == False),  # noqa: E712
        "B!=T": (lambda: B != True, b != True),  # noqa: E712
        "B<1": (lambda: B < 1, b < 1),
        "B>=0": (lambda: B >= 0, b >= 0),
        "B>-1": (lambda: B > -1, b > -1),
        "B<=2": (lambda: B <= 2, b <= 2),
        "X>0": (lambda: X > 0, x > 0),
        "X<=0": (lambda: X <= 0, x <= 0),
        "X==X": (lambda: X == X, x == x),
        "X!=0.5": (lambda: X != 0.5, x != 0.5),
        "I8>=-3": (lambda: I8 >= -3, i8 >= -3),
        "I8<9": (lambda: I8 < 9, i8 < 9),
        "-X<1e9": (lambda: -X < 1e9, -x < 1e9),
        "2*X>-1e9": (lambda: 2 * X > -1e9, 2 * x > -1e9),
        "B|col": (lambda: B | pc.matrix(col), b | col),
        "B^row": (lambda: B ^ pc.matrix(row), b ^ row),
        "B&~row": (lambda: B & ~pc.matrix(row), b & ~row),
        "col==B": (lambda: pc.matrix(col) == B, col == b),
        "X>col": (lambda: X > pc.matrix(col.astype(float)), x > col),
        "B|True": (lambda: B | True, b | True),
        "B^True": (lambda: B ^ True, b ^ True),
        "~B.T.T": (lambda: (~B).T.T, ~b),
        "astype": (lambda: X.astype("bool"), x.astype(bool)),
        "I8 astype": (lambda: (I8 * 0 + 1).astype("bool"), np.ones((n, m), bool)),
        "copy": (lambda: (~B).copy(), ~b),
        "slice": (lambda: (~pc.matrix(np.ones((n, m + 5), bool)))[:, :m] | True, np.ones((n, m), bool)),
        "ones": (lambda: pc.ones((n, m), dtype="bool"), np.ones((n, m), bool)),
        "full": (lambda: pc.matrix(np.ones((n, m), bool)) | B, np.ones((n, m), bool)),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (f, want) in cases.items():
            got = f()
            assert got.dtype == "bool", name
            assert np.array_equal(np.asarray(got), want), name
            assert int(got.sum()) == int(want.sum()), name
            gram = np.asarray(got @ got.T)
            assert np.array_equal(gram, want.astype(np.int64) @ want.T.astype(np.int64)), name


def test_a_zero_on_any_diagonal_position_of_a_triangle_is_a_singular_solve():
    """solve / solve_triangular raise NumPy's singular error for a zero pivot at every position,
    the first and the last included, on a triangle, its transpose and a diagonal."""
    n = 5
    for dt in ("float64", "complex128"):
        for z in range(n):
            u = np.triu(np.arange(1.0, n * n + 1).reshape(n, n)).astype(dt)
            u[z, z] = 0
            T = pc._native._pack_as(pc.matrix(u), "triangular", has_diagonal=True)
            d = np.arange(1.0, n + 1).astype(dt)
            d[z] = 0
            for M in (T, T.T, pc.diag(d)):
                for f in (pc.solve, pc.solve_triangular):
                    with pytest.raises(np.linalg.LinAlgError, match="Singular"):
                        f(M, np.ones((n, 2)))


def test_a_dense_window_times_a_structured_matrix_skips_its_structural_zeros():
    # The non-finite rule (a structural zero times anything is 0) passed over every windowed
    # operand: M[1:2, :] @ T had nan where T's zeros met M's nan (at n = 1000 the whole row), the
    # copy and M @ T did not (round 20). A window of a dense matrix has no structural zeros of its
    # own; the other operand's are skipped, either side, triangular or antisymmetric.
    M = pc.matrix([[1.0, 2.0], [3.0, np.nan]])
    T = pc.TriangularMatrix(2, dtype="float64", has_diagonal=True)
    T[:, :] = [[1, 1], [0, 1]]
    A = pc.antisymmetric(np.array([[0.0, 1.0], [-1.0, 0.0]]))
    for f in (lambda W: W @ T, lambda W: W @ A):
        np.testing.assert_array_equal(to_np(f(M[1:2, :])), to_np(f(M[1:2, :].copy())))
    for f in (lambda W: T.T @ W, lambda W: A @ W):
        np.testing.assert_array_equal(to_np(f(M[:, 1:2])), to_np(f(M[:, 1:2].copy())))
    np.testing.assert_array_equal(to_np(M[1:2, :] @ T), [[3.0, np.nan]])


def test_a_determinant_is_not_derived_from_one_that_underflowed():
    # det(f * A) is derived from a cached det(A) as f^n det(A); a det(A) that underflowed to -0.0
    # or a subnormal had lost the digits f^n brings back: det(2.5 * A) gave -0.0 where it is
    # ~1e106, and from a subnormal a value 1.1e-5 off (round 20). Computed afresh there.
    n = 1100
    q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((n, n)))
    A = pc.matrix(0.5 * q)
    assert pc.det(A) == 0.0  # |det| = 2^-1100: below the subnormals
    want = np.linalg.det(1.25 * q)
    np.testing.assert_allclose(pc.det(2.5 * A), want, rtol=1e-8)
    np.testing.assert_allclose(pc.det(2.5 * A.T), want, rtol=1e-8)
    s = 10 ** (-320.0 / n)
    C = pc.matrix(s * q)
    assert 0.0 < abs(pc.det(C)) < 1e-300
    np.testing.assert_allclose(pc.det(1.4 * C), np.linalg.det(1.4 * s * q), rtol=1e-8)


def test_a_transposed_vector_is_the_1_by_n_matrix_numpy_sees():
    # v.T has shape (1, n), and NumPy treats its export as a 1 x n matrix: norm(v.T, 1) is its
    # largest column (4 for [3, 4, 0]), not the vector's sum (7); 'fro', diagonal, svd, pinv and
    # the square checks of det / inv raised "1-dimensional" or a conversion error (round 20).
    r = pc.vector([3.0, 4.0, 0.0]).T
    a = to_np(r)
    assert a.shape == (1, 3)
    for o in (None, "fro", 1, -1, 2, np.inf, -np.inf, "nuc"):
        assert pc.norm(r, o) == pytest.approx(np.linalg.norm(a, o)), o
    np.testing.assert_array_equal(to_np(pc.diagonal(r)), np.diagonal(a))
    np.testing.assert_allclose(to_np(pc.svd(r, compute_uv=False)), np.linalg.svd(a, compute_uv=False))
    np.testing.assert_allclose(to_np(pc.pinv(r)), np.linalg.pinv(a))
    for f in (pc.det, pc.inv):
        with pytest.raises(np.linalg.LinAlgError, match="square"):
            f(r)
    q = pc.vector([2.0]).T
    assert pc.det(q) == 2.0
    np.testing.assert_array_equal(to_np(pc.inv(q)), [[0.5]])
    np.testing.assert_array_equal(to_np(pc.matrix_power(q, 3)), [[8.0]])
    s = 2.5 * pc.vector([1j, 2.0]).conj().T
    assert pc.norm(s, 1) == pytest.approx(np.linalg.norm(to_np(s), 1))


@pytest.mark.parametrize("dt", ["float32", "complex_float32"])
@pytest.mark.parametrize("vdt", [np.int32, np.int64])
def test_a_scaled_single_precision_identity_multiplies_by_its_rounded_value(dt, vdt):
    # (1/3) I of float32 reads 0.3333333432674408 by every route (VERIFY 38); its products with
    # a wider operand used the unrounded factor: int32 [3, 3] @ it gave 1.0 where NumPy on the
    # exports gives 1.0000000298023224 (round 20, VERIFY 266). A DiagonalMatrix was right.
    V = (1 / 3) * pc.identity(2, dtype=dt)
    x = pc.vector(np.array([3, 3], vdt))
    e, xe = to_np(V), np.array([3, 3], vdt)
    np.testing.assert_array_equal(to_np(x.T @ V).ravel(), xe @ e)
    np.testing.assert_array_equal(to_np(V @ x), e @ xe)


@pytest.mark.parametrize("diag", [-np.inf, np.inf, np.nan])
def test_a_hermitian_divided_by_a_scalar_reads_its_diagonal_alike_by_every_route(diag):
    # 24b: a Hermitian diagonal's imaginary part is a structural zero under any real factor. H / 2
    # (a new stored matrix: complex division made -inf + nan i) read -inf + 0i through V[1, 1] and
    # -inf + nan i through the export, V[1], tolist and sum (round 20, VERIFY 264).
    H = pc.hermitian([[1, 2 + 1j], [2 - 1j, diag]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for V in (H / 2, H / -3, H * 0.5):
            want = V[1, 1]
            assert want.imag == 0.0
            for got in (to_np(V)[1, 1], to_np(V[1])[1], V.tolist()[1][1]):
                np.testing.assert_array_equal(got, want)
            assert pc.sum(V).imag == 0.0


def test_products_of_scaled_rectangular_identities_do_not_recurse():
    # (s I) @ J moved s onto J, which made it a scaled rectangular identity in turn: the product
    # called itself until the stack ran out and the process died (round 21). Two identities give
    # the plain product times both factors; every place but the first k diagonal ones is a
    # structural zero (0 under an infinite factor).
    I32, I24 = pc.identity((3, 2)), pc.identity((2, 4))
    for A, B in ((2 * I32, I24), (-I32, I24), (I32, 2 * I24), (2.5 * I32, 3 * I24),
                 (2 * pc.identity((3, 2), dtype="float16"), I24)):
        np.testing.assert_array_equal(to_np(A @ B), to_np(A) @ to_np(B))
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(to_np((np.inf * I32) @ I24), [[np.inf, 0, 0, 0], [0, np.inf, 0, 0], [0, 0, 0, 0]])
    Ai, Bi = 3 * pc.identity((3, 2), dtype="int32"), pc.identity((2, 4), dtype="int32")
    np.testing.assert_array_equal(to_np(Ai @ Bi), to_np(Ai) @ to_np(Bi))
    np.testing.assert_array_equal(to_np((2 * pc.identity(3)) @ pc.identity((3, 4))), 2 * np.eye(3, 4))


def test_a_scaled_rectangular_identity_keeps_the_pairs_result_dtype():
    # int64 @ (2 * identity((2, 3), float32)) is float64 as NumPy's on the exports; moving the
    # factor onto the int64 operand made it float64, and float64 with float32 is float32: the
    # product came out float32, 2147483648 for 2147483650 (round 21).
    a = pc.matrix(np.array([[2**30 + 1, 7]]))
    for dt in ("float32", "complex_float32"):
        I = 2 * pc.identity((2, 3), dtype=dt)
        got, want = to_np(a @ I), np.array([[2**30 + 1, 7]]) @ to_np(I)
        assert got.dtype == want.dtype, dt
        np.testing.assert_array_equal(got, want)


def test_an_identity_with_an_infinite_factor_converts_with_structural_zeros():
    # Its reads and the export give the factor on the diagonal and 0 elsewhere; materialize, X + 0
    # and astype gave nan off the diagonal of a rectangular one (astype("int32"): INT_MIN
    # everywhere), and astype(complex) inf + nan i on a square one's diagonal (round 21).
    with np.errstate(all="ignore"):
        X = pc.identity((2, 3)) * np.inf
        want = to_np(X)
        np.testing.assert_array_equal(want, [[np.inf, 0, 0], [0, np.inf, 0]])
        np.testing.assert_array_equal(to_np(pc.materialize(X)), want)
        np.testing.assert_array_equal(to_np(X + 0), want + 0)
        np.testing.assert_array_equal(to_np(X.astype("int32")), want.astype(np.int32))
        Y = pc.identity(2) * np.inf
        np.testing.assert_array_equal(to_np(Y.astype("complex_float64")), to_np(Y).astype(np.complex128))


@requires_lazy  # (eager, 2 * C is a stored int8 triangle: VERIFY 294)
def test_a_scaled_causal_matrix_times_a_large_integer_vector_stays_on_the_bits():
    # (2 * C) @ x with int64 values near 2^40: k C x's bound passes 2^53, and the product went to
    # the general integer route, which wrote 2 * C out as a dense integer matrix: 818 MB at
    # n = 5,000 for a 40 KB result; at n = 200,000 it filled a 32 GB machine's memory and its disk
    # until Windows stopped responding (round 21, VERIFY 293). Now k (C x) over the bits, exact;
    # under a temporary-storage bound of its operands' size alone (no share of the free memory)
    # it still runs.
    n = 5000
    C = pc.causet(n=n, seed=1).C
    xa = np.random.default_rng(0).integers(2**40, 2**41, n).astype(np.int64)
    x = pc.vector(xa)
    base = [int(t) for t in to_np(C @ x)]
    base_t = [int(t) for t in to_np(C.T @ x)]
    old = pc._native._set_temp_budget_ram_fraction(0.0)
    try:
        for f, k, ref in ((lambda: (2 * C) @ x, 2, base), (lambda: (3 * C).T @ x, 3, base_t),
                          (lambda: x @ (2 * C), 2, base_t)):
            pc._native._debug_kernel_log_start()
            try:
                y = f()
            finally:
                log = pc._native._debug_kernel_log_stop()
            assert "cpu.matvec.bit_scaled_int" in log
            assert y.dtype == "int64"
            assert [int(t) for t in to_np(y)] == [k * r for r in ref]
    finally:
        pc._native._set_temp_budget_ram_fraction(old)


def test_a_product_refuses_a_temporary_beyond_its_bound_before_allocating_it():
    # The guard behind the fix above (core/TempBudget.hpp): a matrix-vector product's own
    # storage is bounded by its operands' size or half the free memory, whichever is larger; past
    # it the call raises MemoryError before anything is written. A float32 triangular matrix times
    # a complex64 vector still writes the matrix out as dense complex64 (4x its packed storage):
    # with no share of the free memory it is refused, with the default it runs and is right. (The
    # routes this test used first are gone: the integer ones, VERIFY 294, are exact over the stored
    # rows, and bits or integer classes times complex64, VERIFY 299, read their rows.)
    n = 5000
    F = pc.causet(n=n, seed=1).C.astype("float32")
    rng = np.random.default_rng(0)
    vn = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    v = pc.vector(vn)
    old = pc._native._set_temp_budget_ram_fraction(0.0)
    try:
        with pytest.raises(MemoryError, match="refused"):
            F @ v
    finally:
        pc._native._set_temp_budget_ram_fraction(old)
    want = to_np(F).astype(np.complex128) @ vn.astype(np.complex128)
    np.testing.assert_allclose(to_np(F @ v), want, rtol=1e-4, atol=1e-3)


def test_bits_and_integer_classes_times_complex64_read_their_rows():
    # VERIFY 299: C @ v with a complex64 vector wrote C out as a dense complex64 matrix (8 bytes an
    # element: 72 MB at n = 3,000, 320 GB at 200,000); (C + I) the same. Now the rows are read in
    # complex128 (integers exact there) and the n results rounded once: no temporary of the
    # matrix's size (with no share of the free memory for temporaries it would be refused).
    n = 3000
    C = pc.causet(n=n, seed=1).C
    Cn = to_np(C).astype(np.float64)
    rng = np.random.default_rng(0)
    vn = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    v = pc.vector(vn)
    v128 = vn.astype(np.complex128)
    old = pc._native._set_temp_budget_ram_fraction(0.0)
    try:
        for name, got, want in [
            ("C @ v", lambda: C @ v, Cn @ v128),
            ("C.T @ v", lambda: C.T @ v, Cn.T @ v128),
            ("v @ C", lambda: v @ C, v128 @ Cn),
            ("(C + I) @ v", lambda: (C + pc.identity(n, dtype="int8")) @ v, (Cn + np.eye(n)) @ v128),
            ("(3 * C) @ v", lambda: (3 * C) @ v, 3 * Cn @ v128),
        ]:
            r = got()
            assert "complex_float32" in str(r.dtype) or "complex64" in str(r.dtype), name
            # The exact sum rounded once: within one complex64 rounding of each part.
            np.testing.assert_allclose(to_np(r), want.astype(np.complex64), rtol=2e-7, atol=1e-6, err_msg=name)
    finally:
        pc._native._set_temp_budget_ram_fraction(old)
    # Dense bool and integer matrices keep the general product (round 23: the route took a dense
    # bool matrix, which the device refuses: "kernel contract").
    B = np.array([[True, False], [True, True]])
    w = np.array([1, 2 + 1j], np.complex64)
    for M in (pc.matrix(B), pc.matrix(B).T, pc.matrix(B.astype(np.int16))):
        np.testing.assert_array_equal(to_np(M @ pc.vector(w)), to_np(M).astype(np.complex64) @ w)


def test_inverting_a_singular_identity_or_diagonal_raises_at_every_position():
    """inv raises NumPy's singular error for 0 * I (the factor of an identity is its whole
    diagonal) and for a diagonal with a zero at any position, the first and the last included.
    Without the checks inv(0 * I) returned an identity of factor inf (nan for complex)."""
    n = 5
    for dt, pdt in (("float64", "float64"), ("int32", "int32"), ("complex128", "complex_float64")):
        with pytest.raises(np.linalg.LinAlgError, match="singular"):
            pc.inv(pc.IdentityMatrix(n, dtype=pdt) * 0)
        for z in range(n):
            d = np.arange(1, n + 1).astype(dt)
            d[z] = 0
            D = pc.diag(d)
            assert type(D) is pc.DiagonalMatrix
            with pytest.raises(np.linalg.LinAlgError, match="singular"):
                pc.inv(D)


def test_lstsq_drops_singular_values_below_numpys_cutoff():
    """lstsq's cutoff is NumPy's rcond = eps * max(m, n): a 100 x 2 matrix with singular values
    1 and 1e-14 has rank 1, so x stays O(1) (eps * min(m, n) would keep the small value and give
    x ~ 1e14). float32 shares the line; its cast noise (~1e-6) is the size of the gap there."""
    rng = np.random.default_rng(0)
    U, _ = np.linalg.qr(rng.standard_normal((100, 2)))
    V, _ = np.linalg.qr(rng.standard_normal((2, 2)))
    b = rng.standard_normal((100, 1))
    A = U @ np.diag([1.0, 1e-14]) @ V.T
    want = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.abs(want).max() < 10
    np.testing.assert_allclose(to_np(pc.lstsq(pc.matrix(A), pc.matrix(b))), want, rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------- exact integer matrix-vector products
def test_integer_matvec_past_2_53_is_exact_without_writing_the_matrix_out():
    # VERIFY 294: (C + I) @ x, an eager 2 * C and a stored int8 matrix with int64 values near 2^40
    # (sums past the float64 route's 2^53) went to the general product, which wrote the matrix out
    # as a dense integer matrix (200 MB at n = 5,000; past the free memory it was refused). Now an
    # exact kernel over the stored rows: no temporary of the matrix's size (with no share of the
    # free memory for temporaries it would be refused), every value exact.
    n = 3000
    C = pc.causet(n=n, seed=1).C
    Cn = to_np(C).astype(np.int64)
    xn = np.random.default_rng(0).integers(2**40, 2**41, n).astype(np.int64)
    x = pc.vector(xn)
    I8 = pc.identity(n, dtype="int8")
    cases = {
        "C + I": (C + I8, Cn + np.eye(n, dtype=np.int64)),
        "2 * C (eager)": (pc.materialize(2 * C) if hasattr(pc, "materialize") else 2 * C, 2 * Cn),
        "int8 dense": (pc.matrix((Cn * 3 - 1).astype(np.int8)), Cn * 3 - 1),
    }
    old = pc._native._set_temp_budget_ram_fraction(0.0)
    try:
        for name, (M, Mn) in cases.items():
            got = M @ x
            assert [int(t) for t in to_np(got)] == [int(t) for t in Mn @ xn], name  # no overflow: exact in int64
            assert str(got.dtype) in ("int64", "<class 'numpy.int64'>") or "int64" in str(got.dtype), name
    finally:
        pc._native._set_temp_budget_ram_fraction(old)


def test_causal_times_vector_overflow_raises_without_a_dense_temporary():
    # VERIFY 295: C @ v whose sums overflow int64 built a dense temporary of 40-56 bytes per
    # element before raising OverflowError (n = 5,001: ~1 GB). With no share of the free memory
    # for temporaries the old route was refused with MemoryError; now OverflowError, found by the
    # exact 128-bit sums. Every orientation, and the sums that fit still exact.
    n = 5001
    C = pc.causet(n=n, seed=1).C
    big = pc.vector(np.full(n, 2**61, dtype=np.int64))
    old = pc._native._set_temp_budget_ram_fraction(0.0)
    try:
        for name, f in [("C @ v", lambda: C @ big), ("C.T @ v", lambda: C.T @ big), ("v @ C", lambda: big @ C)]:
            with pytest.raises(OverflowError):
                f()
        Cn = to_np(C).astype(object)
        xn = np.full(n, 2**50 + 3, dtype=np.int64)
        ok = pc.vector(xn)
        want = [int(t) for t in Cn @ xn.astype(object)]
        assert [int(t) for t in to_np(C @ ok)] == want
        want_t = [int(t) for t in Cn.T @ xn.astype(object)]
        assert [int(t) for t in to_np(C.T @ ok)] == want_t
    finally:
        pc._native._set_temp_budget_ram_fraction(old)


def test_integer_products_from_negative_operands_reaching_2_63_give_uint64():
    # VERIFY 296: a product whose bound is [2^63, 2^64) from negative operands ([[-2^33]] @
    # [[-2^30]] = 2^63) raised "does not fit in output dtype": uint64 needs non-negative operands
    # to widen them, and int64 does not hold the result. Exact in 128 bits now, uint64 as the
    # element-wise product gives; past 2^64 it still raises.
    a = pc.matrix(np.array([[-(2**33)]], dtype=np.int64))
    b = pc.matrix(np.array([[-(2**30)]], dtype=np.int64))
    for got in (a @ b, pc.vector(np.array([-(2**33)], dtype=np.int64)) @ b,
                a @ pc.vector(np.array([-(2**30)], dtype=np.int64))):
        assert "uint64" in str(got.dtype)
        assert [int(t) for t in np.asarray(to_np(got)).ravel()] == [2**63]
    assert "uint64" in str((a * b).dtype)  # the element-wise product agrees
    m = pc.matrix(np.array([[-(2**33), -(2**33)], [-1, -1]], dtype=np.int64))
    n = pc.matrix(np.array([[-(2**30), -1], [-(2**30) + 1, -1]], dtype=np.int64))
    want = [[int(x) for x in row] for row in np.array(to_np(m), dtype=object) @ np.array(to_np(n), dtype=object)]
    assert want[0][0] == 2**64 - 2**33
    got = m @ n
    assert "uint64" in str(got.dtype)
    assert [[int(x) for x in row] for row in to_np(got)] == want
    with pytest.raises(OverflowError):
        pc.matrix(np.array([[-(2**33), -(2**33)]], dtype=np.int64)) @ pc.matrix(
            np.array([[-(2**31)], [-(2**31)]], dtype=np.int64))


def test_folding_a_factor_keeps_the_overflow_and_underflow_the_view_shows():
    # VERIFY 297: scalar factors fold into one view factor, which skipped what the view reads:
    # M * 1e200 of 1e200 reads inf, and (M * 1e200) * 1e-200 gave 1e200 (NumPy: inf); (v * 1e-200)
    # * 1e-200 reads 0, then * 1e300 gave 1e-100 (NumPy: 0). A view whose values leave the normal
    # range is written out before the next factor.
    import warnings

    m = np.array([[1e200, 2.0], [3.0, 4.0]])
    M = pc.matrix(m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(to_np((M * 1e200) * 1e-200), (m * 1e200) * 1e-200)
        np.testing.assert_array_equal(to_np((M * 1e200) / 2.0**600), (m * 1e200) / 2.0**600)
        v = np.array([1.0, 2.0])
        V = pc.vector(v)
        np.testing.assert_array_equal(to_np(((V * 1e-200) * 1e-200) * 1e300), ((v * 1e-200) * 1e-200) * 1e300)
        np.testing.assert_array_equal(to_np(((M * 1e-200) * 1e-200) * 1e300), ((m * 1e-200) * 1e-200) * 1e300)
        # In range: the chain still folds and is exact.
        np.testing.assert_array_equal(to_np((M * 2.0) * 0.5), m)


def test_a_one_element_row_times_a_row_is_numpys_matrix():
    # VERIFY 268: (1, 1) @ (1, 3) raised "a row times a row"; NumPy gives [[8, 10, 12]].
    r = pc.vector([2]).T @ pc.vector([4, 5, 6]).T
    assert isinstance(r, pc.MatrixBase)
    assert np.array_equal(np.asarray(r), np.array([[2]]) @ np.array([[4, 5, 6]]))
    r = pc.vector([2.0]).T @ pc.vector([3.0]).T
    assert isinstance(r, pc.MatrixBase) and np.asarray(r).tolist() == [[6.0]]
    with pytest.raises(ValueError):
        pc.vector([1, 2]).T @ pc.vector([4, 5, 6]).T


def test_a_transposed_bool_vector_masks_a_row():
    # VERIFY 289: v.T[v.T > 0] raised IndexError; NumPy's (1, n) mask selects the values.
    a = np.array([1.0, -2.0, 3.0])
    v = pc.vector(a)
    assert np.asarray(v.T[v.T > 0]).tolist() == a[None, :][a[None, :] > 0].tolist()
    M = pc.matrix(a[None, :])
    assert np.asarray(M[v.T > 0]).tolist() == [1.0, 3.0]
    y = v.T
    y[y < 0] = 0
    assert np.asarray(y).tolist() == [[1.0, 0.0, 3.0]]
    with pytest.raises(IndexError):
        pc.matrix(np.ones((2, 3)))[v.T > 0]


def test_uint64_past_2_63_in_a_product_with_signed_integers_raises_overflow():
    # VERIFY 267: the dtype rule's ValueError "no integer dtype holds both"; R1's uint64 rule:
    # values of 2^63 or more with a signed operand raise OverflowError.
    u = np.array([2**63, 2], np.uint64)
    for f in (lambda: pc.vector(u) @ pc.matrix(np.array([[1], [-1]])),
              lambda: pc.vector(u) @ pc.vector(np.array([1, -1])),
              lambda: pc.matrix(u[None, :]) @ pc.matrix(np.array([[1], [-1]]))):
        with pytest.raises(OverflowError):
            f()
    r = pc.vector(np.array([3, 2], np.uint64)) @ pc.matrix(np.array([[1], [-1]]))
    assert np.asarray(r).tolist() == [1]


def test_a_percolation_set_keeps_its_seed_through_save_and_load(tmp_path):
    # VERIFY 292: the seed was None after load (the order identical).
    c = pc.synthetic.transitive_percolation(0.3, 40, seed=12345)
    c.save(tmp_path / "c.pycauset")
    d = pc.CausalSet.load(tmp_path / "c.pycauset")
    assert d.seed == 12345
    assert np.array_equal(np.asarray(d.causal_matrix), np.asarray(c.causal_matrix))
    e = pc.synthetic.chain(5)
    e.save(tmp_path / "e.pycauset")
    assert pc.CausalSet.load(tmp_path / "e.pycauset").seed is None


def test_a_write_into_a_scaled_hermitian_with_an_infinite_diagonal_keeps_the_viewed_values():
    # VERIFY 287: the fold computed the diagonal as a complex product (inf + nan j) and refused
    # the write; the view reads inf + 0j.
    for k in (2, -2.5):
        V = k * pc.hermitian(np.array([[np.inf, 1 + 1j], [1 - 1j, 2]]))
        before = np.asarray(V).copy()
        assert before[0, 0] == k * np.inf + 0j
        V[0, 1] = 5 + 1j
        want = before.copy()
        want[0, 1], want[1, 0] = 5 + 1j, 5 - 1j
        assert np.array_equal(np.asarray(V), want)


def test_float_sums_are_pairwise_as_numpys():
    # VERIFY 273: four running accumulators summed 10,000 x 0.1 to 999.9999999999603 (~350 ulps
    # from NumPy's pairwise 999.9999999999999); 300-600 ulps up to 10^7, mean too.
    rng = np.random.default_rng(273)
    for a in (np.full(10_000, 0.1), np.full(1_000_003, 0.1), rng.random(200_001)):
        want = np.sum(a)
        ulp = np.spacing(want)
        assert abs(pc.sum(pc.vector(a)) - want) <= 4 * ulp
        assert abs(pc.sum(pc.matrix(a.reshape(1, -1))) - want) <= 4 * ulp
        assert abs(pc.vector(a).mean() * a.size - want) <= 8 * ulp
    c = np.full(10_000, 0.1 + 0.1j)
    got = pc.sum(pc.vector(c))
    assert abs(got.real - 1000.0) <= 4 * np.spacing(1000.0) and abs(got.imag - 1000.0) <= 4 * np.spacing(1000.0)


def test_a_scaled_identity_scales_a_narrower_float_operand_in_the_results_precision():
    # Round 23 (A1): (3 I) @ x of float16 moved the factor onto x in float16 (711.5 * 3 = 2134.5
    # rounded to 2134) though the result is float64; NumPy 2134.5. Rectangular identities and
    # matrices too, and (A9) a scaled float16 identity times int8 keeps NumPy's float16.
    x = np.array([711.5, 1], np.float16)
    v = pc.vector(x)
    for I, In in ((pc.identity(2) * 3.0, np.eye(2) * 3.0), (pc.identity((3, 2)) * 3.0, np.eye(3, 2) * 3.0)):
        np.testing.assert_array_equal(to_np(I @ v), In @ x)
        np.testing.assert_array_equal(to_np(I @ pc.matrix(x.reshape(2, 1))), In @ x.reshape(2, 1))
    np.testing.assert_array_equal(to_np(v @ (pc.identity(2) * 3.0)), x @ (np.eye(2) * 3.0))
    r = pc.identity((5, 3), dtype="float16") * 2.0 @ pc.matrix(np.ones((3, 2), np.int8))
    assert r.dtype == "float16"
    np.testing.assert_array_equal(to_np(r), (np.eye(5, 3, dtype=np.float16) * 2) @ np.ones((3, 2), np.int8))


def test_axis_sums_of_a_signed_matrix_are_int64_when_the_bound_passes_it():
    # Round 23 (A4): the value bounds gave uint64 for [[2**62, 1]] * 2 rows (docs and NumPy: int64).
    a = np.array([[2**62, 1], [2**62, 1]], np.int64)
    r = pc.sum(pc.matrix(a), axis=1)
    assert r.dtype == "int64" and to_np(r).tolist() == a.sum(axis=1).tolist()
    assert pc.sum(pc.diag(pc.vector(np.array([2**62, 2**62]))), axis=0).dtype == "int64"
    r = pc.sum(pc.matrix(a), axis=0)  # 2**63: past int64, exact in uint64 (VERIFY 58; NumPy wraps)
    assert r.dtype == "uint64" and to_np(r).tolist() == [2**63, 2]
    assert pc.sum(pc.matrix(np.array([[2**63, 1]], np.uint64)), axis=1).dtype == "uint64"


def test_an_antisymmetric_matrix_into_an_unsigned_dtype_is_dense_with_numpys_values():
    # Round 23 (A8): the docs said it raises; it gives NumPy's values as a DenseMatrix.
    a = np.array([[0, 2.5], [-2.5, 0]])
    r = pc.antisymmetric(a).astype("uint8")
    assert isinstance(r, pc.DenseMatrix)
    with np.errstate(all="ignore"):
        assert to_np(r).tolist() == a.astype(np.int64).astype(np.uint8).tolist()


def test_a_half_vector_with_an_inf_keeps_numpys_inf_past_the_half_range():
    # Round 23 (A3): the finite terms were summed in float16 (2 * -60000 = -inf) and the inf
    # term added to them gave nan; NumPy accumulates half products in float32: inf.
    w = np.array([np.inf, -60000.0], np.float16)
    for X in (np.array([[1, 2]], np.uint8), np.array([[1, 2], [3, 4]], np.int8)):
        r = pc.matrix(X) @ pc.vector(w)
        assert r.dtype == "float16"
        np.testing.assert_array_equal(to_np(r), X @ w)
        np.testing.assert_array_equal(to_np(pc.vector(w) @ pc.matrix(X.T.copy())), w @ X.T)


@pytest.mark.timed
def test_a_vector_fill_is_one_bulk_write():
    # VERIFY 279: fill wrote element by element through Python objects: pc.ones(10**8, "int8")
    # 3 s, ~300x the matrix's fill.
    pc.ones(10, dtype="int8")
    t0 = time.perf_counter()
    v = pc.ones(10**7, dtype="int8")
    dt = time.perf_counter() - t0
    assert to_np(v[:5]).tolist() == [1] * 5 and int(pc.sum(v)) == 10**7
    assert dt < 0.1, dt
    w = pc.vector(np.zeros(4))
    w.fill(2.5)
    assert to_np(w).tolist() == [2.5] * 4
    u = pc.vector(np.zeros(3, np.int16)).T
    u.fill(7)
    assert to_np(u).tolist() == [[7, 7, 7]]


def test_floats_past_the_range_cast_to_narrow_integers_as_the_dense_class_does():
    # Round 23 (VERIFY 307): antisymmetric / Hermitian / skew-Hermitian float values past a narrow
    # integer's range went through int64 (2.5e10 -> 47616 in uint16); NumPy (x86) and the dense
    # class give 0.
    a = np.array([[0, 2.5e10], [-2.5e10, 0]])
    K = pc.SkewHermitianMatrix(2, "complex_float64")
    K[0, 1] = 2.5e10 + 1j
    H = pc.hermitian(np.array([[1, 2.5e10 + 1j], [2.5e10 - 1j, 2]]))
    for M in (pc.antisymmetric(a), K, H):
        for dt in ("uint16", "int16", "uint8", "int32"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                want = to_np(pc.matrix(to_np(M)).astype(dt))
                got = to_np(M.astype(dt))
            assert got.tolist() == want.tolist(), (type(M).__name__, dt)


def test_a_sprinkled_order_refuses_writes_and_keeps_its_seed_and_coordinates(tmp_path):
    # Round 23 (B2): after c.C[i, j] = False the set (and its saved file) kept seed=1 and the
    # sprinkle's coordinates, which contradict the written order. M4 (#11): every set is
    # read-only, so its order is always the one its seed makes; a copy of C is writable.
    c = pc.causet(n=50, seed=1)
    i, j = map(int, c.longest_chain()[:2])
    with pytest.raises(ValueError, match="read-only"):
        c.C[i, j] = False
    assert c.seed == 1 and c.C[i, j] and c.coordinates().shape == (50, 2)
    D = c.C.copy()
    D[i, j] = False
    assert not D[i, j] and c.C[i, j]
    c.save(tmp_path / "w.pycauset")
    d = pc.CausalSet.load(tmp_path / "w.pycauset")
    assert d.seed == 1 and d.C[i, j] and not d.C.writeable
    p = pc.synthetic.transitive_percolation(0.5, 10, seed=3)
    with pytest.raises(ValueError, match="read-only"):
        p.C[0, 9] = not p.C[0, 9]
    assert p.seed == 3


def test_complex_extremes_of_a_transpose_return_numpys_first_nan():
    # VERIFY 288: the flat scan read a transposed complex matrix in storage order, so with several
    # nan the result was the first nan in storage order, not in NumPy's row-major order.
    rng = np.random.default_rng(288)
    for _ in range(200):
        a = rng.standard_normal((4, 5)) + 1j * rng.standard_normal((4, 5))
        for _ in range(int(rng.integers(2, 4))):
            a[rng.integers(0, 4), rng.integers(0, 5)] = complex(np.nan if rng.random() < 0.5 else 1.0,
                                                                np.nan if rng.random() < 0.5 else 2.0)
        for M in (pc.matrix(a).T, pc.matrix(a).conj().T):
            A = to_np(M)
            for f, g in ((pc.max, np.max), (pc.min, np.min)):
                assert str(complex(f(M))) == str(complex(g(A)))


def test_integer_column_sums_of_a_dense_matrix_are_numpys():
    # VERIFY 280: the column sums went through the product with ones read as doubles (~3x NumPy);
    # a column-block kernel now (sum.axis0_small_int), int64 / uint64 as NumPy's, exact.
    rng = np.random.default_rng(280)
    for dt in (np.int8, np.int16, np.int32, np.uint8, np.uint16, np.uint32):
        info = np.iinfo(dt)
        a = rng.integers(info.min, info.max, (300, 2100), endpoint=True).astype(dt)
        for M, A in ((pc.matrix(a), a), (pc.matrix(a).T, a.T), (pc.matrix(a) * 2, a.astype(np.int64) * 2)):
            r = pc.sum(M, axis=0)
            assert to_np(r).tolist() == A.sum(axis=0, dtype=np.int64 if info.min < 0 or A.dtype == np.int64
                                              else np.uint64).tolist()
        assert str(pc.sum(pc.matrix(a), axis=0).dtype) == str(a.sum(axis=0).dtype)


@pytest.mark.timed
def test_integer_column_sums_are_not_slower_than_numpy():
    a = np.random.default_rng(0).integers(-100, 100, (4000, 4000)).astype(np.int8)
    M = pc.matrix(a)
    pc.sum(M, axis=0)
    t0 = time.perf_counter()
    for _ in range(5):
        pc.sum(M, axis=0)
    ours = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(5):
        a.sum(axis=0)
    theirs = time.perf_counter() - t0
    assert ours < 1.5 * theirs, (ours, theirs)


def test_a_backing_file_larger_than_the_disk_is_refused_before_any_block_is_reserved():
    # VERIFY 313: the disk was reserved in full before the call failed, so other writers
    # saw a full disk and the error counted 0 bytes free. The free space it names is the
    # disk's, measured before anything was reserved.
    import os
    import re

    def free_bytes(path):
        import shutil

        return shutil.disk_usage(path).free

    # A first refusal names the backing directory; the second asks for 1.5x its free space.
    with pytest.raises(MemoryError) as e:
        pc.zeros((1 << 26, 1 << 26))  # 32 PB
    where = os.path.dirname(re.search(r"backing file (\S+?\.pycauset-tmp)", str(e.value)).group(1))
    n = int(((free_bytes(where) * 1.5) / 8) ** 0.5) + 1
    with pytest.raises(MemoryError) as e:
        pc.zeros((n, n))
    named = re.search(r"(\d+) bytes free", str(e.value))
    assert named, str(e.value)
    assert int(named.group(1)) >= 0.5 * free_bytes(where), str(e.value)


@requires_lazy
@pytest.mark.parametrize("dt", ["float32", "complex64", "complex128"])
def test_a_causal_matrix_and_its_views_times_a_single_or_complex_vector_read_the_bits(dt):
    # VERIFY 315, 316: these vector dtypes had no bit kernel. Complex vectors read C's rows as
    # complex values (20-40x the float64 product); float32 and complex64 with a view of C wrote
    # the view out as an n x n matrix (refused at n = 50,000). Now two float64 passes over the
    # bits, rounded once; NumPy's values (the matrix in the result dtype, PyCauset's rule).
    from pycauset import _native as nt

    rng = np.random.default_rng(5)
    n = 257
    C = pc.causal_matrix(n, seed=4)
    x = rng.standard_normal(n) + (1j * rng.standard_normal(n) if dt.startswith("complex") else 0)
    x = x.astype(dt)
    v = pc.vector(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        views = {"C": C, "C.T": C.T, "C + C.T": C + C.T, "C - C.T": C - C.T, "2 * C": 2 * C,
                 "-2.5 * C.T": -2.5 * C.T, "0.5 * (C - C.T)": 0.5 * (C - C.T)}
        for name, M in views.items():
            Mn = to_np(M)
            for left in (False, True):
                r = v @ M if left else M @ v
                trace = nt._debug_last_kernel_trace()
                plain_bits = dt == "float32" and name in ("C", "C.T")  # the float32 bit kernel
                assert trace == "cpu.matvec.bit" if plain_bits else trace.endswith("bit_split"), (name, left, trace)
                got = to_np(r)
                ref = (x @ Mn if left else Mn @ x)
                assert got.dtype == np.dtype(dt), (name, got.dtype)
                tol = 1e-5 if dt != "complex128" else 1e-12
                np.testing.assert_allclose(got, ref, rtol=tol, atol=tol * np.abs(ref).max(), err_msg=f"{name} {left}")


@requires_lazy
@pytest.mark.timed
def test_a_causal_matrix_times_a_complex_vector_is_not_slower_than_two_real_products():
    # VERIFY 316: C @ v of a complex128 v took 20-40x the float64 product.
    rng = np.random.default_rng(6)
    n = 6000
    C = pc.causal_matrix(n, seed=4)
    xr = pc.vector(rng.standard_normal(n))
    xc = pc.vector(rng.standard_normal(n) + 1j * rng.standard_normal(n))

    def best(f):
        f()
        t = []
        for _ in range(5):
            t0 = time.perf_counter()
            f()
            t.append(time.perf_counter() - t0)
        return min(t)

    real, cplx = best(lambda: C @ xr), best(lambda: C @ xc)
    assert cplx <= 5 * real + 0.002, (cplx, real)


@pytest.mark.timed
def test_bits_times_int64_values_past_the_int64_bound_take_the_bit_kernel():
    # VERIFY 317: C @ v whose bound passes int64 read C's rows as int64 for 128-bit sums (22-84 s
    # at n = 150,000, the bit kernel 3). Now two int64 bit passes over the halves of v, exact.
    rng = np.random.default_rng(7)
    n = 6000
    C = pc.causal_matrix(n, seed=8)
    big = rng.integers(-(2**55), 2**55, n)
    small = pc.vector(rng.integers(-100, 100, n))

    def best(f):
        f()
        t = []
        for _ in range(5):
            t0 = time.perf_counter()
            f()
            t.append(time.perf_counter() - t0)
        return min(t)

    v = pc.vector(big)
    assert best(lambda: C @ v) <= 4 * best(lambda: C @ small) + 0.003
    exact = [sum(int(b) for b, s in zip(big, row) if s) for row in to_np(C[:40, :])]
    assert [int(y) for y in to_np(C @ v)[:40]] == exact
    with pytest.raises(OverflowError):
        C @ pc.vector(np.full(n, 2**62, np.int64))


def test_bits_times_int64_halves_are_exact_and_raise_past_the_dtype():
    # VERIFY 317 (values): the two-halves route against exact Python sums, signed and unsigned,
    # both sides, including -2**63 and results that need uint64.
    rng = np.random.default_rng(9)
    n = 150
    C = pc.causal_matrix(n, seed=10)
    c = to_np(C).astype(object)
    for x in (rng.integers(-(2**62), 2**62, n) // n, rng.integers(0, 2**63, n, dtype=np.uint64) // n,
              np.full(n, 2**62, np.int64) // n * 3, np.full(n, -(2**63), np.int64)):
        for left in (False, True):
            M = c.T if left else c
            ref = [sum(int(a) * int(b) for a, b in zip(row, x)) for row in M]
            fits = all(-(2**63) <= r < 2**63 for r in ref) or all(0 <= r < 2**64 for r in ref)
            v = pc.vector(x)
            if fits:
                assert [int(y) for y in to_np(v @ C if left else C @ v)] == ref
            else:
                with pytest.raises(OverflowError):
                    v @ C if left else C @ v


def test_a_causal_matrix_power_past_int64_is_uint64_on_every_route():
    # VERIFY 276: a non-negative power whose entries pass int64 came back uint64 from squaring
    # but raised "does not fit int64" from the capped route (an intermediate square past 64
    # bits). R1's rule: a non-negative result past int64 is uint64, exact; past uint64 raises.
    from math import comb

    from pycauset import synthetic

    C = synthetic.chain(70).C
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in (29, 30, 33, 40, 41, 68):
            # paths of k steps from i to j in a chain: comb(j - i - 1, k - 1)
            top = comb(68, k - 1)
            if top >= 2**64:
                with pytest.raises(OverflowError, match="uint64"):
                    pc.matrix_power(C, k)
                continue
            r = pc.matrix_power(C, k)
            m = to_np(r)
            assert int(m[0, 69]) == top, k
            if top > 2**63 - 1:
                assert r.dtype == "uint64", (k, r.dtype)


@requires_lazy
def test_a_single_or_half_precision_chain_of_factors_does_not_fold_past_its_range():
    # VERIFY 318: the fold rule judged the range in float64, so a float32 / float16 chain folded
    # through inf and through values below its normal range, where NumPy's steps give inf or 0.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = np.array([[3e38, 1.0]], dtype=np.float32)
        M = pc.matrix(a)
        np.testing.assert_array_equal(to_np((2 * M) / 4), (a * 2) / 4)
        b = np.array([[1e-20]], dtype=np.float32)
        np.testing.assert_array_equal(to_np((pc.matrix(b) * 1e-30) * 1e30), (b * np.float32(1e-30)) * np.float32(1e30))
        h = np.array([[-6e-08]], dtype=np.float16)
        got = to_np(2 * (0.5 * pc.matrix(h)))
        assert got[0, 0] == 0.0 and np.signbit(got[0, 0])
        S = pc.matrix(np.array([[3e38, 1.0], [1.0, 2.0]], dtype=np.float32))
        np.testing.assert_array_equal(to_np((3 * S.T) / 4), (np.float32([[3e38, 1], [1, 2]]).T * 3) / 4)


def test_a_factor_carried_through_a_matrix_vector_product_does_not_overflow_on_its_own():
    # VERIFY 319: (k D) @ v formed D v before the factor: inf where NumPy's k D values times v
    # are finite (float32 diagonal 3e38; v @ (0.25 A) of a float64 dense 1.5e308).
    d = np.array([3e38, 1.0], dtype=np.float32)
    D = pc.diag(pc.vector(d))
    v = np.array([3.0, 1.0], dtype=np.float32)
    ref = np.diag(d * np.float32(0.25)) @ v
    np.testing.assert_allclose(to_np((0.25 * D) @ pc.vector(v)), ref, rtol=1e-6)
    np.testing.assert_allclose(to_np(pc.vector(v) @ (0.25 * D)), ref, rtol=1e-6)
    a = np.array([[1.5e308, 0.0], [0.0, 1.0]])
    w = np.array([3.0, 1.0])
    np.testing.assert_allclose(to_np(pc.vector(w) @ (0.25 * pc.matrix(a))), w @ (0.25 * a))
    np.testing.assert_allclose(to_np((0.25 * pc.matrix(a)) @ pc.vector(w)), (0.25 * a) @ w)


def test_a_scaled_rectangular_identity_times_a_vector_has_numpys_dtype_and_values():
    # VERIFY 320, 321: x @ (3 I) of int32 x and a float32 identity was float32 (NumPy float64,
    # 16777217 * 3 exact); an int16 -I times a uint64 vector raised "no integer dtype holds
    # both" though the values fit int64.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = np.array([16777217, 1, 2], dtype=np.int32)
        r = pc.vector(x) @ (3 * pc.identity((3, 2), dtype="float32"))
        ref = x @ (3 * np.eye(3, 2, dtype=np.float32))
        assert r.dtype == "float64"
        np.testing.assert_array_equal(to_np(r), ref)
        u = np.array([1, 2, 3, 4], dtype=np.uint64)
        r = (-pc.identity((3, 4), dtype="int16")) @ pc.vector(u)
        assert r.dtype == "int64"
        np.testing.assert_array_equal(to_np(r), [-1, -2, -3])
        r = pc.vector(u[:3]) @ (-pc.identity((3, 4), dtype="int16"))
        np.testing.assert_array_equal(to_np(r), [-1, -2, -3, 0])
        r = (3 * pc.identity((3, 4), dtype="uint64")) @ pc.vector(np.array([1, -2, 3, 4], dtype=np.int8))
        np.testing.assert_array_equal(to_np(r), [3, -6, 9])


@pytest.mark.parametrize("dt", ["float16", "complex_float16"])
def test_a_python_float_with_half_precision_is_numpys_half_value(dt):
    # VERIFY 322: float16 [0.1] - 0.1 was -2.4e-05 (the scalar applied in float32); NumPy 2 rounds
    # a Python float to the array's float16 first: 0.
    a = np.array([[0.1, 0.3, 7.0]], dtype=np.float16)
    m = pc.matrix(a)
    if dt == "complex_float16":
        m = m.astype("complex_float16")
    for got, ref in ((m - 0.1, a - 0.1), (0.1 - m, 0.1 - a), (m / 0.1, a / 0.1), (m + 0.1, a + 0.1)):
        g = to_np(got)
        np.testing.assert_array_equal(g.real if dt == "complex_float16" else g, ref)


def test_a_factor_on_a_window_folds_only_within_its_dtype():
    # VERIFY 325: a window of a float32 matrix scaled twice had no stored magnitudes, so the fold
    # rule took the factors' product (1.0) and lost the overflow and underflow NumPy has.
    a = np.array([[3e38, 1.0], [2.0, 1e-30]], dtype=np.float32)
    m = pc.matrix(a)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(to_np(m[0:2, 0:1] * 2.0 * 0.5), a[0:2, 0:1] * np.float32(2.0) * np.float32(0.5))
        # 1e-30 underflows to 0 as in NumPy; 1.0 within an ulp (the factors are folded).
        np.testing.assert_allclose(to_np(m[0:2, 1:2] * 1e-20 * 1e20), a[0:2, 1:2] * 1e-20 * 1e20, rtol=1e-6, atol=0)


def test_a_factor_carried_by_either_operand_of_an_integer_product_does_not_overflow():
    # VERIFY 326: int32 [[2]] @ (0.5 * [[1e308]]) was inf (the factor 0.5 applied after the
    # product 2e308); NumPy 1e308. The vector forms carried the vector's factor the same way.
    i = pc.matrix(np.array([[2]], dtype=np.int32))
    big = np.array([[1e308]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(to_np(i @ (0.5 * pc.matrix(big))), [[1e308]])
        np.testing.assert_array_equal(to_np((0.5 * pc.matrix(big)) @ i), [[1e308]])
        v = 0.5 * pc.vector(np.array([1e308]))
        np.testing.assert_array_equal(to_np(i @ v), [1e308])
        np.testing.assert_array_equal(to_np(v @ i), [1e308])


def test_a_scaled_half_vector_against_a_float64_matrix_is_float64():
    # VERIFY 327: float64 ones @ (float16 [1, 2] * 1e5) was inf at float16 (NumPy float64 3e5:
    # 1e5 is a weak scalar, the float16 vector holds inf, and float64 @ float16 is float64).
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = np.array([1, 2], dtype=np.float16)
        r = pc.matrix(np.ones((2, 2))) @ (pc.vector(h) * 1e5)
        ref = np.ones((2, 2)) @ (h * 1e5)
        assert r.dtype == "float64"
        np.testing.assert_array_equal(to_np(r), ref)


def test_a_scaled_identity_with_a_signed_dtype_times_uint64_takes_the_value_bounds():
    # VERIFY 328: (2 * identity((2, 3), int16)) @ uint64 raised the dtype rule's ValueError where
    # the values fit int64 (the vector form already took the bounds; VERIFY 321).
    u = np.arange(1, 7, dtype=np.uint64).reshape(3, 2)
    r = (2 * pc.identity((2, 3), dtype="int16")) @ pc.matrix(u)
    np.testing.assert_array_equal(to_np(r), 2 * u[:2].astype(np.int64))
    r = pc.matrix(u.T) @ (-2 * pc.identity((3, 2), dtype="int16"))
    np.testing.assert_array_equal(to_np(r), -2 * u.T[:, :2].astype(np.int64))


def test_a_subnormal_python_float_with_half_precision_is_numpys_half_value():
    # VERIFY 329: float16 [60000, 1000, 1] * 1e-7 kept 1e-7 unrounded in the half-precision
    # product; NumPy rounds the Python float to float16 (1.192e-07) first.
    h = np.array([60000, 1000, 1], dtype=np.float16)
    with np.errstate(all="ignore"):
        ref = h * 1e-7
    np.testing.assert_array_equal(to_np(pc.vector(h) * 1e-7), ref)
    np.testing.assert_array_equal(to_np(pc.matrix(h.reshape(1, 3)) * 1e-7), ref.reshape(1, 3))


@pytest.mark.parametrize("value", [2**62, -(2**62) - 1, 2**63 - 1])
def test_a_bool_identity_or_diagonal_times_a_large_int64_vector_is_exact(value):
    # VERIFY 332: bool identity / diagonal @ an int64 vector with |x| >= 2^62 crashed the process
    # (the bit route's halves took a matrix with no bit kernel); NumPy is exact here.
    x = np.array([value, 1], dtype=np.int64)
    v = pc.vector(x)
    for m in (pc.identity(2, dtype="bool"), pc.diag(np.array([True, True]))):
        np.testing.assert_array_equal(to_np(m @ v), x)
        np.testing.assert_array_equal(to_np(v @ m), x)
    u = pc.vector(np.array([2**64 - 1, 1], dtype=np.uint64))
    np.testing.assert_array_equal(to_np(pc.identity(2, dtype="bool") @ u), [2**64 - 1, 1])


def test_a_scaled_rectangular_integer_identity_in_a_matrix_product_does_not_wrap():
    # VERIFY 333: int8 [[100, 1]] @ (3 * identity((2, 3), int8)) was int8 [[44, 3, 0]]: the
    # scaled operand, widened to int16 by its bounds, was converted back to int8.
    a = np.array([[100, 1]], dtype=np.int8)
    r = pc.matrix(a) @ (pc.identity((2, 3), dtype="int8") * 3)
    assert r.dtype == "int16"
    np.testing.assert_array_equal(to_np(r), [[300, 3, 0]])
    b = np.array([[2**30 - 1, 1]], dtype=np.int32)
    r = pc.matrix(b) @ (pc.identity((2, 3), dtype="int32") * 5)
    np.testing.assert_array_equal(to_np(r), [[5 * (2**30 - 1), 5, 0]])
    c = np.full((3, 2), 100, dtype=np.uint8)
    r = (pc.identity((2, 3), dtype="uint8") * 100) @ pc.matrix(c)
    np.testing.assert_array_equal(to_np(r), np.full((2, 2), 10000))


@pytest.mark.parametrize("dt", ["float16", "float32", "complex_float16"])
def test_a_scaled_rectangular_single_or_half_identity_multiplies_by_its_rounded_value(dt):
    # VERIFY 334: (0.1 * identity((3, 2), float16)) @ ones gave 0.1, where the identity's elements
    # (and NumPy's product of the exports) hold 0.0999755859375; float32 and complex32 likewise.
    i = pc.identity((3, 2), dtype=dt) * 0.1
    e = to_np(i)
    w = e.astype(np.complex128 if "complex" in dt else np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(to_np(i @ pc.vector(np.ones(2))), w @ np.ones(2))
        np.testing.assert_array_equal(to_np(pc.vector(np.ones(3)) @ i), np.ones(3) @ w)
        np.testing.assert_array_equal(to_np(i @ pc.matrix(np.ones((2, 2)))), w @ np.ones((2, 2)))
        k = np.ones((2, 2), dtype=np.int64)
        np.testing.assert_array_equal(to_np(i @ pc.matrix(k)), e @ k)


def test_a_float32_tol_below_its_precision_raises_at_every_size():
    # VERIFY 336: eigvals_arnoldi of a symmetric float32 matrix of n = 20 accepted tol=1e-8 (the
    # dense route for small input ran before the documented check); n = 40 raised.
    rng = np.random.default_rng(2770)
    s = rng.standard_normal((20, 20)).astype(np.float32)
    s = s + s.T
    for m in (pc.symmetric(s), pc.matrix(s)):
        with pytest.raises(ValueError, match="precision"):
            pc.eigvals_arnoldi(m, 1, tol=1e-8)


def test_skew_eigensolvers_name_a_nan_not_a_skew_symmetry_failure():
    # VERIFY 337: an AntiSymmetricMatrix holding nan was "not skew-symmetric (A[0, 1] != -A[1, 0])".
    a = pc.antisymmetric(np.array([[0.0, np.nan], [np.nan, 0.0]]))
    for f in (pc.eigvals_skew, pc.eig_skew):
        with pytest.raises(ValueError, match="nan"):
            f(a, 1)


def test_error_messages_name_the_problem_as_numpy_does():
    # VERIFY 338: norm(vector, 'fro') said "could not convert string to float"; inv of a singular
    # matrix said "solve: matrix is singular".
    for o in ("fro", "nuc"):
        with pytest.raises(ValueError, match="Invalid norm order"):
            pc.norm(pc.vector([3.0, 4.0]), o)
    with pytest.raises(np.linalg.LinAlgError, match="^Singular matrix"):
        pc.inv(pc.matrix(np.zeros((3, 3))))


def test_an_integer_operand_times_an_identity_of_another_integer_dtype_has_numpys_dtype():
    # VERIFY 340: int32 A @ identity(uint32) was int32 (NumPy int64), uint16 v @ identity(uint64)
    # uint16, bool @ bool identity int8 (the dense rule: int32): the identity's dtype was dropped.
    a = np.array([[1, 2], [3, 4]], dtype=np.int32)
    i = pc.identity(2, dtype="uint32")
    for r in (pc.matrix(a) @ i, i @ pc.matrix(a), pc.matrix(a) @ i[0:2, 0:2]):
        assert r.dtype == "int64"
        np.testing.assert_array_equal(to_np(r), a)
    assert (pc.vector(np.array([1, 2], dtype=np.uint16)) @ pc.identity(2, dtype="uint64")).dtype == "uint64"
    assert (pc.matrix(np.array([[200, 1], [2, 3]], dtype=np.uint8)) @ pc.identity(2, dtype="int8")).dtype == "int16"
    b = pc.matrix(np.ones((2, 2), dtype=bool))
    assert (b @ pc.identity(2, dtype="bool")).dtype == (b @ pc.matrix(np.eye(2, dtype=bool))).dtype


@pytest.mark.parametrize("dt", ["float16", "float32", "float64", "complex_float32"])
def test_a_scaled_identity_written_out_by_a_fold_keeps_its_structural_zeros(dt):
    # VERIFY 341: (identity(3, float16) * 65504) * 1e30 became a DenseMatrix whose off-diagonal
    # zeros read 0 * inf = nan (documented: a structural zero stays 0 under an inf factor).
    big = {"float16": 65504.0, "float32": 3e38, "float64": 1e308, "complex_float32": 3e38}[dt]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = (pc.identity(3, dtype=dt) * big) * 1e30
        e = to_np(x)
    assert type(x).__name__ in ("DiagonalMatrix", "IdentityMatrix")
    assert x[0, 1] == 0 and np.all(e[~np.eye(3, dtype=bool)] == 0)
    assert np.all(np.isinf(e.real[np.eye(3, dtype=bool)]))
    assert type((pc.identity(3, dtype=dt) * 2.0) * 3).__name__ in ("DiagonalMatrix", "IdentityMatrix")


@pytest.mark.timed
def test_slice_writes_into_vectors_and_bool_matrices_run_at_storage_speed():
    # VERIFY 342 / 343: v[0:n] = array went through a position list per element (int8, n = 1M:
    # 2.1 ms, NumPy 0.035 ms); a bool vector or a block of a bool matrix packed bit by bit
    # (11 ms / 18 ms). A contiguous run is now copied a row run at a time (words for bits).
    import time

    def best(f):
        times = []
        for _ in range(7):
            t = time.perf_counter()
            f()
            times.append(time.perf_counter() - t)
        return min(times)

    n = 4_000_000
    rng = np.random.default_rng(3)
    for dt in ("int8", "bool", "float64"):
        src = (rng.random(n) < 0.5) if dt == "bool" else rng.integers(-100, 100, n).astype(dt)
        v, ref = pc.zeros(n, dtype=dt), np.zeros(n, dtype=dt)
        v[3:n - 5] = src[3:n - 5]
        ref[3:n - 5] = src[3:n - 5]
        np.testing.assert_array_equal(np.asarray(v), ref)
        mine = best(lambda: v.__setitem__(slice(0, n), src))
        theirs = best(lambda: ref.__setitem__(slice(0, n), src))
        assert mine < 20 * theirs + 2e-3, (dt, mine, theirs)  # 60-300x NumPy before

    m, ref = pc.zeros((2000, 2000), dtype="bool"), np.zeros((2000, 2000), bool)
    block = rng.random((1500, 1337)) < 0.5
    m[7:1507, 13:1350] = block
    ref[7:1507, 13:1350] = block
    m[100, 5:70] = True
    ref[100, 5:70] = True
    np.testing.assert_array_equal(np.asarray(m), ref)
    mine = best(lambda: m.__setitem__((slice(7, 1507), slice(13, 1350)), block))
    theirs = best(lambda: ref.__setitem__((slice(7, 1507), slice(13, 1350)), block))
    assert mine < 20 * theirs + 2e-3, (mine, theirs)


def test_a_complex_float16_object_saved_to_npy_reads_back_as_complex_float32(tmp_path):
    # VERIFY 344: documented (NumPy has no complex32); the values survive.
    a = pc.matrix(np.array([[1 + 2j, 0.5j]], dtype=np.complex64), dtype="complex_float16")
    pc.save_npy(a, tmp_path / "a.npy")
    assert np.load(tmp_path / "a.npy").dtype == np.complex64
    b = pc.load_npy(tmp_path / "a.npy")
    assert b.dtype == "complex_float32"
    np.testing.assert_array_equal(to_np(b), to_np(a).astype(np.complex64))


@pytest.mark.timed
def test_block_writes_into_packed_structured_matrices_do_not_go_through_python_objects():
    # VERIFY 345: S[0:500, 1000:2000] = 0.5 took 66 ms (NumPy 0.23 ms): every element was read
    # into a Python object (its old value, for all-or-nothing) and written from one. The value
    # now converts once and is written typed; all or nothing still holds.
    import time

    n = 2000
    s = pc.SymmetricMatrix(n, dtype="float64")
    block = np.arange(500 * 1000, dtype=np.float64).reshape(500, 1000)
    s[0:500, 1000:2000] = block
    np.testing.assert_array_equal(to_np(s[1000:2000, 0:500]), block.T)  # the mirror
    start = time.perf_counter()
    s[0:500, 1000:2000] = 0.5
    s[0:500, 1000:2000] = block
    t = pc.TriangularMatrix(n, dtype="float32", has_diagonal=True)
    t[0:500, 1000:2000] = block
    assert time.perf_counter() - start < 0.1  # 66 ms each before, about 12 ms now
    assert t[499, 1999] == block[499, 999] and t[1000, 0] == 0

    a = pc.AntiSymmetricMatrix(4, dtype="int32")
    a[0, 1:4] = [1, 2, 3]
    with pytest.raises(ValueError):
        a[0:2, 0:2] = np.ones((2, 2))  # a nonzero diagonal: nothing written
    np.testing.assert_array_equal(to_np(a)[0], [0, 1, 2, 3])
    tri = pc.TriangularMatrix(4, dtype="int64", has_diagonal=True)
    with pytest.raises(ValueError):
        tri[0:2, 0:2] = np.array([[1, 2], [3, 4]])  # (1, 0) is below: nothing written
    assert not np.any(to_np(tri))


def test_an_identity_product_whose_pair_has_no_integer_dtype_uses_the_values():
    # VERIFY 346 / 347: the scaled operand's dtype was checked against the pair's through the
    # dtype rule, which has no integer dtype for uint64 with int8 or int64 with uint64: a uint64
    # identity @ a bool matrix and uint32 @ (2 * identity int8) raised ValueError.
    b = np.array([[True, False], [True, True]])
    for r in (pc.identity(2, dtype="uint64") @ pc.matrix(b), pc.matrix(b) @ pc.identity(2, dtype="uint64")):
        assert r.dtype == "uint64"
        np.testing.assert_array_equal(to_np(r), b.astype(np.uint64))
    assert (pc.identity(2, dtype="uint64") @ pc.vector(np.array([True, False]))).dtype == "uint64"
    u = np.array([[1, 4294967295]], dtype=np.uint32)
    r = pc.matrix(u) @ (pc.identity(2, dtype="int8") * 2)
    assert r.dtype == "int64"
    np.testing.assert_array_equal(to_np(r), [[2, 8589934590]])
    x = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    r = (pc.identity(2, dtype="int8") * 2**31) @ pc.matrix(x)
    np.testing.assert_array_equal(to_np(r), x.astype(np.int64) * 2**31)


def test_uint64_times_a_rectangular_identity_ignores_the_values_it_drops():
    # VERIFY 348: the dropped column 2**64 - 3 (past int64, with an int32 identity) raised
    # OverflowError though the result [[2 * (2**62 + 3)]] fits uint64.
    a = np.array([[2**62 + 3, 2**64 - 3]], dtype=np.uint64)
    for r in (pc.matrix(a) @ (pc.identity([2, 1], dtype="int32") * 2),
              (pc.identity([1, 2], dtype="int32") * 2) @ pc.matrix(a.T.copy())):
        assert r.dtype == "uint64"
        assert to_np(r).tolist() == [[2 * (2**62 + 3)]]
    with pytest.raises(OverflowError):  # a kept element that does not fit still raises
        pc.matrix(np.array([[2**64 - 3, 1]], dtype=np.uint64)) @ (pc.identity([2, 1], dtype="int32") * -1)


def test_a_scaled_complex_float16_identity_written_out_keeps_its_structural_zeros():
    # VERIFY 349: identity(2, complex_float16) * 1e10 * 1e10 was a DenseMatrix of nan + nan j
    # everywhere (the second factor wrote it out, the inf factor then met the zeros).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = pc.identity(2, dtype="complex_float16") * 1e10 * 1e10
        e = to_np(y)
    assert type(y).__name__ in ("DiagonalMatrix", "IdentityMatrix")
    assert e[0, 1] == 0 and e[1, 0] == 0
    z = pc.identity(3, dtype="complex_float16") * 2 * 3
    np.testing.assert_array_equal(to_np(z), 6 * np.eye(3))


def test_uint64_minus_uint64_whose_range_needs_a_sign_and_passes_int64_uses_the_elements():
    # VERIFY 350: [2**63 + 1, 0] - [1, 0] has the range [-1, 2**63 + 1], which fits no 64-bit type:
    # it raised OverflowError, though the result [2**63, 0] fits uint64 (NumPy: uint64).
    a = pc.vector(np.array([2**63 + 1, 0], dtype=np.uint64))
    r = a - pc.vector(np.array([1, 0], dtype=np.uint64))
    assert r.dtype == "uint64" and to_np(r).tolist() == [2**63, 0]
    with pytest.raises(OverflowError):  # an actual negative element
        a - pc.vector(np.array([1, 1], dtype=np.uint64))
    small = pc.vector(np.array([5, 0], dtype=np.uint64)) - pc.vector(np.array([1, 0], dtype=np.uint64))
    assert small.dtype == "int64" and to_np(small).tolist() == [4, 0]  # the range rule, as before
    m = pc.matrix(np.array([[2**63 + 1, 7]], dtype=np.uint64)) - pc.identity(2, dtype="uint64")[0:1, 0:2]
    assert m.dtype == "uint64" and to_np(m).tolist() == [[2**63, 7]]


def test_an_element_or_small_window_of_a_lazy_integer_product_reads_a_row_and_a_column():
    # VERIFY 351: (C @ C)[0, n - 1] computed the whole product (n = 8000: 1.6 s; the row times
    # the column 0.15 ms). The product stays lazy; values are the whole product's.
    n = 300
    c = pc.causet(n=n, seed=1).C
    a = to_np(c).astype(np.int64)
    r = a @ a
    lazy = pc._native._get_lazy()  # PYCAUSET_LAZY=0: every product computed; values checked either way
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f, t in ((1, False), (1, True), (3, False), (-2, True)):
            p = c @ c if f == 1 else (c @ c) * f
            if t:
                p = p.T
            ref = (r * f).T if t else r * f
            assert p.is_lazy or not lazy
            assert all(p[i, j] == ref[i, j] for i in range(0, n, 37) for j in range(0, n, 41))
            w = p[3:40, 100:180]
            assert w.dtype == p.dtype and np.array_equal(to_np(w), ref[3:40, 100:180])
            assert p.is_lazy or not lazy
            np.testing.assert_array_equal(to_np(p), ref)
        p = c @ c
        assert [p[i, i + 5] for i in range(100)] == [r[i, i + 5] for i in range(100)]
        assert not p.is_lazy  # after 64 element reads the product is computed


def test_a_sprinkle_past_what_a_process_can_address_raises_the_documented_memory_error():
    # VERIFY 352: n = 2**60 said "vector::_M_default_append", n = 2**64 named the internal binding
    # (TypeError), density 1e20 NumPy's "lam value too large".
    for kw in ({"n": 2**60}, {"n": 2**64}, {"density": 1e19}, {"density": 1e20}):
        with pytest.raises(MemoryError, match="bytes of RAM for the coordinates"):
            pc.causet(seed=1, **kw)
    with pytest.raises(ValueError, match="too big"):
        pc.causal_matrix(2**62, populate=False)


def test_compute_k_and_list_operand_errors_name_what_is_wrong():
    # VERIFY 353: compute_k of a dense bool matrix said "expects ... dtype bool, got bool"; C & a
    # list was called a "comparison".
    with pytest.raises(TypeError, match="another class"):
        pc.compute_k(pc.matrix(np.zeros((3, 3), bool)), 2.0)
    with pytest.raises(TypeError, match="bitwise operators"):
        pc.causal_matrix(3) & [[True] * 3] * 3


def test_an_integer_product_with_a_rectangular_identity_ignores_every_dropped_value():
    # VERIFY 354: 348's rule held only for uint64 with a signed integer. X int64 @ -identity((3, 2))
    # raised OverflowError for the dropped column's -2**63 (the kept part is [[0, 2**63], ...] in
    # uint64), and (2 * identity((2, 3), uint16)) @ uint64 for a dropped 2**64 - 1 (round 28 sweep).
    x = np.array([[0, -2**63, 5], [-1, -2**63, 6], [-1, -2**63 + 1, -2**63]], dtype=np.int64)
    r = pc.matrix(x) @ (pc.identity([3, 2], dtype="int64") * -1)
    assert r.dtype == "uint64"
    assert to_np(r).tolist() == [[0, 2**63], [1, 2**63], [1, 2**63 - 1]]
    u = np.array([[1, 2, 3], [4, 5, 6], [2**64 - 1, 1, 0]], dtype=np.uint64)
    r = (pc.identity([2, 3], dtype="uint16") * 2) @ pc.matrix(u)
    assert r.dtype == "uint64" and to_np(r).tolist() == [[2, 4, 6], [8, 10, 12]]
    with pytest.raises(OverflowError):  # a kept value past 64 bits still raises
        (pc.identity([3, 2], dtype="uint16") * 2) @ pc.matrix(u[[2, 0], :].copy())


def test_identity_products_keep_integer_factors_and_rounded_float_factors_exact():
    # VERIFY 356: an integer identity's factor product past 2**53 went through a double
    # ((2**31 + 1) * I @ (2**31 + 1) * I was off by one); 357: a rectangular float32 identity
    # with factor 1e20, A.T @ A, gave nan off the diagonal (inf * 0) where NumPy gives 0; 358:
    # I @ (0.1 * float16 identity) used 0.1, not the stored float16 value (round 29 tester A).
    k = 2**31 + 1
    sq = pc.identity(2, dtype="int64") * k
    for r in (sq @ sq, sq * sq):
        assert to_np(r).tolist() == [[k * k, 0], [0, k * k]]
    assert (sq @ sq)[0, 0] == k * k
    j = pc.identity([1, 2], dtype="int64") * k
    assert to_np(j.T @ j).tolist() == [[k * k, 0], [0, 0]]
    a = pc.identity([2, 3], dtype="float32") * 1e20
    with np.errstate(all="ignore"):
        want = np.asarray(to_np(a)).T @ np.asarray(to_np(a))
        assert np.array_equal(to_np(a.T @ a), want)
    h = pc.identity(2, dtype="float16") * 0.1
    assert (pc.identity(2, dtype="int32") @ h)[0, 0] == float(np.float16(0.1))


def test_an_axis_sum_past_int64_with_negative_elements_is_uint64_when_the_sums_are_not_negative():
    # VERIFY 359: the sums [3 * 2**62, 0] fit uint64, but the elements' signed range passed int64
    # and the row-sum product raised OverflowError (round 29 tester A).
    a = np.array([[2**62] * 3, [1, 2, -3]], dtype=np.int64)
    r = pc.matrix(a).sum(axis=1)
    assert r.dtype == "uint64" and to_np(r).tolist() == [3 * 2**62, 0]
    r = pc.matrix(a.T.copy()).sum(axis=0)
    assert r.dtype == "uint64" and to_np(r).tolist() == [3 * 2**62, 0]
    with pytest.raises(OverflowError, match="does not fit"):
        pc.matrix(np.array([[2**62] * 3, [-2**62] * 3], dtype=np.int64)).sum(axis=1)


def test_a_vector_astype_to_uint8_or_uint16_gives_numpys_values_for_out_of_range_floats():
    # VERIFY 360: a vector's astype wrapped from int64 (3.8e12 into uint8 was 164), the matrix
    # path went through int32 as NumPy on x86 (0) (round 29 tester A).
    x = np.array([3806875178404.0, -5.0, 300.7, -3e9, -70000.5])
    for dt in ("uint8", "uint16"):
        with np.errstate(all="ignore"):
            want = x.astype(dt)
        assert to_np(pc.vector(x).astype(dt)).tolist() == want.tolist()
        assert to_np(pc.matrix(x[None]).astype(dt)).tolist() == [want.tolist()]


def test_comparisons_with_a_numpy_float64_or_complex128_scalar_do_not_round_it():
    # VERIFY 361: np.float64 and np.complex128 subclass Python's float and complex, and were taken
    # as weak Python scalars: rounded to float16 / float32 / complex64 before comparing (NumPy
    # compares in float64; round 30 tester A).
    h = np.array([np.inf, 0.0], dtype=np.float16)
    f = np.array([16777216.0, 0.1], dtype=np.float32)
    c = np.array([0.1 + 0j], dtype=np.complex64)
    cases = [(h, np.float64(1e5), operator.eq), (h, np.float64(1e-8), operator.lt),
             (f, np.float64(16777217.0), operator.ge), (f, np.float64(0.1), operator.eq),
             (c, np.complex128(0.1), operator.eq)]
    for x, k, op in cases:
        for a in (pc.vector(x), pc.matrix(x[None])):
            assert np.asarray(op(a, k)).ravel().tolist() == op(x, k).tolist()
            assert np.asarray(op(k, a)).ravel().tolist() == op(k, x).tolist()
    assert np.asarray(pc.vector(f) == 0.1).tolist() == [False, True]  # a Python float stays weak


def test_astype_of_a_plain_real_matrix_or_vector_is_one_typed_cast_loop():
    # VERIFY 362: every real -> real / complex cast but integer -> integer read each element as a
    # complex double (int16 -> float32 at 90,000 elements 0.49 ms, NumPy 0.008; float16 -> float16
    # and a float16 vector's copy 0.8 ms, NumPy 0.005; round 30 tester A). One typed loop now,
    # with the general path's values.
    x = np.array([3806875178404.0, -5.0, 300.7, -3e9, -70000.5, np.nan, np.inf, -np.inf, 0.1, 1e19])
    with np.errstate(all="ignore"):
        for src in ("int16", "int64", "float16", "float32", "float64"):
            xs = x.astype(src)
            for dt in ("int8", "int16", "int32", "int64", "uint8", "uint16", "float16", "float32",
                       "float64", "complex64", "complex128"):
                for a in (pc.vector(xs), pc.matrix(xs[None])):
                    pc._native._debug_clear_kernel_trace()
                    got = np.asarray(a.astype(dt)).ravel()
                    assert pc._native._debug_last_kernel_trace() == "convert.map", (src, dt)
                    assert got.dtype == np.dtype(dt)
                    np.testing.assert_array_equal(got, xs.astype(dt), err_msg=f"{src} -> {dt}")
    pc._native._debug_clear_kernel_trace()
    pc.vector(np.array([0.5, -2.0], dtype=np.float16)).copy()
    assert pc._native._debug_last_kernel_trace() == "convert.map"


def test_factorizations_of_a_diagonal_or_identity_matrix_are_answered_from_its_diagonal():
    # VERIFY 363: solve, lstsq, cholesky, lu, qr, eig, eigh and svd of a DiagonalMatrix or
    # IdentityMatrix wrote it out dense and ran LAPACK (svd at n = 3000 17.7 s, lstsq 6.4 s;
    # solve of a diagonal at n = 100,000 sized an 80 GB file), though the docs say they are
    # answered from the diagonal (round 30 tester B). The values are LAPACK's on that diagonal.
    d = np.array([3.0, -2.0, 0.5, -2.0, 3.0, 1.0, -7.0])
    b = np.array([1.0, -2.0, 3.0, 0.25, 5.0, -1.0, 2.0])
    D, a = pc.diag(d), np.diag(d)
    cases = {
        "solve.diagonal": lambda x: pc.solve(x, pc.matrix(b[:, None])),  # (a vector's result is
        "lstsq.diagonal": lambda x: pc.lstsq(x, pc.matrix(b[:, None])),  # converted after: its trace)
        "lu.diagonal": pc.lu, "qr.diagonal": pc.qr, "eig.diagonal": pc.eig, "eigh.diagonal": pc.eigh,
        "svd.diagonal": pc.svd,
    }
    for trace, f in cases.items():
        pc._native._debug_clear_kernel_trace()
        f(D)
        assert pc._native._debug_last_kernel_trace() == trace
    np.testing.assert_array_equal(np.asarray(pc.solve(D, pc.vector(b))), np.linalg.solve(a, b))
    np.testing.assert_allclose(np.asarray(pc.lstsq(D, pc.vector(b))), np.linalg.lstsq(a, b)[0], rtol=1e-15)
    w, v = pc.eigh(D)
    nw, nv = np.linalg.eigh(a)
    np.testing.assert_array_equal(np.asarray(w), nw)
    np.testing.assert_array_equal(np.asarray(v), nv)  # LAPACK's order of equal eigenvalues too
    w, v = pc.eig(D)
    np.testing.assert_array_equal(np.asarray(w), np.linalg.eig(a)[0])
    np.testing.assert_array_equal(np.asarray(v), np.eye(7))
    u, s, vt = pc.svd(D)
    np.testing.assert_array_equal(np.asarray(s), np.linalg.svd(a)[1])
    np.testing.assert_allclose(np.asarray(u) * np.asarray(s) @ np.asarray(vt), a, atol=1e-15)
    q, r = pc.qr(D)
    np.testing.assert_array_equal(np.asarray(q), np.eye(7))
    np.testing.assert_array_equal(np.asarray(r), a)
    p, low, up = pc.lu(D)
    assert np.array_equal(np.asarray(p), np.eye(7)) and np.array_equal(np.asarray(low), np.eye(7))
    np.testing.assert_array_equal(np.asarray(up), a)
    pc._native._debug_clear_kernel_trace()
    low = pc.cholesky(pc.diag(np.array([4.0, 9.0])))
    assert pc._native._debug_last_kernel_trace() == "cholesky.diagonal"  # (before the export's own)
    np.testing.assert_array_equal(np.asarray(low), np.diag([2.0, 3.0]))
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        pc.cholesky(D)
    with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
        pc.solve(pc.diag(np.array([1.0, 0.0])), pc.vector(np.ones(2)))
    # A complex pivot: ?geqrf's reflector (NumPy's Q and R).
    z = np.array([1 + 1j, -2.0 + 0.5j, 3.0 + 0j])
    q, r = pc.qr(pc.diag(z))
    nq, nr = np.linalg.qr(np.diag(z))
    np.testing.assert_allclose(np.asarray(q), nq, atol=1e-15)
    np.testing.assert_allclose(np.asarray(r), nr, atol=1e-15)
    # The size the docs promise: no dense work buffer.
    n = 100_000
    x = pc.solve(pc.diag(np.arange(1.0, n + 1)), pc.vector(np.ones(n)))
    assert np.asarray(x)[[0, -1]].tolist() == [1.0, 1.0 / n]
    x = pc.solve(pc.identity(n) * 2.0, pc.vector(np.ones(n)))
    assert np.asarray(x)[[0, -1]].tolist() == [0.5, 0.5]


def test_qr_of_a_full_rank_matrix_has_numpys_signs_where_a_pivot_is_exactly_zero():
    # VERIFY 364: the LQ of the transposed buffer left +0 where NumPy's ?geqrf leaves -0 in a
    # subcolumn's leading entry, and the next reflector's sign follows it: a row of R (and a
    # column of Q) of this full-rank matrix was -1 times NumPy's (round 30 tester B).
    a = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    for mode in ("reduced", "complete"):
        q, r = pc.qr(pc.matrix(a), mode)
        nq, nr = np.linalg.qr(a, mode)
        np.testing.assert_allclose(np.asarray(q), nq, atol=1e-15)
        np.testing.assert_allclose(np.asarray(r), nr, atol=1e-15)
    rng = np.random.default_rng(0)
    for _ in range(300):
        x = rng.integers(0, 2, (rng.integers(1, 6), rng.integers(1, 6))).astype(float)
        np.testing.assert_allclose(np.asarray(pc.qr(pc.matrix(x), "r")), np.linalg.qr(x, "r"), atol=1e-12)



def test_a_scaled_identity_times_uint64_from_2_63_is_the_scalar_product():
    # VERIFY 367: (-1 * identity(2, int8)) @ uint64 [2**63, 1] raised OverflowError ("uint64
    # values of 2**63 or more with a signed integer operand"), though the product is -1 * v,
    # [-2**63, -1] in int64, and the docs call identity products exact as `*` is (round 31 A).
    v = pc.vector(np.array([2**63, 1], dtype=np.uint64))
    n_id = pc.identity(2, dtype="int8") * -1
    for r in (n_id @ v, v @ n_id):
        assert r.dtype == "int64" and to_np(r).tolist() == [-2**63, -1]
    w = pc.vector(np.array([-5, 7], dtype=np.int64))
    r = (pc.identity(2, dtype="uint64") * 3) @ w
    assert r.dtype == "int64" and to_np(r).tolist() == [-15, 21]
    m = pc.matrix(np.array([[2**63, 1], [3, 2**64 - 1]], dtype=np.uint64))
    with pytest.raises(OverflowError):  # -(2**64 - 1) fits no 64-bit dtype
        n_id @ m
    with pytest.raises(OverflowError, match="uint64 operand with values of 2"):
        pc.matrix(np.array([[1, -1]], dtype=np.int64)) @ m


def test_extremes_and_casts_of_a_window_read_its_stored_rows():
    """VERIFY 369: the min / max of a window (a[1:, 1:], its transpose) went through the
    element-wise reader (an int8 4000 x 4000 window's max: 16 ms, NumPy 0.9), and so did every
    integer + - * on windows, which reads both operands' ranges; a window's astype took the general
    conversion (18x the whole matrix's). Both read the window's stored rows now, same values."""
    rng = np.random.default_rng(369)
    for dt in (np.int8, np.uint16, np.int32, np.uint64, np.float32, np.float64):
        a = rng.integers(0 if np.dtype(dt).kind == "u" else -90, 90, (37, 41)).astype(dt)
        if np.dtype(dt).kind == "f":
            a[5, 7] = np.nan
        m = pc.matrix(a)
        views = ((m[3:30, 2:39], a[3:30, 2:39]), (m[3:30, 2:39].T, a[3:30, 2:39].T), (m.T[2:39, 3:30], a.T[2:39, 3:30]))
        for view, ref in views:
            for f in ("min", "max"):
                pc._native._debug_clear_kernel_trace()
                got = getattr(view, f)()
                assert pc._native._debug_last_kernel_trace() == "reduce.extremes"
                np.testing.assert_array_equal(np.float64(got), np.float64(getattr(ref, f)()))
        w = m[3:30, 2:39]
        for target in ("int16", "float64", "complex64", "uint8"):
            pc._native._debug_clear_kernel_trace()
            got = w.astype(target)
            assert pc._native._debug_last_kernel_trace() == "convert.map"
            with np.errstate(invalid="ignore"):
                np.testing.assert_array_equal(np.asarray(got), a[3:30, 2:39].astype(target))


@pytest.mark.timed
def test_integer_and_storage_tier_arithmetic_on_windows_is_not_many_times_the_plain_case():
    """VERIFY 370: int8 W + W on a 4000 x 4000 window took 68 ms (NumPy 1.9; the same values
    copied out, 1 ms): the strided kernel read 64 columns per call and merged the result's extremes
    per piece. uint8 + uint8 (a storage-tier dtype, computed in int16) copied both operands into
    int16 first: 11.7 ms, NumPy 2.7. Now within a few times the plain int8 case."""
    import time

    rng = np.random.default_rng(370)
    a = rng.integers(-5, 6, (2000, 2000)).astype(np.int8)
    m = pc.matrix(a)
    w = m[1:, 1:]
    plain = pc.matrix(a[1:, 1:].copy())
    u = pc.matrix(a[1:, 1:].astype(np.uint8) % 6)

    def best(f):
        out = 1e9
        for _ in range(5):
            t = time.perf_counter()
            f()
            out = min(out, time.perf_counter() - t)
        return out

    base = best(lambda: plain + plain)
    np.testing.assert_array_equal(np.asarray(w + w), a[1:, 1:] + a[1:, 1:])
    np.testing.assert_array_equal(np.asarray(u * u), (a[1:, 1:].astype(np.uint8) % 6) ** 2)
    assert best(lambda: w + w) < 8 * base + 0.002
    assert best(lambda: w * w) < 8 * base + 0.002
    assert best(lambda: u + u) < 10 * base + 0.003


@pytest.mark.timed
def test_complex_vector_sum_and_norms_are_not_many_times_numpy():
    """VERIFY 371: the sum of a complex vector applied the view rule per element (deciding the
    factor's case each time; 10^5 complex128 0.8 ms, NumPy 0.04), and norm(z, 1) / norm(z, inf)
    took |z| on one thread (10^6: 14 ms, NumPy 1.7). Same values (the span form of the rule, the
    same pairwise order; the hypot in parallel blocks)."""
    import time

    rng = np.random.default_rng(371)
    z = rng.standard_normal(10**6) + 1j * rng.standard_normal(10**6)
    v = pc.vector(z)

    def best(f):
        out = 1e9
        for _ in range(5):
            t = time.perf_counter()
            f()
            out = min(out, time.perf_counter() - t)
        return out

    np.testing.assert_allclose(complex(pc.sum(v)), z.sum(), rtol=1e-12)
    np.testing.assert_allclose(pc.norm(v, 1), np.linalg.norm(z, 1), rtol=1e-12)
    assert best(lambda: pc.sum(v)) < 1.5 * best(lambda: z.sum()) + 0.0005
    assert best(lambda: pc.norm(v, 1)) < 5 * best(lambda: np.linalg.norm(z, 1)) + 0.001


def test_bool_symmetric_slices_bool_vector_slices_and_vector_index_arrays_gather_in_bulk():
    """VERIFY 372: S[10:800, 10:1200] of a 4000 x 4000 bool symmetric matrix read each row whole
    as int64 and packed a bit at a time (10 ms, NumPy 0.08); a bool vector's slice built a
    position list and gathered a bit at a time (v[::-1] of 10^7: 46 ms); a vector's index array or
    mask went element by element through get / set (v[idx] 22-32 ms, NumPy 1.2-3.5). Same values."""
    rng = np.random.default_rng(372)
    b = rng.random((300, 300)) < 0.5
    s = np.triu(b) | np.triu(b, 1).T
    sym = pc.symmetric(s)
    for key in ((slice(3, 40), slice(100, 200)), (slice(None, None, -3), slice(5, 300, 7)), ([3, 299, 0], slice(None)),
                ([7, 7, 250], slice(299, 0, -2))):
        pc._native._debug_clear_kernel_trace()
        got = np.asarray(sym[key])
        assert pc._native._debug_last_kernel_trace() == "bit_words.symmetric_elements"
        np.testing.assert_array_equal(got, s[key])
    bv = rng.random(1000) < 0.5
    v = pc.vector(bv)
    m = pc.matrix(b)
    lines = ((lambda: v[::-1], bv[::-1]), (lambda: v[3::7], bv[3::7]), (lambda: v[900:2:-5], bv[900:2:-5]),
             (lambda: m[4, ::-2], b[4, ::-2]), (lambda: m[::3, 7], b[::3, 7]), (lambda: m.T[::-1, 5], b.T[::-1, 5]))
    for got_f, ref in lines:
        pc._native._debug_clear_kernel_trace()
        got = np.asarray(got_f())
        assert pc._native._debug_last_kernel_trace() == "gather_dense_line"
        np.testing.assert_array_equal(got, ref)
    x = rng.standard_normal(1000)
    for vec, ref in ((pc.vector(x), x), (pc.vector(bv), bv), (pc.vector(x.astype(np.int8)), x.astype(np.int8))):
        for key in (np.array([5, -1, 0, 5]), [999, 3], x > 0, np.zeros(1000, bool)):
            pc._native._debug_clear_kernel_trace()
            got = np.asarray(vec[key])
            assert pc._native._debug_last_kernel_trace() == "gather_dense_points"
            np.testing.assert_array_equal(got, ref[key])
            assert got.dtype == ref[key].dtype


def test_complex_float16_writes_and_list_constructors_round_float64_values_once():
    """VERIFY 373: an array, a PyCauset vector or a list written into complex_float16 (and
    pc.matrix / pc.vector of a list with dtype complex_float16) went through complex64 first, so a
    float64 value just above a half midpoint was rounded twice, to the wrong neighbour:
    14548.00048828125 gave 14544, float16 14552. astype and the NumPy-array constructor were right."""
    x = 14548.00048828125
    vals = np.array([x, -x, 1.0009765625 + 2**-30, 3.5, 2.0**-24 * 1.5000001, 65519.99])
    z = vals + 1j * vals[::-1]
    ref = vals.astype(np.float16).astype(np.float32) + 1j * vals[::-1].astype(np.float16).astype(np.float32)
    n = len(z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pc.zeros((1, n), dtype="complex_float16")
        m[:, :] = z.reshape(1, n)
        v = pc.zeros(n, dtype="complex_float16")
        v[:] = z
        w = pc.zeros(n, dtype="complex_float16")
        w[:] = pc.vector(z)
        r = pc.zeros((1, n), dtype="complex_float16")
        r[0, :] = pc.vector(z)
        real = pc.zeros((1, n), dtype="complex_float16")
        real[:, :] = vals.reshape(1, n)
        got = [m, v, w, r, pc.matrix([list(z)], dtype="complex_float16"), pc.vector(list(z), dtype="complex_float16"),
               pc.matrix(z.reshape(1, n), dtype="complex_float16")]
    for g in got:
        np.testing.assert_array_equal(np.asarray(g).ravel(), ref.astype(np.complex64))
    np.testing.assert_array_equal(np.asarray(real).ravel().real, vals.astype(np.float16).astype(np.float32))


def test_an_empty_vector_still_converts_the_value_written_into_it():
    """VERIFY 375: v[:] = nan / 1 + 2j / 300 into an empty int8 vector raised nothing (NumPy raises
    ValueError, TypeError, OverflowError; a non-empty vector's empty selection raised already)."""
    v = pc.zeros(0, dtype="int8")
    with pytest.raises(ValueError):
        v[:] = float("nan")
    with pytest.raises(TypeError):
        v[:] = 1 + 2j
    with pytest.raises(OverflowError):
        v[:] = 300
    v[:] = 5
    v[:] = []
    assert np.asarray(v).shape == (0,)


def test_datetime_and_timedelta_values_are_refused_in_writes():
    """VERIFY 376: np.datetime64("2020-01-01") written into an int32 element stored 18262, and an
    array of them raised "cannot include dtype 'M' in a buffer". Writes refuse them as the
    constructors do."""
    m = pc.zeros((2, 2), dtype="int32")
    v = pc.zeros(2, dtype="float64")
    for value in (np.datetime64("2020-01-01"), np.timedelta64(5, "D"), np.array(["2020-01-01"], dtype="M8[D]"),
                  [np.timedelta64(1, "D")]):
        with pytest.raises(TypeError, match="Unsupported NumPy dtype"):
            m[0, 0] = value if np.ndim(value) == 0 else value[0]
        with pytest.raises(TypeError, match="Unsupported NumPy dtype"):
            m[0, :1] = value
        with pytest.raises(TypeError, match="Unsupported NumPy dtype"):
            v[:1] = value
    np.testing.assert_array_equal(np.asarray(m), 0)


@pytest.mark.timed
def test_bool_block_writes_from_a_bool_matrix_and_strided_bool_writes_are_word_copies():
    """VERIFY 374: M[:, :] = P of two 2000 x 2000 bool matrices took 15 ms (NumPy 0.3): the value
    was copied through int64 rows; M[:, ::2] = b[:, ::2] set one bit at a time on one thread (14 ms,
    NumPy 0.9). Same values."""
    import time

    rng = np.random.default_rng(374)
    a = rng.random((70, 130)) < 0.5
    b = rng.random((70, 130)) < 0.5
    m = pc.matrix(a)
    m[:, :] = pc.matrix(b)
    np.testing.assert_array_equal(np.asarray(m), b)
    m2 = pc.matrix(a)
    m2[::-1, :] = m2  # aliased: the value is copied first
    np.testing.assert_array_equal(np.asarray(m2), a[::-1])
    for rows, cols in ((slice(None), slice(None, None, 2)), (slice(1, None, 3), slice(None, None, -3)),
                       (slice(None, None, -1), [129, 0, 129, 64])):
        ref = a.copy()
        val = rng.random(ref[rows][:, cols].shape) < 0.5
        out = pc.matrix(a)
        ref[rows][:, cols]  # (shape only)
        r_idx = np.arange(70)[rows]
        ref[np.ix_(r_idx, np.asarray(np.arange(130)[cols]))] = val
        out[rows, cols] = pc.matrix(val) if isinstance(cols, list) else val
        np.testing.assert_array_equal(np.asarray(out), ref)

    def best(f):
        out = 1e9
        for _ in range(5):
            t = time.perf_counter()
            f()
            out = min(out, time.perf_counter() - t)
        return out

    big_a = rng.random((2000, 2000)) < 0.5
    big_b = rng.random((2000, 2000)) < 0.5
    big = pc.matrix(big_a)
    src = pc.matrix(big_b)
    ref = big_a.copy()
    whole = best(lambda: ref.__setitem__((slice(None), slice(None)), big_b))
    strided = best(lambda: ref.__setitem__((slice(None), slice(None, None, 2)), big_b[:, ::2]))
    assert best(lambda: big.__setitem__((slice(None), slice(None)), src)) < 5 * whole + 0.001
    assert best(lambda: big.__setitem__((slice(None), slice(None, None, 2)), big_b[:, ::2])) < 6 * strided + 0.001


def test_numpy_scalar_and_zero_d_writes_into_structured_blocks_cast_as_numpy():
    """VERIFY 377: S[0, 1:3] = np.int64(300) of an int8 symmetric matrix stored the wrapped 44 (a
    triangle -128, an antisymmetric np.uint64(2**63) 0); element and dense block writes raise
    NumPy's OverflowError. VERIFY 380: a 0-d array was not cast as NumPy casts it in a block
    write (M[0, :] = np.array(300.) raised; NumPy stores 44) or for nan (ValueError)."""
    s = pc.symmetric(np.zeros((3, 3), np.int8))
    t = pc.TriangularMatrix(3, dtype="int8", has_diagonal=True)
    a = pc.antisymmetric(np.zeros((3, 3), np.int8))
    for m, value in ((s, np.int64(300)), (t, np.int32(128)), (a, np.uint64(2**63))):
        with pytest.raises(OverflowError):
            m[0, 1:3] = value
        np.testing.assert_array_equal(np.asarray(m), 0)
    u = pc.symmetric(np.zeros((3, 3), np.uint8))
    ref = np.zeros((3, 3), np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for value in (np.float64(-1.0), np.float32(-1.5), np.complex128(2 + 1j)):
            u[0, 1:3] = value
            ref[0, 1:3] = value
            ref[1:3, 0] = ref[0, 1:3]
            np.testing.assert_array_equal(np.asarray(u), ref)
        m = pc.matrix(np.zeros((2, 2), np.int8))
        m[0, :] = np.array(300.0)
        np.testing.assert_array_equal(np.asarray(m)[0], [44, 44])
        v = pc.vector(np.zeros(2, np.int32))
        w = np.zeros(2, np.int32)
        v[0] = np.array(np.nan)
        w[0] = np.array(np.nan)
        v[:] = np.array(300.0)
        w[:] = np.array(300.0)
        np.testing.assert_array_equal(np.asarray(v), w)


def test_uint64_products_with_a_signed_operand_of_zeros_are_computed_in_uint64():
    """VERIFY 378: uint64 [[2**63, 1], [0, 5]] @ an int64 zero matrix raised OverflowError ("no
    integer type holds both"): the bound [0, 0] chose int64, which does not hold 2**63, though
    uint64 holds both operands (with [[1, 0], [0, 0]] it was uint64 already). A negative signed
    value still raises."""
    u = pc.matrix(np.array([[2**63, 1], [0, 5]], np.uint64))
    z = pc.matrix(np.zeros((2, 2), np.int64))
    for got in (u @ z, z @ u, pc.dot(u, pc.matrix(np.zeros((2, 2), np.int8))), u @ pc.vector(np.zeros(2, np.int64))):
        assert got.dtype == "uint64"
        np.testing.assert_array_equal(np.asarray(got), 0)
    with pytest.raises(OverflowError, match="negative"):
        u @ pc.matrix(np.array([[-1, 0], [0, 0]], np.int64))


def test_structured_matrices_times_a_factor_past_int64_keep_their_class():
    """VERIFY 379: identity(n, int8) * 2**63 (and a diagonal, symmetric, triangular or causal
    matrix times 2**63 or np.uint64(2**63), and -D of a uint64 diagonal
    holding 2**63) wrote a dense n x n uint64 result: 550 MB at n = 6000, where * 2**62 kept the
    class."""
    rng = np.random.default_rng(379)
    n = 6
    tri = pc._native._pack_as(pc.matrix(np.triu(rng.integers(0, 2, (n, n))).astype(np.uint8)), "triangular", True)
    big_diag = pc.diag(pc.vector(np.array([0, 1, 2**63, 3, 1, 0], np.uint64)))
    cases = [
        (pc.identity(n, dtype="int8"), 2**63, pc.DiagonalMatrix),
        (-1 * pc.identity(n, dtype="int8"), np.uint64(2**63), pc.DiagonalMatrix),
        (pc.identity(n, dtype="uint64"), 2**64 - 1, pc.DiagonalMatrix),
        (pc.diag(pc.vector(rng.integers(0, 2, n).astype(np.uint8))), 2**63, pc.DiagonalMatrix),
        (big_diag, -1, pc.DiagonalMatrix),
        (pc.symmetric(np.ones((n, n), np.uint8)), np.uint64(2**63), pc.SymmetricMatrix),
        (tri, 2**63, pc.TriangularMatrix),
        (tri.T, 2**63 + 7, pc.TriangularMatrix),
        (pc.causal_matrix(np.triu(rng.random((n, n)) < 0.5, 1)), 2**63, pc.TriangularMatrix),
    ]
    for m, f, cls in cases:
        want = np.asarray(m).astype(object) * int(f)
        for got in (m * f, f * m):
            assert isinstance(got, cls), (type(m).__name__, f, type(got).__name__)
            np.testing.assert_array_equal(np.asarray(got).astype(object), want)
    neg = -big_diag
    assert isinstance(neg, pc.DiagonalMatrix) and neg.dtype == "int64"
    np.testing.assert_array_equal(np.asarray(neg).astype(object), -np.asarray(big_diag).astype(object))


@pytest.mark.timed
def test_a_vector_slice_write_does_not_copy_the_vector():
    """VERIFY 381: every slice, index-array or mask write into a dense vector went through its
    1 x n row, a second holder of the storage, so the write gate copied the whole vector first:
    v[0:2] = 1 of 10^7 float64 11.6 ms (NumPy 0.0004), the same write into a 1 x n matrix
    0.001 ms. A copy, an exported array or a value read from the vector keeps copy on write."""
    import time

    def best(f, k=7):
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    small = pc.vector(np.zeros(16))
    big = pc.vector(np.zeros(10**7))
    t_small = best(lambda: small.__setitem__(slice(0, 2), 1.0))
    t_big = best(lambda: big.__setitem__(slice(0, 2), 1.0))
    assert t_big < 20 * t_small + 0.0002
    v = pc.vector(np.arange(6.0))
    c, e, s = v.copy(), np.asarray(v), v * 2
    v[0:2] = 9
    v[[4]] = 8
    np.testing.assert_array_equal(np.asarray(v), [9, 9, 2, 3, 8, 5])
    for kept in (np.asarray(c), e, np.asarray(s) / 2):
        np.testing.assert_array_equal(kept, np.arange(6.0))
    v[0:3] = v[3:6]
    np.testing.assert_array_equal(np.asarray(v), [3, 8, 5, 3, 8, 5])
    assert v.sum() == 32 and v.max() == 8


def test_an_out_of_range_numpy_integer_is_not_called_a_python_integer():
    """VERIFY 382: int8 v[[0, 2]] = np.uint16(300) raised "Python integer 300 out of bounds". It
    still raises for every key (Differences from NumPy: NumPy's index-array writes wrap there)."""
    v = pc.vector(np.zeros(3, np.int8))
    for key in (1, slice(0, 2), np.array([0, 2]), [0, 2], np.array([True, False, True])):
        with pytest.raises(OverflowError, match=r"^integer 300 out of bounds"):
            v[key] = np.uint16(300)
    with pytest.raises(OverflowError, match="Python integer 300"):
        v[0] = 300


def test_a_negated_integer_symmetric_divisor_has_unsigned_zeros():
    """VERIFY 383: int16 S1 / -S2 of two symmetric matrices gave -inf where S2 stores 0 (NumPy
    +inf): the symmetric-rows kernel read the integer storage as float32 and then negated it, so
    a stored 0 became -0.0. int8, int16 and int32 (into float32 / float64), transposed too."""
    for dt in (np.int8, np.int16, np.int32, np.int64):
        s1 = pc.symmetric(np.array([[3, 1], [1, 3]], dtype=dt))
        s2 = pc.symmetric(np.array([[0, 1], [1, 0]], dtype=dt))
        with np.errstate(divide="ignore"):
            want = np.asarray(s1) / -np.asarray(s2)  # negated as integers: +inf
        for got in (s1 / -s2, s1 / (-s2).T):
            g = np.asarray(got).astype(np.float64)
            np.testing.assert_array_equal(g, want)
            assert not np.signbit(g[0, 0]), dt


@requires_lazy
def test_reads_of_a_lazy_integer_product_through_views_and_principal_windows_stay_lazy():
    """VERIFY 384: P[10:13, 10:13] of a lazy P = C @ C (a principal window, a triangle), P.T[i, j],
    and building -P or 2 * P computed the whole product (n = 6000: 730-790 ms, the read 0.6):
    the principal window took the structured-window path, a transposed product's operands have
    no row window, and -P / 2 * P read P's exact range for their dtype. Same values and dtypes."""
    c = pc.causal_matrix(300, seed=384)
    q = np.asarray(c @ c)
    cases = [
        (lambda p: p[10:13, 10:13], q[10:13, 10:13]),
        (lambda p: p.T[150, 3], q[3, 150]),
        (lambda p: p.T[20:23, 10:13], q.T[20:23, 10:13]),
        (lambda p: (-p)[3, 150], -q[3, 150]),
        (lambda p: (2 * p)[3, 150], 2 * q[3, 150]),
    ]
    for read, want in cases:
        p = c @ c
        assert p.is_lazy
        got = read(p)
        np.testing.assert_array_equal(np.asarray(got), want)
        assert p.is_lazy
    p = c @ c
    assert (-p).dtype == (-pc.matrix(q)).dtype and (2 * p).dtype == (2 * pc.matrix(q)).dtype
    assert isinstance(p[10:13, 10:13], pc.TriangularMatrix)


@requires_lazy
def test_a_lazy_product_counts_its_own_element_reads():
    """The 64 element reads a lazy integer product answers before it is computed were counted per
    thread by the storage's address: a new product whose storage landed on a freed one's address
    inherited its count, and its first element read computed all of it (67 of 500 fresh products
    here on Windows; the flaky failure of the test above on CI). The storage counts its own reads."""
    c = pc.causal_matrix(300, seed=5)
    q = np.asarray(c @ c)

    def use_the_64_reads():
        a = c @ c
        for k in range(64):
            assert a[k, 299] == q[k, 299] and a.is_lazy
        assert a[70, 299] == q[70, 299] and not a.is_lazy  # then it is computed: the same values

    def first_read_keeps_it_lazy():
        p = c @ c
        assert p.is_lazy and p[3, 250] == q[3, 250]
        return p.is_lazy

    for _ in range(300):
        use_the_64_reads()
        assert first_read_keeps_it_lazy()
    # Two products read in turn each count their own reads.
    a, b = c @ c, c @ c
    for k in range(40):
        assert a[k, 299] == q[k, 299] and b[k, 298] == q[k, 298]
    assert a.is_lazy and b.is_lazy


@pytest.mark.timed
def test_a_transposed_matrix_against_a_broadcast_line_reads_in_storage_order():
    """VERIFY 385: A.T + col and A.T < col of int8 at n = 1500 read A down its columns: 8.4 and
    3.5 ms, NumPy 0.22 and 0.21. Now (A op col.T).T. Same values (7,200 cases against the old
    route)."""
    import time

    def best(f, k=7):
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    rng = np.random.default_rng(385)
    a = rng.integers(-5, 6, (1500, 1500)).astype(np.int8)
    col = rng.integers(-5, 6, (1500, 1)).astype(np.int8)
    big, line = pc.matrix(a), pc.matrix(col)
    np.testing.assert_array_equal(np.asarray(big.T + line), a.T + col)
    np.testing.assert_array_equal(np.asarray(line.T < big.T), col.T < a.T)
    assert best(lambda: big.T + line) < 10 * best(lambda: a.T + col) + 0.0005
    assert best(lambda: big.T < line) < 10 * best(lambda: a.T < col) + 0.0005


def test_a_transposed_triangle_compared_with_a_scalar_keeps_its_triangle():
    """VERIFY 388: U > 0 was a TriangularMatrix but U.T > 0, C.T != 0, (0.5 * C).T > 0 were dense
    (Matrix Guide, Comparisons: a triangular operand keeps its structure where 0 op k is False)."""
    rng = np.random.default_rng(388)
    c = pc.causal_matrix(8, seed=388)
    u = pc._native._pack_as(pc.matrix(np.triu(rng.integers(-2, 3, (8, 8))).astype(np.int16)), "triangular", True)
    for m in (u.T, c.T, (0.5 * c).T):
        for got, want in ((m > 0, np.asarray(m) > 0), (m != 0, np.asarray(m) != 0), (m < 0.5, np.asarray(m) < 0.5)):
            np.testing.assert_array_equal(np.asarray(got), want)
        assert isinstance(m > 0, pc.TriangularMatrix) and isinstance(m != 0, pc.TriangularMatrix)
    assert not isinstance(u.T == 0, pc.TriangularMatrix)


def test_signed_and_uint64_operands_keep_the_structure_rules():
    """VERIFY 387: D(int32) * X(uint64), U(int8) + U(uint64), S(int16) + S(uint64) were dense
    (with an int64 operand they keep their class): the exact uint64 / signed loop wrote a dense
    result. Operands and results within int64 now take the int64 rules."""
    n = 5
    rng = np.random.default_rng(387)
    x = rng.integers(0, 4, (n, n))
    d = pc.diag(pc.vector(np.arange(1, n + 1, dtype=np.int32)))
    u8 = pc._native._pack_as(pc.matrix(np.triu(x).astype(np.int8)), "triangular", True)
    u64 = pc._native._pack_as(pc.matrix(np.triu(x).astype(np.uint64)), "triangular", True)
    s16 = pc.symmetric((x + x.T).astype(np.int16))
    s64 = pc.symmetric((x + x.T).astype(np.uint64))
    cases = [
        (d * pc.matrix(x.astype(np.uint64)), pc.DiagonalMatrix),
        (u8 + u64, pc.TriangularMatrix),
        (u64 * u8, pc.TriangularMatrix),
        (s16 + s64, pc.SymmetricMatrix),
        (s64 * s16, pc.SymmetricMatrix),
    ]
    for got, cls in cases:
        assert isinstance(got, cls) and got.dtype == "int64", (type(got).__name__, got.dtype)
    np.testing.assert_array_equal(np.asarray(u8 + u64), 2 * np.triu(x))
    np.testing.assert_array_equal(np.asarray(s16 + s64), 2 * (x + x.T))


def test_exact_64_bit_elementwise_results_keep_the_structure_rules():
    D = pc.diag(np.array([2**40, 3], dtype=np.uint64))
    X = pc.matrix(np.array([[1, 2**40], [2**40, 1]], dtype=np.uint64))
    Di = pc.diag(np.array([-1, 3], dtype=np.int64))
    Xu = pc.matrix(np.array([[0, 2**63], [2**63, 0]], dtype=np.uint64))
    S = pc.symmetric(np.array([[2**63, 1], [1, 2]], dtype=np.uint64))
    S8 = pc.symmetric(np.array([[1, 2], [2, 3]], dtype=np.int8))
    t = np.triu(np.full((3, 3), 2**62, dtype=np.int64))
    T = pc._native._pack_as(pc.matrix(t), "triangular", True)
    D8 = pc.diag(np.array([2**62, 1, 1], dtype=np.int64))
    cases = [
        (D * X, "DiagonalMatrix", [[2**40, 0], [0, 3]]),
        (Di * Xu, "DiagonalMatrix", [[0, 0], [0, 0]]),
        (S + S8, "SymmetricMatrix", [[2**63 + 1, 3], [3, 5]]),
        (T + D8, "TriangularMatrix", (t.astype(object) + np.diag([2**62, 1, 1]).astype(object)).tolist()),
    ]
    for r, cls, want in cases:
        assert type(r).__name__ == cls
        assert [[int(x) for x in row] for row in np.asarray(r).tolist()] == want
    L = T.T + D8.T
    assert type(L).__name__ == "TriangularMatrix"
    assert [[int(x) for x in row] for row in np.asarray(L).tolist()] == np.array(cases[3][2], dtype=object).T.tolist()


def test_empty_signed_and_uint64_products_and_numpy_string_norm_orders():
    a = pc.vector(np.array([], np.int8))
    b = pc.vector(np.array([], np.uint64))
    assert pc.dot(a, b) == 0
    assert pc.vecdot(a, b) == 0
    m = pc.matrix(np.zeros((2, 0), np.int8)) @ pc.matrix(np.zeros((0, 2), np.uint64))
    assert np.asarray(m).tolist() == [[0, 0], [0, 0]]
    A = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    assert pc.norm(A, "f") == pytest.approx(np.linalg.norm(np.asarray(A), "f"))
    for o in ("inf", "-inf", "1", "-1", "2", "-2", "F"):
        with pytest.raises(ValueError):
            pc.norm(A, o)
    w = pc.vector(np.array([3037000500, -1], np.int64))
    with pytest.raises(OverflowError, match="int64"):
        pc.dot(w, w)


@pytest.mark.timed
def test_unsigned_comparisons_through_transposed_and_scaled_views_cost_as_plain():
    """VERIFY 394: an unsigned operand compares in its compute dtype, converted first; a transposed
    one was converted in its read order and a scaled one element by element, so uint8 `M.T.any()`
    at n = 2000 took 13 ms (`M.any()` 1.1, NumPy 0.16) and `(2 * M).all(axis=1)` 9 ms."""
    import time

    def best(f, k=5):
        f()
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    x = np.arange(2000 * 2000, dtype=np.uint64).reshape(2000, 2000).astype(np.uint8)
    M = pc.matrix(x)
    S = 2 * M
    plain = best(lambda: M != 0)
    assert best(lambda: M.T != 0) < 4 * plain + 0.0005
    assert best(lambda: S != 0) < 4 * plain + 0.0005
    assert np.array_equal(np.asarray(M.T != 0), x.T != 0)
    assert np.array_equal(np.asarray(S < 3), 2 * x.astype(np.int64) < 3)
    assert np.array_equal(np.asarray((2 * M).astype("int16")), 2 * x.astype(np.int16))


@pytest.mark.timed
def test_axis_reductions_of_diagonal_and_identity_matrices_read_n_values():
    """VERIFY 395: `any(axis)` / `all(axis)` sum `D != 0` (a bool diagonal) along the axis, and the
    integer and bool diagonal matrix-vector product read all n^2 elements (identity(8000, int8)
    .any(axis=0) 79 ms, NumPy on the dense eye 4.9); complex diagonal and identity axis sums too
    (complex64 identity at n = 8000 121 ms, the real one 0.03)."""
    import time

    def best(f, k=3):
        f()
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    def cost(n):
        identity = pc.identity(n, dtype="int8")
        d = pc.diag(np.ones(n, np.int8))
        c = pc.identity(n, dtype="complex64")
        return (best(lambda: identity.any(axis=0)), best(lambda: d.all(axis=1)),
                best(lambda: pc.sum(c, axis=0)))

    for small, big in zip(cost(500), cost(8000)):
        assert big < 40 * small + 0.002
    d = np.array([3, 0, -2], np.int8)
    D = pc.diag(d)
    assert np.asarray(D.any(axis=0)).tolist() == [True, False, True]
    assert np.asarray(D.all(axis=1)).tolist() == [False, False, False]
    assert np.asarray(pc.vector([1, 2, 3]) @ D).tolist() == [3, 0, -6]
    c = np.array([complex(np.inf, 0), complex(-0.0, -0.0), 1 + 2j], np.complex128)
    got = np.asarray(pc.sum(pc.diag(c), axis=0))
    assert np.array_equal(got, np.diag(c).sum(axis=0)) and not np.isnan(got[0])
    assert np.signbit(got[1].real) == np.signbit(np.diag(c).sum(axis=0)[1].real)


@pytest.mark.timed
def test_vector_p_norms_take_their_powers_in_parallel_blocks():
    """VERIFY 396: a vector norm of ord other than None / 2 / inf / 0 took a pow per element on one
    thread: 10^6 float32 ord 3 19 ms, ord 1 2.4, NumPy 1.8. The blocks are fixed by the length,
    so the value does not depend on the thread count."""
    import math
    import time

    def best(f, k=9):
        f()
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    x = np.random.default_rng(0).normal(size=10**6).astype(np.float32)
    v = pc.vector(x)
    assert best(lambda: pc.norm(v, 3)) < 4 * best(lambda: pc.norm(v, 1)) + 0.0005
    exact = math.fsum(np.abs(x.astype(np.float64)) ** 3) ** (1 / 3)
    assert abs(pc.norm(v, 3) - exact) <= 1e-14 * exact


def test_uint64_identity_products_lower_triangle_classes_and_division_by_big_python_ints():
    """VERIFY 398-400: identity(uint64) @ int8 X kept int8 (narrower than NumPy's float64; `I * X`
    and a dense uint64 eye give int64); T.T * D past int64 was dense (a diagonal with small
    values); an integer matrix divided by a Python int past 64 bits raised (NumPy: float64)."""
    X = pc.matrix(np.array([[1, -2], [3, 4]], dtype=np.int8))
    for dt in ("int8", "int16", "int32"):
        Xd = X.astype(dt)
        for r in (pc.identity(2, dtype="uint64") @ Xd, Xd @ pc.identity(2, dtype="uint64")):
            assert r.dtype == "int64"
            assert np.asarray(r).tolist() == [[1, -2], [3, 4]]
    T = pc.TriangularMatrix(2, dtype="int64")
    T[0, 1] = 2**62
    D = pc.diag(pc.vector(np.array([3, 5], dtype=np.int64)))
    for r in (T.T * D, D * T.T, T.T * pc.identity(2, dtype="uint64") * 3):
        assert type(r).__name__ == "DiagonalMatrix"
    assert (D * T.T).dtype == "uint64" and not np.asarray(D * T.T).any()
    M = pc.matrix(np.array([[3]], dtype=np.int8))
    a = np.array([[3]], np.int8)
    for got, want in ((M / 2**64, a / 2**64), (2**64 / M, 2**64 / a), (M / (-(2**63) - 1), a / (-(2**63) - 1))):
        assert got.dtype == "float64" and np.asarray(got).tolist() == want.tolist()
    with pytest.raises(OverflowError, match="int64 and uint64"):
        M + 2**64


def test_a_crafted_huge_shape_is_refused_at_load_and_ndarray_at_transposed_vector(tmp_path):
    """VERIFY 401: load compared the payload with the storage size in 64-bit arithmetic, so a
    1 x 6 float64 file with cols = 2**61 + 6 (metadata CRC recomputed) loaded and read past its
    payload (a segfault); 2**32-scale and negative shapes raised RuntimeError. VERIFY 402:
    ndarray @ v.T dropped the transpose (the inner product, or a matrix-vector product)."""
    import struct
    import zlib

    src = tmp_path / "ok.pycauset"
    pc.save(pc.matrix(np.arange(6.0).reshape(1, 6)), str(src))
    for key, value in ((b"cols", 2**61 + 6), (b"cols", 2**61), (b"rows", 2**32 + 2), (b"rows", -3)):
        b = bytearray(src.read_bytes())
        mo, ml = struct.unpack("<QQ", b[40:56])
        meta = bytearray(b[mo:mo + ml])
        i = meta.find(key + b"\x03") + len(key) + 1
        meta[i:i + 8] = struct.pack("<q", value)
        meta[24:28] = struct.pack("<I", zlib.crc32(bytes(meta[32:])))
        b[mo:mo + ml] = meta
        bad = tmp_path / "bad.pycauset"
        bad.write_bytes(bytes(b))
        with pytest.raises(ValueError, match="invalid file"):
            pc.load(str(bad))
    v = pc.vector([1.0, 2.0, 3.0, 4.0])
    w = np.array([1.0, 0, 0, 0])
    assert np.asarray(w @ v.T).tolist() == np.asarray(pc.vector(w) @ v.T).tolist()
    assert np.asarray(w @ v.T).shape == (4, 4)
    with pytest.raises(ValueError):
        np.arange(16.0).reshape(4, 4) @ v.T
    assert np.asarray(np.ones((4, 1)) @ v.T).tolist() == [[1.0, 2.0, 3.0, 4.0]] * 4


@pytest.mark.timed
def test_integer_structure_checks_read_the_storage_in_tiles():
    """VERIFY 403: whether an integer matrix is (anti)symmetric was read through int64 rows and
    columns: int8 at n = 3000 28 ms, so a float antisymmetric astype("int8") (which checks the
    cast values before packing them back) took 34-47 ms, NumPy's cast 2.5-4.7."""
    import time

    def best(f, k=5):
        f()
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    n = 3000
    u = np.triu(np.random.default_rng(0).normal(size=(n, n)) * 10, 1).astype(np.float32)
    D = pc.matrix(u - u.T)
    Di = D.astype("int8")
    check = best(lambda: pc._native._has_structure(Di, "antisymmetric", 0.0, 0.0))
    assert check < 4 * best(lambda: D.astype("int8")) + 0.001
    A = pc.antisymmetric(u - u.T)
    r = A.astype("int8")
    assert type(r).__name__ == "AntiSymmetricMatrix"
    assert np.array_equal(np.asarray(r), (u - u.T).astype(np.int8))
    x = np.asarray(Di).copy()
    x[n - 1, 5] += 1
    assert not pc._native._has_structure(pc.matrix(x), "antisymmetric", 0.0, 0.0)
    assert pc._native._has_structure(pc.matrix(x + x.T), "symmetric", 0.0, 0.0)


@pytest.mark.timed
def test_half_precision_and_diagonal_exports_cost_about_a_dense_export():
    """VERIFY 404: np.asarray of a float16 identity, diagonal, triangle or symmetric matrix took
    31-42 ms at n = 3000 (each element rounded in software after a double-precision pass), a
    complex_float16 one 79-140 ms, a uint8 identity 6.5 ms (np.eye 0.5); a dense float16 export
    takes 0.8 ms, a dense complex_float16 one 11."""
    import time

    def best(f, k=3):
        f()
        out = []
        for _ in range(k):
            s = time.perf_counter()
            f()
            out.append(time.perf_counter() - s)
        return min(out)

    n = 3000
    ones = np.ones((n, n))
    for dt, bar in (("complex_float16", 4),):
        dense = pc.matrix(ones).astype(dt)
        t_dense = best(lambda: np.asarray(dense))
        S = pc.symmetric(ones).astype(dt)
        assert best(lambda: np.asarray(S)) < bar * max(t_dense, 0.004) + 0.002
    for dt in ("float16", "uint8", "float32"):
        identity = pc.identity(n, dtype=dt)
        assert best(lambda: np.asarray(identity)) < 6 * best(lambda: np.eye(n, dtype=dt)) + 0.002
    d = np.array([1.5, -0.0, np.inf], np.float16)
    assert np.asarray(pc.diag(d)).tobytes() == np.diag(d).tobytes()
    assert np.array_equal(np.asarray(-pc.diag(d)), -np.diag(d)) and np.signbit(np.asarray(-pc.diag(d))[0, 1])


def test_scaled_causal_and_identity_products_take_the_dense_dtype_and_diagonal_norms_read_n():
    """VERIFY 405: (2 C) @ uint8 v was uint8 (NumPy and the dense copy int16; uint16 -> int32,
    uint32 -> int64, bool -> int32 for int8, and v @ (2 C) with uint64 v uint64 for int64).
    VERIFY 406: identity(int8) @ uint64 X was uint64 where a dense eye and `I * X` give int64.
    VERIFY 407: norm(D, 1 / -1 / inf / -inf) of a diagonal read all n^2 elements (10^6: 30 min)."""
    C = pc.causal_matrix(np.triu(np.ones((5, 5), dtype=bool), 1))
    for K in (2 * C, (2 * C).T, 300 * C, -3 * C):
        dense = pc.matrix(np.asarray(K))
        for vd in ("uint8", "uint16", "uint32", "uint64", "bool", "int8"):
            v = pc.vector(np.array([1, 0, 3, 1, 1]).astype(vd))
            for got, want in ((K @ v, dense @ v), (v @ K, v @ dense)):
                assert got.dtype == want.dtype
                assert np.asarray(got).tolist() == np.asarray(want).tolist()
    U = pc.matrix(np.ones((3, 3), np.uint64))
    u = pc.vector(np.array([1, 2, 3], dtype=np.uint64))
    for dt in ("int8", "int64"):
        identity = pc.identity(3, dtype=dt)
        eye = pc.matrix(np.eye(3, dtype=dt))
        assert (identity @ U).dtype == (eye @ U).dtype == "int64"
        assert (identity @ u).dtype == (eye @ u).dtype == "int64"
    assert (pc.identity(3, dtype="uint64") @ pc.matrix(np.eye(3, dtype=np.int8))).dtype == "int64"
    big = pc.vector(np.array([2**63, 1, 2], dtype=np.uint64))
    assert (pc.identity(3, dtype="int8") @ big).dtype == "uint64"  # (DType System 7)
    import time
    D = pc.diag(np.arange(10**6, dtype=np.int32))
    s = time.perf_counter()
    assert pc.norm(D, 1) == 999999.0 and pc.norm(D, -np.inf) == 0.0
    assert time.perf_counter() - s < 2.0
    d = np.array([3.0, -np.nan, -5.0])
    assert np.isnan(pc.norm(pc.diag(d), np.inf))


@pytest.mark.timed
def test_a_diagonal_cast_to_a_real_or_uint64_dtype_reads_n_values():
    """VERIFY 413: a complex diagonal's astype into a real dtype, a float one's into uint64, and
    a complex view's (factor, conjugation) in its own dtype wrote the matrix out n x n and
    packed it again (complex128 at n = 4000 21 ms, 0.01 now; at n = 10^5 it asked for an 80 GB
    file)."""
    import time
    import warnings

    def best(f):
        t = []
        for _ in range(5):
            s = time.perf_counter()
            f()
            t.append(time.perf_counter() - s)
        return min(t)

    D = pc.diag(np.arange(4000) * (1 + 1j))
    F = pc.diag(np.arange(4000.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        U = pc.diag((np.arange(4000) % 200).astype(np.uint8))
        cases = ((D, "float32"), (D.conj(), "int32"), (3 * D, "float64"), (F, "uint64"), (-F, "uint64"),
                 (D.conj(), "complex128"), (0.5 * D, "complex128"), (3 * U, "uint8"), (U, "uint8"))
        for M, dt in cases:
            r = M.astype(dt)
            assert type(r).__name__ == "DiagonalMatrix" and r.dtype == dt
            assert np.array_equal(np.asarray(r), np.asarray(M).astype(dt))
            assert best(lambda: M.astype(dt)) < 0.004


def test_a_copied_or_pickled_causal_set_keeps_its_seed_and_coordinates():
    """VERIFY 414: copy.deepcopy and pickle of a sprinkled set (and of a random synthetic order)
    gave seed None and coordinates() raised "the matrix was written to after it was sprinkled":
    the copied matrix starts its own write count."""
    import copy
    import pickle

    c = pc.causet(n=50, spacetime=pc.spacetime.MinkowskiDiamond(3), seed=4950)
    t = pc.synthetic.transitive_percolation(0.3, 40, seed=4974)
    for d in (copy.deepcopy(c), pickle.loads(pickle.dumps(c))):
        assert d.seed == 4950
        assert np.array_equal(d.coordinates(), c.coordinates())
    for d in (copy.deepcopy(t), pickle.loads(pickle.dumps(t))):
        assert d.seed == 4974
    with pytest.raises(ValueError, match="read-only"):
        copy.deepcopy(c).C[0, 49] = True  # copies are sets too: read-only


@pytest.mark.timed
def test_a_causal_interval_is_one_pass_over_a_row_and_a_column():
    """VERIFY 415: CausalSet.interval(x, y) intersected the sorted index lists of future(x) and
    past(y): 15-23x NumPy's `flatnonzero(C[x] & C[:, y])` at n = 1000."""
    import time

    c = pc.causet(n=1000, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=4962)
    C = np.asarray(c.C)
    rng = np.random.default_rng(4963)
    for x, y in zip(rng.integers(0, 1000, 50).tolist(), rng.integers(0, 1000, 50).tolist()):
        got = c.interval(x, y)
        assert np.array_equal(got, np.flatnonzero(C[x] & C[:, y])) and got.dtype == np.intp

    def best(f):
        t = []
        for _ in range(7):
            s = time.perf_counter()
            for _ in range(50):
                f()
            t.append(time.perf_counter() - s)
        return min(t) / 50

    assert best(lambda: c.interval(100, 900)) < 8 * best(lambda: np.flatnonzero(C[100] & C[:, 900])) + 30e-6


@pytest.mark.timed
def test_norms_of_scaled_diagonal_and_identity_matrices_read_n_values():
    """VERIFY 417: a norm of a single-precision or half diagonal / identity under a factor wrote
    it out n x n (complex64 3 D at n = 12000: +1.1 GB, 0.9 s); ord 2 / -2 / nuc ran the SVD of
    the n x n matrix (6 s at n = 4000), fro of a half or scaled integer one read n^2 elements."""
    import time

    n = 3000
    v = np.arange(n) % 7 + 1.0
    mats = []
    for dt in ("float32", "complex64", "float16", "int8", "bool", "float64"):
        D = pc.diag(pc.vector(v.astype(dt)))
        mats += [D, pc.identity(n, dtype=dt)]
        if dt != "bool":
            mats += [3 * D, 0.1 * D, 3 * pc.identity(n, dtype=dt)]
    for M in mats:
        d = np.diag(np.asarray(M)).astype(np.complex128)
        for o in (None, "fro", 1, -1, np.inf, -np.inf, 2, -2, "nuc"):
            s = time.perf_counter()
            got = pc.norm(M, o)
            assert time.perf_counter() - s < 0.01, (M, o)
            a = np.abs(d)
            want = {None: np.sqrt(np.sum(a * a)), "fro": np.sqrt(np.sum(a * a)), 2: a.max(), -2: a.min(),
                    "nuc": a.sum()}.get(o, a.max() if o in (1, np.inf) else a.min())
            assert got == pytest.approx(want, rel=1e-6), (M, o)


def test_skew_eigenvalues_check_int64_values_exactly():
    """VERIFY 418: eigvals_skew / eig_skew compared int64 elements as float64, so A[0, 1] =
    2**62 + 1 against A[1, 0] = -2**62 passed as skew-symmetric."""
    for a in ([[0, 2**62 + 1], [-2**62, 0]], [[0, 2**53 + 1], [-2**53, 0]], [[0, 2**63 - 1], [-2**63 + 2, 0]]):
        M = pc.matrix(np.array(a, np.int64))
        for f in (pc.eigvals_skew, pc.eig_skew):
            with pytest.raises(ValueError, match="not skew-symmetric"):
                f(M, 2)
    ok = pc.matrix(np.array([[0, 2**62], [-2**62, 0]], np.int64))
    assert np.allclose(np.sort(np.abs(np.asarray(pc.eigvals_skew(ok, 2)).imag)), [2.0**62, 2.0**62])


@pytest.mark.timed
def test_a_diagonal_times_a_vector_reads_x_once():
    """VERIFY 409 (part): D @ x copied x twice and read d through the accessor: complex128 at
    n = 10^6 16 ms, NumPy's d * x 2.5; an integer one checked each product's range."""
    import time

    def best(f):
        t = []
        for _ in range(7):
            s = time.perf_counter()
            f()
            t.append(time.perf_counter() - s)
        return min(t)

    n = 10**6
    d = (np.arange(n) % 5 + 1) * (1 - 1j)
    x = np.ones(n, np.complex128) * 2j
    D, X = pc.diag(pc.vector(d)), pc.vector(x)
    assert np.array_equal(np.asarray(D @ X), d * x) and np.array_equal(np.asarray(X @ D.conj()), x * np.conj(d))
    assert best(lambda: D @ X) < 4 * best(lambda: d * x) + 0.0005
    # An integer diagonal: each product's range was checked one by one (int32 37 ms, NumPy 0.55);
    # now once from the operands' ranges.
    di = (np.arange(n) % 5).astype(np.int32)
    Di, Xi = pc.diag(pc.vector(di)), pc.vector(np.ones(n, np.int32))
    assert np.array_equal(np.asarray(Di @ Xi), di.astype(np.int32))
    assert best(lambda: Di @ Xi) < 30 * best(lambda: di * np.ones(n, np.int32)) + 0.003


@pytest.mark.timed
def test_a_bool_or_half_diagonal_compared_with_a_scalar_reads_n_values():
    """VERIFY 423: a bool, float16 or complex32 diagonal compared with a scalar (`D == 1`, a
    diagonal result) was written out as n x n bits and packed again: 125 GB at n = 10^6 (a
    MemoryError), 20000: 50 MB and ~0.1 s."""
    import time

    n = 20000
    d = np.arange(n) % 3
    for D in (pc.diag(pc.vector(d == 1)), pc.diag(pc.vector(d.astype(np.float16))),
              pc.diag(pc.vector(d.astype(np.complex64))).astype("complex_float16")):
        values = np.asarray(D.diagonal())
        for k, want in ((1, values == 1), (0.5, values >= 0.5)):
            s = time.perf_counter()
            r = D == k if k == 1 else D >= k
            assert time.perf_counter() - s < 0.02
            assert type(r).__name__ == "DiagonalMatrix" and np.array_equal(np.asarray(r.diagonal()), want)


def test_astype_uint64_past_its_range_gives_this_platforms_numpy_values():
    """VERIFY 429: astype("uint64") of inf and of floats from 2^64 gave 0, NumPy's value with GCC
    (Linux); NumPy's Windows build (MSVC) gives 2^63 there."""
    v = np.array([np.inf, 1e30, 2.0**64, 2.0**63, 1.5 * 2.0**63, -np.inf, np.nan, -1.0, 3.7])
    for dt in (np.float64, np.float32, np.complex128, np.complex64):
        x = v.astype(dt)
        want = x.real.astype(np.uint64) if np.iscomplexobj(x) else x.astype(np.uint64)
        np.testing.assert_array_equal(np.asarray(pc.vector(x).astype("uint64")), want, err_msg=str(dt))
        np.testing.assert_array_equal(np.asarray(pc.matrix(x.reshape(3, 3)).astype("uint64")).reshape(-1), want)
        np.testing.assert_array_equal(np.diag(np.asarray(pc.diag(pc.vector(x)).astype("uint64"))), want)


def test_negating_int64_minimum_gives_uint64_when_every_result_is_non_negative():
    """VERIFY 430: -A of int64 data holding -2^63 raised OverflowError where every result fits
    uint64 (A * -1 and 0 - A gave uint64, Value Bounds' rule); mixed signs still raise."""
    m = np.int64(-(2**63))
    for a in (pc.matrix(np.array([[m, -1], [0, -5]])), pc.vector(np.array([m, -1])),
              pc.diag(pc.vector(np.array([m, -1]))), pc.identity(2, dtype="int8") * -(2**63)):
        want = np.asarray(a * -1)
        r = -a
        assert r.dtype == "uint64" and type(r).__name__ == type(a * -1).__name__
        np.testing.assert_array_equal(np.asarray(r), want)
        assert np.asarray(r).astype(object).max() == 2**63
    with pytest.raises(OverflowError):
        -pc.matrix(np.array([[m, 5]]))


def test_a_real_structured_matrix_times_a_complex_vector_keeps_its_structural_zeros():
    """VERIFY 431: a real triangle or diagonal (every real dtype) times a complex vector holding
    inf gave nan in every row: the complex row reader turned each structural zero into 0 + 0j and
    0 * inf is nan (Differences from NumPy: products skip structural zeros). A complex triangle
    gave the right rows."""
    for xd in (np.complex128, np.complex64):
        x = pc.vector(np.array([1 + 1j, complex(np.inf, 0), 2], dtype=xd))
        for dt in ("float64", "float32", "int64", "int8", "float16", "bool"):
            T = pc.TriangularMatrix(3, has_diagonal=True, dtype=dt)
            for i in range(3):
                for j in range(i, 3):
                    T[i, j] = 1
            finite = (T @ pc.vector(np.ones(3, xd))).dtype
            r = T @ x
            assert r.dtype == finite
            got = np.asarray(r)
            assert got[2] == 2 and got[0].imag == 1 and np.isinf(got[0].real), (dt, got)
            assert np.asarray(x @ T)[0] == 1 + 1j and np.asarray(T.T @ x)[0] == 1 + 1j
            D = pc.diag(pc.vector(np.array([1, 2, 3]).astype(dt if dt != "float16" else np.float16)))
            for g in (np.asarray(D @ x), np.asarray(x @ D)):
                assert g[0] == 1 + 1j and g[2] == (6 if dt != "bool" else 2), (dt, g)


@pytest.mark.timed
def test_a_diagonal_of_another_dtype_than_the_vector_multiplies_in_o_n():
    """VERIFY 432: D @ x and x @ D with a diagonal of another dtype than the result (int64, bool,
    uint8 or float16 times float64, float64 times complex128, complex32 times float64) read n rows
    of n elements: 150-450 ms at n = 16000, NumPy's d * x 0.02."""
    n = 16000
    for dd, xd in ((np.float16, np.float64), (np.int64, np.float64), (bool, np.float64), (np.uint8, np.float64),
                   (np.float64, np.complex128), (np.uint64, np.float32)):
        dv, xv = (np.arange(n) % 3).astype(dd), (np.arange(n) % 7).astype(xd)
        D, X = pc.diag(pc.vector(dv)), pc.vector(xv)
        np.testing.assert_allclose(np.asarray(D @ X), dv * xv)
        np.testing.assert_allclose(np.asarray(X @ D), xv * dv)
        t = time.perf_counter()
        D @ X
        X @ D
        assert time.perf_counter() - t < 0.03, (dd, xd)
    # Half results (float16 D @ float16 x, float16 D.sum(axis)) take the same O(n) route: 47-50 ms.
    hv = (np.arange(n) % 3).astype(np.float16)
    H, Y = pc.diag(pc.vector(hv)), pc.vector(np.ones(n, np.float16))
    np.testing.assert_array_equal(np.asarray(H @ Y), hv)
    np.testing.assert_array_equal(np.asarray(H.sum(axis=0)), hv)
    t = time.perf_counter()
    H @ Y
    H.sum(axis=0)
    assert time.perf_counter() - t < 0.03


def test_a_diagonal_past_int64_computes_on_its_diagonal():
    """VERIFY 433: element-wise results of int64 / uint64 diagonals past int64 built n x n dense
    temporaries (D + D at n = 8000: 1.5 GB, then packed back). Now on the n diagonal values."""
    n = 8000
    D = pc.diag(pc.vector(np.full(n, 2**62, dtype=np.int64)))
    two = pc.diag(pc.vector(np.full(n, 2, dtype=np.int64)))
    for f in (lambda: D + D, lambda: D * two):
        r = f()
        assert pc._debug_last_kernel_trace() == "diagonal_from_vector"  # not the dense loop + pack_as
        assert type(r).__name__ == "DiagonalMatrix" and r.dtype == "uint64"
        assert int(np.asarray(r.diagonal())[0]) == 2**63
    with pytest.raises(OverflowError):
        D * D.T  # 2^124: past every 64-bit dtype
    U = pc.diag(pc.vector(np.array([2**63, 0, 1], dtype=np.uint64)))
    with pytest.raises(OverflowError):
        U + U


@pytest.mark.timed
def test_a_scalar_overflow_raises_before_any_copy():
    """VERIFY 433: uint64 D * 2 (2^64) and D * D raised OverflowError only after writing the
    diagonal out as n x n values (n = 8000: 0.6-1.2 GB, a third of a second)."""
    U = pc.diag(pc.vector(np.full(8000, 2**63, dtype=np.uint64)))
    for f in (lambda: U * U, lambda: U * 2):
        t = time.perf_counter()
        with pytest.raises(OverflowError):
            f()
        assert time.perf_counter() - t < 0.02


def test_a_diagonal_compared_with_a_scalar_into_a_dense_result_reads_n_values():
    """VERIFY 434: a complex diagonal against a scalar where the zeros compare True (D != 1, D < 2)
    was written out as n x n complex128 values first (n = 10000: 1.6 GB, 0.5 s)."""
    n = 3000
    d = (np.arange(n) % 5 + 1).astype(np.complex128)
    for D in (pc.diag(pc.vector(d)), pc.diag(pc.vector(d.real)), 2 * pc.identity(n)):
        dv = np.diag(np.asarray(D))
        for r, want in ((D != 1, dv != 1), (D < 2, dv < 2), (D >= 0, dv >= 0)):
            assert pc._debug_last_kernel_trace().startswith("zip.")
            got = np.asarray(r)
            assert got.dtype == bool and got[0, 1] and got[n - 1, 0]
            np.testing.assert_array_equal(np.diag(got), want)


def test_crafted_metadata_raises_a_clear_error(tmp_path):
    """VERIFY 435: a saved file's metadata edited with its checksums recomputed: a string shape
    loaded, a string factor raised the binding's TypeError, and a dense payload under an identity
    or unit-vector header loaded as that class."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("edit_meta", os.path.join(os.path.dirname(__file__), "_edit_meta.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cases = [
        (pc.matrix(np.ones((2, 2))), lambda m: m.__setitem__("rows", "2"), "integers"),
        (pc.matrix(np.ones((2, 2))), lambda m: m.setdefault("view", {}).__setitem__("scalar", "x"), "number"),
        (pc.matrix(np.ones((2, 2))), lambda m: m.__setitem__("structure", "identity"), "stores none"),
        (pc.vector(np.ones(3)), lambda m: m.__setitem__("structure", "unit_vector"), "stores none"),
    ]
    for k, (obj, edit, msg) in enumerate(cases):
        p = tmp_path / f"c{k}.pycauset"
        pc.save(obj, p)
        mod.rewrite(p, edit)
        with pytest.raises(ValueError, match=msg):
            pc.load(p)


def test_a_p_norm_of_the_largest_float_follows_numpys_power():
    """VERIFY 436: norm(v, 0.5) of [DBL_MAX] was inf: MSVC's pow(1.34e154, 2) overflows where the
    square (NumPy's power for 2) is 1.7976931348623155e308. sqrt for 0.5, 1 / x for -1 too."""
    big = np.array([1.7976931348623157e308])
    assert pc.norm(pc.vector(big), 0.5) == np.linalg.norm(big, 0.5)
    rng = np.random.default_rng(3)
    v = rng.random(1000) * 10
    for p in (0.5, -1, 2, 3, 0.25):
        np.testing.assert_allclose(pc.norm(pc.vector(v), p), np.linalg.norm(v, p), rtol=1e-14)


def test_broadcast_errors_name_a_vector_by_its_own_shape():
    """VERIFY 426: vector(6) + vector(5) said shapes (1,6) and (1,5), the 1 x n row the engine
    computes on; NumPy says (6,) (5,)."""
    a, b, m = pc.vector(np.ones(6)), pc.vector(np.ones(5)), pc.matrix(np.ones((3, 6)))
    for f, shapes in ((lambda: a + b, "(6,) (5,)"), (lambda: a < b, "(6,) (5,)"), (lambda: m + b, "(3,6) (5,)"),
                      (lambda: b + m, "(5,) (3,6)"), (lambda: np.ones(5) + a, "(5,) (6,)")):
        with pytest.raises(ValueError, match=re.escape(shapes)):
            f()
    bb = pc.vector(np.ones(6, bool))
    with pytest.raises(ValueError, match=re.escape("(6,) (5,)")):
        bb & pc.vector(np.ones(5, bool))


def test_trace_of_a_vector_raises_numpys_error():
    """VERIFY 427: pc.trace(vector) said "matrix() expects 2-D input ... use vector()", a hint
    about another function; NumPy: "diag requires an array of at least two dimensions"."""
    with pytest.raises(ValueError, match="at least two dimensions"):
        pc.trace(pc.vector(np.ones(5)))
    with pytest.raises(ValueError, match="at least two dimensions"):
        pc.trace([1, 2])
    assert pc.trace(pc.vector(np.array([3.0, 4.0])).T) == 3.0


def test_a_uint64_class_past_two_to_the_63_keeps_its_class_under_a_float_factor():
    """VERIFY 437: a uint64 diagonal, triangle or symmetric matrix holding values from 2^63 times
    (or over) a float or complex scalar came back dense: n x n for a diagonal (10^5: 80 GB).
    The values are NumPy's (uint64 converted to float64 first) either way."""
    u = np.array([1, 2**63, 3, 2**64 - 1], np.uint64)
    D = pc.diag(pc.vector(u))
    for k in (0.5, 1j, np.float32(0.25), np.inf):
        r = D * k
        assert type(r).__name__ == "DiagonalMatrix" and r.dtype == ("complex_float64" if k == 1j else "float64")
        np.testing.assert_array_equal(np.diag(np.asarray(r)), u * k if k != 1j else u.astype(np.complex128) * k)
    assert type(D / 2).__name__ == "DiagonalMatrix"
    S = pc.symmetric(np.array([[1, 2**63], [2**63, 0]], np.uint64))
    assert type(S * 0.5).__name__ == "SymmetricMatrix"


@pytest.mark.timed
def test_a_large_mask_on_a_structured_matrix_reads_it_once():
    """VERIFY 410: a 2-D bool mask selecting much of a symmetric or triangular matrix gathered
    element by element: 10-14x NumPy (3000 x 3000, every position: 204 ms, NumPy 17). A mask
    selecting at least an eighth of the matrix now writes it out once and takes the dense gather."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal((3000, 3000))
    s = a + a.T
    S = pc.symmetric(s)
    mask = np.ones(s.shape, bool)

    def best(f):
        f()
        b = 1e9
        for _ in range(3):
            t = time.perf_counter()
            f()
            b = min(b, time.perf_counter() - t)
        return b

    np.testing.assert_array_equal(np.asarray(S[mask]), s[mask])
    assert pc._debug_last_kernel_trace() == "gather_dense_points"
    assert best(lambda: S[mask]) < 7 * best(lambda: s[mask]) + 0.01


def test_a_loaded_identity_or_unit_vector_saves_again(tmp_path):
    """VERIFY 439: saving an identity or unit vector that was loaded from a file copied the
    source file's bytes past its header (its metadata block) in as a payload; since load refuses
    a payload under these classes (435), the second file did not load."""
    for k, o in enumerate((pc.identity(3), pc.identity(3) * 3, pc.identity((3, 5), dtype="int8"), pc.UnitVector(5, 2))):
        a, b = tmp_path / f"a{k}.pycauset", tmp_path / f"b{k}.pycauset"
        pc.save(o, a)
        pc.save(pc.load(a), b)
        r = pc.load(b)
        assert type(r) is type(o)
        np.testing.assert_array_equal(np.asarray(r), np.asarray(o))
        pc.save(r, a)  # over the file it came from
        np.testing.assert_array_equal(np.asarray(pc.load(a)), np.asarray(o))


def test_bool_diagonal_operations_compute_on_the_diagonal():
    """VERIFY 440: a bool diagonal or identity combined element-wise or bitwise with a bool
    (D * True, D * E, D & True, D | E, D ^ E, I * True) wrote n x n bits and packed them again:
    quadratic (n = 10^5: 12.5 s and 3.7 GB). Now the n diagonal values."""
    n = 50
    rng = np.random.default_rng(2)
    d, e = rng.random(n) < 0.5, rng.random(n) < 0.5
    D, E, I = pc.diag(pc.vector(d)), pc.diag(pc.vector(e)), pc.identity(n, dtype="bool")
    for f, want in ((lambda: D * True, d), (lambda: D * False, d & False), (lambda: D * E, d & e),
                    (lambda: D & True, d), (lambda: D | E, d | e), (lambda: D ^ E, d ^ e),
                    (lambda: I * True, np.ones(n, bool)), (lambda: D * 0.5, d * 0.5)):
        r = f()
        t = pc._debug_last_kernel_trace()
        assert t == "diagonal_from_vector" or t.startswith("zip."), t
        assert type(r).__name__ == "DiagonalMatrix"
        np.testing.assert_array_equal(np.asarray(r), np.diag(want))


def test_a_scaled_half_diagonal_times_a_vector_stays_o_n():
    """VERIFY 441: (2 * D) @ x of a float16 or complex32 diagonal wrote the rounded view out
    n x n first: 0.6-0.9 s at n = 10^4, MemoryError ("20 GB of temporary storage") at 10^5."""
    n = 100_000
    h = (np.arange(n) % 7).astype(np.float16)
    D, x = pc.diag(pc.vector(h)), pc.vector(np.ones(n, np.float16))
    np.testing.assert_array_equal(np.asarray((2 * D) @ x), (2 * h).astype(np.float16))
    np.testing.assert_array_equal(np.asarray(x @ (D * 0.5)), (h * np.float16(0.5)).astype(np.float16))


def test_crafted_metadata_values_of_the_wrong_type_raise_value_error(tmp_path):
    """VERIFY 442: more edited metadata (checksums recomputed): a dict seed or structure, a payload
    offset of 0 raised TypeError / RuntimeError; a string view, "yes" as is_transposed, a complex
    factor on float64 storage and 0.5 or nan on int32 storage loaded other values silently."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("edit_meta", os.path.join(os.path.dirname(__file__), "_edit_meta.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    M = pc.matrix(np.array([[1.0, 2.0], [3.0, 4.0]])) * 2.0
    Mi = pc.matrix(np.array([[7, 8], [9, 10]], np.int32))
    cases = [
        (M, lambda m: m.__setitem__("seed", {"a": 1})),
        (M, lambda m: m.__setitem__("structure", {"a": 1})),
        (M, lambda m: m.__setitem__("view", "str")),
        (M, lambda m: m["view"].__setitem__("is_transposed", "yes")),
        (M, lambda m: m["view"].__setitem__("scalar", {"real": 1.0, "imag": 1.0})),
        (Mi, lambda m: m.setdefault("view", {}).__setitem__("scalar", 0.5)),
        (Mi, lambda m: m.setdefault("view", {}).__setitem__("scalar", float("nan"))),
    ]
    for k, (obj, edit) in enumerate(cases):
        p = tmp_path / f"c{k}.pycauset"
        pc.save(obj, p)
        mod.rewrite(p, edit)
        with pytest.raises(ValueError, match="invalid file"):
            pc.load(p)
    # Factors the dtypes carry still load: an integer factor on integer storage, 1j on complex.
    for k, obj in enumerate((pc.identity(3, dtype="int8") * -(2**63), pc.matrix(np.ones((2, 2), np.int8)) * 3,
                             pc.matrix(np.ones((2, 2))) * 1j)):
        p = tmp_path / f"ok{k}.pycauset"
        pc.save(obj, p)
        np.testing.assert_array_equal(np.asarray(pc.load(p)), np.asarray(obj))


def test_a_row_vector_sum_past_its_dtype_raises_the_sum_message():
    """VERIFY 446: u.sum(axis=1) of a uint64 row (a transposed vector) past uint64 raised
    "OverflowError: int too big to convert"; a matrix says the row sum does not fit."""
    u = pc.vector(np.array([-1, -2, 3], np.int64)).T.astype("uint64")
    with pytest.raises(OverflowError, match="row sum does not fit uint64"):
        u.sum(axis=1)
    assert np.asarray(pc.vector(np.array([1, 2, 3], np.uint64)).T.sum(axis=1)).tolist() == [6]


def test_printing_shows_numpys_values_and_reads_only_what_it_shows():
    """VERIFY 449 (the maintainer's own use): print(w) of an eigvalsh result, and the (w, V) of
    eigh, showed only summaries. str is now NumPy's print of the values (summarised past the
    print threshold, reading only the shown elements); repr is NumPy's with the class. Printing a
    lazy float product does not compute it."""
    w = pc.eigvalsh(pc.matrix(np.diag([1.0, 2.0, 3.0])))
    assert str(w) == str(np.array([1.0, 2.0, 3.0])) and repr(w) == "DenseVector([1., 2., 3.], dtype=float64)"
    for x in (np.arange(5000.0), np.arange(40000.0).reshape(200, 200), np.arange(3000).reshape(1, 3000) % 7,
              np.eye(50, dtype=bool), (np.arange(2000) * (1 + 1j)).astype(np.complex64)):
        p = pc.vector(x) if x.ndim == 1 else pc.matrix(x)
        assert str(p) == str(x.astype(np.uint8) if x.dtype == bool else x), x.shape  # bools: 1 / 0
    with np.printoptions(precision=3, threshold=10, edgeitems=2):
        x = np.linspace(0, 1, 100).reshape(10, 10)
        assert str(pc.matrix(x)) == str(x)
    a = np.random.default_rng(0).random((600, 600))
    A = pc.matrix(a)
    P = A @ A
    s = str(P)
    from tests.conftest import LAZY

    assert P._pending or not LAZY  # not computed by printing (PYCAUSET_LAZY=0: computed when formed)
    want = a @ a
    with np.printoptions(precision=4):
        assert str(pc.matrix(want)).split()[:3] == str(want).split()[:3]
    assert s.split()[0] == str(want).split()[0]
    C = pc.causet(n=3000, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=4).C
    assert repr(C).startswith("TriangularMatrix([[0, 0,") and repr(C).endswith("dtype=bool)")


def test_a_long_eigensolver_call_reports_ctrl_c_at_once(capsys):
    """VERIFY 450 (the maintainer's own use): eigvalsh of a 10,000 x 10,000 complex matrix ran
    silently for minutes on a laptop and Ctrl-C did nothing until LAPACK ended. The routine now
    runs beside a watching thread: a progress line with an estimate, and on Ctrl-C a notice at
    once, then KeyboardInterrupt when the routine ends."""
    import _thread
    import threading

    rng = np.random.default_rng(5)
    # n = 1600: the routine lasts past every Ctrl-C below on any machine (about 1 s here, several
    # on CI's two threads), so the call never ends before its Ctrl-C.
    a = rng.standard_normal((1600, 1600)) + 1j * rng.standard_normal((1600, 1600))
    H = pc.matrix(a + a.conj().T)
    native = pc._native
    native._set_watch_from_elements(0.0)
    notice = "pycauset eigenvalues and vectors: stopping (Ctrl-C) when its current BLAS / LAPACK step ends"
    try:
        # A Ctrl-C that lands before the routine begins (the copy before it is slow under the
        # sanitizers: CI) stops the call there, without the notice: a later one is sent then.
        for delay in (0.05, 0.3):
            timer = threading.Timer(delay, _thread.interrupt_main)
            timer.start()
            try:
                with pytest.raises(KeyboardInterrupt):
                    pc.eigh(H)
            finally:
                timer.cancel()
                timer.join()
            err = capsys.readouterr().err
            if notice in err:
                break
    finally:
        native._set_watch_from_elements(262144.0)
    assert notice in err
    w = np.asarray(pc.eigvalsh(pc.matrix(np.diag([3.0, 1.0, 2.0]))))
    np.testing.assert_array_equal(w, [1.0, 2.0, 3.0])


def test_top_k_eigen_solvers_take_the_pauli_jordan_operator():
    """VERIFY 451 (the maintainer's own use): eigvals_skew(iD, 5) of iD = 0.5j * (C - C.T) raised
    "real matrices only", as did eig_skew and eigvals_arnoldi; only the full eigvalsh worked. iD
    is i times the real closure 0.5 (C - C.T), decided from its constants: the solvers take that
    and multiply the eigenvalues by i."""
    C = pc.causet(n=300, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=2).C
    for M in (0.5j * (C - C.T), (0.5j * (C - C.T)).T, -0.5j * (C - C.T)):
        want = np.linalg.eigvalsh(np.asarray(M))
        want = np.sort(want[np.argsort(-np.abs(want))][:6])
        for w in (pc.eigvals_skew(M, 6), pc.eigvals_arnoldi(M, 6)):
            w = np.asarray(w)
            assert w.dtype == np.complex128 and np.all(w.imag == 0)
            np.testing.assert_allclose(np.sort(w.real), want, atol=1e-8)
        w, V = pc.eig_skew(M, 4)
        V, w = np.asarray(V), np.asarray(w)
        assert np.abs(np.asarray(M) @ V - V * w).max() < 1e-10
    with pytest.raises(TypeError, match="real matrices only"):  # other complex matrices: not yet
        pc.eigvals_skew(pc.matrix(np.array([[0, 1j], [1, 0]])), 1)


def test_the_named_pauli_jordan_function():
    from tests.conftest import LAZY

    """VERIFY 452 (the maintainer, 2026-12-08: one of the R1 additions): pc.pauli_jordan(c) and
    c.pauli_jordan() build iΔ, 0.5j (C - C.T) in 2D and 1j a (L - L.T), a = sqrt(rho) / (2 pi
    sqrt 6), in 4D: lazy complex128 views over the bits, which the eigensolvers take."""
    c = pc.causet(n=200, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=1)
    Cn = np.asarray(c.C).astype(float)
    for iD in (pc.pauli_jordan(c), c.pauli_jordan(), pc.pauli_jordan(c.C)):
        assert type(iD).__name__ == "AntiSymmetricMatrix" and iD.dtype == "complex_float64"
        assert iD.is_lazy or not LAZY
        np.testing.assert_allclose(np.asarray(iD), 0.5j * (Cn - Cn.T))
    w = np.sort(np.asarray(pc.eigvals_skew(c.pauli_jordan(), 4)).real)
    ref = np.linalg.eigvalsh(0.5j * (Cn - Cn.T))
    np.testing.assert_allclose(w, np.sort(ref[np.argsort(-np.abs(ref))][:4]), atol=1e-8)
    c4 = pc.causet(n=400, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
    L = np.asarray(c4.links()).astype(float)
    a = np.sqrt(c4.density) / (2 * np.pi * np.sqrt(6))
    np.testing.assert_allclose(np.asarray(pc.pauli_jordan(c4)), 1j * a * (L - L.T))
    np.testing.assert_allclose(np.asarray(pc.pauli_jordan(c4.C, d=4, density=c4.density)), 1j * a * (L - L.T))
    with pytest.raises(ValueError, match="density"):
        pc.pauli_jordan(c4.C, d=4)
    with pytest.raises(ValueError, match="2 and 4 dimensions"):
        pc.pauli_jordan(c, d=3)
    with pytest.raises(TypeError):
        pc.pauli_jordan(np.eye(2))



def test_every_long_operation_draws_a_named_progress_bar_and_stops_at_ctrl_c(capsys):
    """VERIFY 456 (the maintainer, 2026-12-08: "any operation could take a long time"): a long
    call shows one line with the operation's name, a bar, the time spent and the time left (it
    showed "pycauset: 37% after ..." for parallel loops only, nothing for BLAS / LAPACK calls), and
    Ctrl-C stops it at its next check (a dense product ran 4 s past Ctrl-C, inv 11 s, a triangular
    integer product 12 s)."""
    import _thread
    import threading

    native = pc._native
    rng = np.random.default_rng(8)
    a = pc.matrix(rng.standard_normal((3500, 3500)))  # det: ~0.5 s here, several draws
    native._set_progress_after(0.0)
    native._set_watch_from_elements(0.0)
    try:
        pc.det(a)
        err = capsys.readouterr().err
        assert "pycauset determinant" in err and "[" in err and "spent" in err, err[-300:]
        # Ctrl-C during a dense product: its panels stop at the next one.
        b = pc.matrix(rng.standard_normal((4000, 4000)))
        threading.Timer(0.3, _thread.interrupt_main).start()
        t = time.perf_counter()
        with pytest.raises(KeyboardInterrupt):
            for _ in range(50):
                pc.materialize(b @ b)
        assert time.perf_counter() - t < 20
        assert "stopping (Ctrl-C)" in capsys.readouterr().err
        np.testing.assert_allclose(np.asarray(pc.inv(pc.matrix(np.diag([2.0, 4.0])))), np.diag([0.5, 0.25]))
    finally:
        native._set_progress_after(5.0)
        native._set_watch_from_elements(262144.0)


def test_a_causal_set_and_a_block_matrix_print_their_values():
    """VERIFY 449 (part): print(c) of a causal set printed only its summary line, print(B) of a
    block matrix only its block layout; now the values as NumPy prints them (repr unchanged)."""
    from pycauset._internal.blockmatrix import BlockMatrix

    c = pc.causet(n=100, seed=1)
    assert str(c) == repr(c) + "\n" + str(np.asarray(c.C).astype(np.uint8))  # 1 / 0
    B = BlockMatrix([[pc.matrix(np.eye(2)), pc.matrix(np.ones((2, 2)))],
                     [pc.matrix(np.zeros((2, 2))), pc.matrix(np.eye(2))]])
    assert str(B) == str(np.asarray(B)) and repr(B).startswith("BlockMatrix(shape=(4, 4)")


def test_booleans_print_as_one_and_zero():
    """The maintainer's choice (2026-12-11): a bool matrix or vector prints 1 / 0, not True / False
    (a causal matrix reads as a 0 / 1 matrix); the dtype stays bool."""
    import pycauset as pc

    import numpy as np

    C = pc.causal_matrix(np.triu(np.ones((3, 3), dtype=bool), 1))
    assert str(C) == "[[0 1 1]\n [0 0 1]\n [0 0 0]]"
    assert repr(C).endswith("dtype=bool)") and "True" not in repr(C)
    assert str(pc.vector(np.array([True, False]))) == "[1 0]"
    big = str(pc.matrix(np.eye(2000, dtype=bool)))  # summarised
    assert "..." in big and "True" not in big and "False" not in big


def test_a_causal_set_from_a_causal_matrix():
    """pc.causet(C) takes a causal matrix as its first argument (it said "n must be an integer" and
    printed the whole matrix); 0 / 1 arrays and lists too; the strict relation is kept, set
    diagonal entries are dropped with a warning; relations below the diagonal are refused."""
    import warnings

    import pycauset as pc

    import numpy as np
    import pytest

    c = pc.causet(8, seed=3)
    # A read-only view of the same storage (no copy).
    assert pc._native._storage_version(pc.causet(c.C).C) == pc._native._storage_version(c.C)
    assert repr(pc.causet(c.C)) == "<CausalSet n=8>"
    assert pc.causet(np.asarray(c.C).astype(np.int64)).n == 8
    chain = [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = pc.causet(chain)
    assert d.relation_fraction() == 1.0 and d.seed is None
    for diag in ([[1, 1, 1], [0, 1, 1], [0, 0, 1]], [[1, 1, 1], [0, 0, 1], [0, 0, 0]]):
        with pytest.warns(pc.PyCausetWarning, match="strict causal relation") as w:
            e = pc.causet(diag)
        assert w[0].filename == __file__
        assert np.array_equal(np.asarray(e.C), np.asarray(d.C))
    with pytest.raises(ValueError, match="below the diagonal"):
        pc.causet([[0, 0], [1, 0]])
    with pytest.raises(ValueError, match="0 and 1 only"):
        pc.causet([[0, 2], [0, 0]])
    with pytest.raises(ValueError, match="transitive"):
        pc.causet([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    with pytest.raises(TypeError, match="n must be an integer, not str"):
        pc.causet("10")


def test_pc_plot_draws_a_set_without_coordinates_in_layers():
    """pc.plot(c) is the Hasse diagram; a set built from a matrix (no coordinates) is drawn in
    layers instead of raising."""
    import pytest

    pytest.importorskip("plotly")
    import pycauset as pc

    d = pc.causet([[0, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    fig = pc.plot(d)
    nodes = fig.data[1]
    assert list(nodes.y) == [0, 1, 2, 1] and list(nodes.x) == [0, -0.5, 0, 0.5]
    assert pc.plot(pc.causet(30, seed=1)).layout.yaxis.title.text == "t"


def test_bool_objects_print_as_blocks_when_asked():
    """pc.set_bool_print("blocks") (the maintainer, 2026-12-11): bool objects print as a grid of
    cells, a filled cell for 1 and a dot for 0, like a heat map in the terminal; custom cells;
    summarised with ellipsis cells; the previous setting returned and restorable."""
    import pycauset as pc

    import numpy as np
    import pytest

    C = pc.causal_matrix(np.triu(np.ones((3, 3), dtype=bool), 1))
    previous = pc.set_bool_print("blocks")
    try:
        assert previous == {"style": "digits", "one": "██", "zero": "· "}
        assert str(C) == "· ████\n· · ██\n· · ·"
        assert repr(C).startswith("TriangularMatrix(shape=(3, 3), dtype=bool)\n")
        c = pc.causet(C)
        assert str(c) == repr(c) + "\n" + str(C)
        pc.set_bool_print("blocks", one="#", zero=".")
        assert str(C) == ".##\n..#\n..." and str(pc.vector(np.array([True, False]))) == "#."
        big = str(pc.matrix(np.eye(3000, dtype=bool))).split("\n")
        assert len(big) == 7 and big[3] == ":::+:::" and big[0] == "#..~..."  # ASCII cells: ASCII marks
        assert str(pc.matrix(np.eye(2))) == str(np.eye(2))  # other dtypes as before
        with pytest.raises(ValueError, match="digits"):
            pc.set_bool_print("heat")
        with pytest.raises(TypeError, match="string"):
            pc.set_bool_print("blocks", one=1)
    finally:
        pc.set_bool_print(**previous)
    assert str(C) == "[[0 1 1]\n [0 0 1]\n [0 0 0]]" and pc.get_bool_print() == previous


def _topk_reference(A, k, hermitian):
    w = np.linalg.eigvalsh(A) if hermitian else np.linalg.eigvals(A)
    return w[np.lexsort((-w.real, -np.abs(w)))][:k]  # |w| descending, ties the larger first


def _assert_eigenpairs(A, w, V, k, tol=1e-6):
    w, V = np.asarray(w), np.asarray(V)
    assert w.shape == (k,) and V.shape == (A.shape[0], k)
    np.testing.assert_allclose(np.linalg.norm(V, axis=0), 1.0, atol=1e-12)
    for j in range(k):
        r = np.linalg.norm(A @ V[:, j] - w[j] * V[:, j])
        assert r <= 2 * tol * max(abs(w[j]), 1e-12), (j, r, w[j])


def test_top_k_eigenvectors_with_k():
    """The maintainer (2026-12-11): the top-k eigenvectors in R1, out of core as the top-k
    eigenvalues. pc.eigh / pc.eig with k return the k eigenpairs of largest magnitude from the
    block solver (symmetric, antisymmetric, the Pauli-Jordan iD) or Arnoldi (general real); the
    small-matrix dense route and the diagonal rule give vectors too; eigvalsh / eigvals with k the
    values (the same ones)."""
    rng = np.random.default_rng(11)
    n = 400
    S = rng.standard_normal((n, n))
    S = S + S.T
    w, V = pc.eigh(pc.matrix(S), k=6)
    assert w.dtype == "float64" and V.dtype == "float64"
    np.testing.assert_allclose(np.asarray(w), _topk_reference(S, 6, True), rtol=1e-6)
    _assert_eigenpairs(S, w, V, 6)
    np.testing.assert_array_equal(np.asarray(pc.eigvalsh(pc.matrix(S), k=6)), np.asarray(w))
    K = rng.standard_normal((n, n))
    K = K - K.T
    w, V = pc.eig(pc.matrix(K), k=6)
    assert w.dtype == "complex_float64" and V.dtype == "complex_float64"
    _assert_eigenpairs(K, w, V, 6)
    Vn = np.asarray(V)
    np.testing.assert_allclose(Vn[:, 1], Vn[:, 0].conj())  # +i mu, then -i mu: conjugate vectors
    G = rng.standard_normal((n, n))
    w, V = pc.eig(pc.matrix(G), k=5)
    np.testing.assert_allclose(np.sort(np.abs(np.asarray(w))), np.sort(np.abs(_topk_reference(G, 5, False))), rtol=1e-5)
    _assert_eigenpairs(G, w, V, 5)
    for M, f in ((S[:12, :12], pc.eigh), (K[:13, :13], pc.eig), (G[:9, :9], pc.eig)):  # the dense route
        w, V = f(pc.matrix(M), k=4)
        _assert_eigenpairs(M, w, V, 4, tol=1e-12)
    w, V = pc.eig(pc.diag(pc.vector(np.array([3.0, -5.0, 1.0, 4.0]))), k=2)
    np.testing.assert_array_equal(np.asarray(w), [-5, 4])
    np.testing.assert_array_equal(np.asarray(V).real, [[0, 0], [1, 0], [0, 0], [0, 1]])


def test_top_k_eigenvectors_of_the_pauli_jordan_matrix_out_of_core():
    """eigh(iD, k): real values, complex unit eigenvectors, the same values as eigvalsh(iD, k), the
    causal matrix in a file (it is read through products only)."""
    previous = pc.get_memory_threshold()
    pc.set_memory_threshold(1 << 16)
    try:
        c = pc.causet(2000, seed=5)
        assert c.C.is_file_backed() if hasattr(c.C, "is_file_backed") else True
        iD = pc.pauli_jordan(c)
        w, V = pc.eigh(iD, k=8)
    finally:
        pc.set_memory_threshold(previous)
    A = np.asarray(iD)
    assert w.dtype == "float64" and V.dtype == "complex_float64"
    # (The +- pairs are equal in magnitude to rounding: NumPy's order within a pair is its rounding's.)
    np.testing.assert_allclose(np.sort(np.asarray(w)), np.sort(_topk_reference(A, 8, True)), rtol=1e-6)
    _assert_eigenpairs(A, w, V, 8)
    np.testing.assert_array_equal(np.asarray(pc.eigvalsh(iD, k=8)), np.asarray(w))
    Vn = np.asarray(V)
    np.testing.assert_allclose(Vn.conj().T @ Vn, np.eye(8), atol=1e-10)
    assert np.asarray(w)[0] > 0 and np.asarray(w)[1] == -np.asarray(w)[0]  # ties: positive first


def test_top_k_eigen_arguments_are_checked():
    rng = np.random.default_rng(3)
    G = pc.matrix(rng.standard_normal((50, 50)))
    S = pc.matrix(np.eye(50) + 0.0)
    with pytest.raises(ValueError, match="not exactly symmetric"):
        pc.eigh(G, k=3)
    with pytest.raises(ValueError, match="triangular"):
        pc.eig(pc.causet(60, seed=1).C, k=3)
    with pytest.raises(TypeError, match="complex"):
        pc.eigh(pc.matrix(np.eye(50) * (1 + 1j)), k=3)
    with pytest.raises(TypeError, match="pass k"):
        pc.eigh(S, tol=1e-8)
    with pytest.raises(ValueError, match="exceeds"):
        pc.eigvalsh(S, k=51)
    with pytest.raises(ValueError, match="positive"):
        pc.eig(G, k=0)
    with pytest.raises(TypeError, match="integer"):
        pc.eig(G, k=2.5)  # (2.0 is a count: whole-number floats are)


@requires_lazy  # (eager, iD of 40,000 elements is a stored 12.8 GB matrix: 45 s, CI's lazy-0 step)
def test_the_progress_line_of_a_top_k_solve_never_goes_back(capsys):
    """The block solver's passes are many loops: each drew the bar from 0 to 100% (64%, 99%, 19%,
    ...). Its convergence now draws it (core::OwnProgress): the fraction never decreases."""
    import re

    native = pc._native
    # (The solve is watched at the default size threshold; a threshold of 0 would watch every
    # small call too, which with lazy results off took 45 s.)
    native._set_progress_after(0.0)
    try:
        iD = pc.pauli_jordan(pc.causet(40000, seed=2))
        capsys.readouterr()
        pc.eigh(iD, k=10)
        err = capsys.readouterr().err
    finally:
        native._set_progress_after(5.0)
    shares = [int(p) for p in re.findall(r"pycauset eigenvalues and vectors \[[#-]+\]\s+(\d+)%", err)]
    assert shares == sorted(shares), shares


def test_top_k_findings_of_the_first_sweep():
    """The first sweep of the top-k eigen functions (2026-12-11) found: (a) iD = 0 (a set with no
    relation) refused as "not Hermitian" (the zero matrix is symmetric too); (b) on the dense
    route of small matrices, the eigenvectors of zero eigenvalues of an antisymmetric matrix were
    a vector and its conjugate, the same real vector (not orthonormal); (c) there eigvalsh(k)
    differed from eigh(k) in the last digits (LAPACK's values-only mode, 2-5x faster: kept and
    documented, the values agree to rounding there); (d) a +- pair cut by k
    kept -l for iD (the documented order is ties positive first), and pairs equal only to
    rounding came negative first."""
    empty = pc.causet(matrix=pc.causal_matrix(np.zeros((6, 6), bool)))
    w, V = pc.eigh(pc.pauli_jordan(empty), k=3)
    np.testing.assert_array_equal(np.asarray(w), [0, 0, 0])
    for n, k in ((8, 8), (13, 10), (100, 100)):
        c = pc.causet(n, seed=4)
        A = np.asarray(pc.pauli_jordan(c))
        w, V = pc.eigh(pc.pauli_jordan(c).T, k=k)
        Vn = np.asarray(V)
        np.testing.assert_allclose(Vn.conj().T @ Vn, np.eye(k), atol=1e-10)
        wn = np.asarray(w)
        scale = np.abs(wn).max()
        for j in range(k):
            assert np.linalg.norm(A.T @ Vn[:, j] - wn[j] * Vn[:, j]) <= 1e-6 * abs(wn[j]) + 1e-12 * scale
        np.testing.assert_allclose(np.asarray(pc.eigvalsh(pc.pauli_jordan(c).T, k=k)), wn, rtol=0, atol=1e-12 * scale)
    c = pc.causet(200, seed=1)
    w3 = np.asarray(pc.eigvalsh(pc.pauli_jordan(c), k=3))
    assert w3[0] > 0 and w3[1] == -w3[0] and w3[2] > 0
    assert np.asarray(pc.eigvals(0.5 * (c.C - c.C.T), k=3))[2].imag > 0
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.standard_normal((300, 300)))
    d = np.concatenate([[5, -5, 5, -5], rng.uniform(-1, 1, 296)])
    S = (q * d) @ q.T
    w = np.asarray(pc.eigh(pc.matrix((S + S.T) / 2), k=4)[0])
    np.testing.assert_allclose(w, [5, 5, -5, -5])
    assert list(np.sign(w)) == [1, 1, -1, -1]


def test_top_k_findings_of_the_independent_tester():
    """The independent tester of the top-k eigen functions (2026-12-11): a dense iD = 1j * K (not a
    closure) refused although the message described it as accepted; k = 1 on a symmetric +-l pair
    returned -l (the solver cut the near-tie before the documented order applied); tol >= 1
    accepted, returning values that were not eigenvalues."""
    rng = np.random.default_rng(3)
    K = rng.standard_normal((80, 80))
    K = K - K.T
    ref = np.asarray(pc.eigvalsh(1j * pc.antisymmetric(K), k=4))
    for M in (pc.matrix(1j * K), 1j * pc.matrix(K), pc.hermitian(1j * K)):
        np.testing.assert_allclose(np.asarray(pc.eigvalsh(M, k=4)), ref, rtol=1e-9)
    S = K @ K.T
    np.testing.assert_allclose(np.asarray(pc.eigvalsh(pc.matrix(S.astype(complex)), k=3)),
                               np.asarray(pc.eigvalsh(pc.matrix(S), k=3)), rtol=1e-9)
    with pytest.raises(TypeError, match="all real or all imaginary"):
        pc.eigvalsh(pc.matrix(S + 1j * K), k=3)
    B = rng.standard_normal((20, 20))
    A = np.block([[0 * B, B], [B.T, 0 * B]])  # eigenvalues in exact +-l pairs, equal to rounding
    assert np.asarray(pc.eigvalsh(pc.matrix(A), k=1))[0] > 0
    for tol in (1.0, 10.0, 0.0):
        with pytest.raises(ValueError, match="tol"):
            pc.eigvalsh(pc.matrix(S), k=3, tol=tol)


@pytest.mark.timed
def test_top_k_of_an_in_ram_matrix_is_never_much_slower_than_every_eigenpair():
    """k of about n / 20 or more on a stored matrix was 10-90x slower than the full solve (n = 1500,
    k = 400: 7.1 s against 0.56) and ignored Ctrl-C until it ended. Such k now take the dense
    solve; an iterative solve stops at Ctrl-C between its steps."""
    import _thread
    import threading

    X = np.random.default_rng(0).standard_normal((1500, 1500))
    S = pc.matrix(X + X.T)
    t = time.perf_counter()
    pc.eigvalsh(S)
    full = time.perf_counter() - t
    t = time.perf_counter()
    pc.eigvalsh(S, k=400)
    assert time.perf_counter() - t < 3 * full + 0.5
    Y = np.random.default_rng(1).standard_normal((3000, 3000))
    T = pc.matrix(Y + Y.T)
    threading.Timer(0.3, _thread.interrupt_main).start()
    t = time.perf_counter()
    with pytest.raises(KeyboardInterrupt):
        for _ in range(20):
            pc.eigvalsh(T, k=15, tol=1e-12)
    assert time.perf_counter() - t < 2.5


@pytest.mark.timed
def test_loading_a_causal_set_does_not_scan_its_matrix_element_by_element(tmp_path):
    """The maintainer (Windows notes, 2026-12-11): loading a causal set of 100,000 elements took
    67 s (sprinkling it 1.6 s, loading its bare matrix 0.2 s). The causal-set constructor's input
    check (added with pc.causet(C) the same day) read the bit matrix element by element (5 s at
    n = 30,000); a strictly upper bit-packed causal matrix needs no scan (n reads at most, for a
    stored diagonal)."""
    c = pc.causet(30000, seed=2)
    t = time.perf_counter()
    assert pc._native._causal_input_check(c.C) == (False, False)
    assert time.perf_counter() - t < 0.05
    path = tmp_path / "c.pycauset"
    pc.save(c, path)
    t = time.perf_counter()
    loaded = pc.load(path, verify=False)
    assert time.perf_counter() - t < 1.0
    assert loaded.n == 30000 and np.array_equal(np.asarray(loaded.C[:40, :40]), np.asarray(c.C[:40, :40]))
    # The check's answers where it matters: a diagonal, a transposed (lower) matrix.
    T = pc.causal_matrix(np.triu(np.ones((5, 5), bool), 1))
    assert pc._native._causal_input_check(T) == (False, False)
    assert pc._native._causal_input_check(T.T)[1]
    with pytest.raises(ValueError, match="below the diagonal"):
        pc.causet(T.T)


@pytest.mark.timed
@requires_lazy  # (eager, C @ C is computed before the Ctrl-C is set: the save alone can be quick)
def test_ctrl_c_stops_a_path_count_product_between_rows(tmp_path):
    """The maintainer (Windows notes, 2026-12-11): Ctrl-C during a save of a lazy C @ C at
    n = 100,000 took 30+ s to act. The path-count kernel split the rows in 256 fixed chunks and
    stopped only between them (a chunk: ~30 s of one thread there); it checks the operation's
    stop flag every row now (core::stop_flag)."""
    import _thread
    import threading

    c = pc.causet(20000, seed=1)
    A = c.C @ c.C  # lazy: computed by the save
    timer = threading.Timer(0.5, _thread.interrupt_main)
    timer.start()
    t = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt):
            pc.save(A, tmp_path / "cc.pycauset")
    finally:
        timer.cancel()
        timer.join()
    assert time.perf_counter() - t < 1.5


@pytest.mark.timed
@requires_lazy  # (eager, C @ C is a plain product before the save: no "computing a lazy result")
def test_the_progress_line_names_the_phase_and_never_goes_back(tmp_path, capsys):
    """The maintainer (Windows notes, 2026-12-11): saving a lazy C @ C showed "saving" while it
    computed the product, the bar jumped (each engine call of the save drew its own 0-100% under
    one name), no estimate showed for a minute without saying why, and after Ctrl-C the bar kept
    ticking below the "stopping" notice. Each phase is named now (core::OperationPhase), the
    fraction never goes back within one, "estimating time left..." stands in until an estimate
    exists, and nothing is drawn after Ctrl-C."""
    import re

    native = pc._native
    native._set_progress_after(0.0)
    native._set_watch_from_elements(0.0)
    try:
        c = pc.causet(16000, seed=1)  # each phase long enough to be drawn (the printer redraws every 0.4 s)
        capsys.readouterr()
        pc.save(c.C @ c.C, tmp_path / "cc.pycauset")
        err = capsys.readouterr().err
        pc.load(tmp_path / "cc.pycauset")
        err_load = capsys.readouterr().err
    finally:
        native._set_progress_after(5.0)
        native._set_watch_from_elements(262144.0)
    lines = [ln for ln in err.split("\r") if ln.startswith("pycauset ")]
    labels = {re.match(r"pycauset (.*?)\s+\[", ln).group(1) for ln in lines}
    # (The writing phase is drawn when it lasts past the printer's 0.4 s redraw; here it is short.)
    assert "save: computing a lazy result" in labels and all(lb.startswith("save: ") for lb in labels), labels
    assert err_load == "" or "checking the checksum" in err_load  # the checksum is off by default: empty
    for label in labels:
        shares = [int(m) for ln in lines if ln.startswith(f"pycauset {label} ")
                  for m in re.findall(r"\]\s+(\d+)%", ln)]
        assert shares == sorted(shares), (label, shares)
    assert all(("left" in ln) or ("unknown" in ln) for ln in lines)  # an estimate, or says why not


def test_sizes_and_counts_take_whole_number_floats():
    """The maintainer (Windows notes, 2026-12-11): `pc.causet(1e3)` was refused (1e3 is a float).
    A float that holds a whole number is a size or count wherever one is taken: the causal set's
    n, shapes, the causal-matrix size, a spacetime's dimension, the synthetic orders, the eigen
    functions' k and m, thread counts, byte limits, and the native constructors. 2.8, nan, inf and
    bool still raise TypeError."""
    assert pc.causet(1e3, seed=1).n == 1000 and pc.causet(100.0).n == 100
    assert pc.zeros(3.0).shape == (3,) and pc.zeros((2.0, np.float32(3))).shape == (2, 3)
    assert pc.causal_matrix(4.0, populate=False).shape == (4, 4)
    assert pc.spacetime.MinkowskiDiamond(4.0).dimension() == 4 and pc.synthetic.chain(5.0).n == 5
    S = pc.matrix(np.diag([3.0, 2.0, 1.0]))
    assert list(pc.eigvalsh(S, k=2.0)) == [3.0, 2.0]
    assert pc.DenseMatrix(2.0, 3.0).shape == (2, 3) and pc.TriangularMatrix(4.0).shape == (4, 4)
    assert pc.DenseVector(np.float64(5)).shape == (5,)
    for bad in (2.8, 100.0001, float("nan"), float("inf"), True):
        with pytest.raises(TypeError):
            pc.causet(bad)
        with pytest.raises(TypeError):
            pc.DenseMatrix(bad, 2)
    with pytest.raises(TypeError):
        pc.zeros(2.5)


def test_the_link_matrix_is_c_dot_l():
    """The maintainer (Windows notes, 2026-12-11): `c.C` is the causal matrix, and there was no
    `c.L` for the link matrix (`c.links()` only)."""
    c = pc.causet(300, seed=4)
    np.testing.assert_array_equal(np.asarray(c.L), np.asarray(c.links()))
    assert type(c.L).__name__ == "TriangularMatrix" and c.L.dtype == "bool"


def test_a_dense_lapack_call_that_cannot_fit_in_ram_is_refused_up_front():
    """R1 (the maintainer, 2026-12-11): a full eigendecomposition, and every other dense LAPACK
    call (they copy the whole matrix into RAM with their workspace), that cannot fit in the free
    RAM above the memory reserve raises MemoryError up front, naming the call and the sizes, and
    for the eigen functions pointing to k (out of core); it swapped the machine instead."""
    import psutil

    a = pc.matrix(np.random.default_rng(0).standard_normal((2000, 2000)))
    previous = pc.get_memory_reserve()
    # Nothing left above it, whatever other processes free meanwhile (with "available - 20 MB"
    # the parallel suite's other processes freed more and a 35 MB solve fitted).
    pc.set_memory_reserve(int(psutil.virtual_memory().total))
    try:
        with pytest.raises(MemoryError, match="With k") as info:
            pc.eigvalsh(a)
        assert str(info.value).startswith("eigenvalues:") and "MB of RAM" in str(info.value)
        for f in (pc.inv, pc.det, pc.svd, pc.qr):
            with pytest.raises(MemoryError, match="refused rather than swap"):
                f(a)
    finally:
        pc.set_memory_reserve(previous)
    assert pc.eigvalsh(a).shape == (2000,)  # with the reserve back


def test_comparison_and_bitwise_broadcast_errors_name_both_shapes():
    """VERIFY 446 (the comparison wording): comparisons said "(cols 4 vs 5)" and bitwise ops
    "(bitwise ops: shapes 4 vs 5)" where + - * / give NumPy's "with shapes (3,4) and (3,5)"."""
    A, B = pc.matrix(np.ones((3, 4))), pc.matrix(np.ones((3, 5)))
    for f in (lambda: A < B, lambda: A == B):
        with pytest.raises(ValueError, match=r"broadcast together with shapes \(3,4\) and \(3,5\)"):
            f()
    Ab, Bb = pc.matrix(np.ones((3, 4), bool)), pc.matrix(np.ones((3, 5), bool))
    with pytest.raises(ValueError, match=r"broadcast together with shapes \(3,4\) and \(3,5\)"):
        Ab & Bb


@pytest.mark.timed
def test_solve_and_inv_keep_pace_with_numpy_at_large_n():
    """solve and inv ran 3.2x NumPy at n = 9,000 (34 s against 10.5; 1.6x at 6,000): the
    triangular solves after the LU ran in panels of 256 right-hand sides for Ctrl-C, and
    OpenBLAS's right-sided ?trsm divides its work over those rows (27 GFLOP/s against 200 on
    all of them). Now block substitution along the triangle (?gemm updates): 0.8x NumPy, with
    Ctrl-C still seen within about half a second."""
    import time

    n = 5000
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n))
    A = pc.matrix(a)
    pc.inv(pc.matrix(a[:500, :500]))  # warm the threads
    t = time.perf_counter()
    X = pc.inv(A)
    ours = time.perf_counter() - t
    t = time.perf_counter()
    ref = np.linalg.inv(a)
    theirs = time.perf_counter() - t
    assert np.abs(np.asarray(X) - ref).max() <= 1e-9 * np.abs(ref).max()
    assert ours < 1.3 * theirs, (ours, theirs)


def test_pauli_jordan_refuses_a_density_for_a_2d_set():
    """The second top-k tester's F5: pc.pauli_jordan(c2d, density=5.0) ignored the density
    silently (the 2D iD = (i/2)(C - C^T) has none); a 2D set's own density is not used either."""
    c = pc.causet(200, seed=1)
    with pytest.raises(ValueError, match="density applies to d = 4"):
        pc.pauli_jordan(c, density=5.0)
    np.testing.assert_allclose(np.asarray(pc.pauli_jordan(c)), np.asarray(c.pauli_jordan()))


@pytest.mark.parametrize("diag", [[np.inf, 0.0], [0.0, np.inf], [-np.inf, 0.0, 2.0], [complex(np.inf, 0), 0j]])
def test_det_of_an_inf_and_a_zero_pivot_is_zero(diag):
    """An exact zero pivot makes the determinant 0 wherever it sits, as NumPy (LAPACK info > 0);
    the product of the pivots alone gives inf * 0 = nan."""
    a = np.diag(np.array(diag))
    assert np.linalg.det(a) == 0
    for m in (pc.matrix(a), pc.matrix(np.triu(a))):
        assert pc.det(m) == 0
        assert pc.slogdet(m)[1] == -np.inf


def test_det_with_a_nan_pivot_stays_nan():
    assert np.isnan(pc.det(pc.matrix(np.diag([np.nan, 0.0]))))


def test_unitvector_takes_sizes_and_indices_like_its_siblings():
    """A whole float is a size and bool is not (as DenseVector); a float index is a clean
    TypeError, not pybind's signature dump."""
    assert pc.UnitVector(1e1, 2).shape == (10,)
    with pytest.raises(TypeError, match="a size must be an integer"):
        pc.UnitVector(True, 0)
    with pytest.raises(TypeError, match="an index must be an integer"):
        pc.UnitVector(3, 1.0)


def test_set_backing_dir_onto_a_file_leaves_the_old_root(tmp_path):
    """The directory is created before the engine switches to it: a failure leaves both the
    engine and the Python side on the old root."""
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    old = pc._storage_root()
    with pytest.raises(OSError):
        pc.set_backing_dir(str(blocker / "sub"))
    assert pc._storage_root() == old
    m = pc.zeros((4, 4), storage="disk")
    assert m.shape == (4, 4)


def test_a_transitivity_violation_is_reported_without_exporting_the_matrix():
    M = np.zeros((50, 50), dtype=bool)
    M[40, 41] = M[41, 42] = True  # 40 -> 41 -> 42 without 40 -> 42
    pc.set_export_max_bytes(100)  # below the 2,500 bytes of the whole matrix
    try:
        with pytest.raises(ValueError, match="not transitive"):
            pc.causet(M)
    finally:
        pc.set_export_max_bytes(None)


def test_a_causal_set_spacetime_must_be_a_region_from_pycauset_spacetime():
    class Duck:
        def volume(self):
            return 1.0

        def dimension(self):
            return 2

    with pytest.raises(TypeError, match="pycauset.spacetime"):
        pc.CausalSet(n=5, spacetime=Duck())
    with pytest.raises(TypeError, match="not the class"):
        pc.CausalSet(n=5, spacetime=pc.spacetime.MinkowskiDiamond)


def test_windows_of_structured_classes_read_like_numpy():
    """The row and diagonal readers read every class (windows of structured ones through the
    accessor): no caller writes them out first. A window of a diagonal or triangle need not be
    one, so det and inv do not take its diagonal."""
    rng = np.random.default_rng(0)
    n = 9
    for A in [np.diag(rng.random(n) + 1), np.triu(rng.random((n, n)) + 1), (lambda a: a + a.T)(rng.random((n, n))),
              np.triu(rng.integers(-5, 5, (n, n))).astype(np.int8)]:
        M = pc.matrix(A)
        for r0, r1, c0, c1 in [(0, 4, 1, 5), (2, 7, 2, 7), (1, 8, 0, 6)]:
            W, w = M[r0:r1, c0:c1], A[r0:r1, c0:c1]
            x = rng.random(c1 - c0)
            assert np.array_equal(np.asarray(W), w)
            assert np.array_equal(np.asarray(W.diagonal()), np.diagonal(w))
            assert np.isclose(pc.trace(W), np.trace(w)) and np.isclose(pc.sum(W), w.sum())
            assert np.allclose(np.asarray(W @ pc.vector(x)), w @ x)
            assert np.array_equal(np.asarray(W + 1), w + 1)
            if r1 - r0 == c1 - c0 and A.dtype != np.int8:
                assert np.isclose(pc.det(W), np.linalg.det(w))
                if abs(np.linalg.det(w)) > 1e-9:
                    assert np.allclose(np.asarray(pc.inv(W)), np.linalg.inv(w))


@pytest.mark.parametrize("dt", [np.complex64, np.complex128])
@pytest.mark.parametrize("structure", ["dense", "triangular", "antisymmetric", "diagonal"])
def test_a_new_factor_folds_into_a_complex_view_only_where_the_fold_is_exact(dt, structure):
    # Issue #100 (1): (M * 2) * 0.5 of a complex M holding -inf + 0j folded the factors into one
    # (x1.0) and read -inf + 0j. NumPy multiplies twice, each real factor as k + 0j: (-inf + 0j) * 2
    # is -inf + nan j, then * 0.5 nan + nan j. A fold is exact only where every value the view can
    # hold gives the same value both ways; otherwise the view is written out and the new factor
    # applied to its values. Finite values with a non-finite factor too: 1j * inf as one factor is
    # nan + inf j, so ((M * 1j) * inf) read nan + nan j everywhere.
    a = np.array([[-np.inf + 0j, 1 + 2j, 3 - 1j], [0, np.inf + 1j, 2j], [0, 0, np.nan + 1j]], dtype=dt)
    finite = np.array([[1 + 1j, 2 - 1j, 0.5j], [0, 3, 1 - 2j], [0, 0, -2 + 1j]], dtype=dt)
    shape = {"dense": lambda x: x, "triangular": np.triu, "diagonal": lambda x: np.diag(np.diag(x)),
             "antisymmetric": lambda x: np.triu(x, 1) - np.triu(x, 1).T}[structure]
    with np.errstate(all="ignore"):
        # (Not the factors 1 and -1: x * 1 is x and x * -1 is -x here, documented.)
        nonfinite = (np.inf, -np.inf, complex(np.inf, 1), complex(1, np.inf), np.nan)
        for values, f0s, ks in ((a, (2, -2, 2.5, 1j), (0.5, 2, -0.5, 0.4, 1j)),
                                (finite, (2, -2, 1j), nonfinite)):
            x = shape(values)
            M = pc.matrix(x) if structure == "dense" else pc._native._pack_as(pc.matrix(x), structure, True)
            # (A structural zero times anything is 0: ViewValue.hpp's structural_zero.)
            structural = {"dense": np.zeros((3, 3), bool), "triangular": np.tri(3, k=-1, dtype=bool),
                          "diagonal": ~np.eye(3, dtype=bool), "antisymmetric": np.eye(3, dtype=bool)}[structure]
            for f0 in f0s:
                for k in ks:
                    want = np.where(structural, 0, (x * dt(f0)) * dt(k))
                    np.testing.assert_array_equal(to_np((M * f0) * k), want, err_msg=f"({structure} * {f0}) * {k}")


def test_a_transposed_window_of_bits_materializes_and_copies():
    """materialize / copy of a window or transpose of bits stays bool. (convert sent a structured
    bool window kept in its class to the scalar kernel, which has no bool result and raised; bool
    windows are copies today, so that branch is gone and such a window is written out as bits.)"""
    c = pc.causal_matrix(12, populate=True, seed=5)
    C = to_np(c).astype(bool)
    d = pc.matrix(np.diag(np.arange(6) % 2).astype(bool))
    D = to_np(d).astype(bool)
    for m, ref in [(c[0:3, 0:3].T, C[0:3, 0:3].T), (c[2:9, 1:5], C[2:9, 1:5]), (c[1:6, 1:6].T, C[1:6, 1:6].T),
                   (c.T, C.T), (d[1:4, 0:5].T, D[1:4, 0:5].T)]:
        for got in (pc.materialize(m), m.copy()):
            assert str(got.dtype) == "bool"
            assert np.array_equal(to_np(got).astype(bool), ref)


@pytest.mark.parametrize("dtype", ["float16", "float32", "complex64", "complex128"])
def test_a_scaled_unit_vectors_element_is_its_exported_value(dtype):
    """u[k] of a scaled unit vector is the value its export holds. (The active element was read
    by a dtype switch that sent every float dtype through float64: a float32 u * 0.1 read 0.1,
    not float32(0.1); it now reads through the view rule of its own dtype.)"""
    u = pc.UnitVector(5, 2, dtype=dtype) * 0.1
    assert complex(u[2]) == complex(np.asarray(u)[2])
