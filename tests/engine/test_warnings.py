"""PyCauset's warnings: what triggers each one, its category, and that it never changes a result.

Policy (CLAUDE.md): guesses may warn, never decide. Each test also checks the value, so a
warning path that altered the answer would fail here. Moved from the old suite
(test_float_underpromotion_warning, test_integer_matmul_overflow[_risk_warning]).
"""
from __future__ import annotations

import os
import subprocess
import sys
import warnings

import pycauset as pc

import numpy as np
import pytest


def _caught(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, w


def _of(w, category, text):
    return [x for x in w if issubclass(x.category, category) and text in str(x.message)]


def test_float_underpromotion_warns_every_call_and_returns_float32():
    a = pc.matrix(np.diag([1.0, 1.0]).astype(np.float32))
    b = pc.matrix(np.diag([2.0, 3.0]))
    (c1, c2), w = _caught(lambda: (a @ b, a @ b))
    # Python's warnings filter owns deduplication: under "always" every call warns.
    assert len(_of(w, pc.PyCausetDTypeWarning, "float32 with float64 gives float32")) == 2
    for c in (c1, c2):
        assert c.dtype == "float32"  # F-034: within-float under-promotion
        np.testing.assert_array_equal(np.asarray(c), np.diag([2.0, 3.0]).astype(np.float32))


def test_engine_warnings_point_at_the_users_line():
    """A warning the bindings issue (C++) names the caller's file and line, through a public function
    (wrapped by the operation-name layer) as through an operator."""
    import warnings

    a = pc.matrix(np.diag([1.0, 1.0]).astype(np.float32))
    b = pc.matrix(np.diag([2.0, 3.0]))
    for call in (lambda: a @ b, lambda: pc.matmul(a, b)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            call()
        hits = _of(w, pc.PyCausetDTypeWarning, "float32 with float64")
        assert hits and all(x.filename == __file__ for x in hits), [x.filename for x in hits]


def test_bit_arithmetic_counts_without_a_warning():
    # The maintainer (2026-12-08): the warning that bits are counted fired on every Pauli-Jordan
    # expression 0.5j * (C - C.T) and on C @ C, and helped no one (NumPy's bool - bool raises).
    a = pc.matrix(np.ones((2, 2), dtype=bool))
    out, w = _caught(lambda: a + a)
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(20, seed=1).C
    _, w2 = _caught(lambda: (0.5j * (C - C.T), C @ C, pc.vector(np.ones(3, bool)) + pc.vector(np.ones(3, bool)),
                             pc.matrix_power(C, 3)))
    assert not _of(w + w2, pc.PyCausetDTypeWarning, "")
    assert out.dtype == "int8"  # bool + bool is in [0, 2]
    np.testing.assert_array_equal(np.asarray(out), np.full((2, 2), 2))


def test_integer_matmul_has_no_overflow_estimate():
    # The sampled int32 overflow estimate is gone: the value bounds decide the dtype
    # exactly (n * v * v does not fit int32, so the product is int64), nothing can wrap.
    n, v = 256, 46340
    x = np.zeros((n, n), dtype=np.int32)
    x[0, 0] = v
    a = pc.matrix(x)
    c, w = _caught(lambda: a @ a)
    assert not _of(w, pc.PyCausetOverflowRiskWarning, "")
    assert c.dtype == "int64" and c[0, 0] == v * v


def test_integer_matmul_overflow_raises():
    x = np.zeros((2, 2), dtype=np.int32)
    x[0, 0] = 2**31 - 1
    y = np.zeros((2, 2), dtype=np.int32)
    y[0, 0] = 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pc.matrix(x) @ pc.matrix(y)  # past int32: int64 (value bounds; it raised, F-055)
    assert r.dtype == "int64" and r[0, 0] == 2 * (2**31 - 1)
    with pytest.raises(OverflowError):  # past 64 bits
        pc.matrix(np.full((2, 2), 2**40, np.int64)) @ pc.matrix(np.full((2, 2), 2**40, np.int64))


@pytest.mark.parametrize("first", ["numpy", "pycauset"])
def test_numpy_imported_first_imports_under_warnings_as_errors_and_spins_as_briefly(first):
    """Review 3.8 C-13: an import-time warning for NumPy imported first broke `-W error`. R2 1e:
    NumPy's OpenBLAS, loaded first, read no OPENBLAS_THREAD_TIMEOUT and its threads spun ~0.1 s
    after each NumPy call, slowing PyCauset's calls next to them 1.5-4x. When the engine loads,
    every OpenBLAS in the process gets the timeout pycauset sets (2^18 cycles), in either order
    (compute/cpu/BlasSpin.cpp; Linux: the Windows server does not spin)."""
    other = "pycauset" if first == "numpy" else "numpy"
    code = f"import {first}; import {other}; print(sorted(pycauset._native._blas_info()['spin'].values()))"
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_THREAD_TIMEOUT"}
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(pc.__file__)))
    r = subprocess.run(
        [sys.executable, "-W", "error", "-c", code], capture_output=True, text=True, env=env, timeout=120
    )
    assert r.returncode == 0, r.stderr
    if sys.platform.startswith("linux"):
        assert r.stdout.strip() == str([1 << 18, 1 << 18]), r.stdout  # NumPy's OpenBLAS and ours


@pytest.mark.parametrize("make", [
    lambda: pc.causal_matrix(np.zeros((3, 3), dtype=bool)),
    lambda: pc.TriangularMatrix(3, dtype="float64", has_diagonal=True),
])
def test_writing_outside_the_stored_triangle_raises(make):
    m = make()
    with pytest.raises(ValueError):
        m[2, 0] = 1


def test_the_engine_never_prints():
    """Information reaches the user as a warning, an exception, the IO trace or debug_mode,
    never as stdout / stderr from C++ (streamed matmuls and file-backed allocations used to
    print)."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    offenders = [
        f"{p.relative_to(root)}:{i}"
        for d in ("src", "include") for p in sorted((root / d).rglob("*.[ch]pp"))
        for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1)
        if re.search(r"std::(cout|cerr)|\bprintf\(", line) and not line.lstrip().startswith("//")
    ]
    assert not offenders, offenders


@pytest.mark.parametrize("da, db", [("float32", "float64"), ("complex64", "complex128"), ("complex64", "float64")])
def test_every_narrower_float_result_warns(da, db):
    """3.3 C-6: only float32 with float64 warned; complex mixes were silent."""
    a, b = pc.matrix(np.ones((2, 2), dtype=da)), pc.matrix(np.ones((2, 2), dtype=db))
    for op in (lambda: a + b, lambda: a @ b):
        _, w = _caught(op)
        assert _of(w, pc.PyCausetDTypeWarning, "NumPy would widen")


@pytest.mark.parametrize("da, db", [("float16", "float32"), ("float16", "float64"), ("float16", "complex64"),
                                    ("float16", "complex128")])
def test_half_precision_widens_as_numpy_and_says_nothing(da, db):
    """Maintainer, 2026-12-05: float16 with a wider float is the wider one (it was float16, three
    digits and inf from 65,504); nothing narrows, so nothing to warn about."""
    big = np.full((2, 2), 70000.0, dtype=db)
    a, b = pc.matrix(np.ones((2, 2), dtype=da)), pc.matrix(big)
    for op, want in ((lambda: a + b, np.ones((2, 2), da) + big), (lambda: a @ b, np.ones((2, 2), da) @ big)):
        out, w = _caught(op)
        assert str(np.asarray(out).dtype) == str(want.dtype)
        np.testing.assert_array_equal(np.asarray(out), want)
        assert not _of(w, pc.PyCausetDTypeWarning, "NumPy would widen")


def test_same_width_and_widening_results_do_not_warn():
    a, b = pc.matrix(np.ones((2, 2), dtype="float32")), pc.matrix(np.ones((2, 2), dtype="complex64"))
    _, w = _caught(lambda: a + b)
    assert not _of(w, pc.PyCausetDTypeWarning, "NumPy would widen")


def test_a_wider_numpy_scalar_warns():
    """DType System §9: a NumPy scalar never widens a float matrix; say so."""
    m = pc.matrix(np.ones((2, 2), dtype=np.float32))
    out, w = _caught(lambda: m + np.float64(1))
    assert out.dtype == "float32" and _of(w, pc.PyCausetDTypeWarning, "NumPy would widen")
    _, w = _caught(lambda: m + 1.0)  # Python floats are weak: nothing to say
    assert not _of(w, pc.PyCausetDTypeWarning, "NumPy would widen")
