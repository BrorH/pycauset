"""Differential sweep of the bulk paths against NumPy: random operands
(dense, triangular, symmetric, antisymmetric, diagonal, causal matrices, C +- C.T closures, cast
views, bool symmetric; plain, transposed, scaled, negated) through comparisons, + - *, scalar ops,
extremes, slices and copies; every answer is NumPy's on the exported operands. It found the
transposed bool diagonal whose copy() raised."""
from __future__ import annotations

import operator as o
import warnings

import pycauset as pc

import numpy as np
import pytest

pack = pc._native._pack_as
DT = ["bool", "int8", "int16", "int32", "int64", "uint8", "float32", "float64", "complex128"]
KINDS = ["dense", "tri", "stri", "sym", "anti", "diag", "causal", "cpc", "cmc", "scaled_c", "bsym"]


def values(rng, n, dt):
    if dt == "bool":
        return rng.random((n, n)) < 0.4
    if dt.startswith("u"):
        return rng.integers(0, 50, (n, n)).astype(dt)
    if dt.startswith("int"):
        return rng.integers(-50, 50, (n, n)).astype(dt)
    if dt.startswith("complex"):
        return (rng.integers(-9, 9, (n, n)) + 1j * rng.integers(-9, 9, (n, n))).astype(dt)
    return (rng.integers(-50, 50, (n, n)) + rng.choice([0, 0.5, 0.25], (n, n))).astype(dt)


def causal_operand(rng, n, kind):
    seed = int(rng.integers(0, 1 << 30))
    C = pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=seed).C if n > 1 else pc.causal_matrix(np.zeros((1, 1), bool))
    if kind == "causal":
        return C
    if kind == "cpc":
        return C + C.T
    if kind == "cmc":
        return C - C.T
    if kind == "scaled_c":
        return float(rng.choice([0.5, 2, -3])) * C
    return pc.materialize(C | C.T)


def structured_operand(rng, n, kind, dt):
    a = values(rng, n, dt)
    if kind == "dense":
        return pc.matrix(a)
    if kind in ("tri", "stri"):
        if dt == "bool":
            return pc.causal_matrix(np.triu(a, 1))
        return pack(pc.matrix(np.triu(a, 0 if kind == "tri" else 1)), "triangular", kind == "tri")
    if kind == "sym":
        if dt == "bool":
            return pc.materialize(pc.matrix(a) | pc.matrix(a).T)
        return pack(pc.matrix(np.triu(a) + np.triu(a, 1).T), "symmetric", False)
    if kind == "anti":
        if dt == "bool" or dt.startswith("u"):
            return pc.matrix(a)
        return pack(pc.matrix((np.triu(a, 1) - np.triu(a, 1).T).astype(dt)), "antisymmetric", False)
    return pack(pc.matrix(np.diag(np.diag(a))), "diagonal", False)


def operand(rng, n):
    kind = str(rng.choice(KINDS))
    dt = str(rng.choice(DT))
    if kind in ("causal", "cpc", "cmc", "scaled_c", "bsym"):
        X = causal_operand(rng, n, kind)
    else:
        X = structured_operand(rng, n, kind, dt)
    view = rng.choice(["plain", "T", "scale", "neg"])
    dtype = str(X.dtype)
    if view == "T":
        X = X.T
    elif view == "scale" and dtype != "bool":
        X = X * (2 if "int" in dtype else 1.5)
    elif view == "neg" and dtype != "bool" and not dtype.startswith("uint"):
        X = -X
    return X


def check(name, got, want):
    got, want = np.asarray(got), np.asarray(want)
    if got.shape != want.shape:
        return f"{name}: shape {got.shape} vs {want.shape}"
    if want.dtype.kind in "fc" or got.dtype.kind in "fc":
        ok = np.allclose(got.astype(np.complex128), want.astype(np.complex128), rtol=1e-6, atol=1e-6, equal_nan=True)
    else:
        def as_int(v):
            return v if v.dtype.kind == "b" else v.astype(np.int64)
        ok = np.array_equal(as_int(got), as_int(want))
    return None if ok else f"{name}: values differ"


@pytest.mark.parametrize("seed", range(4))
def test_bulk_paths_agree_with_numpy_on_random_operands(seed):
    warnings.simplefilter("ignore")
    for it in range(40):
        rng = np.random.default_rng(seed * 1000 + it)
        n = int(rng.choice([1, 2, 5, 31, 64, 65, 70]))
        X, Y = operand(rng, n), operand(rng, n)
        x, y = np.asarray(X), np.asarray(Y)
        msgs = []
        for op in (o.eq, o.lt, o.ge):
            m = check(op.__name__, op(X, Y), op(x, y))
            m and msgs.append(m)
        xi = x.astype(np.int64) if x.dtype == bool else x
        yi = y.astype(np.int64) if y.dtype == bool else y
        for op in (o.add, o.sub, o.mul):
            try:
                r = op(X, Y)
            except (TypeError, OverflowError):
                continue
            both_int = xi.dtype.kind in "iu" and yi.dtype.kind in "iu"
            m = check(op.__name__, r, op(xi.astype(np.result_type(xi, yi, np.int64)) if both_int else xi, yi))
            m and msgs.append(m)
        for f, g in ((lambda A: A + 1, lambda a: a + 1), (lambda A: A * 2.5, lambda a: a * 2.5),
                     (lambda A: 3 - A, lambda a: 3 - a)):
            try:
                r = f(X)
            except (TypeError, OverflowError):
                continue
            m = check("scalar", r, g(xi.astype(np.int64) if xi.dtype.kind in "iu" else xi))
            m and msgs.append(m)
        if x.dtype.kind != "c" and x.size:
            assert pc.max(X) == x.max() and pc.min(X) == x.min()
        if n > 2:
            r0, r1 = sorted(rng.integers(0, n, 2))
            c0, c1 = sorted(rng.integers(0, n, 2))
            r1, c1 = r1 + 1, c1 + 1
            for name, got, want in (("slice", X[r0:r1, c0:c1], x[r0:r1, c0:c1]), ("copy", X.copy(), x)):
                m = check(name, got, want)
                m and msgs.append(m)
        assert not msgs, f"iter {it} n={n} {type(X).__name__}/{X.dtype} {type(Y).__name__}/{Y.dtype}: {msgs}"
