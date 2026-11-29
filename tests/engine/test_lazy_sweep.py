"""The lazy contract on random expressions (review session 10). Expressions of depth 1-3 over a
causal, an int32, a float triangular, a float symmetric, an int32 diagonal and a complex matrix,
with scalar factors, divisions, transposes, negation, identity shifts, conjugation and the four
binary operators, including two views of one result (`x op f(x)`). Each is evaluated lazily and
eagerly (`_set_lazy(False)`): same class, dtype and values, or the same exception. The sweep found
two-view expressions of lazy-only views whose class differed (`(2 * A) + (2 * A).T`) and an
integer view with a conjugation flag that went dense; both are fixed and the seeds are fixed."""

from __future__ import annotations

import random
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import requires_lazy

native = pc._native
N = 5
B = np.triu(np.arange(1, 26).reshape(5, 5) % 3 + 1)


def _sources():
    return {
        "C": pc.causal_matrix(np.triu(np.arange(25).reshape(5, 5) % 3 == 0, 1)),
        "A": pc.matrix(np.arange(25).reshape(5, 5) % 4 - 1, dtype="int32"),
        "T": native._pack_as(pc.matrix(B.astype(float)), "triangular", True),
        "S": native._pack_as(pc.matrix((B + B.T).astype(float)), "symmetric"),
        "D": pc.diag(pc.diagonal(pc.matrix(B, dtype="int32"))),
        "Z": pc.matrix(np.arange(25).reshape(5, 5) % 3 + 1j, dtype="complex_float64"),
    }


UNARY = [("2*", lambda x: 2 * x), ("0.5*", lambda x: 0.5 * x), ("/3", lambda x: x / 3), (".T", lambda x: x.T),
         ("-", lambda x: -x), ("+I", lambda x: x + pc.IdentityMatrix(N)), ("I-", lambda x: pc.IdentityMatrix(N) - x),
         ("conj", lambda x: x.conj()), ("*-1.5", lambda x: x * -1.5), ("+1", lambda x: x + 1),
         ("!=0", lambda x: x != 0), (">1", lambda x: x > 1), ("==0", lambda x: x == 0)]
BINARY = [("+", lambda x, y: x + y), ("-", lambda x, y: x - y), ("*", lambda x, y: x * y), ("@", lambda x, y: x @ y),
          ("&", lambda x, y: x & y), ("|", lambda x, y: x | y), ("^", lambda x, y: x ^ y),
          ("!=", lambda x, y: x != y), ("<", lambda x, y: x < y)]


def _expression(rng, depth):
    if depth == 0:
        k = rng.choice("CATSDZ")
        return (lambda s: s[k]), k
    if rng.random() < 0.5:
        f, name = _expression(rng, depth - 1)
        uname, u = rng.choice(UNARY)
        return (lambda s: u(f(s))), f"{uname}({name})"
    f, name = _expression(rng, depth - 1)
    bname, b = rng.choice(BINARY)
    if rng.random() < 0.5:  # two views of one result
        uname, u = rng.choice(UNARY)

        def shared(s):
            x = f(s)
            return b(x, u(x))
        return shared, f"x={name}: x {bname} {uname}(x)"
    g, name2 = _expression(rng, depth - 1)
    return (lambda s: b(f(s), g(s))), f"({name}) {bname} ({name2})"


def _evaluate(f, lazy):
    previous = native._get_lazy()
    native._set_lazy(lazy)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = f(_sources())
            return type(r).__name__, str(r.dtype), np.asarray(pc.to_numpy(r, allow_huge=True))
    except Exception as e:  # the same exception in both modes is part of the contract
        return "raises", type(e).__name__, None
    finally:
        native._set_lazy(previous)


@requires_lazy
@pytest.mark.parametrize("seed", [1, 3, 7, 11])
def test_random_expressions_are_the_same_lazy_and_eager(seed):
    rng = random.Random(seed)
    bad = []
    for _ in range(1000):
        f, name = _expression(rng, rng.choice([1, 2, 3]))
        lazy, eager = _evaluate(f, True), _evaluate(f, False)
        same = lazy[:2] == eager[:2] and (
            (lazy[2] is None and eager[2] is None)
            or (lazy[2] is not None and eager[2] is not None and lazy[2].shape == eager[2].shape
                and np.allclose(lazy[2], eager[2], equal_nan=True, rtol=1e-12, atol=1e-12)))
        if not same:
            bad.append((name, lazy[:2], eager[:2]))
    assert not bad, bad[:10]
