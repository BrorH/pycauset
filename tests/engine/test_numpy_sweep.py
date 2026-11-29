"""Random compositions against NumPy (review session 10). The atlas checks each operation on
every dtype x structure x view; this checks chains of them: expressions of depth 1-3 over an
int32, a float triangular, a float symmetric, an int32 diagonal and a complex matrix, with scalar
factors, divisions, transposes, negation, identity shifts, conjugation, windows (including
stepped ones) and the four binary operators, including two views of one result (`x op f(x)`).
Same values and dtype as NumPy, or both raise. (The causal matrix is left out: bool + bool counts
in PyCauset, F-013, where NumPy computes a logical or.)"""

from __future__ import annotations

import random
import warnings

import pycauset as pc

import numpy as np
import pytest

native = pc._native
B = np.triu(np.arange(1, 26).reshape(5, 5) % 3 + 1)


def _np_sources():
    return {"A": (np.arange(25).reshape(5, 5) % 4 - 1).astype(np.int32), "T": B.astype(float),
            "S": (B + B.T).astype(float), "D": np.diag(np.diag(B)).astype(np.int32),
            "Z": (np.arange(25).reshape(5, 5) % 3 + 1j).astype(np.complex128)}


def _pc_sources():
    return {"A": pc.matrix(np.arange(25).reshape(5, 5) % 4 - 1, dtype="int32"),
            "T": native._pack_as(pc.matrix(B.astype(float)), "triangular", True),
            "S": native._pack_as(pc.matrix((B + B.T).astype(float)), "symmetric"),
            "D": pc.diagonal(pc.matrix(B, dtype="int32")),
            "Z": pc.matrix(np.arange(25).reshape(5, 5) % 3 + 1j, dtype="complex_float64")}


def _eye(lib, x):
    return pc.IdentityMatrix(x.shape[0]) if lib == "pc" else np.eye(x.shape[0])


UNARY = [("2*", lambda x, L: 2 * x), ("0.5*", lambda x, L: 0.5 * x), ("/3", lambda x, L: x / 3),
         (".T", lambda x, L: x.T), ("-", lambda x, L: -x), ("+I", lambda x, L: x + _eye(L, x)),
         ("I-", lambda x, L: _eye(L, x) - x), ("conj", lambda x, L: x.conj()), ("*-1.5", lambda x, L: x * -1.5),
         ("+1", lambda x, L: x + 1), ("[1:4,1:4]", lambda x, L: x[1:4, 1:4]), ("[::2,::2]", lambda x, L: x[::2, ::2]),
         ("[1:,:-1]", lambda x, L: x[1:, :-1])]
BINARY = [("+", lambda x, y: x + y), ("-", lambda x, y: x - y), ("*", lambda x, y: x * y), ("@", lambda x, y: x @ y)]


def _expression(rng, depth):
    if depth == 0:
        k = rng.choice("ATSDZ")
        return (lambda s, L: s[k]), k
    if rng.random() < 0.5:
        f, name = _expression(rng, depth - 1)
        uname, u = rng.choice(UNARY)
        return (lambda s, L: u(f(s, L), L)), f"{uname}({name})"
    f, name = _expression(rng, depth - 1)
    bname, b = rng.choice(BINARY)
    if rng.random() < 0.5:  # two views of one result
        uname, u = rng.choice(UNARY)

        def shared(s, L):
            x = f(s, L)
            return b(x, u(x, L))
        return shared, f"x={name}: x {bname} {uname}(x)"
    g, name2 = _expression(rng, depth - 1)
    return (lambda s, L: b(f(s, L), g(s, L))), f"({name}) {bname} ({name2})"


def _sweep(seed, count):
    rng = random.Random(seed)
    bad = []
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for _ in range(count):
            f, name = _expression(rng, rng.choice([1, 2, 3]))
            try:
                want = np.asarray(f(_np_sources(), "np"))
            except Exception as e:
                want = e
            try:
                got = np.asarray(pc.to_numpy(f(_pc_sources(), "pc"), allow_huge=True))
            except Exception as e:
                got = e
            if isinstance(want, Exception) or isinstance(got, Exception):
                if isinstance(want, Exception) != isinstance(got, Exception):
                    bad.append((name, repr(want)[:60], repr(got)[:60]))
            elif got.dtype != want.dtype or got.shape != want.shape or not np.allclose(
                    got, want, rtol=1e-9, atol=1e-9, equal_nan=True):
                bad.append((name, str(want.dtype), str(got.dtype)))
    return bad


@pytest.mark.parametrize("seed", [5, 9, 13])
def test_random_compositions_match_numpy(seed):
    bad = _sweep(seed, 1500)
    assert not bad, bad[:10]


def test_random_compositions_match_numpy_file_backed():
    previous = pc.get_memory_threshold()
    pc.set_memory_threshold(64)  # every 5 x 5 result in a file (force_disk's 1 KiB is above them)
    try:
        assert pc.matrix(np.ones((5, 5))).backing_file != ":memory:"
        bad = _sweep(17, 600)
    finally:
        pc.set_memory_threshold(previous if previous is not None else 8 * 1024**3)
    assert not bad, bad[:10]
