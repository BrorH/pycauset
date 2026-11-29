"""The lazy contract (review/features/LAZY.md section 2): a lazy result is indistinguishable from
the eager one except for speed and memory, so it has the same class, dtype and values. The
PYCAUSET_LAZY=0 run compares values only; this compares the class too, for every structure and
common dtype under the operations that make views or closures (session 10 found integer
diagonal views and closure scalar ops whose class differed between the two modes)."""

from __future__ import annotations

import itertools

import pycauset as pc

import numpy as np
import pytest

native = pc._native
BASE = np.triu(np.arange(1, 26).reshape(5, 5) % 3 + 1)
STRUCTURES = ["dense", "triangular", "diagonal", "symmetric", "antisymmetric", "identity", "causal"]
DTYPES = ["bool", "int8", "int32", "uint8", "float32", "float64", "complex_float32", "complex_float64"]
OPS = {
    "2*A": lambda a: 2 * a, "0.5*A": lambda a: 0.5 * a, "1j*A": lambda a: 1j * a, "-A": lambda a: -a,
    "A+1": lambda a: a + 1, "A/2": lambda a: a / 2, "A.T": lambda a: a.T, "A.conj()": lambda a: a.conj(),
    "A+A": lambda a: a + a, "A-A.T": lambda a: a - a.T, "A+A.T": lambda a: a + a.T, "A*A": lambda a: a * a,
    "A@A": lambda a: a @ a, "2*A+A": lambda a: 2 * a + a, "(2*A).T": lambda a: (2 * a).T, "A.T*3": lambda a: a.T * 3,
    # Two views of one source, made once (K, K.T) and made twice (two separate results; review
    # session 10: views of a causal matrix share its storage, two eager results do not).
    "K-K.T, K=0.5A": lambda a: (lambda k: k - k.T)(0.5 * a), "K+K.T, K=2A": lambda a: (lambda k: k + k.T)(2 * a),
    "(0.5A)-(0.5A).T": lambda a: (0.5 * a) - (0.5 * a).T, "(2A)+(2A).T": lambda a: (2 * a) + (2 * a).T,
    "(2A)*(2A).T": lambda a: (2 * a) * (2 * a).T, "(0.5A)@(0.5A)": lambda a: (0.5 * a) @ (0.5 * a),
    "A+I": lambda a: a + pc.IdentityMatrix(5), "I-A": lambda a: pc.IdentityMatrix(5) - a,
    "A.T+I": lambda a: a.T + pc.IdentityMatrix(5), "(A-A.T)*0.5": lambda a: (a - a.T) * 0.5,
    "0.5*(A-A.T)+A": lambda a: 0.5 * (a - a.T) + a, "A.T*A": lambda a: a.T * a,
    # A conjugation flag on integer values changes nothing (it made -(...) dense lazily).
    "-((-A).conj())": lambda a: -((-a).conj()), "2*((-A).conj())": lambda a: 2 * ((-a).conj()),
}


def _make(structure, dtype):
    if structure == "causal":
        return pc.causal_matrix(np.triu(np.arange(25).reshape(5, 5) % 3 == 0, 1))
    if structure == "identity":
        return pc.IdentityMatrix(5, dtype=dtype)
    if structure == "symmetric":
        return native._pack_as(pc.matrix((BASE + BASE.T).astype(np.int64), dtype=dtype), "symmetric")
    if structure == "antisymmetric":
        return native._pack_as(pc.matrix((BASE - BASE.T).astype(np.int64), dtype=dtype), "antisymmetric")
    m = pc.matrix(BASE.astype(np.int64), dtype=dtype)
    if structure == "triangular":
        return native._pack_as(m, "triangular", True)
    if structure == "diagonal":
        return pc.diag(pc.diagonal(m))
    return m


def _outcome(structure, dtype, op, lazy):
    previous = native._get_lazy()
    native._set_lazy(lazy)
    try:
        r = OPS[op](_make(structure, dtype))
        return type(r).__name__, str(r.dtype), np.asarray(r).tolist()
    except Exception as e:  # the same exception in both modes is part of the contract
        return "raises", type(e).__name__, None
    finally:
        native._set_lazy(previous)


CASES = [(s, d) for s, d in itertools.product(STRUCTURES, DTYPES)
         if not (s == "causal" and d != "bool") and not (s == "antisymmetric" and d in ("bool", "uint8"))]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("structure,dtype", CASES)
def test_lazy_and_eager_results_have_the_same_class_dtype_and_values(structure, dtype):
    bad = []
    for op in OPS:
        lazy, eager = _outcome(structure, dtype, op, True), _outcome(structure, dtype, op, False)
        if lazy != eager:
            bad.append((op, lazy[:2], eager[:2], lazy[2] == eager[2]))
    assert not bad, bad
