"""Results keep the structure their operands imply (review session 10): for every pair of
structures under + - * (element-wise) and @, the result class is never less structured than
the mathematics guarantees (a diagonal times anything is diagonal, upper + upper is upper,
symmetric * antisymmetric is antisymmetric, diagonal @ triangular is triangular, ...). A dense
result where a packed one is implied costs twice the memory or more. Found and fixed: complex
element-wise results, diagonal @ triangular, complex triangular @ triangular."""

from __future__ import annotations

import itertools

import pycauset as pc

import numpy as np
import pytest

B = np.triu(np.arange(1, 26).reshape(5, 5) % 3 + 1)
STRUCTURES = ["dense", "upper", "diagonal", "symmetric", "antisym", "identity", "causal"]
NAME = {"DenseMatrix": "dense", "TriangularMatrix": "upper", "DiagonalMatrix": "diagonal",
        "SymmetricMatrix": "symmetric", "AntiSymmetricMatrix": "antisym", "IdentityMatrix": "diagonal"}
RANK = {"diagonal": 0, "upper": 1, "symmetric": 1, "antisym": 1, "dense": 2}
ZERO = {"upper": "upper", "diagonal": "diagonal", "causal": "upper", "identity": "diagonal"}


def _make(structure, dtype):
    if structure == "causal":
        return pc.causal_matrix(np.triu(np.arange(25).reshape(5, 5) % 3 == 0, 1))
    if structure == "dense":
        return pc.matrix(np.arange(25).reshape(5, 5) % 4 + 1, dtype=dtype)
    if structure == "upper":
        return pc._native._pack_as(pc.matrix(B, dtype=dtype), "triangular", True)
    if structure == "diagonal":
        return pc.diag(pc.diagonal(pc.matrix(B, dtype=dtype)))
    if structure == "symmetric":
        return pc._native._pack_as(pc.matrix(B + B.T, dtype=dtype), "symmetric")
    if structure == "antisym":
        return pc._native._pack_as(pc.matrix(B - B.T, dtype=dtype), "antisymmetric")
    return pc.IdentityMatrix(5, dtype=dtype)


def _implied(sa, sb, op):
    ka, kb = ZERO.get(sa, sa), ZERO.get(sb, sb)
    if op == "*":
        if "diagonal" in (ka, kb):
            return "diagonal"
        if "upper" in (ka, kb):
            return "upper"
        if (ka, kb) == ("symmetric", "symmetric") or (ka, kb) == ("antisym", "antisym"):
            return "symmetric"
        if {ka, kb} == {"symmetric", "antisym"}:
            return "antisym"
        return "dense"
    if op in ("+", "-"):
        if ka == kb == "diagonal":
            return "diagonal"
        if {ka, kb} <= {"upper", "diagonal"}:
            return "upper"
        if ka == kb and ka in ("symmetric", "antisym"):
            return ka
        if {ka, kb} <= {"symmetric", "diagonal"}:
            return "symmetric"
        return "dense"
    if ka == kb == "diagonal":
        return "diagonal"
    if {ka, kb} <= {"upper", "diagonal"}:
        return "upper"
    return "dense"


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", ["int32", "float64", "complex_float64"])
@pytest.mark.parametrize("sa,sb", list(itertools.product(STRUCTURES, STRUCTURES)))
def test_results_keep_the_implied_structure(dtype, sa, sb):
    a, b = _make(sa, dtype), _make(sb, dtype)
    ops = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y, "@": lambda x, y: x @ y}
    for op, f in ops.items():
        try:
            r = f(a, b)
        except (OverflowError, TypeError, ValueError):
            continue  # an operation PyCauset refuses (as NumPy would, or an integer overflow)
        got = NAME.get(type(r).__name__, "dense")
        assert RANK[got] <= RANK[_implied(sa, sb, op)], (dtype, sa, op, sb, type(r).__name__)
