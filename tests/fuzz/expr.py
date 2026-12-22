"""Differential fuzzing of whole expressions against NumPy.

    python -m tests.fuzz.expr --minutes 10 [--seed S] [--out DIR]   # a run
    python -m tests.fuzz.expr --cases 500 --seed 1                  # a fixed number of cases
    python -m tests.fuzz.expr --repro S/I                           # case I of seed S, node by node

tests/fuzz/fuzz.py draws one operation on fresh operands. This draws a tree of them: the
operands are the atlas's (tests/atlas/atlas.py: structure x dtype x view, mixed inside one
tree), the inner nodes are operators, element-wise functions, products, casts and the functions
of NumPy's surface (`cumsum`, `sort`, `kron`, `multi_dot`, ...: every name in NODES that
`pycauset` has; one that is not there yet is skipped, and drawn the day it lands), and the root
is the matrix itself or a reduction of it. What a single-operation case cannot reach is reached
here: an operation whose operand is a lazy result, a view of a result, a result of another
class or dtype than any constructor gives.

The oracle. NumPy's dtypes are not PyCauset's (integers widen and never wrap, bools count,
float32 stays float32: "Differences from NumPy"), so NumPy does not evaluate the tree in its
own dtypes. Every node is evaluated twice, side by side: PyCauset's own result, and NumPy's
function on the children's reference values in exact arithmetic (Python integers) or double
precision, then rounded to the dtype PyCauset gave the node. The root is compared with the
atlas's `_close` (exact for integers). A wrong root is replayed with every node compared, and
the finding names the first node that differs.

Outcomes: ok; wrong (values); kind (a result dtype of a lower kind than NumPy's own); raises
(PyCauset raised and it is not an integer past 64 bits or a line of EXPECTED_RAISES); crash and
hang (the worker process); nonfinite (the reference reached inf or nan: counted, not compared,
since a structural zero against inf is a documented difference); overflow (an integer past 64
bits raised, as documented).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import warnings
from collections import Counter
from queue import Empty, Queue

import pycauset as pc  # before NumPy, as the atlas imports them

import numpy as np

from tests.atlas import atlas as A

DTYPES = [d for d in A.DTYPES if d != "complex_float16"]  # shelved (see fuzz.py)
MATRICES = [s for s in A.STRUCTURES if s not in ("vector", "unit_vector")]
SQUARE_VIEWS = ("plain", "plain", "plain", "T", "scaled_int", "scaled_float", "conj", "H", "lazy_sum", "conj_cscale")
WINDOW_VIEWS = ("window0", "window1", "window_shift")
KINDS = {"b": 0, "u": 1, "i": 1, "f": 2, "c": 3}

# PyCauset raises where NumPy computes, by design: (pattern of "Type: message", where it is
# documented). A raise that matches none of these is a finding.
EXPECTED_RAISES: list[tuple[str, str]] = [
    (r"ValueError: no integer dtype holds both", "Value Bounds: int64 with uint64 has no exact integer dtype"),
    (r"TypeError: .*\(no casting\)", "Differences from NumPy: `A += x` and `out=` take no casting"),
    (r"OverflowError: \w+: a uint64 value past int64 with a signed operand",
     "Value Bounds: uint64 with a signed operand"),
]


@contextlib.contextmanager
def atlas_side(n: int):
    """The atlas's operands at side n (its N, W and a block grid cut for that side: the atlas's
    own cuts are for 16, and leave empty blocks below it)."""
    saved = A.N, A.W, A.BLOCK_ROWS, A.BLOCK_COLS
    A.N, A.W = n, n - 2
    A.BLOCK_ROWS, A.BLOCK_COLS = (0, n // 3, n), (0, n // 2, n // 2 + 2, n)
    try:
        yield
    finally:
        A.N, A.W, A.BLOCK_ROWS, A.BLOCK_COLS = saved


# Findings that are filed and open, by signature (`signature`): listed apart in the summary, and
# not failures of tests/fuzz/test_expr.py. A line goes when its fix merges.
KNOWN: dict[str, str] = {
    "wrong: inplace(v *= v)": "in-place &=, |=, ^=, *= of bool matrices with a transposed or causal operand",
    "wrong: v.T": "a BlockMatrix's transpose with antisymmetric / Hermitian blocks (PR 355)",
    "wrong: v.H": "a BlockMatrix's transpose with antisymmetric / Hermitian blocks (PR 355)",
    "raises: RuntimeError: in place: a result other than the call's was written into the destination":
        "a refused in-place operation (int64 -= uint64 triangles) raises an internal error and changes the destination",
    "raises: ValueError: matmul: windows and conjugated operands are written out by dispatch_matmul, not passed to "
    "the kernels": "a bool operand @ a BlockMatrix with a block 0 or 1 columns wide",
    "raises: ValueError: Strictly upper triangular": "strict triangle += full triangle: not the no-casting TypeError",
    "raises: ValueError: Strictly lower triangular (transposed)":
        "strict triangle += full triangle: not the no-casting TypeError",
    "raises: ValueError: no block matrix of dtype DT": "a mask selecting few elements of a larger BlockMatrix",
}


class Raised(Exception):
    """PyCauset raised at a node."""

    def __init__(self, text: str, error: BaseException):
        super().__init__(f"{type(error).__name__}: {str(error)[:300]}")
        self.text, self.error = text, error


class Differs(Exception):
    """A node's values differ (the replay that compares every node)."""


# --------------------------------------------------------------------------- reference values

def _kind_of_ref(x: np.ndarray) -> int:
    x = np.asarray(x)
    return 1 if x.dtype == object else KINDS[x.dtype.kind]


def _domain(arrays, floor: int = 0):
    """The arrays in the arithmetic they are combined in: bools, exact Python integers, float64
    or complex128, whichever is the highest among them (and at least `floor`)."""
    k = max([floor, *map(_kind_of_ref, arrays)])
    if k == 0:
        return [np.asarray(x, dtype=bool) for x in arrays]
    if k == 1:
        return [np.asarray(x).astype(object) if np.asarray(x).dtype != bool
                else np.asarray(x).astype(np.int64).astype(object) for x in arrays]
    wide = np.float64 if k == 2 else np.complex128
    return [np.asarray(x.astype(np.float64) if np.asarray(x).dtype == object else x).astype(wide) for x in arrays]


def _to_dtype(x, dtype: str):
    """A reference result as PyCauset's dtype holds it (integers stay exact: a value the dtype
    cannot hold is then a wrong result, not a wrapped one)."""
    x = np.asarray(x)
    if dtype == "bool":
        return x.astype(bool)
    if dtype == "int" or (dtype in A.DTYPES and A.is_int(dtype)):
        if x.dtype == object:
            return x
        if x.dtype.kind in "fc":  # floor, trunc, ...: an integer-valued float
            return np.vectorize(lambda v: int(v.real), otypes=[object])(x) if x.size else x.astype(object)
        return x.astype(np.int64).astype(object) if x.dtype == bool else x.astype(object)
    if dtype not in A.DTYPES:
        return x
    target = A.np_dtype(dtype)
    if x.dtype == object:
        x = x.astype(np.float64)
    if x.dtype.kind == "c" and A.kind(dtype) != "c":
        x = x.real
    with np.errstate(all="ignore"):
        return x.astype(target)


def _finite(x) -> bool:
    x = np.asarray(x)
    return x.dtype == object or x.dtype.kind in "biu" or bool(np.isfinite(x).all())


def _past_64_bits(x) -> bool:
    """An exact integer result past int64 (a signed result's dtype; an unsigned one may go to
    2^64 - 1, and a raise between the two is not told apart here)."""
    x = np.asarray(x)
    if x.dtype != object or not x.size:
        return False
    flat = [int(v) for v in x.ravel()]
    return max(flat) > 2 ** 63 - 1 or min(flat) < -2 ** 63


# --------------------------------------------------------------------------- nodes

class Value:
    """A node's two results: PyCauset's (`pc`) and the reference in PyCauset's dtype (`ref`)."""

    __slots__ = ("pc", "ref", "dtype", "text", "shape", "bits")

    def __init__(self, obj, ref, text: str, bits: int = 64):
        self.pc, self.text = obj, text
        self.dtype = A._pc_dtype_of(obj)
        # The narrowest float precision among this value and what it was computed from.
        own = 64 if self.dtype not in A.DTYPES or A.kind(self.dtype) not in "fc" else \
            16 if self.dtype.endswith("16") else 32 if self.dtype.endswith("32") else 64
        self.bits = min(bits, own)
        self.ref = _to_dtype(ref, self.dtype)
        self.shape = "V" if np.asarray(self.ref).ndim == 1 else "M" if np.asarray(self.ref).ndim == 2 else "S"

    @property
    def kind(self) -> int:
        return 0 if self.dtype == "bool" else 1 if self.dtype == "int" or A.is_int(self.dtype) else \
            3 if A.kind(self.dtype) == "c" else 2


class Node:
    """An operation the fuzzer draws: `run` on PyCauset objects, `ref` on the reference arrays
    (already in one arithmetic, `_domain`), `shapes` of its operands ('M' matrix, 'V' vector),
    `out` its result's shape, `text` a format of the operands' texts. `accepts` filters by the
    operands (their dtype kinds, values); `floor` is the least arithmetic the reference is
    computed in (2: float64, for a division or a float function of integers)."""

    def __init__(self, name, run, ref, shapes="M", out="M", text=None, accepts=None, floor=0, weight=1.0,
                 own=False):
        self.name, self.run, self.ref, self.shapes, self.out = name, run, ref, shapes, out
        # own: on float operands NumPy's function runs in the operands' own dtype (a running sum
        # is rounded at every step: no rounding of a double result gives a float16 scan).
        self.own = own
        self.text = text or (name + "(" + ", ".join("{}" for _ in shapes) + ")")
        self.accepts, self.floor, self.weight = accepts, floor, weight


def _real(*vs):
    return all(v.kind < 3 for v in vs)


def _numeric(*vs):
    return all(v.kind > 0 for v in vs)


def _floats(*vs):
    return all(v.kind >= 2 for v in vs)


def _ints(*vs):
    return all(v.kind <= 1 for v in vs)


def _bounded(limit):
    """Operands whose values a float function takes exactly in every float dtype."""
    def ok(*vs):
        for v in vs:
            r = np.asarray(v.ref)
            if r.size and float(np.max(np.abs(r.astype(np.complex128)))) > limit:
                return False
        return True
    return ok


def _both(*tests):
    return lambda *vs: all(t(*vs) for t in tests)


def _pcf(name):
    return getattr(pc, name, None)


def _nodes() -> list[Node]:
    n = []

    def add(*args, **kw):
        node = Node(*args, **kw)
        if node.run is not None:
            n.append(node)

    for shape in ("M", "V"):
        s = dict(shapes=shape, out=shape)
        ss = dict(shapes=shape * 2, out=shape)
        # operators
        add("neg", lambda x: -x, lambda a: -a, text="(-{})", accepts=_numeric, **s, floor=1)
        add("abs", lambda x: abs(x), lambda a: np.abs(a), text="abs({})", **s)
        add("conj", lambda x: x.conj(), lambda a: np.conj(a) if a.dtype.kind == "c" else a, text="{}.conj()", **s)
        add("mul2", lambda x: x * 2, lambda a: a * 2, text="({} * 2)", accepts=_numeric, **s, floor=1)
        add("mulhalf", lambda x: x * 0.5, lambda a: a * 0.5, text="({} * 0.5)", floor=2, **s)
        add("mulj", lambda x: x * 1j, lambda a: a * 1j, text="({} * 1j)", floor=3, **s)
        add("add3", lambda x: x + 3, lambda a: a + 3, text="({} + 3)", accepts=_numeric, **s, floor=1)
        add("rsub3", lambda x: 3 - x, lambda a: 3 - a, text="(3 - {})", accepts=_numeric, **s, floor=1)
        add("div2", lambda x: x / 2, lambda a: a / 2, text="({} / 2)", floor=2, **s)
        add("add", lambda x, y: x + y, lambda a, b: a + b, text="({} + {})", weight=3, **ss, floor=1)
        add("sub", lambda x, y: x - y, lambda a, b: a - b, text="({} - {})", weight=3, **ss, floor=1)
        add("mul", lambda x, y: x * y, lambda a, b: a * b, text="({} * {})", weight=3, **ss, floor=1)
        add("eq", lambda x, y: x == y, lambda a, b: a == b, text="({} == {})", **ss)
        add("lt", lambda x, y: x < y, lambda a, b: a < b, text="({} < {})", accepts=_real, **ss)
        add("ge1", lambda x: x >= 1, lambda a: a >= 1, text="({} >= 1)", accepts=_real, **s)
        add("and", lambda x, y: x & y, lambda a, b: a & b, text="({} & {})",
            accepts=lambda x, y: x.kind == 0 and y.kind == 0, **ss)
        add("or", lambda x, y: x | y, lambda a, b: a | b, text="({} | {})",
            accepts=lambda x, y: x.kind == 0 and y.kind == 0, **ss)
        add("xor", lambda x, y: x ^ y, lambda a, b: a ^ b, text="({} ^ {})",
            accepts=lambda x, y: x.kind == 0 and y.kind == 0, **ss)
        # element-wise functions (float results: the argument is exact in every float dtype)
        # (An argument's rounding upstream is an absolute error of the result here: arguments of
        # a few units; complex ones grow as exp|Im|.)
        small = _bounded(8)
        for name in ("sin", "cos", "tanh", "arctan"):
            f = getattr(np, name)
            # (arctan of a complex value: a branch cut along the imaginary axis, where the sign
            # of a zero decides; the single-operation fuzz counts those as "signed zero".)
            add(name, lambda x, f=f: f(x), lambda a, f=f: f(a), text=f"np.{name}({{}})",
                accepts=_both(small, _real) if name == "arctan" else small, floor=2, **s)
        add("sqrt_abs", lambda x: np.sqrt(abs(x)), lambda a: np.sqrt(np.abs(a)), text="np.sqrt(abs({}))",
            accepts=small, floor=2, **s)
        add("square", lambda x: np.square(x), lambda a: a * a, text="np.square({})", accepts=_numeric, **s, floor=1)
        add("floor", lambda x: np.floor(x), lambda a: np.floor(a), text="np.floor({})",
            accepts=lambda x: x.kind == 2, **s)
        add("maximum", lambda x, y: np.maximum(x, y), lambda a, b: np.maximum(a, b), text="np.maximum({}, {})",
            accepts=_real, **ss)
        add("minimum", lambda x, y: np.minimum(x, y), lambda a, b: np.minimum(a, b), text="np.minimum({}, {})",
            accepts=_real, **ss)
        if _pcf("where"):
            add("where", lambda c, x, y: pc.where(c, x, y), None, shapes=shape * 3, out=shape,
                text="pc.where({}, {}, {})")
            n[-1].ref = "where"  # the condition is a truth value, not an operand of the arithmetic
        # casts and copies
        add("copy", lambda x: x.copy(), lambda a: a, text="{}.copy()", **s)
        add("materialize", lambda x: pc.materialize(x), lambda a: a, text="pc.materialize({})", **s)
        for target in ("float32", "float64", "complex_float64", "int64"):
            add(f"astype_{target}", lambda x, t=target: x.astype(t),
                (lambda a: A._cast(a, "int64")) if target == "int64" else (lambda a: a),  # (a cast wraps, as NumPy's)
                text=f'{{}}.astype("{target}")',
                accepts=(_ints if target == "int64" else _real if target.startswith("float") else None),
                floor={"int64": 0, "float32": 2, "float64": 2}.get(target, 3), **s)
        # the scan family (PR 332)
        for name in ("cumsum", "cumprod", "nancumsum", "nancumprod"):
            f, g = _pcf(name), getattr(np, name)
            if f is None:
                continue
            prod = "prod" in name
            ok = _both(_bounded(4), lambda x: x.shape == "V" or True) if prod else None
            if shape == "V":
                add(name, lambda x, f=f: f(x), lambda a, g=g: g(a), text=f"pc.{name}({{}})", accepts=ok, own=True,
                    floor=1, **s)
            else:
                for ax in (0, 1):
                    add(f"{name}_axis{ax}", lambda x, f=f, ax=ax: f(x, axis=ax), lambda a, g=g, ax=ax: g(a, axis=ax),
                        text=f"pc.{name}({{}}, axis={ax})", accepts=ok, own=True, floor=1, **s)
                add(f"{name}_flat", lambda x, f=f: f(x), lambda a, g=g: g(a), shapes="M", out="V",
                    text=f"pc.{name}({{}})", accepts=ok, own=True, floor=1)
        # the lines family (sort, diff), when it lands
        if _pcf("sort"):
            if shape == "V":
                add("sort", lambda x: pc.sort(x), lambda a: np.sort(a), text="pc.sort({})", accepts=_real, **s)
            else:
                for ax in (0, 1):
                    add(f"sort_axis{ax}", lambda x, ax=ax: pc.sort(x, axis=ax), lambda a, ax=ax: np.sort(a, axis=ax),
                        text=f"pc.sort({{}}, axis={ax})", accepts=_real, **s)

    # broadcasting (a matrix with a row vector, a column or a row of sums), and stacks
    for name, f in (("add_b", lambda a, b: a + b), ("sub_b", lambda a, b: a - b), ("mul_b", lambda a, b: a * b)):
        sym = {"add_b": "+", "sub_b": "-", "mul_b": "*"}[name]
        add(name, f, f, shapes="MM", text=f"({{}} {sym} {{}})", floor=1)
    add("hstack", (lambda x, y: pc.hstack([x, y])) if _pcf("hstack") else None, lambda a, b: np.hstack([a, b]),
        shapes="MM", text="pc.hstack([{}, {}])")
    add("vstack", (lambda x, y: pc.vstack([x, y])) if _pcf("vstack") else None, lambda a, b: np.vstack([a, b]),
        shapes="MM", text="pc.vstack([{}, {}])")
    # matrices only
    add("T", lambda x: x.T, lambda a: a.T, text="{}.T")
    add("H", lambda x: x.H, lambda a: np.conj(a).T if a.dtype.kind == "c" else a.T, text="{}.H")
    add("matmul", lambda x, y: x @ y, lambda a, b: a @ b, shapes="MM", text="({} @ {})", weight=3, floor=1)
    add("matvec", lambda x, v: x @ v, lambda a, b: a @ b, shapes="MV", out="V", text="({} @ {})", weight=2, floor=1)
    add("outer", _pcf("outer"), lambda a, b: np.multiply.outer(a, b), shapes="VV", out="M", text="pc.outer({}, {})",
        floor=1)
    add("diagonal", _pcf("diagonal"), lambda a: np.diagonal(a).copy(), out="V", text="pc.diagonal({})")
    add("triu", _pcf("triu"), lambda a: np.triu(a), text="pc.triu({})")
    add("tril", _pcf("tril"), lambda a: np.tril(a), text="pc.tril({})")
    for name, g in (("sum", np.sum), ("max", np.max), ("min", np.min), ("mean", np.mean), ("prod", np.prod),
                    ("any", np.any), ("all", np.all), ("count_nonzero", np.count_nonzero)):
        f = _pcf(name)
        ok = _real if name in ("max", "min") else _bounded(2) if name == "prod" else None
        floor = 2 if name == "mean" else 1 if name in ("sum", "prod") else 0
        for ax in (0, 1):
            add(f"{name}_axis{ax}", (lambda x, f=f, ax=ax: f(x, axis=ax)) if f else None,
                lambda a, g=g, ax=ax: g(a, axis=ax), out="V", text=f"pc.{name}({{}}, axis={ax})", accepts=ok,
                floor=floor)
    # NumPy's surface, when it lands (slot 3): the matrix forms
    add("kron", _pcf("kron"), lambda a, b: np.kron(a, b), shapes="MM", out="K", text="pc.kron({}, {})", floor=1)
    add("inner", _pcf("inner"), lambda a, b: a @ b.T, shapes="MM", text="pc.inner({}, {})", floor=1)
    add("inner_v", _pcf("inner"), lambda a, b: a @ b, shapes="VV", out="S", text="pc.inner({}, {})", floor=1)
    f = _pcf("tensordot")
    add("tensordot1", (lambda x, y, f=f: f(x, y, axes=1)) if f else None, lambda a, b: a @ b, shapes="MM",
        text="pc.tensordot({}, {}, axes=1)", floor=1)
    f = _pcf("multi_dot")
    add("multi_dot", (lambda x, y, z, f=f: f([x, y, z])) if f else None, lambda a, b, c: a @ b @ c, shapes="MMM",
        text="pc.multi_dot([{}, {}, {}])", floor=1)
    f = _pcf("diff")
    for ax in (0, 1):
        add(f"diff_axis{ax}", (lambda x, f=f, ax=ax: f(x, axis=ax)) if f else None,
            lambda a, ax=ax: a[1:] - a[:-1] if ax == 0 else a[:, 1:] - a[:, :-1], out="K",
            text=f"pc.diff({{}}, axis={ax})", accepts=_numeric)
    return n


def _roots() -> list[Node]:
    """What the root does with the tree's value: nothing, or a reduction to a number."""
    r = [Node("value", lambda x: x, lambda a: a, text="{}", weight=6)]

    def add(name, run, ref, accepts=None, floor=0, text=None):
        if run is not None:
            r.append(Node(name, run, ref, out="S", text=text or f"pc.{name}({{}})", accepts=accepts, floor=floor))

    for name, g, ok, floor in (("sum", np.sum, None, 1), ("max", np.max, _real, 0), ("min", np.min, _real, 0),
                               ("mean", np.mean, None, 2), ("count_nonzero", np.count_nonzero, None, 0),
                               ("ptp", lambda a: a.max() - a.min(), _both(_real, _numeric), 1),
                               ("var", np.var, None, 2), ("std", np.std, None, 2),
                               ("argmax", np.argmax, _ints, 0), ("argmin", np.argmin, _ints, 0)):
        add(name, _pcf(name), lambda a, g=g: g(a), ok, floor)
    add("norm", _pcf("norm"), lambda a: np.sqrt(np.sum(np.abs(a) ** 2)), None, 2)
    add("any", lambda x: x.any(), lambda a: np.any(a), text="{}.any()")
    add("all", lambda x: x.all(), lambda a: np.all(a), text="{}.all()")
    return r


NODES = _nodes()
ROOTS = _roots()
MATRIX_ROOTS = [Node("trace", pc.trace, lambda a: np.trace(a), out="S", text="pc.trace({})", floor=1)]
# For a NumPy-kind check: the root's NumPy function on the operands' own NumPy dtypes is not
# available for a tree (PyCauset's dtypes differ inside it), so the kind is checked per node:
# PyCauset's result kind is at least the highest kind among the node's operands and its floor.


# --------------------------------------------------------------------------- one tree

def _fit(node: Node, args: list[Value]) -> bool:
    """Whether the operands' shapes suit the node (its `shapes` letters give the dimensions;
    `rule` the relation between them)."""
    shapes = [np.shape(a.ref) for a in args]
    if any(len(sh) != (2 if letter == "M" else 1) for sh, letter in zip(shapes, node.shapes)):
        return False
    if any(0 in sh for sh in shapes):
        return False
    rule = RULES.get(node.name.split("_axis")[0], "same")
    if rule == "any" or len(args) == 1:
        return True
    if rule == "inner":  # a @ b, b @ c: the inner sides agree
        return all(x[-1] == y[0] for x, y in zip(shapes, shapes[1:]))
    if rule == "inner_T":  # a @ b.T
        return shapes[0][-1] == shapes[1][-1]
    if rule == "rows":
        return shapes[0][0] == shapes[1][0]
    if rule == "cols":
        return shapes[0][1] == shapes[1][1]
    if rule == "broadcast":
        try:
            return len(np.broadcast_shapes(*shapes)) == len(shapes[0])
        except ValueError:
            return False
    return all(sh == shapes[0] for sh in shapes)


# The relation between a node's operand shapes (default: equal).
RULES = {"matmul": "inner", "matvec": "inner", "outer": "any", "kron": "any", "inner": "inner_T", "inner_v": "same",
         "tensordot1": "inner", "multi_dot": "inner", "hstack": "rows", "vstack": "cols", "add_b": "broadcast",
         "mul_b": "broadcast", "sub_b": "broadcast"}


def _slice_step(r: random.Random, size: int) -> slice:
    """A non-empty slice of range(size): contiguous, stepped or reversed."""
    step = r.choice((1, 1, 1, 2, 3, -1, -2))
    a = r.randrange(size)
    b = r.randrange(a, size)
    if step > 0:
        return slice(a, b + 1, step if step > 1 else None)
    return slice(b, a - 1 if a > 0 else None, step)


def _slice_text(s: slice) -> str:
    return ":".join("" if v is None else str(v) for v in (s.start, s.stop, s.step)) if s.step else \
        f"{'' if s.start is None else s.start}:{'' if s.stop is None else s.stop}"


def _parametric(r: random.Random, shape: tuple) -> Node | None:
    """A node whose parameters are drawn for the operand's shape: slices, picks, stacks of
    itself, in-place operators on a copy, a mask."""
    kind = r.choice(("slice", "slice", "pick", "ravel", "flip", "keepdims", "mask", "inplace", "power", "floordiv",
                     "mod", "clip", "triu_k", "diagonal_k"))
    if len(shape) == 1:
        if kind in ("slice", "pick", "ravel", "triu_k", "diagonal_k"):
            s = _slice_step(r, shape[0])
            return Node("vslice", lambda x: x[s], lambda a: a[s], shapes="V", out="V", text=f"{{}}[{_slice_text(s)}]")
    elif kind == "slice":
        s0, s1 = _slice_step(r, shape[0]), _slice_step(r, shape[1])
        return Node("slice", lambda x: x[s0, s1], lambda a: a[s0, s1],
                    text=f"{{}}[{_slice_text(s0)}, {_slice_text(s1)}]")
    elif kind == "pick":
        if r.random() < 0.5:
            i = r.randrange(shape[0])
            return Node("row", lambda x: x[i], lambda a: a[i], out="V", text=f"{{}}[{i}]")
        j = r.randrange(shape[1])
        return Node("column", lambda x: x[:, j], lambda a: a[:, j], out="V", text=f"{{}}[:, {j}]")
    elif kind == "ravel":
        return Node("ravel", lambda x: x.ravel(), lambda a: a.ravel(), out="V", text="{}.ravel()")
    elif kind == "triu_k":
        k = r.randint(-2, 2)
        f = r.choice(("triu", "tril"))
        return Node(f"{f}_k", lambda x: getattr(pc, f)(x, k), lambda a: getattr(np, f)(a, k), text=f"pc.{f}({{}}, {k})")
    elif kind == "diagonal_k":
        k = r.randint(-min(shape[0] - 1, 2), min(shape[1] - 1, 2))
        return Node("diagonal_k", lambda x: pc.diagonal(x, k), lambda a: np.diagonal(a, k).copy(), out="V",
                    text=f"pc.diagonal({{}}, {k})")
    elif kind == "keepdims":
        ax = r.choice((0, 1))
        return Node("sum_keepdims", lambda x: pc.sum(x, axis=ax, keepdims=True),
                    lambda a: np.sum(a, axis=ax, keepdims=True), text=f"pc.sum({{}}, axis={ax}, keepdims=True)",
                    floor=1)
    letter = "V" if len(shape) == 1 else "M"
    same = dict(shapes=letter, out=letter)
    if kind == "flip" and hasattr(pc, "flip"):
        return Node("flip", lambda x: pc.flip(x), lambda a: np.flip(a), text="pc.flip({})", **same)
    if kind == "mask":
        return Node("mask", lambda x: x[x > 1], lambda a: a[a > 1], shapes=letter, out="V", text="{0}[{0} > 1]",
                    accepts=_real)
    if kind == "inplace":
        op = r.choice(("+=", "-=", "*="))

        def run(x, y, op=op):
            z = x.copy()
            if op == "+=":
                z += y
            elif op == "-=":
                z -= y
            else:
                z *= y
            return z

        ref = {"+=": lambda a, b: a + b, "-=": lambda a, b: a - b, "*=": lambda a, b: a * b}[op]
        return Node("inplace", run, ref, shapes=letter * 2, out=letter, text=f"inplace({{}} {op} {{}})", floor=1)
    if kind == "power":
        return Node("power2", lambda x: x ** 2, lambda a: a * a, text="({} ** 2)", accepts=_numeric, floor=1, **same)
    if kind == "floordiv":
        return Node("floordiv2", lambda x: x // 2, lambda a: a // 2, text="({} // 2)", accepts=_both(_ints, _numeric),
                    floor=1, **same)
    if kind == "mod":
        return Node("mod3", lambda x: x % 3, lambda a: a % 3, text="({} % 3)", accepts=_both(_ints, _numeric),
                    floor=1, **same)
    if kind == "clip" and hasattr(pc, "clip"):
        return Node("clip", lambda x: pc.clip(x, -1, 2), lambda a: np.clip(a, -1, 2), text="pc.clip({}, -1, 2)",
                    accepts=_both(_real, _numeric), floor=1, **same)
    return None


class Tree:
    """One case: a program of up to eight steps over a pool of operands, drawn and evaluated
    together from `random.Random(f"expr/{seed}/{index}")`.

    The pool starts with a few operands (the atlas's structures and views at side n, plain
    rectangular matrices n x m and m x n, vectors of both lengths). A step draws a node and
    operands for it from the pool, the later values more often (so the program is deep, and a
    value is used twice: a lazy result read by two consumers), and adds the result to the pool.
    The last value, or a reduction of it, is the case's result. The draw depends on the
    reference values and dtypes only, so a case replays step for step."""

    overflow = False

    def __init__(self, seed: int, index: int, check_nodes: bool = False, verbose: bool = False):
        self.r = random.Random(f"expr/{seed}/{index}")
        self.seed, self.index = seed, index
        self.check_nodes, self.verbose = check_nodes, verbose
        u = self.r.random()
        self.n = self.r.randint(6, 16) if u < 0.6 else self.r.randint(17, 40) if u < 0.92 else self.r.randint(41, 90)
        self.m = self.r.choice((1, 2, 3, self.n - 1, self.n + 1, self.r.randint(1, 2 * self.n)))
        self.dtype = self.r.choice(DTYPES)
        self.steps = self.r.randint(1, 8)
        self.wide = self.r.random() < 0.15  # full-range integers (exact: they widen or raise past 64 bits)
        self.leaves = 0
        self.nonfinite = False
        self.ops: list[str] = []
        self.pool: list[Value] = []
        self.program: list[str] = []

    # -- operands
    def leaf(self) -> Value:
        for _ in range(60):
            dtype = self.dtype if self.r.random() < 0.6 else self.r.choice(DTYPES)
            u = self.r.random()
            self.leaves += 1
            seed = (self.seed * 7919 + self.index) * 131 + self.leaves
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if u < 0.25:  # a plain matrix or vector of the case's sides
                        n, m = self.n, self.m
                        shape = self.r.choice(((n, m), (m, n), (m, m), (m,), (n,)))
                        x = self.values(dtype, shape, seed)
                        v = pc.matrix(x, dtype=dtype) if len(shape) == 2 else pc.vector(x, dtype=dtype)
                        name = f"{'x'.join(map(str, shape))}:{dtype}"
                    else:
                        if u < 0.4:
                            structure = "vector" if self.r.random() < 0.85 else "unit_vector"
                            view = self.r.choice(("plain", "plain", "scaled_int", "scaled_float", "conj", "lazy_sum",
                                                  "conj_cscale", "vwindow"))
                        else:
                            structure = self.r.choice(MATRICES)
                            view = self.r.choice(SQUARE_VIEWS + WINDOW_VIEWS + ("rect_T", "rect_T_scaled"))
                        if structure in ("causal", "c_plus_ct"):
                            dtype = "bool"
                        v, x, _ = A._operand(structure, dtype, view, seed, False)
                        name = f"{structure}:{dtype}" + ("" if view == "plain" else f"[{view}]")
            except Exception:  # noqa: BLE001 - not offered (the atlas's "unavailable"): draw again
                continue
            return self.made(Value(v, x, name), name)
        raise RuntimeError("no operand could be built")

    def values(self, dtype: str, shape, seed: int) -> np.ndarray:
        if self.wide and A.is_int(dtype) and dtype != "bool":
            info = np.iinfo(A.np_dtype(dtype))
            rng = np.random.default_rng(seed)
            return rng.integers(int(info.min), int(info.max), size=shape, endpoint=True, dtype=A.np_dtype(dtype))
        return A._values(dtype, shape, seed)

    # -- values
    def made(self, value: Value, text: str) -> Value:
        name = f"v{len(self.pool)}"
        if not _finite(value.ref):
            self.nonfinite = True
        shape = "x".join(map(str, np.shape(value.ref))) or "scalar"
        line = f"{name} = {text}"
        self.program.append(line)
        if self.verbose:
            print(f"  {line[:150]:60}  # {value.dtype} {type(value.pc).__name__} {shape}")
        value.text = name
        self.pool.append(value)
        if self.check_nodes and not self.nonfinite and not self.close(value):
            raise Differs(line)
        return value

    def close(self, value: Value) -> bool:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = A._to_np(value.pc)
        if value.dtype == "int" or isinstance(value.pc, (bool, int)) and not isinstance(value.pc, np.generic):
            return bool(np.asarray(value.ref).astype(object).item() == value.pc)
        if value.dtype not in A.DTYPES:
            return False
        dtype = value.dtype
        if A.kind(dtype) in "fc" and value.bits < 64:
            # Downstream of a single- or half-precision value the values carry its rounding (a
            # float32 cosine is not the rounded double one), whatever dtype they are held in
            # now: the tolerance of the narrowest float the value was computed from (unless
            # the values have outgrown that dtype's range).
            narrow = f"complex_float{value.bits}" if A.kind(dtype) == "c" else f"float{value.bits}"
            r = np.asarray(value.ref)
            top = float(np.max(np.abs(r[np.isfinite(r)]), initial=0.0)) if r.dtype != object else 0.0
            if top < float(np.finfo(np.float16 if value.bits == 16 else np.float32).max) / 4:
                dtype = narrow
            else:  # past the narrow dtype's range: its tolerance, the values as they are
                tol = A.TOL[narrow]
                g = np.asarray(got).reshape(r.shape) if np.size(got) == r.size else np.asarray(got)
                atol = tol * max(top, 1.0)
                if g.dtype.kind in "fc" and not np.all(np.isfinite(g)):
                    # (a sum computed in the narrow dtype overflowed where the double reference
                    # did not: counted as nonfinite, not compared)
                    self.nonfinite = True
                    return True
                return g.shape == r.shape and bool(np.allclose(g, r, rtol=tol, atol=atol, equal_nan=True))
        return A._close(got, value.ref, dtype, False)

    def apply(self, node: Node, args: list[Value]) -> Value:
        text = node.text.format(*(a.text for a in args))
        self.ops.append(node.name)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if node.ref == "where":
                x, y = _domain([args[1].ref, args[2].ref])
                c = np.asarray(args[0].ref)
                ref = np.where(c != 0 if c.dtype == object else c.astype(bool), x, y)
            elif node.own and all(np.asarray(a.ref).dtype.kind in "fc" for a in args):
                ref = node.ref(*(np.asarray(a.ref) for a in args))
            else:
                ref = node.ref(*_domain([a.ref for a in args], node.floor))
            if _past_64_bits(ref):
                self.overflow = True
            try:
                got = node.run(*(a.pc for a in args))
            except Exception as e:  # noqa: BLE001 - classified by the caller
                raise Raised(f"v{len(self.pool)} = {text}", e) from None
        value = Value(got, ref, text, min([64, *(a.bits for a in args)]))
        low = max([node.floor if node.floor >= 2 else 0, *(a.kind for a in args)]) if node.name not in _LOWERS else 0
        if value.kind < low and value.dtype in A.DTYPES:
            raise Raised(f"v{len(self.pool)} = {text}", TypeError(
                f"KIND: result dtype {value.dtype} below its operands' ({', '.join(a.dtype for a in args)})"))
        return self.made(value, text)

    def pick(self) -> Value:
        """A value of the pool, the later ones more often."""
        k = len(self.pool)
        return self.pool[min(k - 1, int(k * self.r.random() ** 0.5))]

    def step(self) -> Value | None:
        for _ in range(60):
            if self.r.random() < 0.2:
                arg = self.pick()
                node = _parametric(self.r, np.shape(arg.ref)) if np.ndim(arg.ref) else None
                if node is None:
                    continue
                args = [arg] + [self.pick() for _ in node.shapes[1:]]
            else:
                node = self.r.choices(NODES, [nd.weight for nd in NODES])[0]
                args = [self.pick() for _ in node.shapes]
            if not _fit(node, args) or (node.accepts is not None and not node.accepts(*args)):
                continue
            if (node.out == "K" or node.name == "outer") and np.size(args[0].ref) * np.size(args[-1].ref) > 40_000:
                continue
            return self.apply(node, args)
        return None

    def run(self) -> Value:
        for _ in range(self.r.randint(2, 5)):
            self.leaf()
        value = self.pool[-1]
        for _ in range(self.steps):
            value = self.step() or value
            if np.size(value.ref) == 0:
                break
        if np.ndim(value.ref) == 0 or np.size(value.ref) == 0:
            return value
        roots = ROOTS + (MATRIX_ROOTS if np.ndim(value.ref) == 2 else [])
        roots = [nd for nd in roots if nd.accepts is None or nd.accepts(value)]
        root = self.r.choices(roots, [nd.weight for nd in roots])[0]
        return value if root.name == "value" else self.apply(root, [value])


# Nodes whose result kind is lower than their operands' by definition.
_LOWERS = {"eq", "lt", "ge1", "abs", "any_axis0", "any_axis1", "all_axis0", "all_axis1", "count_nonzero_axis0",
           "count_nonzero_axis1", "any", "all", "count_nonzero", "argmax", "argmin", "norm", "astype_float32",
           "astype_float64", "astype_int64", "astype_complex_float64", "where", "var", "std", "floor", "sqrt_abs",
           "mask"}


def run_case(seed: int, index: int) -> dict:
    out = {"seed": seed, "index": index, "outcome": "ok", "error": "", "expr": "", "node": "", "ops": []}
    tree = Tree(seed, index)
    with atlas_side(tree.n):
        try:
            value = tree.run()
            if tree.nonfinite:
                out["outcome"] = "nonfinite"
            elif not tree.close(value):
                out["outcome"], out["error"] = "wrong", f"values differ (result dtype {value.dtype})"
                out["node"] = _first_wrong_node(seed, index)
        except Raised as e:
            out["error"] = str(e)
            if str(e).startswith("TypeError: KIND:"):
                out["outcome"] = "kind"
            elif isinstance(e.error, OverflowError) and tree.overflow:
                out["outcome"] = "overflow"
            elif tree.nonfinite:
                out["outcome"] = "nonfinite"
            elif any(re.search(p, str(e)) for p, _ in EXPECTED_RAISES):
                out["outcome"] = "expected raise"
            else:
                out["outcome"] = "raises"
            out["node"] = e.text
        except Exception as e:  # noqa: BLE001 - the harness's own bug: reported, never silent
            out["outcome"], out["error"] = "harness", f"{type(e).__name__}: {str(e)[:300]}"
        out["ops"] = tree.ops
        out["n"] = tree.n
        out["expr"] = "; ".join(tree.program)
    return out


def _first_wrong_node(seed: int, index: int) -> str:
    """Replay with every node compared: the first node whose values differ ("" when only the
    whole tree does: the difference needs the operands lazy)."""
    try:
        tree = Tree(seed, index, check_nodes=True)
        with atlas_side(tree.n):
            tree.run()
    except Differs as e:
        return str(e)
    except Exception:  # noqa: BLE001
        return ""
    return ""


def signature(result: dict) -> str:
    """What findings are grouped by: the outcome and the failing node's operation, or the raise's
    message without its numbers and dtypes."""
    if result["outcome"] in ("raises", "kind"):
        msg = re.sub(r"\d+", "N", result["error"])
        msg = re.sub(r"\b(bool|u?intN|floatN|complex_floatN|complexN)\b", "DT", msg)
        msg = re.sub(r"\b[A-Z][A-Za-z]+(Matrix|Vector)\b", "CLASS", msg)
        return f"{result['outcome']}: {msg[:160]}"
    node = result["node"] or (result["expr"].split("; ")[-1] if result["expr"] else "")
    op = re.sub(r"\bv\d+\b", "v", node.split(" = ", 1)[-1])
    op = re.sub(r"\d+", "N", op)
    return f"{result['outcome']}: {op[:80]}"


FINDINGS = ("wrong", "kind", "raises", "harness", "crash", "hang")


# --------------------------------------------------------------------------- run

def worker(seed: int, start: int) -> None:
    for index in range(start, 1 << 62):
        print(f"\nstart {index}", flush=True)
        print("\ndone " + json.dumps(run_case(seed, index)), flush=True)


def run(seed: int, minutes: float | None, cases: int | None, case_timeout: float = 120):
    deadline = time.monotonic() + (minutes * 60 if minutes else 1e9)
    results: list[dict] = []
    index = 0

    def more():
        return time.monotonic() < deadline and (cases is None or index < cases)

    while more():
        proc = subprocess.Popen([sys.executable, "-m", "tests.fuzz.expr", "--worker", str(seed), str(index)],
                                stdout=subprocess.PIPE, text=True)
        queue: Queue = Queue()
        threading.Thread(target=lambda p=proc, q=queue: [*map(q.put, p.stdout), q.put("")], daemon=True).start()
        current, started = None, time.monotonic()
        while True:
            left = min(deadline, started + case_timeout) - time.monotonic()
            try:
                line = queue.get(timeout=left) if left > 0 else None
            except Empty:
                line = None
            if line and line.startswith("start "):
                current, started = int(line.split()[1]), time.monotonic()
            elif line and line.startswith("done "):
                results.append(json.loads(line[5:]))
                index, current = results[-1]["index"] + 1, None
                if not more():
                    line = None
                    break
            elif not line:
                break
        hung = line is None and current is not None and time.monotonic() - started >= case_timeout
        proc.kill()
        proc.wait()
        if current is not None and (hung or line == ""):
            what = "hang" if hung else "crash"
            results.append({"seed": seed, "index": current, "outcome": what, "ops": [], "expr": "", "node": "",
                            "error": f"over {case_timeout:.0f} s" if hung else f"exit code {proc.returncode}"})
            index = current + 1
    return results


def summary(results: list[dict], seed: int) -> str:
    counts = Counter(r["outcome"] for r in results)
    lines = [f"# Expression fuzz: seed {seed}, {len(results)} cases", "",
             ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), ""]
    groups: dict[str, list[dict]] = {}
    for r in results:
        if r["outcome"] in FINDINGS:
            groups.setdefault(signature(r), []).append(r)
    for known in (False, True):
        some = [(sig, rs) for sig, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])) if (sig in KNOWN) == known]
        if some:
            lines += ["## Known (filed, open)" if known else "## New findings", ""]
        for sig, rs in some:
            lines.append(f"- **{sig}** ({len(rs)} cases)" + (f": {KNOWN[sig]}" if known else ""))
            for r in sorted(rs, key=lambda r: len(r["expr"]))[:1 if known else 3]:
                lines.append(f"  - `{r['node'] or r['expr']}`: {r['error']} "
                             f"(`python -m tests.fuzz.expr --repro {r['seed']}/{r['index']}`)")
        if some:
            lines.append("")
    used = Counter(op for r in results for op in r["ops"])
    lines += ["", "Nodes drawn: " + ", ".join(f"{k} {v}" for k, v in sorted(used.items()))]
    never = sorted({nd.name for nd in NODES + ROOTS + MATRIX_ROOTS} - set(used) - {"value"})
    if never:
        lines += ["", "Not drawn: " + ", ".join(never)]
    return "\n".join(lines) + "\n"


def repro(spec: str) -> int:
    seed, index = (int(v) for v in spec.split("/"))
    result = run_case(seed, index)
    print(json.dumps({k: v for k, v in result.items() if k != "ops"}, indent=1))
    tree = Tree(seed, index, check_nodes=True, verbose=True)
    with atlas_side(tree.n):
        try:
            tree.run()
        except Differs as e:
            print(f"first node that differs: {e}")
        except Raised as e:
            print(f"raised at: {e.text}\n  {e}")
    return 1 if result["outcome"] in FINDINGS else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--minutes", type=float, default=None)
    p.add_argument("--cases", type=int, default=None)
    p.add_argument("--seed", type=int, default=None, help="default: from the clock (printed)")
    p.add_argument("--out", default="fuzz-expr-report")
    p.add_argument("--repro", metavar="SEED/INDEX")
    p.add_argument("--worker", nargs=2, type=int, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        worker(*args.worker)
        return 0
    if args.repro:
        return repro(args.repro)
    seed = args.seed if args.seed is not None else int(time.time()) % 1_000_000_007
    if args.minutes is None and args.cases is None:
        args.minutes = 10
    print(f"expression fuzz: seed {seed}, {len(NODES)} nodes, {len(ROOTS)} roots", flush=True)
    results = run(seed, args.minutes, args.cases)
    text = summary(results, seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "findings.json"), "w") as f:
        json.dump({"seed": seed, "cases": len(results),
                   "findings": [r for r in results if r["outcome"] in FINDINGS]}, f, indent=1)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text.split("\nNodes drawn")[0])
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
