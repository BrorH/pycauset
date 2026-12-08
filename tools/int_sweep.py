"""Every integer dtype pair (bool, int8..uint64) x integer structures (dense, diagonal,
triangular, symmetric, identities scaled by 1, -1, 2, 2**31) in + - * @, with extreme values
(each dtype's min, max and small values), against exact Python integers.

    PYTHONPATH=python python tools/int_sweep.py [seed]

Prints a line per case: VALUE (a wrong value: always a bug) or RAISE (an error although the
exact result fits a 64-bit type). Some RAISE lines are documented: a matrix product keeps the
range rule (a signed range past int64 raises), and uint64 values of 2**63 or more with a signed
operand raise in a product (Value Bounds). Ends with "cases N bad M".
"""
from __future__ import annotations

import itertools
import sys
import warnings

import pycauset as pc

import numpy as np

DTYPES = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
KINDS = ["dense", "diag", "tri", "sym", "id", "idn", "id2", "idb"]
FACTORS = {"id": 1, "idn": -1, "id2": 2, "idb": 2**31}
N = 3
LO, HI = -(2**63), 2**64 - 1


def extremes(d: str) -> list[int]:
    if d == "bool":
        return [0, 1]
    ii = np.iinfo(d)
    return sorted({int(ii.min), int(ii.min) + 1, -1 if ii.min < 0 else 0, 0, 1, 2, 3, int(ii.max) - 1, int(ii.max)})


def zeros() -> np.ndarray:
    z = np.empty((N, N), dtype=object)
    z[:] = 0
    return z


class Sweep:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def pick(self, d: str) -> int:
        e = extremes(d)
        return e[int(self.rng.integers(0, len(e)))]

    def build(self, kind: str, d: str):
        """(PyCauset object, exact object array of its logical values), or None."""
        ex = zeros()
        if kind == "dense":
            for i, j in itertools.product(range(N), range(N)):
                ex[i, j] = self.pick(d)
            return pc.matrix(np.array(ex.tolist(), dtype=d)), ex
        if kind in ("diag", "tri", "sym"):
            if kind == "sym" and d == "bool":
                return None
            m = {"diag": lambda: pc.DiagonalMatrix(N, dtype=d),
                 "tri": lambda: pc.TriangularMatrix(N, dtype=d, has_diagonal=True),
                 "sym": lambda: pc.SymmetricMatrix(N, dtype=d)}[kind]()
            for i in range(N):
                for j in range(i, i + 1 if kind == "diag" else N):
                    x = self.pick(d)
                    m[i, j] = x
                    ex[i, j] = x
                    if kind == "sym":
                        ex[j, i] = x
            return m, ex
        f = FACTORS[kind]
        if d == "bool" and f != 1:
            return None
        for i in range(N):
            ex[i, i] = f
        return (pc.identity(N, dtype=d) * f if f != 1 else pc.identity(N, dtype=d)), ex


def exact(op: str, a: np.ndarray, b: np.ndarray) -> list[int]:
    if op == "@":
        return [sum(int(a[i, k]) * int(b[k, j]) for k in range(N)) for i in range(N) for j in range(N)]
    f = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y}[op]
    return [f(int(a[i, j]), int(b[i, j])) for i in range(N) for j in range(N)]


def apply(op: str, p, q):
    if op == "+":
        return p + q
    if op == "-":
        return p - q
    if op == "*":
        return p * q
    return p @ q


def main() -> None:
    warnings.simplefilter("ignore")
    s = Sweep(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    bad = cases = 0
    for d1, d2 in itertools.product(DTYPES, DTYPES):
        for k1, k2 in itertools.product(KINDS, ["dense", "diag", "tri"]):
            a, b = s.build(k1, d1), s.build(k2, d2)
            if a is None or b is None:
                continue
            for op in ("+", "-", "*", "@"):
                for (p, pe), (q, qe) in ((a, b), (b, a)):
                    want = exact(op, pe, qe)
                    cases += 1
                    try:
                        got = [int(v) for v in np.asarray(apply(op, p, q)).ravel().tolist()]
                    except (OverflowError, ValueError, TypeError) as e:
                        fits = all(LO <= v <= HI for v in want) and not (min(want) < 0 and max(want) > 2**63 - 1)
                        if fits:
                            bad += 1
                            print("RAISE", k1, d1, k2, d2, op, type(e).__name__, str(e)[:70], want)
                        continue
                    if got != want:
                        bad += 1
                        print("VALUE", k1, d1, k2, d2, op, want, got)
    print("cases", cases, "bad", bad)


if __name__ == "__main__":
    main()
