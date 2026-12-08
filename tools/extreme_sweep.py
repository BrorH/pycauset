"""Every atlas structure x dtype x view times vectors and matrices with extreme values, against
NumPy on the exports.

The operands: int64 / uint64 near 2^62-2^64, float32 near 3e38, float16 near 65504 and
subnormal, complex64, float64 1e308. Integer results are compared exactly. Float results are
compared after rounding the reference to the result dtype (a single / half result rounds a
double operand first, as the engine documents). Skipped as documented or order-dependent: complex
infinities (not R1), and elements whose |a| @ |x| bound passes the result dtype's range (inf or
nan by summation order).

    PYTHONPATH=python:. python tools/extreme_sweep.py [structure,structure,...]

Prints one line per mismatch and "DONE ... bad N". Structural zeros under inf (documented: they
stay 0) show as mismatches in strict_triangular with f64huge.
"""
from __future__ import annotations

import itertools
import sys
import warnings

import pycauset as pc

import numpy as np

from tests.atlas import atlas as A

VIEWS = ["plain", "T", "scaled_int", "scaled_float", "window0", "conj_cscale"]


def operands(n: int) -> dict[str, np.ndarray]:
    r = np.random.default_rng(5)
    sign = np.where(np.arange(n) % 3 == 0, -1, 1)
    return {
        "i64big": np.array([2**62 + k for k in range(n)], dtype=np.int64) * sign,
        "u64big": np.array([2**64 - 1 - k for k in range(n)], dtype=np.uint64),
        "i64small": r.integers(-5, 5, n).astype(np.int64),
        "i8": r.integers(-100, 100, n).astype(np.int8),
        "f32big": (r.random(n) * 3e38).astype(np.float32),
        "f16big": (r.random(n) * 60000).astype(np.float16),
        "f16tiny": (r.random(n) * 1e-6).astype(np.float16),
        "c64": (r.random(n) * 1e38 + 1j * r.random(n)).astype(np.complex64),
        "f64": r.standard_normal(n),
        "f64huge": r.random(n) * 1e308,
    }


def exact(x: np.ndarray) -> np.ndarray:
    return x.astype(object) if x.dtype.kind in "iub" else x


def as_half(t: np.ndarray) -> np.ndarray:
    re = t.real.astype(np.float16).astype(np.float64)
    return re + 1j * t.imag.astype(np.float16).astype(np.float64) if np.iscomplexobj(t) else re


def int_case(got, ea, ex) -> str | None:
    r = exact(ea) @ exact(ex)
    if not np.array_equal(np.asarray(got).astype(object), r):
        return f"{np.ravel(np.asarray(got))[:3]} {np.ravel(r)[:3]}"
    return None


def int_raise_ok(e: Exception, ea, ex) -> bool:
    r = np.ravel(exact(ea) @ exact(ex))
    if not r.size:
        return False
    big = max(abs(int(v)) for v in r)
    fits = big < 2**63 or (min(int(v) for v in r) >= 0 and big < 2**64)
    return not fits or (isinstance(e, OverflowError) and "2**63" in str(e))


def float_case(got, ea, ex) -> str | None:
    g = np.asarray(got)
    half = "16" in str(got.dtype)
    single = np.dtype(g.dtype) in (np.float32, np.complex64)
    w = np.complex128 if (np.iscomplexobj(ea) or np.iscomplexobj(ex)) else np.float64

    def rnd(t):
        if half:
            return as_half(t)
        if single and t.dtype in (np.float64, np.complex128):
            return t.astype(np.complex64 if np.iscomplexobj(t) else np.float32)
        return t

    r = (rnd(ea).astype(w) @ rnd(ex).astype(w)).astype(g.dtype if g.dtype.kind in "fc" else w)
    if half:
        r = as_half(r)
    gg, rr = g.astype(np.complex128), np.asarray(r).astype(np.complex128)
    if w is np.complex128 and not (np.all(np.isfinite(rr)) and np.all(np.isfinite(gg))):
        return None  # the complex-infinity family: not R1
    fa, fx = np.abs(ea).astype(np.float64), np.abs(ex).astype(np.float64)
    scale = fa @ fx if np.all(np.isfinite(fa)) and np.all(np.isfinite(fx)) else np.abs(rr)
    top = 65504.0 if half else float(np.finfo(np.float32 if single else np.float64).max)
    amb = ~(np.asarray(scale, dtype=np.float64) <= top)
    fin = np.isfinite(rr) & ~amb
    if half:
        tol = 2e-2
    else:
        tol = 2e-5 if single else 1e-10
    ok = np.all(np.abs(gg - rr)[fin] <= tol * np.asarray(scale, dtype=np.float64)[fin] + 1e-300)
    nf = ~np.isfinite(rr) & ~amb
    same_nf = np.all(np.isinf(gg.real[nf]) == np.isinf(rr.real[nf])) and np.all(
        np.isnan(gg.real[nf]) == np.isnan(rr.real[nf]))
    return None if ok and same_nf else f"{g.dtype} {np.ravel(g)[:2]} {np.ravel(r)[:2]}"


def products(m, a: np.ndarray, x: np.ndarray):
    """(label, thunk, left export, right export) for m @ v, v @ m and m @ X."""
    xv = x[: a.shape[0]] if len(x) >= a.shape[0] else np.resize(x, a.shape[0])
    xm = np.stack([x, x[::-1]], 1)
    yield "mv", (lambda: m @ pc.vector(x)), a, x
    yield "vm", (lambda: pc.vector(xv) @ m), xv, a
    yield "mm", (lambda: m @ pc.matrix(xm)), a, xm


def main() -> int:
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    skip = ("vector", "unit_vector")
    structs = sys.argv[1].split(",") if len(sys.argv) > 1 else [s for s in A.STRUCTURES if s not in skip]
    bad = 0
    for s, d, vw in itertools.product(structs, A.DTYPES, VIEWS):
        try:
            m = A.VIEWS[vw][0](A.build(s, d, A.reference(s, d, 3), 3))
            a = np.asarray(m)
        except Exception:
            continue  # not offered for this structure x dtype x view
        for vn, x in operands(a.shape[1]).items():
            for side, thunk, ea, ex in products(m, a, x):
                ints = a.dtype.kind in "iub" and x.dtype.kind in "iub"
                try:
                    got = thunk()
                except (OverflowError, TypeError, ValueError) as e:
                    if ints and not int_raise_ok(e, ea, ex):
                        print("RAISE", s, d, vw, vn, side, type(e).__name__, str(e)[:100])
                        bad += 1
                    continue
                msg = int_case(got, ea, ex) if ints else float_case(got, ea, ex)
                if msg:
                    print("INT" if ints else "FLOAT", s, d, vw, vn, side, msg)
                    bad += 1
    print("DONE", structs, "bad", bad)
    return 0


if __name__ == "__main__":
    sys.exit(main())
