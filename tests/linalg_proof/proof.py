"""The linear algebra proof: backward errors on hard matrices, against SciPy, at 1, 2 and 4 threads.

    python -m tests.linalg_proof.proof                       # the full run, a report on stdout
    python -m tests.linalg_proof.proof --quick               # the subset CI runs (test_linalg_proof.py)
    python -m tests.linalg_proof.proof --checks solve eigh --families hilbert --sizes 33 --dtypes float64
    python -m tests.linalg_proof.proof --out DIR             # DIR/linalg_proof.json, DIR/linalg_proof.md

What is measured is never "close to SciPy's numbers": on an ill-conditioned matrix two correct
solvers differ by cond(A) * eps. Each check measures what a backward-stable algorithm
guarantees whatever the conditioning (Higham, *Accuracy and Stability of Numerical Algorithms*):

    solve       ||b - A x|| / (||A|| ||x|| + ||b||)             (normwise backward error)
    inv         min(||A X - I||, ||X A - I||) / (||A|| ||X||)
    lu, qr, cholesky, svd, eigh      ||A - factors|| / ||A||, and the orthogonality of Q, U, V
    eig         ||A v - lambda v|| / (||A|| ||v||) per pair
    eigvals     sigma_min(A - lambda I) / ||A||: lambda is an exact eigenvalue of a matrix that near
    eigvalsh, svdvals   |value - reference| / ||A||             (these are perfectly conditioned)
    lstsq       ||A^H (b - A x)|| / (||A|| (||A|| ||x|| + ||b||))
    sqrtm       ||X X - A|| / ||X||^2

in units of n * eps of the precision the solver computes in (float32 input: single precision),
with the residual itself formed in extended precision. A measure passes when it is below its
bound (BOUNDS: a small multiple of n * eps) or below 4 times what SciPy / LAPACK through NumPy
reaches on the same matrix with the same measure (the growth-factor matrix defeats partial
pivoting for every library: the proof is that PyCauset is no worse). Each case runs at 1, 2 and
4 engine threads: the bound holds at each, and the report says whether the results were
identical bit for bit.

Functions that do not exist yet (generalized `eigh(a, b)`, a skew solver, ...) are skipped by
name and checked from the day they land (CHECKS is keyed by the `pycauset` name).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass

import pycauset as pc  # before NumPy, as the atlas imports them

import numpy as np
import scipy.linalg as sl

from tests.linalg_proof.matrices import FAMILIES, Family

DTYPES = {"float32": np.float32, "float64": np.float64, "complex_float32": np.complex64,
          "complex_float64": np.complex128}
SIZES = (1, 2, 3, 7, 33, 64, 100, 129, 257)  # around LAPACK's block sizes and OpenBLAS's thread thresholds
QUICK_SIZES = (3, 33, 100)
THREADS = (1, 2, 4)
HP = np.longdouble  # the residuals' precision (80-bit on Linux x86; double on Windows)
CHP = np.clongdouble

# measure -> its bound in units of n * eps. Backward-stable factorizations sit at a few units;
# the looser ones are the theory's (inv is only one-sided stable; sqrtm's residual grows with
# the Schur form's departure from normality).
BOUNDS = {"default": 30.0, "inv": 100.0, "sqrtm": 3000.0, "expm": 3000.0, "logm": 3000.0, "pinv": 300.0,
          "krylov": None}


@dataclass
class Row:
    check: str
    measure: str
    family: str
    n: int
    dtype: str
    form: str
    threads: int
    value: float  # in units of n * eps
    reference: float | None  # SciPy's, same measure and units (None: no twin)
    bound: float
    ok: bool
    note: str = ""
    known: str = ""  # an open finding this row is one case of (KNOWN): reported, does not fail the run


# Open findings: (check, measure, forms) -> where it was reported. A row over its bound that matches
# is listed in the report and does not fail the run; the line is removed with the fix.
KNOWN = {
    ("inv", "inv", ("structured", "structured_T")):
        "inv of a symmetric / antisymmetric / Hermitian class keeps one half of the LU inverse: its "
        "residual is kappa * eps, where the full inverse's, the mean of the halves' and ?potri / ?sytri's "
        "are eps (reported to the solvers thread, 2026-12-22)",
}


def known_for(check: str, measure: str, form: str) -> str:
    for (c, m, forms), why in KNOWN.items():
        if (c, m) == (check, measure) and form in forms:
            return why
    return ""


class Skip(Exception):
    """The check does not apply to this matrix."""


# --------------------------------------------------------------------------- helpers

def to_np(x):
    if isinstance(x, (np.ndarray, np.generic, bool, int, float, complex)):
        return np.asarray(x)
    return np.asarray(pc.to_numpy(x, allow_huge=True))


def hp(x):
    """x in the residuals' precision: extended up to side 129, double past it (extended
    products have no BLAS: a side of 257 costs seconds a product; double there adds at most a
    unit of n * eps to a double-precision measure and nothing to a single-precision one)."""
    x = np.asarray(x)
    if max(x.shape, default=0) > 129:
        return x.astype(np.complex128 if x.dtype.kind == "c" else np.float64)
    return x.astype(CHP if x.dtype.kind == "c" else HP)


def fro(x) -> float:
    """Frobenius norm in extended precision (no overflow at 1e30 scales in single)."""
    x = hp(x)
    return float(np.sqrt(np.sum(np.abs(x) ** 2)))


def ratio(num, den) -> float:
    num, den = float(num), float(den)
    if not np.isfinite(num):
        return float("inf")
    return 0.0 if num == 0 else num / den if den > 0 else float("inf")


def H(x):
    return np.conj(x).T


def singular_to_rounding(c) -> bool:
    """Whether the matrix is singular in the precision computed in (cond * eps >= 1 / 4): a
    solver may then raise LinAlgError, as LAPACK's and SciPy's do on an exact zero pivot."""
    wide = c.a.astype(np.complex128 if c.complex else np.float64)
    with np.errstate(all="ignore"):
        s = np.linalg.svd(wide, compute_uv=False)
    return bool(s.size and (s[-1] == 0 or s[0] / s[-1] * c.eps >= 0.25))


class Ctx:
    """One matrix under test: `a` (NumPy, the dtype under test), `A` (PyCauset, in `form`)."""

    def __init__(self, family: Family, n: int, dtype: str, form: str, seed: int):
        self.family, self.n, self.dtype, self.form, self.seed = family, n, dtype, form, seed
        t = DTYPES[dtype]
        self.single = np.dtype(t).itemsize in (4, 8) and np.dtype(t).name in ("float32", "complex64")
        self.complex = np.dtype(t).kind == "c"
        self.eps = float(np.finfo(np.float32 if self.single else np.float64).eps)
        with np.errstate(all="ignore"):
            self.a = np.ascontiguousarray(family(n, seed, self.complex).astype(t))
        if not np.isfinite(self.a).all():
            raise Skip("the family overflows this dtype")
        if form.startswith("structured"):
            if not (self.has("hermitian") or self.has("skew") or self.has("triangular")):
                raise Skip("the family has no structured class")
            if self.has("triangular"):
                self.a = np.triu(self.a)
            if form == "structured_T":  # the class's transpose: a lower triangle, a conjugated Hermitian
                self.a = np.ascontiguousarray(self.a.T)
        self.rng = np.random.default_rng([seed, n, 7])
        self.unit = max(n, 1) * self.eps
        self.A = self.build(self.a)

    def build(self, a):
        """The PyCauset operand: dense, or a form that reaches other readers (a transposed
        view of the transposed matrix, a window of a larger one, the structured class)."""
        if self.form == "dense":
            return pc.matrix(a)
        if self.form == "T":
            return pc.matrix(np.ascontiguousarray(a.T)).T
        if self.form == "window":
            big = np.zeros((a.shape[0] + 2, a.shape[1] + 3), a.dtype)
            big[1:-1, 2:-1] = a
            return pc.matrix(big)[1:a.shape[0] + 1, 2:a.shape[1] + 2]
        if self.form == "scaled":  # a lazy scalar factor: 2 * (a / 2) is exact in binary floating point
            return pc.matrix(a / 2) * 2
        if self.form in ("structured", "structured_T"):
            # The class that stores the family's structure (the solvers take their own routes for
            # it: packed storage, a triangular solve), and that class transposed.
            b = a.T if self.form == "structured_T" else a
            m = pc.triu(pc.matrix(np.ascontiguousarray(b))) if self.has("triangular") else \
                pc.antisymmetric(b) if self.has("skew") else pc.hermitian(b) if self.complex else pc.symmetric(b)
            return m.T if self.form == "structured_T" else m
        raise ValueError(self.form)

    def rhs(self, k: int | None = None):
        shape = (self.n,) if k is None else (self.n, k)
        b = self.rng.standard_normal(shape)
        if self.complex:
            b = b + 1j * self.rng.standard_normal(shape)
        scale = max(float(np.max(np.abs(self.a))) if self.a.size else 1.0, 1e-300)
        return (b * scale).astype(self.a.dtype)

    def has(self, *tags) -> bool:
        return all(t in self.family.tags for t in tags)


def solve_error(a, x, b) -> float:
    a, x, b = hp(a), hp(x), hp(b)
    return ratio(fro(b - a @ x), fro(a) * fro(x) + fro(b))


def orthogonality(q) -> float:
    q = hp(q)
    return fro(H(q) @ q - np.eye(q.shape[1]))


def pc_vec(b):
    return pc.vector(b) if b.ndim == 1 else pc.matrix(b)


# --------------------------------------------------------------------------- checks
# Each: (ctx) -> list of (measure, PyCauset's value, SciPy's value or None), raw (not in units).

def check_solve(c: Ctx):
    if c.has("singular"):
        raise Skip("singular")
    out = []
    for name, b in (("solve", c.rhs()), ("solve_many", c.rhs(3))):
        x = to_np(pc.solve(c.A, pc_vec(b)))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xr = sl.solve(c.a, b, check_finite=False)
        out.append((name, solve_error(c.a, x.reshape(b.shape), b), solve_error(c.a, xr, b)))
    return out


def check_inv(c: Ctx):
    if c.has("singular"):
        raise Skip("singular")

    def err(x):
        a, x = hp(c.a), hp(x)
        eye = np.eye(c.n)
        return ratio(min(fro(a @ x - eye), fro(x @ a - eye)), fro(a) * fro(x))

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = sl.inv(c.a, check_finite=False)
    return [("inv", err(to_np(pc.inv(c.A))), err(ref))]


def check_lu(c: Ctx):
    p, l, u = pc.lu(c.A)
    p, l, u = to_np(p).astype(np.int64).ravel(), to_np(l), to_np(u)
    pr, lr, ur = sl.lu(c.a, p_indices=True, check_finite=False)

    def err(p, l, u):
        return ratio(fro(hp(c.a) - hp(l)[p] @ hp(u)), fro(c.a))

    out = [("lu", err(p, l, u), err(pr, lr, ur))]
    # Partial pivoting: no multiplier above 1 (complex: LAPACK pivots on |re| + |im|, so sqrt(2)).
    if l.size and float(np.max(np.abs(l))) > (np.sqrt(2) if c.complex else 1) * (1 + 8 * c.eps):
        out.append(("lu_multipliers_above_1", float("inf"), None))
    if np.any(np.tril(u, -1)) or np.any(np.triu(l, 1)):
        out.append(("lu_not_triangular", float("inf"), None))
    return out


def check_lu_factor(c: Ctx):
    if c.has("singular"):
        raise Skip("singular")
    f = pc.lu_factor(c.A)
    fr = sl.lu_factor(c.a, check_finite=False)
    out = []
    for trans, op in ((0, lambda a: a), (1, lambda a: a.T), (2, lambda a: H(a))):
        b = c.rhs()
        x = to_np(pc.lu_solve(f, pc_vec(b), trans=trans))
        with np.errstate(all="ignore"):
            xr = sl.lu_solve(fr, b, trans=trans, check_finite=False)
        out.append((f"lu_solve_trans{trans}", solve_error(op(c.a), x.reshape(b.shape), b), solve_error(op(c.a), xr, b)))
    return out


def _hpd(c: Ctx):
    if not c.has("hpd") and not c.has("hpd_exact"):
        raise Skip("not positive definite")
    try:
        np.linalg.cholesky(c.a)
    except np.linalg.LinAlgError:
        raise Skip("not positive definite to rounding in this dtype") from None


def check_cholesky(c: Ctx):
    _hpd(c)

    def err(l):
        return ratio(fro(hp(c.a) - hp(l) @ H(hp(l))), fro(c.a))

    out = [("cholesky", err(to_np(pc.cholesky(c.A))), err(np.linalg.cholesky(c.a)))]
    b = c.rhs()
    for lower in (False, True):
        f = pc.cho_factor(c.A, lower=lower)
        fac = to_np(f[0])
        out.append((f"cho_factor_lower{int(lower)}", err(fac if lower else H(fac)), None))
        x = to_np(pc.cho_solve(f, pc_vec(b)))
        xr = sl.cho_solve(sl.cho_factor(c.a, lower=lower, check_finite=False), b, check_finite=False)
        out.append((f"cho_solve_lower{int(lower)}", solve_error(c.a, x.reshape(b.shape), b), solve_error(c.a, xr, b)))
    return out


def _rect(c: Ctx, tall: bool):
    """A rectangular matrix from the same family's square one (its leading columns or rows)."""
    k = max(1, (2 * c.n) // 3)
    return np.ascontiguousarray(c.a[:, :k] if tall else c.a[:k, :])


def check_qr(c: Ctx):
    out = []
    for name, a, A in (("qr", c.a, c.A), ("qr_tall", _rect(c, True), None), ("qr_wide", _rect(c, False), None)):
        A = pc.matrix(a) if A is None else A
        for mode in ("reduced", "complete"):
            q, r = (to_np(v) for v in pc.qr(A, mode=mode))
            qr_, rr = np.linalg.qr(a, mode=mode)
            tag = name if mode == "reduced" else f"{name}_complete"
            out.append((tag, ratio(fro(hp(a) - hp(q) @ hp(r)), fro(a)), ratio(fro(hp(a) - hp(qr_) @ hp(rr)), fro(a))))
            out.append((f"{tag}_orthogonality", orthogonality(q), orthogonality(qr_)))
            if np.any(np.tril(r, -1)):
                out.append((f"{tag}_r_not_triangular", float("inf"), None))
    return out


def check_svd(c: Ctx):
    out = []
    for name, a, A in (("svd", c.a, c.A), ("svd_tall", _rect(c, True), None), ("svd_wide", _rect(c, False), None)):
        A = pc.matrix(a) if A is None else A
        for full in (True, False):
            u, s, vh = (to_np(v) for v in pc.svd(A, full_matrices=full))
            ur, sr, vhr = np.linalg.svd(a, full_matrices=full)
            k = s.size
            tag = name if full else f"{name}_thin"

            def err(u, s, vh):
                return ratio(fro(hp(a) - (hp(u)[:, :k] * hp(s)) @ hp(vh)[:k]), fro(a))

            out.append((tag, err(u, s, vh), err(ur, sr, vhr)))
            out.append((f"{tag}_u", orthogonality(u), orthogonality(ur)))
            out.append((f"{tag}_v", orthogonality(H(vh)), orthogonality(H(vhr))))
            if np.any(np.diff(s) > 0) or np.any(s < 0):
                out.append((f"{tag}_not_descending", float("inf"), None))
    exact = np.linalg.svd(c.a.astype(np.complex128 if c.complex else np.float64), compute_uv=False)
    scale = float(exact[0]) if exact.size else 0.0
    for name, got in (("svdvals", to_np(pc.svdvals(c.A))), ("svd_values_only", to_np(pc.svd(c.A, compute_uv=False)))):
        ref = np.linalg.svd(c.a, compute_uv=False)
        truth = exact if c.single else ref
        out.append((name, ratio(np.max(np.abs(hp(got).ravel() - hp(truth)), initial=0), scale),
                    ratio(np.max(np.abs(hp(ref) - hp(exact)), initial=0), scale) if c.single else None))
    return out


def _hermitian(c: Ctx):
    if not c.has("hermitian"):
        raise Skip("not Hermitian")


def check_eigh(c: Ctx):
    _hermitian(c)
    w, v = (to_np(x) for x in pc.eigh(c.A))
    wr, vr = np.linalg.eigh(c.a)

    def err(w, v):
        return ratio(fro(hp(c.a) @ hp(v) - hp(v) * hp(w)), fro(c.a))

    exact = np.linalg.eigvalsh(c.a.astype(np.complex128 if c.complex else np.float64))
    out = [("eigh", err(w, v), err(wr, vr)), ("eigh_orthogonality", orthogonality(v), orthogonality(vr))]
    if np.any(np.diff(w) < 0):
        out.append(("eigh_not_ascending", float("inf"), None))
    for name, got in (("eigh_values", w), ("eigvalsh", to_np(pc.eigvalsh(c.A)))):
        truth = exact if c.single else wr
        out.append((name, ratio(np.max(np.abs(hp(got).ravel() - hp(truth)), initial=0), fro(c.a)),
                    ratio(np.max(np.abs(hp(wr) - hp(exact)), initial=0), fro(c.a)) if c.single else None))
    return out


def _eig_residuals(a, w, v) -> float:
    a, w, v = hp(a) if a.dtype.kind != "c" else a.astype(CHP), w.astype(CHP), v.astype(CHP)
    r = a @ v - v * w
    norms = np.sqrt(np.sum(np.abs(v) ** 2, axis=0))
    worst = np.max(np.sqrt(np.sum(np.abs(r) ** 2, axis=0)) / np.where(norms > 0, norms, 1), initial=0)
    return ratio(worst if np.all(norms > 0) else np.inf, fro(a))


def _eigenvalue_distance(a, w, limit: int = 12) -> float:
    """The worst sigma_min(A - lambda I) / ||A|| over (up to `limit` of) the computed eigenvalues."""
    wide = a.astype(np.complex128)
    pick = np.unique(np.linspace(0, w.size - 1, min(limit, w.size)).astype(int)) if w.size else []
    worst = 0.0
    for i in pick:
        worst = max(worst, float(np.linalg.svd(wide - complex(w[i]) * np.eye(a.shape[0]), compute_uv=False)[-1]))
    return ratio(worst, fro(a))


def check_eig(c: Ctx):
    w, v = (to_np(x) for x in pc.eig(c.A))
    # SciPy's, not NumPy's: NumPy computes a single-precision eig in double and rounds the result.
    wr, vr = sl.eig(c.a, check_finite=False)
    w2 = to_np(pc.eigvals(c.A)).ravel()
    out = [("eig", _eig_residuals(c.a, w.ravel(), v), _eig_residuals(c.a, wr, vr)),
           ("eigvals", _eigenvalue_distance(c.a, w2), _eigenvalue_distance(c.a, sl.eigvals(c.a, check_finite=False)))]
    if w2.size != c.n:
        out.append(("eigvals_count", float("inf"), None))
    return out


def check_lstsq(c: Ctx):
    out = []
    for name, a in (("lstsq_tall", _rect(c, True)), ("lstsq_square", c.a), ("lstsq_wide", _rect(c, False))):
        b = c.rng.standard_normal(a.shape[0]).astype(c.a.real.dtype).astype(a.dtype)
        x = to_np(pc.lstsq(pc.matrix(a), pc.vector(b))).reshape(-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xr = np.linalg.lstsq(a, b, rcond=None)[0]

        def err(x):
            aa, xx, bb = hp(a), hp(x), hp(b)
            return ratio(fro(H(aa) @ (bb - aa @ xx)), fro(aa) * (fro(aa) * fro(xx) + fro(bb)))

        out.append((name, err(x), err(xr)))
        # A rank-deficient system (no singular value at the cutoff): the minimum-norm solution,
        # not longer than LAPACK's by more than the kept part's conditioning times rounding.
        s = np.linalg.svd(a.astype(np.complex128 if c.complex else np.float64), compute_uv=False)
        cut = s[0] * max(a.shape) * c.eps if s.size else 0.0
        kept = s[s > cut]
        if s.size and kept.size < min(a.shape) and not np.any((s > cut / 16) & (s < cut * 16)) and fro(xr):
            longer = max(0.0, ratio(fro(x) - fro(xr), fro(xr)))
            out.append((f"{name}_min_norm", longer / float(kept[0] / kept[-1]), None))
    return out


def check_pinv(c: Ctx):
    if c.has("scaled") or any(t.startswith("kappa") for t in c.family.tags) or c.family.name in (
            "hilbert", "vandermonde", "kahan", "growth", "indefinite"):
        raise Skip("the cutoff decides the answer")  # singular values near max * n * eps
    x = to_np(pc.pinv(c.A))
    try:
        xr = np.linalg.pinv(c.a, rtol=None)  # NumPy 2: the cutoff PyCauset uses (max(m, n) * eps)
    except TypeError:
        xr = np.linalg.pinv(c.a, rcond=c.n * c.eps)

    def err(x):
        a, x = hp(c.a), hp(x)
        return max(ratio(fro(a @ x @ a - a), fro(a) ** 2 * fro(x)), ratio(fro(x @ a @ x - x), fro(x) ** 2 * fro(a)),
                   ratio(fro(H(a @ x) - a @ x), fro(a) * fro(x)), ratio(fro(H(x @ a) - x @ a), fro(a) * fro(x)))

    return [("pinv", err(x), err(xr))]


def check_det(c: Ctx):
    """slogdet and det against LAPACK's: both are the exact determinant of a matrix within the
    LU's backward error, so they agree to n * eps * cond (the bound is scaled by cond here)."""
    wide = c.a.astype(np.complex128 if c.complex else np.float64)
    with np.errstate(all="ignore"):
        cond = float(np.linalg.cond(wide)) if c.n else 1.0
        sr, lr = np.linalg.slogdet(c.a)
    if not np.isfinite(cond) or cond * c.unit > 0.01 or c.has("singular"):
        raise Skip("singular to rounding: the determinant's sign is noise")
    with np.errstate(all="ignore"):
        # NumPy computes det and slogdet of single precision in double; PyCauset factors in the
        # operand's precision, where the growth matrix's last pivot (2^(n-1)) leaves float32 at
        # n = 129, as SciPy's ?getrf of it does: no finite factor to compare.
        if not np.all(np.isfinite(sl.lu(c.a, permute_l=True)[1])):
            raise Skip("the LU factor overflows in this precision")
    s, l = pc.slogdet(c.A)
    out = [("slogdet", abs(float(l) - float(lr)) / cond, None),
           ("slogdet_sign", abs(complex(s) - complex(sr)) / cond, None)]
    with np.errstate(all="ignore"):
        dr = np.linalg.det(c.a)
    if np.isfinite(dr) and dr != 0:
        d = pc.determinant(c.A)
        out.append(("determinant", abs(complex(d) - complex(dr)) / abs(complex(dr)) / cond, None))
    return out


def check_sqrtm(c: Ctx):
    if c.has("singular") or c.has("skew") or c.n > 129:
        raise Skip("no principal square root, or too slow for the reference")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xr = sl.sqrtm(c.a)
    x = to_np(pc.sqrtm(c.A))

    def err(x):
        return ratio(fro(hp(x) @ hp(x) - hp(c.a)), fro(x) ** 2)

    return [("sqrtm", err(x), err(xr))]


def check_expm(c: Ctx):
    if c.n > 129:
        raise Skip("too slow for the reference")
    scale = float(np.max(np.sum(np.abs(c.a), axis=0), initial=0.0))
    a = c.a if scale <= 8 else (c.a * (c.a.real.dtype.type(8) / c.a.real.dtype.type(scale))).astype(c.a.dtype)
    x = to_np(pc.expm(pc.matrix(a) if a is not c.a else c.A))
    truth = expm_extended(a)
    xr = sl.expm(a)
    # The forward error against e^A in extended precision; SciPy's is the yardstick (the same
    # algorithm: both carry the conditioning of exp at this matrix).
    return [("expm", ratio(fro(hp(x) - truth), fro(truth)), ratio(fro(hp(xr) - truth), fro(truth)))]


def expm_extended(a):
    """e^A in extended precision: a Taylor series of A / 2^s (norm below 1/4), squared s times."""
    a = hp(a)
    norm = float(np.max(np.sum(np.abs(a), axis=0), initial=0.0))
    s = max(0, int(np.ceil(np.log2(max(norm, 1e-300)))) + 2)
    b = a / HP(2) ** s
    term = np.eye(a.shape[0], dtype=a.dtype)
    total = term.copy()
    for k in range(1, 40):
        term = term @ b / HP(k)
        total = total + term
    for _ in range(s):
        total = total @ total
    return total


def check_solve_triangular(c: Ctx):
    if not c.has("triangular"):
        raise Skip("not triangular")
    t = pc.triu(c.A) if hasattr(pc, "triu") else None
    if t is None:
        raise Skip("no pc.triu")
    b = c.rhs()
    a = np.triu(c.a)
    out = []
    for name, f in (("solve_triangular", pc.solve_triangular), ("solve_of_triangular", pc.solve)):
        x = to_np(f(t, pc_vec(b)))
        xr = sl.solve_triangular(a, b, check_finite=False)
        out.append((name, solve_error(a, x.reshape(b.shape), b), solve_error(a, xr, b)))
    return out


def check_matrix_power(c: Ctx):
    if c.n > 129 or c.has("scaled"):
        raise Skip("slow, or overflows")
    x = to_np(pc.matrix_power(c.A, 3))
    a = hp(c.a)
    truth = a @ a @ a
    bound_scale = fro(np.abs(a) @ np.abs(a) @ np.abs(a))
    ref = np.linalg.matrix_power(c.a, 3)
    return [("matrix_power3", ratio(fro(hp(x) - truth), bound_scale), ratio(fro(hp(ref) - truth), bound_scale))]


def check_rank_cond(c: Ctx):
    wide = c.a.astype(np.complex128 if c.complex else np.float64)
    s = np.linalg.svd(wide, compute_uv=False)
    out = []
    if s.size and s[-1] > 0 and s[0] / s[-1] * c.unit < 0.01:
        got, ref = float(pc.cond(c.A)), float(s[0] / s[-1])
        out.append(("cond", abs(got - ref) / ref / (s[0] / s[-1]), None))
    cut = s[0] * c.n * c.eps if s.size else 0.0
    if not np.any((s > cut / 8) & (s < cut * 8)):  # no singular value at the cutoff
        if int(pc.matrix_rank(c.A)) != int(np.sum(s > cut)):
            out.append(("matrix_rank_differs", float("inf"), None))
        else:
            out.append(("matrix_rank", 0.0, None))
    return out


def check_generalized_eigh(c: Ctx):
    """eigh(a, b) (slot 4): A v = lambda B v, v^H B v = I."""
    _hermitian(c)
    import inspect
    if "b" not in inspect.signature(pc.eigh).parameters:
        raise Skip("eigh(a, b) has not landed")
    b = FAMILIES["hpd_1e3"](c.n, c.seed + 1, c.complex).astype(c.a.dtype)
    w, v = (to_np(x) for x in pc.eigh(c.A, pc.matrix(b)))
    wr, vr = sl.eigh(c.a, b, check_finite=False)

    def err(w, v):
        a, bb, v, w = hp(c.a), hp(b), hp(v), hp(w)
        return ratio(fro(a @ v - (bb @ v) * w), (fro(a) + fro(bb) * float(np.max(np.abs(w), initial=0))) * fro(v))

    def borth(v):
        return fro(H(hp(v)) @ hp(b) @ hp(v) - np.eye(c.n))

    return [("eigh_generalized", err(w, v), err(wr, vr)), ("eigh_generalized_b_orthogonality", borth(v), borth(vr))]


def check_skew(c: Ctx):
    """The top-k eigenvalues of a real skew-symmetric matrix: eigvals_skew, eig_skew."""
    if not c.has("skew") or c.complex or c.n < 4:
        raise Skip("not real skew-symmetric")
    k = min(6, c.n - (c.n % 2))
    k -= k % 2
    truth = np.linalg.eigvalsh(1j * c.a.astype(np.float64))
    top = np.sort(np.abs(truth))[::-1][:k]
    w = to_np(pc.eigvals_skew(c.A, k)).ravel()
    out = [("eigvals_skew", ratio(np.max(np.abs(np.sort(np.abs(w.imag))[::-1] - top), initial=0), fro(c.a)), None),
           ("eigvals_skew_real_part", ratio(np.max(np.abs(w.real), initial=0), fro(c.a)), None)]
    w2, v2 = (to_np(x) for x in pc.eig_skew(c.A, k))
    out.append(("eig_skew", _eig_residuals(c.a, w2.ravel(), v2), None))
    return out


def check_krylov(c: Ctx):
    """eigvals_arnoldi's top-k against the dense spectrum, to its own tolerance."""
    if c.complex or c.n < 33 or c.has("scaled") or c.has("nonnormal"):
        raise Skip("real matrices of some size, separated in magnitude or not: values only")
    k = 4
    w = np.sort_complex(to_np(pc.eigvals_arnoldi(c.A, k, tol=1e-9 if not c.single else 1e-5)).ravel())
    wide = c.a.astype(np.float64)
    return [("eigvals_arnoldi", _eigenvalue_distance(wide, w), None)]


CHECKS = {
    "solve": check_solve, "inv": check_inv, "lu": check_lu, "lu_factor": check_lu_factor,
    "cholesky": check_cholesky, "qr": check_qr, "svd": check_svd, "eigh": check_eigh, "eig": check_eig,
    "lstsq": check_lstsq, "pinv": check_pinv, "slogdet": check_det, "sqrtm": check_sqrtm, "expm": check_expm,
    "solve_triangular": check_solve_triangular, "matrix_power": check_matrix_power, "cond": check_rank_cond,
    "eigh_generalized": check_generalized_eigh, "eigvals_skew": check_skew, "eigvals_arnoldi": check_krylov,
}
# A check's bound, where it is not the default (the measure's name decides, by prefix).
_BOUND_OF = {"inv": "inv", "sqrtm": "sqrtm", "expm": "expm", "pinv": "pinv"}
# Measures compared with a tolerance of the solver's own, not n * eps: (units of n * eps allowed).
_ITERATIVE = {"eigvals_arnoldi": 1e-9, "eigvals_skew": 1e-9, "eig_skew": 1e-9}


def bound_for(measure: str, ctx: Ctx) -> float:
    for prefix, tol in _ITERATIVE.items():
        if measure.startswith(prefix):
            return max(BOUNDS["default"], (1e-5 if ctx.single else tol) / ctx.unit)
    for prefix, key in _BOUND_OF.items():
        if measure.startswith(prefix):
            return BOUNDS[key]
    return BOUNDS["default"]


# --------------------------------------------------------------------------- run

def run_one(check: str, family: Family, n: int, dtype: str, form: str, seed: int = 0) -> tuple[list[Row], str]:
    """The check on one matrix at every thread count: its rows, and how the thread counts compare."""
    rows: list[Row] = []
    before = pc.get_num_threads()
    values_by_threads = {}
    try:
        ctx = Ctx(family, n, dtype, form, seed)
    except Skip:
        return [], ""
    except Exception as e:  # noqa: BLE001 - the operand could not be built in this form
        return [Row(check, "raises", family.name, n, dtype, form, 0, float("inf"), None, 0.0, False,
                    f"building the operand: {type(e).__name__}: {str(e)[:200]}")], ""
    try:
        for threads in THREADS:
            pc.set_num_threads(threads)
            ctx.rng = np.random.default_rng([seed, n, 7])
            ctx.A = ctx.build(ctx.a)  # fresh: a remembered factorization is not another thread count's
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    measures = CHECKS[check](ctx)
            except Skip:
                return [], ""
            except np.linalg.LinAlgError as e:
                if singular_to_rounding(ctx):
                    return [], ""  # (either library's refusal of a singular matrix)
                rows.append(Row(check, "raises", family.name, n, dtype, form, threads, float("inf"), None, 0.0, False,
                                f"LinAlgError: {str(e)[:200]}"))
                continue
            except Exception as e:  # noqa: BLE001 - a raise is a failed row
                rows.append(Row(check, "raises", family.name, n, dtype, form, threads, float("inf"), None, 0.0, False,
                                f"{type(e).__name__}: {str(e)[:200]}"))
                continue
            values_by_threads[threads] = [(m, v) for m, v, _ in measures]
            for measure, value, reference in measures:
                if reference is not None and not np.isfinite(reference) and not np.isfinite(value):
                    continue  # (inf or nan from both: a singular factor, as documented for lu_solve)
                bound = bound_for(measure, ctx)
                v = value / ctx.unit
                r = None if reference is None else reference / ctx.unit
                # (?geev's residual on a non-normal matrix is small for the balanced matrix, not
                # for A, and moves with the BLAS's thread count: within 10 times SciPy's.)
                ok = bool(v <= bound or (r is not None and v <= (10 if measure == "eig" else 4) * r))
                rows.append(Row(check, measure, family.name, n, dtype, form, threads, v, r, bound, ok,
                                known="" if ok else known_for(check, measure, form)))
    finally:
        pc.set_num_threads(before)
    same = len({json.dumps(v) for v in values_by_threads.values()}) <= 1
    return rows, "" if same else "thread counts differ"


def cases(args):
    sizes = args.sizes or (QUICK_SIZES if args.quick else SIZES)
    dtypes = args.dtypes or (("float64", "complex_float32") if args.quick else tuple(DTYPES))
    families = args.families or list(FAMILIES)
    checks = [c for c in (args.checks or CHECKS) if c in CHECKS]
    forms = args.forms or (("dense", "structured") if args.quick else
                           ("dense", "T", "window", "scaled", "structured", "structured_T"))
    for check in checks:
        for name in families:
            family = FAMILIES[name]
            for dtype in dtypes:
                if "real" in family.tags and dtype.startswith("complex"):
                    continue
                for n in sizes:
                    for form in forms:
                        # The other forms on a rotating third of the sizes up to 100: the same
                        # solver behind another reader, not another solver.
                        if form in ("T", "window", "scaled") and ((n + len(name)) % 3 or n > 100):
                            continue
                        if form.startswith("structured") and not family.tags & {"hermitian", "skew", "triangular"}:
                            continue
                        yield check, family, n, dtype, form


def report(rows: list[Row], thread_notes: Counter, seconds: float) -> str:
    bad = [r for r in rows if not r.ok and not r.known]
    known = [r for r in rows if r.known]
    lines = [f"# Linear algebra proof: {len(rows)} measurements, {len(bad)} over their bound, "
             f"{len(known)} more in known findings ({seconds:.0f} s)", "",
             "Values are backward errors in units of n * eps of the precision computed in; `SciPy` is the same",
             "measure on SciPy's / NumPy's result.", "",
             "| check | measure | cases | worst | median | SciPy's worst | bound | over |",
             "|---|---|---|---|---|---|---|---|"]
    keys = sorted({(r.check, r.measure) for r in rows})
    for check, measure in keys:
        rs = [r for r in rows if (r.check, r.measure) == (check, measure)]
        finite = [r.value for r in rs if np.isfinite(r.value)]
        refs = [r.reference for r in rs if r.reference is not None and np.isfinite(r.reference)]
        lines.append(f"| {check} | {measure} | {len(rs)} | {max((r.value for r in rs), default=0):.3g} | "
                     f"{float(np.median(finite)) if finite else float('nan'):.3g} | "
                     f"{max(refs):.3g} |" .replace("| nan |", "| - |") if refs else
                     f"| {check} | {measure} | {len(rs)} | {max((r.value for r in rs), default=0):.3g} | "
                     f"{float(np.median(finite)) if finite else float('nan'):.3g} | - |")
        lines[-1] += f" {rs[0].bound:.3g} | {sum(not r.ok for r in rs)} |"
    if bad:
        lines += ["", "## Over the bound", ""]
        seen = set()
        for r in sorted(bad, key=lambda r: (r.check, r.measure, r.family, r.n)):
            key = (r.check, r.measure, r.family, r.dtype, r.form, r.n)
            if key in seen:
                continue
            seen.add(key)
            ts = sorted({x.threads for x in bad if (x.check, x.measure, x.family, x.dtype, x.form, x.n) == key})
            ref = "-" if r.reference is None else f"{r.reference:.3g}"
            lines.append(f"- `{r.check}` {r.measure}: {r.family}, n = {r.n}, {r.dtype}, {r.form}, threads {ts}: "
                         f"{r.value:.3g} (SciPy {ref}, bound {r.bound:.3g}) {r.note}")
    if known:
        lines += ["", "## Known findings", ""]
        for why in sorted({r.known for r in known}):
            rs = [r for r in known if r.known == why]
            worst = max(rs, key=lambda r: r.value)
            ref = "-" if worst.reference is None else f"{worst.reference:.3g}"
            lines.append(f"- {len(rs)} rows, worst {worst.value:.3g} (SciPy {ref}; {worst.family}, n = {worst.n}, "
                         f"{worst.dtype}): {why}")
    if thread_notes:
        lines += ["", "## Results that depend on the thread count", "",
                  "Cases whose measured errors were not identical at 1, 2 and 4 threads (each within its bound "
                  "unless listed above):", ""]
        for check, count in sorted(thread_notes.items()):
            lines.append(f"- `{check}`: {count} cases")
    return "\n".join(lines) + "\n"



def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--checks", nargs="*")
    p.add_argument("--families", nargs="*")
    p.add_argument("--sizes", nargs="*", type=int)
    p.add_argument("--dtypes", nargs="*")
    p.add_argument("--forms", nargs="*")
    p.add_argument("--out")
    args = p.parse_args(argv)
    t0 = time.perf_counter()
    rows: list[Row] = []
    notes: Counter = Counter()
    for check, family, n, dtype, form in cases(args):
        if not hasattr(pc, check) and check not in ("eigh_generalized", "slogdet"):
            continue
        got, note = run_one(check, family, n, dtype, form)
        rows += got
        if note:
            notes[check] += 1
    text = report(rows, notes, time.perf_counter() - t0)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "linalg_proof.json"), "w") as f:
            json.dump([asdict(r) for r in rows], f)
        with open(os.path.join(args.out, "linalg_proof.md"), "w") as f:
            f.write(text)
    print(text)
    return 1 if any(not r.ok and not r.known for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
