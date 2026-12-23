"""Research workflows past the memory limit, each value checked against NumPy / SciPy (Windows job).

Thread "Check real causal set workflows, part 2". Each stage runs in its own process with its own
PYCAUSET_MEMORY_LIMIT and backing dir, writes one JSON line per check and per timing to
OUT/wf_results.jsonl as it goes, deletes what it made, and checks the backing dir is empty.
At the end, the timings go to benchmarks/db (benchdb, suite wf_win) and are copied to OUT.

    python wf_win.py --repo CHECKOUT --dir SCRATCH --out RESULTS [--stop-utc HH:MM] [--scale 1.0]
    python wf_win.py --stage NAME ...         (internal: one stage)
Oracle: the causal matrix from coordinates, dt > 0 and dt^2 > |dx|^2, in row blocks.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

STAGES = [  # name, memory limit, base size (times --scale), minutes cap
    ("small", None, 600, 5),
    ("big2d", "500M", 100_000, 12),
    ("big4d", "100M", 50_000, 8),
    ("sj_dense", "600M", 6_000, 8),
    ("propagator_k", "300M", 9_000, 5),
    ("union", "200M", 60_000, 15),  # last: its top-k on the block union is slow (minutes)
]

ARGS = None
OUT = None
STAGE = None
FAILS = []


def log(kind, name, **kw):
    rec = {
        "t": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "stage": STAGE,
        "kind": kind,
        "name": name,
        **kw,
    }
    line = json.dumps(rec, default=str)
    print(line, flush=True)
    with open(OUT / "wf_results.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def check(name, ok, **info):
    ok = bool(ok)
    if not ok:
        FAILS.append(name)
    log("check", name, ok=ok, **info)


class T:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
        log("time", self.name, seconds=round(self.s, 4), failed=a[0] is not None)


def lifted(name, fn, *a, **kw):
    """Run fn; on a MemoryError under the limit, log the refusal and run it again with the limit lifted."""
    import pycauset as pc

    try:
        return fn(*a, **kw)
    except MemoryError as e:
        log("refusal", name, msg=str(e)[:600], limit=pc.get_memory_limit(), rss_mb=rss_mb())
        old = pc.get_memory_limit()
        pc.set_memory_limit(1 << 60)  # None would restore PYCAUSET_MEMORY_LIMIT
        try:
            return fn(*a, **kw)
        finally:
            pc.set_memory_limit(old)


def rel(a, b):
    import numpy as np

    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def rss_mb():
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return -1.0


def backing_files(d):
    n = 0
    size = 0
    for root, _, files in os.walk(d):
        for f in files:
            n += 1
            try:
                size += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return n, size


# ---------------------------------------------------------------- the oracle
class Oracle:
    def __init__(self, X):
        self.X = X
        self.n = len(X)

    def rows(self, i0, i1):

        X = self.X
        dt_ = X[None, :, 0] - X[i0:i1, None, 0]
        dx2 = ((X[None, :, 1:] - X[i0:i1, None, 1:]) ** 2).sum(-1)
        return (dt_ > 0) & (dt_ * dt_ > dx2)

    def scan(self, vs, B=None):
        """One pass: relation count, row and column sums, C @ v and C.T @ v for each v."""
        import numpy as np

        n = self.n
        B = B or max(50, int(1e7 // max(n, 1)))
        R = 0
        rs = np.zeros(n, np.int64)
        cs = np.zeros(n, np.int64)
        Cv = [np.zeros(n) for _ in vs]
        CTv = [np.zeros(n) for _ in vs]
        for i in range(0, n, B):
            Rb = self.rows(i, min(i + B, n))
            Rf = Rb.astype(np.float64)
            R += int(Rb.sum())
            rs[i : i + B] = Rb.sum(1)
            cs += Rb.sum(0)
            for v, a, b in zip(vs, Cv, CTv):
                a[i : i + B] = Rf @ v
                b += Rf.T @ v[i : i + B]
        return R, rs, cs, Cv, CTv

    def links_row(self, i, cap=5000):
        import numpy as np

        fut = np.flatnonzero(self.rows(i, i + 1)[0])
        if len(fut) > cap:
            return None
        if len(fut) == 0:
            return fut
        Cf = np.vstack([self.rows(int(f), int(f) + 1)[0][fut] for f in fut])
        return fut[~Cf.any(0)]

    def interval_row(self, i, cap=5000):
        """For row i: number of elements strictly between i and j, for every j in i's future."""
        import numpy as np

        fut = np.flatnonzero(self.rows(i, i + 1)[0])
        if len(fut) > cap or len(fut) == 0:
            return None, None
        Cf = np.vstack([self.rows(int(f), int(f) + 1)[0][fut] for f in fut])
        return fut, Cf.sum(0)


def sprinkle(d, n, seed):
    from pycauset.spacetime import MinkowskiDiamond

    import numpy as np

    with T(f"sprinkle {d}D n={n}"):
        c = MinkowskiDiamond(d).sprinkle(n, seed=seed)
    return c, Oracle(np.asarray(c.coordinates()))


def links_rows_check(tag, pc, L, orc, n, seeds=3):
    import numpy as np

    for i in np.random.default_rng(seeds).integers(0, n, seeds):
        i = int(i)
        lk = orc.links_row(i)
        if lk is None:
            continue
        got = np.flatnonzero(pc.to_numpy(L[i, :], allow_huge=True))
        check(f"{tag} links row {i}", np.array_equal(got, lk), got=len(got), ref=len(lk))


# ---------------------------------------------------------------- stages
def st_small(pc, n, tmp):
    """In-RAM baseline on MSVC: every workflow at n ~ 600 against dense NumPy / SciPy."""
    import numpy as np
    import scipy.linalg as sla

    c, orc = sprinkle(2, n, 3)
    C = orc.rows(0, n)
    check("C matches coordinates", np.array_equal(pc.to_numpy(c.C), C))
    Cf = C.astype(float)
    P = Cf @ Cf
    Ln = C & (P == 0)
    L = c.links()
    check("links", np.array_equal(pc.to_numpy(L).astype(bool), Ln))
    ab = c.interval_abundances(4)
    ref = [int((C & (P == k)).sum()) for k in range(4)]
    check("interval abundances", list(map(int, ab))[:4] == ref, got=list(map(int, ab))[:4], ref=ref)
    lay = c.interval_layers(3)
    check("interval layers", all(np.array_equal(pc.to_numpy(a).astype(bool), C & (P == k)) for k, a in enumerate(lay)))
    lc = c.longest_chain()
    check("longest chain is a chain", all(C[int(a), int(b)] for a, b in zip(lc[:-1], lc[1:])), length=len(lc))
    # 2D retarded propagator K = C/2, 4D below; BD 2D
    v = np.random.default_rng(0).standard_normal(n)
    check("K_R = C/2 @ v", rel(pc.to_numpy(0.5 * c.C @ pc.vector(v)), 0.5 * Cf @ v) < 1e-12)
    rho = c.density
    B = -0.5 * pc.identity(n)
    for k, Lk in zip([1, -2, 1], lay):
        B = B + k * Lk.T
    B = 4 * rho * B
    Bn = 4 * rho * (-0.5 * np.eye(n) + sum(k * (C & (P == j)).T.astype(float) for j, k in enumerate([1, -2, 1])))
    check("BD 2D operator", rel(pc.to_numpy(B), Bn) < 1e-12)
    # Pauli-Jordan, spectrum, SJ, entropy
    iDn = 0.5j * (Cf - Cf.T)
    iD = c.pauli_jordan()
    check("Pauli-Jordan 2D", rel(pc.to_numpy(iD), iDn) < 1e-13)
    wn, Vn_ = np.linalg.eigh(iDn)
    w, V = pc.eigh(iD)
    w = pc.to_numpy(w)
    Vp = pc.to_numpy(V)
    check("eigh values", np.abs(w - wn).max() < 1e-10 * abs(wn).max())
    check("eigh residual", np.linalg.norm(iDn @ Vp - Vp * w) < 1e-9 * abs(wn).max() * math.sqrt(n))
    npos = int((w > 0).sum())
    Vpos = V[:, n - npos :]
    lam = pc.vector(w[n - npos :])
    W = Vpos @ pc.diag(lam) @ pc.conj(Vpos).T
    pos = wn > 0
    Wref = (Vn_[:, pos] * wn[pos]) @ Vn_[:, pos].conj().T
    Wn = pc.to_numpy(W)
    check("SJ Wightman", rel(Wn, Wref) < 1e-9, rel=rel(Wn, Wref))
    check("W - W^T = iD", rel(Wn - Wn.T, iDn) < 1e-9)
    X = orc.X
    u, vv = X[:, 0] + X[:, 1], X[:, 0] - X[:, 1]
    R = np.flatnonzero((np.abs(u) < 0.5 * np.abs(u).max()) & (np.abs(vv) < 0.5 * np.abs(vv).max()))
    cR = c.restrict(R)
    DR = iDn[np.ix_(R, R)]
    WR = Wref[np.ix_(R, R)]
    check("restricted iD", rel(pc.to_numpy(cR.pauli_jordan()), DR) < 1e-13)
    dw, dv = np.linalg.eigh(DR)
    keep = np.abs(dw) > 1e-8 * np.abs(dw).max()
    mu = np.real(sla.eigvals(dv[:, keep].conj().T @ WR @ dv[:, keep], np.diag(dw[keep])))
    S_ref = float(np.sum(mu[np.abs(mu) > 1e-12] * np.log(np.abs(mu[np.abs(mu) > 1e-12]))))
    dwp, dvp = pc.eigh(cR.pauli_jordan())
    dwp = pc.to_numpy(dwp)
    kp = np.flatnonzero(np.abs(dwp) > 1e-8 * np.abs(dwp).max())
    Qp = pc.matrix(pc.to_numpy(dvp)[:, kp])
    M = pc.inv(pc.diag(pc.vector(dwp[kp].astype(complex)))) @ (pc.conj(Qp).T @ W[R][:, R] @ Qp)
    mup = np.real(pc.to_numpy(pc.eigvals(M)))
    Sp = float(np.sum(mup[np.abs(mup) > 1e-12] * np.log(np.abs(mup[np.abs(mup) > 1e-12]))))
    check("SJ entropy of a sub-diamond", abs(Sp - S_ref) < 1e-6 * max(1, abs(S_ref)), got=Sp, ref=S_ref, region=len(R))
    # 4D: links-based Pauli-Jordan and propagator
    n4 = max(50, int(n * 0.7))
    c4, o4 = sprinkle(4, n4, 4)
    C4 = o4.rows(0, n4)
    C4f = C4.astype(float)
    L4 = C4 & ((C4f @ C4f) == 0)
    a = math.sqrt(c4.density) / (2 * math.pi * math.sqrt(6))
    check("links 4D", np.array_equal(pc.to_numpy(c4.links()).astype(bool), L4))
    iD4 = 1j * a * (L4.astype(float) - L4.T)
    check("Pauli-Jordan 4D", rel(pc.to_numpy(c4.pauli_jordan()), iD4) < 1e-12)
    w4 = pc.to_numpy(pc.eigvalsh(c4.pauli_jordan(), k=4))
    w4n = np.linalg.eigvalsh(iD4)
    r4 = w4n[np.argsort(-np.abs(w4n), kind="stable")][:4]
    check("4D top-4 eigenvalues", np.allclose(np.sort(w4), np.sort(r4), rtol=1e-6), got=w4.tolist(), ref=r4.tolist())
    # unions as block matrices
    c2, o2 = sprinkle(2, n // 2, 5)
    D1, D2 = iD, c2.pauli_jordan()
    m2 = n // 2
    G = pc.block([[D1, pc.zeros((n, m2), dtype="complex128")], [pc.zeros((m2, n), dtype="complex128"), D2]])
    Gn = np.block([[iDn, np.zeros((n, m2))], [np.zeros((m2, n)), pc.to_numpy(D2)]])
    check("union block values", rel(pc.to_numpy(G), Gn) < 1e-14)
    gw = pc.to_numpy(pc.eigvalsh(G, k=4))
    gwn = np.linalg.eigvalsh(Gn)
    check("union top-4", np.allclose(np.sort(gw), np.sort(gwn[np.argsort(-np.abs(gwn), kind="stable")][:4]), rtol=1e-6))
    # save / reload / continue
    for name, obj in (("causet", c), ("W", W), ("links", L), ("union", G)):
        p = os.path.join(tmp, f"{name}.pycauset")
        with T(f"save {name}"):
            (obj.save(p) if name == "causet" else pc.save(obj, p))
        back = pc.load(p)
        if name == "causet":
            ok = np.array_equal(pc.to_numpy(back.C), C) and rel(pc.to_numpy(back.pauli_jordan()), iDn) < 1e-13
        else:
            ok = np.array_equal(pc.to_numpy(back), pc.to_numpy(obj))
        check(f"reload {name}", ok)
        del back


def st_big2d(pc, n, tmp):
    import numpy as np

    c, orc = sprinkle(2, n, 11)
    rng = np.random.default_rng(0)
    v = rng.standard_normal(n)
    with T("numpy oracle scan"):
        R, rs, cs, (Cv,), (CTv,) = orc.scan([v])
    with T("relation_fraction"):
        rf = c.relation_fraction()
    check("relation fraction", abs(rf - R / (n * (n - 1) / 2)) < 1e-12, got=rf)
    with T("row and column sums"):
        s1 = pc.to_numpy(pc.sum(c.C, axis=1))
        s0 = pc.to_numpy(pc.sum(c.C, axis=0))
    check("row sums", np.array_equal(s1, rs))
    check("column sums", np.array_equal(s0, cs))
    with T("C @ v"):
        r = pc.to_numpy(c.C @ pc.vector(v))
    check("C @ v", rel(r, Cv) < 1e-12)
    with T("C.T @ v"):
        r = pc.to_numpy(c.C.T @ pc.vector(v))
    check("C.T @ v", rel(r, CTv) < 1e-12)
    with T("K_R = C/2 @ v"):
        r = pc.to_numpy((0.5 * c.C) @ pc.vector(v))
    check("retarded propagator 2D @ v", rel(r, 0.5 * Cv) < 1e-12)
    with T("myrheim_meyer"):
        mm = c.myrheim_meyer_dimension()
    check("MM dimension near 2", abs(mm - 2) < 0.1, got=mm)
    with T("longest_chain"):
        lc = c.longest_chain()
    check(
        "longest chain is a chain",
        all(orc.rows(int(a), int(a) + 1)[0][int(b)] for a, b in zip(lc[:-1], lc[1:])),
        length=len(lc),
        two_sqrt_n=2 * math.sqrt(n),
    )
    p = os.path.join(tmp, "c.pycauset")
    with T("save causet"):
        c.save(p)
    del c
    gc.collect()
    with T("load causet"):
        c = pc.load(p)
    with T("reloaded C @ v"):
        r = pc.to_numpy(c.C @ pc.vector(v))
    check("reloaded C @ v", rel(r, Cv) < 1e-12)
    with T("links"):
        L = c.links()
    with T("links sum"):
        nl = int(pc.sum(L))
    with T("interval_abundances(2)"):
        ab = c.interval_abundances(2)
    check("N0 == number of links", int(ab[0]) == nl, n0=int(ab[0]), links=nl)
    links_rows_check("2D", pc, L, orc, n)
    for i in np.random.default_rng(7).integers(0, n, 2):
        fut, cnt = orc.interval_row(int(i))
        if fut is None:
            continue
        # interval_layers(2)[1] row: pairs with exactly one element between
        pass
    pl = os.path.join(tmp, "L.pycauset")
    with T("save links"):
        pc.save(L, pl)
    L2 = pc.load(pl)
    check("reloaded links sum", int(pc.sum(L2)) == nl)
    del L2
    iD = c.pauli_jordan()
    with T("eigh(iD, k=4)"):
        w, V = lifted("eigh k=4", pc.eigh, iD, k=4)
    w = pc.to_numpy(w)
    Vn = pc.to_numpy(V, allow_huge=True)
    for j in range(4):
        x = Vn[:, j]
        y = 0.5j * (pc.to_numpy(c.C @ pc.vector(x)) - pc.to_numpy(c.C.T @ pc.vector(x)))
        res = float(np.linalg.norm(y - w[j] * x) / abs(w[j]))
        check(f"PJ eigenpair {j} residual", res < 1e-5, lam_over_n=float(w[j] / n), res=res)
    # SJ truncated to the top modes: W v = sum over positive modes lam (v_j^H v) v_j, vs NumPy from Vn
    pos = np.flatnonzero(w > 0)
    Vp = V[:, [int(j) for j in pos]]
    Wk = Vp @ pc.diag(pc.vector(w[pos])) @ pc.conj(Vp).T if n <= 20000 else None
    WV = pc.to_numpy(Vp @ (pc.diag(pc.vector(w[pos].astype(complex))) @ (pc.conj(Vp).T @ pc.vector(v.astype(complex)))))
    ref = (Vn[:, pos] * w[pos]) @ (Vn[:, pos].conj().T @ v)
    check("truncated SJ W @ v", rel(WV, ref) < 1e-10)
    pV = os.path.join(tmp, "V.pycauset")
    pc.save(V, pV)
    V2 = pc.load(pV)
    check("eigenvectors reload", np.array_equal(pc.to_numpy(V2, allow_huge=True), Vn))
    del V2, V, Vp, iD, L, c, Wk


def st_big4d(pc, n, tmp):
    import numpy as np

    c, orc = sprinkle(4, n, 12)
    v = np.random.default_rng(1).standard_normal(n)
    with T("numpy oracle scan"):
        R, rs, cs, (Cv,), (CTv,) = orc.scan([v])
    check("relation fraction", abs(c.relation_fraction() - R / (n * (n - 1) / 2)) < 1e-12)
    with T("C @ v"):
        r = pc.to_numpy(c.C @ pc.vector(v))
    check("C @ v", rel(r, Cv) < 1e-12)
    with T("links"):
        L = c.links()
    nl = int(pc.sum(L))
    with T("interval_abundances(3)"):
        ab = c.interval_abundances(3)
    check("N0 == number of links", int(ab[0]) == nl, n0=int(ab[0]), links=nl, ab=[int(x) for x in ab])
    links_rows_check("4D", pc, L, orc, n, seeds=4)
    with T("myrheim_meyer"):
        mm = c.myrheim_meyer_dimension()
    check("MM dimension near 4", abs(mm - 4) < 0.3, got=mm)
    a = math.sqrt(c.density) / (2 * math.pi * math.sqrt(6))
    iD = c.pauli_jordan()
    with T("K_R 4D = a L @ v"):
        Kv = pc.to_numpy((a * L) @ pc.vector(v))
    # oracle for L @ v on sampled rows
    ok = True
    for i in np.random.default_rng(9).integers(0, n, 4):
        lk = orc.links_row(int(i))
        if lk is None:
            continue
        ok &= abs(Kv[int(i)] - a * v[lk].sum()) < 1e-10 * max(1, abs(a * v[lk].sum()))
    check("retarded propagator 4D rows", ok)
    with T("eigvalsh(iD, k=2)"):
        w = pc.to_numpy(lifted("eigvalsh k=2", pc.eigvalsh, iD, k=2))
    with T("eigh(iD, k=2)"):
        w2, V = lifted("eigh k=2", pc.eigh, iD, k=2)
    w2 = pc.to_numpy(w2)
    Vn = pc.to_numpy(V, allow_huge=True)
    check("eigvalsh == eigh values", np.allclose(np.sort(w), np.sort(w2), rtol=1e-6), w=w.tolist(), w2=w2.tolist())
    for j in range(2):
        x = Vn[:, j]
        y = 1j * a * (pc.to_numpy(L @ pc.vector(x)) - pc.to_numpy(L.T @ pc.vector(x)))
        check(f"4D PJ eigenpair {j} residual", np.linalg.norm(y - w2[j] * x) / abs(w2[j]) < 1e-5)
    p = os.path.join(tmp, "c4.pycauset")
    with T("save causet"):
        c.save(p)
    c2 = pc.load(p)
    check("reload links sum", int(pc.sum(c2.links())) == nl)
    del c2, iD, V, L, c


def st_union(pc, n, tmp):
    import numpy as np

    c1, o1 = sprinkle(2, n, 21)
    c2, o2 = sprinkle(2, n // 2, 22)
    n2 = n // 2
    v = np.random.default_rng(2).standard_normal(n + n2)
    _, _, _, (C1v,), _ = o1.scan([v[:n]])
    _, _, _, (C2v,), _ = o2.scan([v[n:]])
    with T("block union"):
        G = pc.block([[c1.C, pc.zeros((n, n2), dtype=c1.C.dtype)], [pc.zeros((n2, n), dtype=c2.C.dtype), c2.C]])
    with T("union @ v"):
        r = pc.to_numpy(G @ pc.vector(v))
    check("union C @ v", rel(r, np.concatenate([C1v, C2v])) < 1e-12)
    with T("union sum"):
        s = int(pc.sum(G))
    check("union relation count", s == int(pc.sum(c1.C)) + int(pc.sum(c2.C)))
    p = os.path.join(tmp, "G.pycauset")
    with T("save union"):
        pc.save(G, p)
    del G
    gc.collect()
    G = pc.load(p)
    with T("reloaded union @ v"):
        r = pc.to_numpy(G @ pc.vector(v))
    check("reloaded union C @ v", rel(r, np.concatenate([C1v, C2v])) < 1e-12)
    # Pauli-Jordan of the union: top-2 = max of the parts' top-2
    D = pc.block(
        [
            [c1.pauli_jordan(), pc.zeros((n, n2), dtype="complex128")],
            [pc.zeros((n2, n), dtype="complex128"), c2.pauli_jordan()],
        ]
    )
    with T("union eigvalsh k=2"):
        wu = np.sort(np.abs(pc.to_numpy(lifted("union eigvalsh k=2", pc.eigvalsh, D, k=2))))
    w1 = np.abs(pc.to_numpy(lifted("part eigvalsh k=2", pc.eigvalsh, c1.pauli_jordan(), k=2)))
    check(
        "union top-2 = largest part's top pair", np.allclose(wu, np.sort(w1), rtol=1e-6), wu=wu.tolist(), w1=w1.tolist()
    )
    del G, D, c1, c2


def st_sj_dense(pc, n, tmp):
    """Dense SJ past the limit: full eigh of iD (n^2 complex), W from PyCauset ops, entropy."""
    import numpy as np
    import scipy.linalg as sla

    c, orc = sprinkle(2, n, 31)
    iD = c.pauli_jordan()
    with T("eigh(iD) dense"):
        w, V = lifted("dense eigh", pc.eigh, iD)
    w = pc.to_numpy(w)
    Cf = orc.rows(0, n).astype(float)
    x = np.random.default_rng(3).standard_normal(n)
    # residual on a few columns from the NumPy operator (no dense NumPy eigh at this size)
    for j in (0, n // 2, n - 1):
        vj = pc.to_numpy(V[:, j], allow_huge=True)
        y = 0.5j * (Cf @ vj - Cf.T @ vj)
        check(f"dense eigpair {j} residual", np.linalg.norm(y - w[j] * vj) < 1e-8 * abs(w).max())
    check("spectrum pairs +-", np.abs(np.sort(w) + np.sort(w)[::-1]).max() < 1e-8 * abs(w).max())
    npos = int((w > 0).sum())
    Vp = V[:, n - npos :]
    with T("W = Vp diag Vp^H"):
        W = Vp @ pc.diag(pc.vector(w[n - npos :])) @ pc.conj(Vp).T
    with T("W - W^T"):
        Dd = W - W.T
    iDn = 0.5j * (Cf - Cf.T)
    err = 0.0
    for i0 in range(0, n, 500):
        blk = pc.to_numpy(Dd[i0 : i0 + 500, :], allow_huge=True)
        err = max(err, float(np.abs(blk - iDn[i0 : i0 + 500]).max()))
    check("W - W^T = iD", err < 1e-9 * abs(w).max(), maxerr=err)
    with T("trace W"):
        tr = complex(pc.trace(W))
    check("trace W = sum of positive eigenvalues", abs(tr - w[w > 0].sum()) < 1e-8 * abs(w).sum())
    X = orc.X
    u, vv = X[:, 0] + X[:, 1], X[:, 0] - X[:, 1]
    R = np.flatnonzero((np.abs(u) < 0.5 * np.abs(u).max()) & (np.abs(vv) < 0.5 * np.abs(vv).max()))
    cR = c.restrict(R)
    with T("W[R][:, R]"):
        WR = W[R][:, R]
    WRn = pc.to_numpy(WR, allow_huge=True)
    DR = iDn[np.ix_(R, R)]
    dw, dv = np.linalg.eigh(DR)
    keep = np.abs(dw) > 1e-8 * np.abs(dw).max()
    mu = np.real(sla.eigvals(dv[:, keep].conj().T @ WRn @ dv[:, keep], np.diag(dw[keep])))
    S_ref = float(np.sum(mu[np.abs(mu) > 1e-12] * np.log(np.abs(mu[np.abs(mu) > 1e-12]))))
    with T("entropy (pycauset)"):
        dwp, dvp = lifted("entropy eigh", pc.eigh, cR.pauli_jordan())
        dwp = pc.to_numpy(dwp)
        kp = np.flatnonzero(np.abs(dwp) > 1e-8 * np.abs(dwp).max())
        Qp = pc.matrix(pc.to_numpy(dvp, allow_huge=True)[:, kp])
        M = lifted("entropy inv", pc.inv, pc.diag(pc.vector(dwp[kp].astype(complex)))) @ (pc.conj(Qp).T @ WR @ Qp)
        mup = np.real(pc.to_numpy(lifted("entropy eigvals", pc.eigvals, M)))
    Sp = float(np.sum(mup[np.abs(mup) > 1e-12] * np.log(np.abs(mup[np.abs(mup) > 1e-12]))))
    check("SJ entropy past the limit", abs(Sp - S_ref) < 1e-6 * max(1, abs(S_ref)), got=Sp, ref=S_ref, region=len(R))
    p = os.path.join(tmp, "W.pycauset")
    with T("save W"):
        pc.save(W, p)
    W2 = pc.load(p)
    with T("reloaded W @ x"):
        a = pc.to_numpy(W2 @ pc.vector(x.astype(complex)))
    b = pc.to_numpy(W @ pc.vector(x.astype(complex)))
    check("reloaded W @ x", rel(a, b) < 1e-14)
    del W2, W, V, Vp, Dd, WR, M, c


def st_propagator_k(pc, n, tmp):
    """Massive 2D propagator K = C (m2 I + C)^-1 (compute_k), dense past the limit, vs SciPy LU."""
    import numpy as np
    import scipy.linalg as sla

    c, orc = sprinkle(2, n, 41)
    x = np.random.default_rng(4).standard_normal(n)
    got = {}
    for m2 in (0.5, -3.0):  # PyCauset first, so NumPy's dense copies do not eat the limit
        with T(f"compute_k m2={m2}"):
            K = lifted("compute_k", pc.compute_k, c.C, m2)
        with T("K @ x"):
            got[m2] = pc.to_numpy(K @ pc.vector(x))
        del K
        gc.collect()
    Cf = orc.rows(0, n).astype(float)
    for m2, Kx in got.items():
        # K x = C y with (m2 I + C) y = x
        y = sla.lu_solve(sla.lu_factor(m2 * np.eye(n) + Cf, overwrite_a=True), x)
        check(f"compute_k m2={m2} @ x", rel(Kx, Cf @ y) < 1e-8, rel=rel(Kx, Cf @ y))


STAGE_FN = {
    "small": st_small,
    "big2d": st_big2d,
    "big4d": st_big4d,
    "union": st_union,
    "sj_dense": st_sj_dense,
    "propagator_k": st_propagator_k,
}


def run_stage(name, n, limit, scratch):
    global STAGE
    STAGE = name
    back = Path(scratch) / f"backing_{name}"
    tmp = Path(scratch) / f"files_{name}"
    back.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    import pycauset as pc

    _t = pc.to_numpy
    pc.to_numpy = lambda a, *k, **kw: _t(a, *k, **{"allow_huge": True, **kw})
    pc.set_backing_dir(str(back))
    log(
        "info",
        "start",
        n=n,
        limit=pc.get_memory_limit(),
        env_limit=os.environ.get("PYCAUSET_MEMORY_LIMIT"),
        rss_mb=rss_mb(),
        pycauset=getattr(pc, "__version__", "?"),
    )
    try:
        STAGE_FN[name](pc, n, str(tmp))
    except Exception as e:
        FAILS.append("EXC")
        log("error", type(e).__name__, msg=str(e)[:2000], tb=traceback.format_exc()[-4000:])
    gc.collect()
    shutil.rmtree(tmp, ignore_errors=True)
    nf, sz = backing_files(back)
    check("backing dir empty after del", nf == 0, files=nf, bytes=sz, rss_mb=rss_mb())
    log("info", "end", fails=FAILS)
    return 1 if FAILS else 0


def main():
    global ARGS, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-utc", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--n", type=int, default=None)
    ARGS = ap.parse_args()
    OUT = Path(ARGS.out)
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(ARGS.repo) / "python"))
    if ARGS.stage:
        return run_stage(ARGS.stage, ARGS.n, None, ARGS.dir)
    global STAGE
    STAGE = "driver"
    stop = None
    if ARGS.stop_utc:
        h, m = map(int, ARGS.stop_utc.split(":"))
        stop = dt.datetime.now(dt.timezone.utc).replace(hour=h, minute=m, second=0, microsecond=0)
        if stop < dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1):
            stop += dt.timedelta(days=1)
    commit = subprocess.run(
        ["git", "-C", ARGS.repo, "log", "-1", "--format=%h %s"], capture_output=True, text=True
    ).stdout.strip()
    log("info", "driver start", commit=commit, platform=sys.platform, scale=ARGS.scale)
    summary = {}
    for name, limit, base, cap in STAGES:
        if ARGS.only and name not in ARGS.only:
            continue
        n = max(50, int(base * (ARGS.scale if name != "small" else 1)))
        left = (stop - dt.datetime.now(dt.timezone.utc)).total_seconds() / 60 if stop else 1e9
        if left < 5:
            log("info", "skip (stop time)", which=name)
            summary[name] = "skipped"
            continue
        env = dict(os.environ, PYTHONPATH=str(Path(ARGS.repo) / "python"))
        env.pop("PYCAUSET_MEMORY_LIMIT", None)
        if limit:
            env["PYCAUSET_MEMORY_LIMIT"] = limit
        t0 = time.perf_counter()
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--repo",
            ARGS.repo,
            "--dir",
            ARGS.dir,
            "--out",
            str(OUT),
            "--stage",
            name,
            "--n",
            str(n),
        ]
        try:
            p = subprocess.run(cmd, env=env, timeout=min(cap, left) * 60)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        mins = (time.perf_counter() - t0) / 60
        shutil.rmtree(Path(ARGS.dir) / f"backing_{name}", ignore_errors=True)
        shutil.rmtree(Path(ARGS.dir) / f"files_{name}", ignore_errors=True)
        summary[name] = {"rc": rc, "minutes": round(mins, 2), "n": n, "limit": limit}
        log("info", "stage done", which=name, rc=rc, minutes=round(mins, 2))
    # timings -> benchmarks/db
    try:
        sys.path.insert(0, str(Path(ARGS.repo) / "benchmarks"))
        import benchdb

        run = benchdb.Run("wf_win", None, record=True, profile="pc-queue-workflows")
        for line in open(OUT / "wf_results.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["kind"] == "time" and not r.get("failed"):
                run.add(f"{r['stage']}: {r['name']}", [r["seconds"]], group=r["stage"])
        path = run.save()
        if path:
            shutil.copy(path, OUT / Path(path).name)
            log("info", "benchdb", path=str(path))
    except Exception as e:
        log("error", "benchdb", msg=f"{type(e).__name__}: {e}")
    log("info", "driver end", summary=summary)
    (OUT / "WF_DONE.txt").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
