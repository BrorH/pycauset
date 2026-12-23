"""The R1 causal-set workloads, PyCauset against the best NumPy / SciPy route (documentation/dev/R1.md §3).

    python benchmarks/causal.py                      # default sizes
    python benchmarks/causal.py --n 2000 8000 --eig-n 1000 2000 --d 2
    python benchmarks/causal.py --only links eigvalsh
    python benchmarks/causal.py --routes points-rows

Three groups:

* order and counting on a causal set sprinkled into the d-dimensional Minkowski diamond, at
  the sizes `--n`;
* the synthetic orders (`pc.synthetic`: transitive percolation, a grid, a chain) at the sizes
  `--n`;
* the Pauli-Jordan matrix iD = (i/2)(C - C^T) (the 2D convention; other dimensions differ by
  the scale and use the links) and its spectrum, at the sizes `--eig-n`.

The sets are sprinkles: they store their points, and the order operations read them. Each
PyCauset row runs once per order route in `--routes` (`pc.set_order_route`): `auto` (the
planner: in 2D a dominance chart over the points; the bits where they pay), `points-rows` (rows
made from the points, without the 2D dominance chart), and `points` or `bits` on request. The
NumPy inputs come from another set of the same points, so that exporting them does not build
the bits of the timed set; the NumPy side is timed once per row.

Lazy results (`C @ C` is a deferred product, `C - C.T` a view over C's bits) are forced with
`pc.materialize` where the row is about computing them.

Each row is `numpy_time / pycauset_time` (above 1: PyCauset is faster), best of `--repeat`
runs. The NumPy side is the fastest plain route a user would write: 0/1 matrices as float32
for BLAS products (exact while counts stay below 2^24; float64 where they may not), bool for
masks and counts, a Python loop of vector operations where NumPy has no kernel (chain ranks),
`np.linalg` / `scipy.sparse.linalg` for the spectra. Inputs are prepared outside the timed
calls. Informal wall-clock numbers: compare runs on one machine, with nothing else running.
"""

from __future__ import annotations

import argparse
import math
import platform
import warnings

import pycauset as pc

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)  # time the computation, not a cached answer
warnings.simplefilter("ignore")  # the documented dtype warnings (bit counting) would flood the table

import numpy as np  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

# --- NumPy routes -------------------------------------------------------------------------

def np_sprinkle(n, d, rng):
    """Uniform points in the unit-height diamond |t| + |x| <= 1, time-ordered, and their order."""
    pts = np.empty((0, d))
    while len(pts) < n:  # rejection from the bounding box
        c = rng.uniform(-1.0, 1.0, size=(2 * n, d))
        c = c[np.abs(c[:, 0]) + np.linalg.norm(c[:, 1:], axis=1) <= 1.0]
        pts = np.vstack([pts, c])
    pts = pts[:n]
    pts = pts[np.argsort(pts[:, 0], kind="stable")]
    C = np.zeros((n, n), dtype=bool)
    for i0 in range(0, n, 512):  # blocks of rows: the full n x n x d broadcast would not fit
        p = pts[i0:i0 + 512, None, :]
        dt = pts[None, :, 0] - p[..., 0]
        C[i0:i0 + 512] = dt * dt > np.sum((pts[None, :, 1:] - p[..., 1:]) ** 2, axis=-1)
        C[i0:i0 + 512] &= dt > 0
    return C


def np_chain_ranks(Cb):
    """rank[j] = length of the longest chain ending at j (C upper triangular)."""
    n = Cb.shape[0]
    rank = np.ones(n, dtype=np.int64)
    for j in range(1, n):
        col = Cb[:j, j]
        if col.any():
            rank[j] = rank[:j][col].max() + 1
    return rank


# --- the table ----------------------------------------------------------------------------

ROWS = []
REC: Run | None = None  # the run being recorded (main)
ROUTE = "auto"  # the order route of the PyCauset rows being run (main)
NP_TIMES = {}  # (group, name, n) -> the NumPy time: timed once, whatever the route


def row(group, name, n, pc_fn, np_fn, repeat, note=""):
    tp = min(REC.time(pc_fn, repeat, name, group=group, params={"impl": "pycauset", "n": n, "route": ROUTE}))
    key = (group, name, n)
    if np_fn is not None and key not in NP_TIMES:
        NP_TIMES[key] = min(REC.time(np_fn, repeat, name, group=group, params={"impl": "numpy", "n": n}, note=note))
    tn = NP_TIMES.get(key, float("nan"))
    if ROUTE != "auto":
        name = f"{name} [{ROUTE}]"
    ROWS.append((group, name, n, tp, tn, note))
    ratio = tn / tp if tp > 0 else float("nan")
    print(f"{group:<8} {name:<48} {n:>7} {tp * 1e3:>11.2f} {tn * 1e3:>11.2f} {ratio:>8.2f}  {note}", flush=True)


def order_rows(n, d, repeat, only):
    sp = pc.spacetime.MinkowskiDiamond(d)
    cs = sp.sprinkle(n, seed=1234)
    C = cs.C
    Cb = np.asarray(sp.sprinkle(n, seed=1234).C)  # the same points; cs keeps answering from its own
    Cf = Cb.astype(np.float32)
    Cd = Cb.astype(np.float64)
    ones_pc = pc.ones(n, dtype="float64")
    want = lambda k: not only or k in only  # noqa: E731

    if want("sprinkle") and ROUTE == "auto":  # the points alone: no order route
        row("order", f"sprinkle ({d}D)", n, lambda: sp.sprinkle(n, seed=7),
            lambda: np_sprinkle(n, d, np.random.default_rng(7)), repeat)
    if want("sprinkle") and ROUTE == "auto":  # a volume element over 8 decades (de Sitter, 4D)
        ds = pc.spacetime.DeSitter(d, eta0=-10.0, eta1=-0.1)
        row("order", f"sprinkle de Sitter ({d}D, eta -10 to -0.1)", n, lambda: ds.sprinkle(n, seed=7), None, repeat)
    if want("relations"):
        row("order", "relation count (fraction)", n, cs.relation_fraction,
            lambda: np.count_nonzero(Cb), repeat)
    if want("links"):
        row("order", "links", n, cs.links, lambda: Cb & ((Cf @ Cf) == 0), repeat, "np: float32 sgemm")
    if want("paths2"):
        row("order", "C @ C (interval sizes)", n, lambda: pc.materialize(C @ C), lambda: Cf @ Cf, repeat,
            "np: float32 sgemm")
    if want("paths3"):
        row("order", "C @ C @ C (3-chains)", n, lambda: pc.matrix_power(C, 3), lambda: Cd @ Cd @ Cd, repeat,
            "np: float64 (counts > 2^24)")
    if want("future"):
        row("order", "future sizes (row sums)", n, lambda: C @ ones_pc, lambda: Cb.sum(axis=1), repeat)
    if want("chain"):
        row("order", "longest chain", n, cs.longest_chain, lambda: np_chain_ranks(Cb), max(1, repeat // 2),
            "np: loop of vector ops")
        row("order", "layers", n, cs.layers, lambda: np.argsort(np_chain_ranks(Cb), kind="stable"),
            max(1, repeat // 2), "np: loop of vector ops")


def np_closure(D):
    """The transitive closure of a strict upper triangle of direct relations, rows from the last
    up (row i: its successors' rows ORed), O(n x relations)."""
    out = D.copy()
    for i in range(D.shape[0] - 2, -1, -1):
        succ = np.flatnonzero(D[i])
        if succ.size:
            out[i] |= out[succ].any(axis=0)
    return out


def np_percolation(n, p, rng):
    return np_closure(np.triu(rng.random((n, n)) < p, 1))


def np_grid(dims):
    n = math.prod(dims)
    C = np.ones((n, n), dtype=bool)
    for x in np.unravel_index(np.arange(n), dims):
        C &= x[:, None] <= x[None, :]
    np.fill_diagonal(C, False)
    return C


def synthetic_rows(n, repeat):
    """The synthetic orders (pc.synthetic), built in the engine; NumPy: dense draws or a dense
    comparison, and the closure above."""
    for p in (0.001, 0.01, 0.1):
        row("synth", f"transitive percolation (p = {p})", n, lambda: pc.synthetic.transitive_percolation(p, n, seed=1),
            lambda: np_percolation(n, p, np.random.default_rng(1)), repeat, "np: dense draws + row closure")
    side = math.isqrt(n)
    row("synth", f"product order ({side} x {side})", side * side, lambda: pc.synthetic.product_order((side, side)),
        lambda: np_grid((side, side)), repeat, "np: dense comparison")
    row("synth", "chain", n, lambda: pc.synthetic.chain(n), lambda: np.triu(np.ones((n, n), bool), 1), repeat,
        "np: np.triu")


def pauli_jordan_rows(n, repeat, only, k):
    sp = pc.spacetime.MinkowskiDiamond(2)
    cs = sp.sprinkle(n, seed=1234)
    C = cs.C
    Cd = np.asarray(sp.sprinkle(n, seed=1234).C).astype(np.float64)  # the same points, another set
    iD = 0.5j * (C - C.T)                     # complex128, a view over C's bits
    iD_np = 0.5j * (Cd - Cd.T)
    iD64 = (C - C.T).astype("complex_float32") * np.complex64(0.5j)
    iD64_np = iD_np.astype(np.complex64)
    A = 0.5 * (C - C.T)                        # the real antisymmetric D, for the Krylov solver
    v_pc = pc.ones(n, dtype="complex_float64")
    v_np = np.ones(n, dtype=np.complex128)
    want = lambda key: not only or key in only  # noqa: E731

    if want("pj_build"):
        row("PJ", "build iD (complex128)", n, lambda: 0.5j * (C - C.T), lambda: 0.5j * (Cd - Cd.T), repeat,
            "pc: a view over the bits")
        row("PJ", "build iD, stored (complex128)", n, lambda: pc.materialize(0.5j * (C - C.T)),
            lambda: 0.5j * (Cd - Cd.T), repeat, "pc: packed antisymmetric")
    if want("pj_matvec"):
        row("PJ", "iD @ v (complex128)", n, lambda: iD @ v_pc, lambda: iD_np @ v_np, repeat)
    if want("eigvalsh"):
        row("PJ", "eigvalsh(iD) complex128", n, lambda: pc.eigvalsh(iD), lambda: np.linalg.eigvalsh(iD_np), 1)
        row("PJ", "eigvalsh(iD) complex64", n, lambda: pc.eigvalsh(iD64), lambda: np.linalg.eigvalsh(iD64_np), 1)
    if want("eigh"):
        row("PJ", "eigh(iD) complex128", n, lambda: pc.eigh(iD), lambda: np.linalg.eigh(iD_np), 1)
        row("PJ", "eigh(iD) complex64", n, lambda: pc.eigh(iD64), lambda: np.linalg.eigh(iD64_np), 1)
    if want("eigvals_skew"):
        row("PJ", "eigvals_skew(D), all", n, lambda: pc.eigvals_skew(A, n), lambda: np.linalg.eigvalsh(iD_np), 1,
            "np: eigvalsh(iD)")
        row("PJ", f"eigvals_skew(D, {k})", n, lambda: pc.eigvals_skew(A, k),
            lambda: spla.eigsh(iD_np, k=k, which="LM", return_eigenvectors=False), 1, "np: scipy eigsh, dense iD")
        row("PJ", f"eig_skew(D, {k})", n, lambda: pc.eig_skew(A, k),
            lambda: spla.eigsh(iD_np, k=k, which="LM"), 1, "np: scipy eigsh, dense iD")
    if want("topk"):
        row("PJ", f"top {k} eigenvalues (Krylov)", n, lambda: pc.eigvals_arnoldi(A, k),
            lambda: spla.eigsh(iD_np, k=k, which="LM", return_eigenvectors=False), 1, "np: scipy eigsh, dense iD")
        row("PJ", f"eigvalsh(iD, k={k})", n, lambda: pc.eigvalsh(iD, k=k),
            lambda: spla.eigsh(iD_np, k=k, which="LM", return_eigenvectors=False), 1, "np: scipy eigsh, dense iD")
        row("PJ", f"eigh(iD, k={k}): top {k} eigenpairs", n, lambda: pc.eigh(iD, k=k),
            lambda: spla.eigsh(iD_np, k=k, which="LM"), 1, "np: scipy eigsh, dense iD")
        row("PJ", f"eigh(iD, k={k}) vs the full eigh", n, lambda: pc.eigh(iD, k=k),
            lambda: np.linalg.eigh(iD_np), 1, "np: np.linalg.eigh, all pairs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[2000, 8000])
    ap.add_argument("--eig-n", type=int, nargs="+", default=[1000, 3000])
    ap.add_argument("--d", type=int, default=4, help="dimension of the sprinkled diamond (order rows)")
    ap.add_argument("--k", type=int, default=20, help="eigenvalues for the Krylov row")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=[], help="row keys: sprinkle (2 spaces) relations links paths2 paths3 "
                    "future chain synthetic pj_build pj_matvec eigvalsh eigh eigvals_skew topk")
    ap.add_argument("--routes", nargs="+", default=["auto", "points-rows"],
                    choices=["auto", "points", "points-rows", "bits"],
                    help="order routes of the PyCauset rows (pc.set_order_route)")
    add_arguments(ap)
    a = ap.parse_args()
    only = set(a.only)
    global REC, ROUTE
    REC = Run("causal", a, settings={"d": a.d, "k": a.k, "repeat": a.repeat, "routes": a.routes})

    info = pc._native._blas_info()
    print(f"{platform.system()} {platform.machine()}, {platform.python_version()}, NumPy {np.__version__}, "
          f"OpenBLAS threads {info.get('threads')}, pycauset {pc.__version__}")
    print(f"{'group':<8} {'operation':<48} {'n':>7} {'pycauset ms':>11} {'numpy ms':>11} {'np/pc':>8}")
    order_keys = {"sprinkle", "relations", "links", "paths2", "paths3", "future", "chain", "synthetic"}
    for ROUTE in a.routes:
        previous = pc.set_order_route(ROUTE)
        try:
            if not only or only & order_keys:
                for n in a.n:
                    order_rows(n, a.d, a.repeat, only)
                    if (not only or "synthetic" in only) and ROUTE == "auto":  # no order route
                        synthetic_rows(n, a.repeat)
            if not only or only - order_keys:
                for n in a.eig_n:
                    pauli_jordan_rows(n, a.repeat, only, a.k)
        finally:
            pc.set_order_route(previous)
    ratios = [tn / tp for *_, tp, tn, _ in ROWS if tp > 0 and not math.isnan(tn)]
    if ratios:
        below = sum(r < 1.0 for r in ratios)
        print(f"\n{len(ratios)} rows; geometric mean np/pc {math.exp(sum(map(math.log, ratios)) / len(ratios)):.2f}; "
              f"{below} below parity")
    REC.save()


if __name__ == "__main__":
    main()
