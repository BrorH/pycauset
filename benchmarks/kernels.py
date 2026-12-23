"""The engine's own kernels on causal-set workloads (the speed work of perf.md, P1-P18): one row
per workload, the best of --repeat wall-clock times, recorded in the database.

    python benchmarks/kernels.py                    # every row
    python benchmarks/kernels.py --only popcount    # the rows of one group (or several)

Groups (``--only``):

* ``popcount``: bit-count kernels: interval abundances (4D n = 40,000 bounded at 10; 2D n = 20,000
  all), a bit dot product (n = 10^8), bit x bit products (n = 4096), the bit count of a causal
  matrix (n = 40,000).
* ``products``: kron and outer of every kind of dtype, and the vector norms (``norm(axis=)``, the
  matrix 1-norm, a vector 3-norm), each beside NumPy's.
* ``sweep``: the dominance sweeps of 2D points (n = 10^5, 10^6): a 4-wide block-product pass,
  ``C @ x`` and the top-10 Pauli-Jordan eigenvalues.
* ``panels``: the routines that read an operand by panels (core/StoredRows.hpp), in RAM
  and in a file, a file also with no room (every panel let go: read from the disk each pass): a
  stepped selection's products (``A[::2, ::-3] @ x``, ``x @ A[::-2, 1::2]``, dense float64 6000 x
  6000), the tiled GEMM (6000 x 600 @ 600 x 6000 from files), ``A.T @ x`` of int8 12000 x 12000
  with a float64 x (the stored panels) and ``v @ H`` of float16 8000 x 8000.
* ``int_product``: ``A @ B`` of int8 operands into int32 (the exact float panels), n = 4000 and 9000,
  in RAM; ``int_product_past_ram`` (not default) the same at n = 24,000 from files in ``--dir``,
  beside a balloon (a 2.3 GB result).
  Each row prints a hash of its result's bytes (a refactor must leave them all unchanged).

Compare two builds on one machine with nothing else running:
``python benchmarks/benchdb.py compare OLD NEW``.
"""

from __future__ import annotations

import argparse
import json
import warnings

import pycauset as pc  # noqa: I001 (before NumPy)

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)  # time the computation, not a cached answer
warnings.simplefilter("ignore")

import numpy as np  # noqa: E402

REC: Run | None = None
REPEAT = 3


def row(group: str, name: str, fn, repeat: int | None = None, **params) -> None:
    fn()  # warm: pages, pools
    t = min(REC.time(fn, repeat or REPEAT, name, group=group, params=params))
    print(json.dumps({"group": group, "op": name, **params, "ms": round(t * 1e3, 3)}), flush=True)


def stored(d: int, n: int, seed: int):
    """A sprinkle as a causal set over stored bits (the bit kernels; a sprinkle keeps its points)."""
    return pc.causet(pc.spacetime.MinkowskiDiamond(d).sprinkle(n, seed=seed).C.copy(), validate=False)


def popcount_rows() -> None:
    d4 = stored(4, 40000, 1)
    row("popcount", "interval_abundances(10)", lambda: d4.interval_abundances(10), d=4, n=40000)
    d2 = stored(2, 20000, 1)
    row("popcount", "interval_abundances()", lambda: d2.interval_abundances(), d=2, n=20000)
    rng = np.random.default_rng(1)
    a, b = pc.vector(rng.random(10**8) < 0.5), pc.vector(rng.random(10**8) < 0.5)
    row("popcount", "bit dot", lambda: a @ b, n=10**8)
    A = pc.matrix(rng.random((4096, 4096)) < 0.5)
    B = pc.matrix(rng.random((4096, 4096)) < 0.5)
    row("popcount", "bit @ bit (int32)", lambda: pc.materialize(A @ B), n=4096)
    C4 = d4.C
    row("popcount", "C.sum() (bit count)", lambda: C4.sum(), d=4, n=40000)


def sweep_rows() -> None:
    # The chart's sweeps (2D from points): a block product pass, and the top-10 solve built on it.
    st = pc.spacetime.MinkowskiDiamond(2)
    rng = np.random.default_rng(2)
    for n in (10**5, 10**6):
        C = st.sprinkle(n, seed=2).C
        P = C - C.T
        X = rng.standard_normal((n, 4))
        row("sweep", "block(C-C.T) pass, w=4", lambda: pc._native._matrix_block_multiply(P, X), d=2, n=n)
        x = pc.vector(rng.standard_normal(n))
        row("sweep", "C @ x", lambda: C @ x, d=2, n=n)
        iD = 0.5j * (C - C.T)
        row("sweep", "eigvalsh(iD, k=10)", lambda: pc.eigvalsh(iD, k=10), repeat=1, d=2, n=n)


def products_rows() -> None:
    # kron and outer (outer is kron of a column and a row) against NumPy's, every kind of dtype.
    for dt in ("bool", "uint8", "int16", "int64", "float32", "float64", "complex128"):
        v = (np.arange(1024) % 3).astype(dt)
        pv = pc.vector(v)
        row("products", "outer", lambda pv=pv: pc.outer(pv, pv), dtype=dt, n=1024, impl="pycauset")
        row("products", "outer", lambda v=v: np.outer(v, v), dtype=dt, n=1024, impl="numpy")
        if not hasattr(pc, "kron"):  # a build from before kron: its outer alone, for old vs new
            continue
        a = (np.random.default_rng(3).random((48, 48)) * 3).astype(dt)
        pa = pc.matrix(a)
        row("products", "kron", lambda pa=pa: pc.kron(pa, pa), dtype=dt, n=48, impl="pycauset")
        row("products", "kron", lambda a=a: np.kron(a, a), dtype=dt, n=48, impl="numpy")
    if not hasattr(pc, "kron"):
        return
    rng = np.random.default_rng(4)
    a = rng.random((2048, 2048))
    pa = pc.matrix(a)
    for ordv in (1, 3):
        row("products", f"norm(ord={ordv}, axis=0)", lambda o=ordv: pc.norm(pa, o, axis=0), n=2048, impl="pycauset")
        row("products", f"norm(ord={ordv}, axis=0)", lambda o=ordv: np.linalg.norm(a, o, axis=0), n=2048,
            impl="numpy")
    row("products", "norm(ord=1) (matrix)", lambda: pc.norm(pa, 1), n=2048, impl="pycauset")
    row("products", "norm(ord=1) (matrix)", lambda: np.linalg.norm(a, 1), n=2048, impl="numpy")
    v = rng.random(10**6)
    pv = pc.vector(v)
    row("products", "norm(vector, ord=3)", lambda: pc.norm(pv, 3), n=10**6, impl="pycauset")
    row("products", "norm(vector, ord=3)", lambda: np.linalg.norm(v, 3), n=10**6, impl="numpy")



def panels_rows() -> None:
    import hashlib

    native = pc._native

    def placed(request, make):
        previous = native._set_thread_placement(request)
        try:
            return make()
        finally:
            native._set_thread_placement(previous)

    def h(y) -> str:
        return hashlib.sha1(np.ascontiguousarray(pc.to_numpy(y, allow_huge=True)).tobytes()).hexdigest()[:12]

    def limited(room, f):
        # f() under no room (room 0: every panel let go after use), `room` bytes beside the
        # process's memory, or the default limit (None).
        old = pc.get_memory_limit()
        try:
            if room == 0:
                pc.set_memory_limit(1)
            elif room is not None:
                private = native._memory_pressure()["process_private"] + native._memory_budget()[1]
                pc.set_memory_limit(private + room)
            return f()
        finally:
            pc.set_memory_limit(old)

    def timed(name, fn, room=None, **params):
        def run():
            out = fn()
            out[0]  # (realized under the limit: a lazy product)
            return out
        sha = h(limited(room, run))
        limited(room, lambda: row("panels", name, run, **params, sha=sha))

    rng = np.random.default_rng(11)
    a = rng.standard_normal((6000, 6000))
    for where, req in (("ram", -2), ("file", 1)):
        A = placed(req, lambda: pc.matrix(a))
        S1, S2 = A[::2, ::-3], A[::-2, 1::2]
        x1, x2 = pc.vector(rng.standard_normal(S1.shape[1])), pc.vector(rng.standard_normal(S2.shape[0]))
        for room in ((None,) if where == "ram" else (None, 0)):
            tag = where if room is None else "disk"
            timed("A[::2, ::-3] @ x", lambda S1=S1, x1=x1: S1 @ x1, room, where=tag)
            timed("x @ A[::-2, 1::2]", lambda S2=S2, x2=x2: x2 @ S2, room, where=tag)
        del A, S1, S2
    previous = native._set_gemm_panel_flops(2e9)  # (the grid of a product 100 times this size)
    try:
        p, q = rng.standard_normal((6000, 600)), rng.standard_normal((600, 6000))
        P, Q = placed(1, lambda: pc.matrix(p)), placed(1, lambda: pc.matrix(q))
        timed("tiled P @ Q", lambda P=P, Q=Q: pc.matmul(P, Q), 120 << 20, where="file")
        del P, Q
    finally:
        native._set_gemm_panel_flops(previous)
    ai = rng.integers(-9, 9, (12000, 12000)).astype(np.int8)  # (another dtype than x: the stored panels)
    vi = pc.vector(rng.standard_normal(12000))
    for where, req in (("ram", -2), ("file", 1)):
        A = placed(req, lambda: pc.matrix(ai))
        for room in ((None,) if where == "ram" else (None, 0)):
            timed("A.T @ x int8", lambda A=A: A.T @ vi, room, where=where if room is None else "disk")
        del A
    hh = rng.standard_normal((8000, 8000)).astype(np.float16)
    v = pc.vector(rng.standard_normal(8000).astype(np.float16))
    for where, req in (("ram", -2), ("file", 1)):
        H = placed(req, lambda: pc.matrix(hh))
        for room in ((None,) if where == "ram" else (None, 0)):
            timed("v @ H float16", lambda H=H: v @ H, room, where=where if room is None else "disk")
        del H


def int_product_rows() -> None:
    # The integer product's exact float panels (cpu::int_product_panels): int8 @ int8 into an
    # int32 result, one band of result rows (n = 4000: 64 MB) and two (n = 9000: 324 MB), in RAM.
    import hashlib
    rng = np.random.default_rng(3)
    for n in (4000, 9000):
        A = pc.matrix(rng.integers(-3, 4, (n, n)).astype(np.int8))
        B = pc.matrix(rng.integers(-3, 4, (n, n)).astype(np.int8))

        def run(A=A, B=B):
            C = A @ B
            C[0, 0]
            return C
        sha = hashlib.sha1(np.ascontiguousarray(pc.to_numpy(run(), allow_huge=True)).tobytes()).hexdigest()[:12]
        row("int_product", "A @ B int8", run, n=n, where="ram", sha=sha)
        del A, B


def int_product_past_ram_rows() -> None:
    # The same product past the memory: int8 n = 24,000 operands (576 MB files in --dir, made once)
    # into a 2.3 GB int32 result. Run it beside a balloon that leaves about 3 GB (on the cloud:
    # 10 GiB held by another process, as benchmarks/residency.py --balloon 10).
    import hashlib
    import os
    n, d = 24000, DIR or "."
    paths = [os.path.join(d, f"int8_{n}_{k}.pycauset") for k in "ab"]
    rng = np.random.default_rng(5)
    for p in paths:
        if not os.path.exists(p):
            pc.save(pc.matrix(rng.integers(-3, 4, (n, n)).astype(np.int8)), p)
    A, B = pc.load(paths[0]), pc.load(paths[1])
    out = {}

    def run():
        C = A @ B
        C[0, 0]
        out["C"] = C
    t = min(REC.time(run, 1, "A @ B int8", group="int_product", params={"n": n, "where": "past ram"}))
    h = hashlib.sha1()
    for r0 in range(0, n, 2000):
        h.update(np.ascontiguousarray(pc.to_numpy(out["C"][r0:r0 + 2000, :], allow_huge=True)).tobytes())
    print(json.dumps({"group": "int_product", "op": "A @ B int8", "n": n, "where": "past ram",
                      "sha": h.hexdigest()[:12], "ms": round(t * 1e3, 3)}), flush=True)


GROUPS = {"popcount": popcount_rows, "sweep": sweep_rows, "products": products_rows, "panels": panels_rows,
          "int_product": int_product_rows,
          "int_product_past_ram": int_product_past_ram_rows}
DIR = None


def main() -> None:
    global REC, REPEAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[], help="groups: " + " ".join(GROUPS))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--dir", default=None, help="int_product_past_ram: where its operand files are made")
    ap.add_argument("--threads", type=int, default=0, help="PyCauset's thread count (0: its default)")
    add_arguments(ap)
    args = ap.parse_args()
    REPEAT = args.repeat
    global DIR
    DIR = args.dir
    if args.threads:
        pc.set_num_threads(args.threads)
    REC = Run("kernels", args, settings={"repeat": args.repeat, "threads": args.threads or pc.get_num_threads()})
    for name, fn in GROUPS.items():
        if (not args.only and name != "int_product_past_ram") or name in args.only:
            fn()
    REC.save()


if __name__ == "__main__":
    main()
