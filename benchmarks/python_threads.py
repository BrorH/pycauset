"""Python threads calling the engine at once, against the same calls in a row (catalog 680, 681).

    python benchmarks/python_threads.py
    python benchmarks/python_threads.py --threads 4 --label new

For each operation and size, `--threads` matrices are made and each one's call is timed two ways:
one after another on one thread ("row"), and each on its own Python thread, all started together
("at once"). "at once" / "row" is the speedup the threads gave: 1 / threads when the calls share
the cores perfectly, 1 when they run one at a time, above 1 when they get in each other's way
(catalog 680: four threads each calling det of 600 x 600 were 8.8x slower at once).

`gil` times the longest stretch a Python thread that only counts is kept from running while
another thread makes one call (catalog 681: the GIL kept for the whole of eig of 500 x 500).
`--label` names the build measured (old / new) in the run's profile.
"""

from __future__ import annotations

import argparse
import threading
import time

import pycauset as pc  # noqa: I001 (before NumPy: its BLAS thread defaults must be set first)

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)  # every call computes

import numpy as np  # noqa: E402

OPS = {
    "det": pc.det,
    "inv": pc.inv,
    "solve": lambda a: pc.solve(a, a),
    "svd": pc.svd,
    "eigvals": pc.eigvals,
    "eig": pc.eig,
    "matmul": lambda a: pc.materialize(a @ a),
}
CASES = [("det", 200), ("det", 600), ("det", 1500), ("inv", 300), ("inv", 800), ("solve", 600),
         ("svd", 150), ("svd", 300), ("eigvals", 150), ("eig", 300), ("matmul", 150), ("matmul", 600)]


def row(f, mats, repeat):
    t0 = time.perf_counter()
    for _ in range(repeat):
        for m in mats:
            f(m)
    return (time.perf_counter() - t0) / repeat


def at_once(f, mats, repeat):
    def work(m):
        for _ in range(repeat):
            f(m)

    threads = [threading.Thread(target=work, args=(m,)) for m in mats]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return (time.perf_counter() - t0) / repeat


def gil_gap(f, m):
    """The longest time a counting thread went without running while `f(m)` ran."""
    stop = threading.Event()
    ticks = []

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())

    t = threading.Thread(target=tick)
    t.start()
    time.sleep(0.01)
    t0 = time.perf_counter()
    f(m)
    t1 = time.perf_counter()
    stop.set()
    t.join()
    seen = [t0] + [x for x in ticks if t0 < x < t1] + [t1]
    return max(b - a for a, b in zip(seen, seen[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=5, help="calls per thread in one sample")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--label", default="", help="the build measured (old / new)")
    add_arguments(ap)
    a = ap.parse_args()
    rec = Run("python_threads", a, settings={"label": a.label, "python_threads": a.threads,
                                             "engine_threads": pc.get_num_threads()})
    rng = np.random.default_rng(0)
    print(f"{'op':>8} {'n':>5} {'row ms':>9} {'at once ms':>11} {'ratio':>6} {'gil ms':>7}")
    for op, n in CASES:
        f = OPS[op]
        mats = [pc.matrix(rng.standard_normal((n, n))) for _ in range(a.threads)]
        for m in mats:  # warm
            f(m)
        params = {"n": n, "threads": a.threads}
        r = [row(f, mats, a.repeat) for _ in range(a.samples)]
        p = [at_once(f, mats, a.repeat) for _ in range(a.samples)]
        g = [gil_gap(f, mats[0]) for _ in range(a.samples)]
        rec.add("row", r, group=op, params=params)
        rec.add("at_once", p, group=op, params=params)
        rec.add("gil_gap", g, group=op, params=params)
        rec.add("ratio", min(p) / min(r), group=op, params=params, unit="ratio")
        print(f"{op:>8} {n:>5} {min(r) * 1e3:9.2f} {min(p) * 1e3:11.2f} {min(p) / min(r):6.2f} {min(g) * 1e3:7.2f}",
              flush=True)
    rec.save()


if __name__ == "__main__":
    main()
