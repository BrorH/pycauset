"""Everyday operations at small, medium and large sizes, for comparing two builds in turns.

    PYTHONPATH=<build>/python python benchmarks/ab_sweep.py --label base [--only GROUP ...]
    PYTHONPATH=<build>/python python benchmarks/ab_sweep.py --label head --past-ram DIR

Element-wise, products, reductions, indexing and slices, transposes, solves, eigenvalues,
causal and bit matrices, in several dtypes. Each case is timed `--repeat` times after one
warm-up call (calls under ~2 ms are looped and the per-call mean kept as one sample). Run the
two builds alternately on one machine (base, head, base, head, ...) and compare the runs with
`benchdb.py compare`; `--label` names the build in the run's profile.

`--past-ram DIR`: the memory limit is set to `--limit-mb` (default 256 MB) and the backing
directory to DIR, so the large operands and results live in files; the large sizes are used
only. Measure the disk next to such a run (its speed is recorded in the profile by `--disk-mbs`).
"""

from __future__ import annotations

import argparse
import os
import time

import pycauset as pc  # noqa: I001 (before NumPy)

import numpy as np  # noqa: E402
from benchdb import Run, add_arguments

# Time the computation, not the derived-value cache (a repeated det / inv / eigvalsh of one
# operand is a cache hit); value ranges stay remembered, as by default (tests/atlas/timing.py).
pc._native._set_derived_cache(False)
pc._native._keep_value_ranges(True)


def M(x):
    return pc.materialize(x)


def cases(size: str, rng):
    n = {"small": 16, "medium": 400, "large": 2000, "past": 6000}[size]
    out = []

    def dense(dt):
        if dt.startswith("complex"):
            a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        elif dt.startswith("int"):
            a = rng.integers(-50, 50, (n, n))
        else:
            a = rng.standard_normal((n, n))
        return pc.matrix(a.astype(dt))

    for dt in ("float64", "float32", "int32", "complex128"):
        A, B = dense(dt), dense(dt)
        v = pc.vector(np.ones(n, dtype=dt))
        g = "elementwise"
        out += [
            (g, f"A+B {dt}", lambda A=A, B=B: M(A + B)),
            (g, f"A*B {dt}", lambda A=A, B=B: M(A * B)),
            (g, f"A+1 {dt}", lambda A=A: M(A + 1)),
        ]
        if dt != "complex128":
            out.append((g, f"A<B {dt}", lambda A=A, B=B: M(A < B)))
        if dt in ("float64", "float32"):
            out.append((g, f"exp(A) {dt}", lambda A=A: M(pc.exp(A))))
        g = "products"
        if size != "past" or dt == "float64":
            out.append((g, f"A@B {dt}", lambda A=A, B=B: M(A @ B)))
        out.append((g, f"A@v {dt}", lambda A=A, v=v: M(A @ v)))
        g = "reductions"
        out += [
            (g, f"sum {dt}", lambda A=A: pc.sum(A)),
            (g, f"sum axis0 {dt}", lambda A=A: M(pc.sum(A, axis=0))),
            (g, f"sum axis1 {dt}", lambda A=A: M(pc.sum(A, axis=1))),
        ]
        if dt != "complex128":
            out.append((g, f"max {dt}", lambda A=A: pc.max(A)))
        g = "indexing"
        h = n // 2
        idx = rng.integers(0, n, max(1, n // 4))
        out += [
            (g, f"A[i,j] {dt}", lambda A=A: A[1, 2]),
            (g, f"A[a:b,c:d] {dt}", lambda A=A, h=h: M(A[h // 2:h + h // 2, 1:h + 1])),
            (g, f"A[idx] {dt}", lambda A=A, idx=idx: M(A[idx])),
            (g, f"row A[i] {dt}", lambda A=A: M(A[3])),
            (g, f"A.T copy {dt}", lambda A=A: M(A.T + 0)),
            (g, f"to_numpy {dt}", lambda A=A: np.asarray(A)),
        ]
        if dt != "complex128":
            out.append((g, f"A[A>0] {dt}", lambda A=A: M(A[A > 0])))
        # NumPy's time on the same machine, the bound test_fancy_indexing holds us to (in RAM: past it, the
        # export is refused by design)
        if dt == "float64" and size != "past":
            a64 = np.asarray(A)
            out.append((g, "NumPy a[a>0] float64", lambda a64=a64: a64[a64 > 0]))
        if dt in ("float64", "float32", "complex128") and size != "past":
            S = M(A + A.T.conj()) if dt == "complex128" else M(A + A.T)
            Sh = pc.hermitian(S) if dt == "complex128" else pc.symmetric(S)
            g = "linalg"
            out += [
                (g, f"solve(A,v) {dt}", lambda A=A, v=v: M(pc.solve(A, v))),
                (g, f"inv {dt}", lambda A=A: M(pc.inv(A))),
                (g, f"det {dt}", lambda A=A: pc.det(A)),
                (g, f"eigvalsh {dt}", lambda Sh=Sh: M(pc.eigvalsh(Sh))),
            ]
            if n <= 400:
                out.append((g, f"eigvals {dt}", lambda A=A: M(pc.eigvals(A))))
    # causal and bit matrices
    nc = {"small": 32, "medium": 2000, "large": 8000, "past": 30000}[size]
    st = pc.spacetime.MinkowskiDiamond(4)
    cs = st.sprinkle(nc, seed=8)
    C = cs.C
    pc._native._build_bits(C)
    x = pc.vector(rng.standard_normal(nc))
    D = M(C + 0) if size != "past" else None
    g = "causal"
    out += [
        (g, "sprinkle 4D", lambda: st.sprinkle(nc, seed=9)),
        (g, "C@x", lambda: M(C @ x)),
        (g, "(C-C.T)@x", lambda: M((C - C.T) @ x)),
        (g, "sum axis1 (future sizes)", lambda: M(pc.sum(C, axis=1))),
        (g, "count_nonzero C", lambda: pc.count_nonzero(C)),
        (g, "C & C.T", lambda: M(C & C.T)),
        (g, "C[i,j]", lambda: C[1, 2]),
        (g, "C[a:b,c:d]", lambda: M(C[nc // 4:nc // 2, nc // 4:nc // 2])),
        (g, "C.T copy", lambda: M(C.T | C.T)),
    ]
    if nc <= 8000:
        out += [
            (g, "C@C", lambda: M(C @ C)),
            (g, "links", lambda: cs.links()),
            (g, "longest chain", lambda: cs.longest_chain()),
        ]
    if D is not None:
        out.append((g, "float C + 0 -> astype", lambda: M(C + 0)))
    if nc <= 2000:
        PJ = pc.pauli_jordan(cs) if hasattr(pc, "pauli_jordan") else None
        if PJ is not None:
            out.append((g, "eigvalsh PJ", lambda PJ=PJ: M(pc.eigvalsh(PJ))))
    return n, nc, out


def time_case(fn, repeat: int, budget_s: float) -> list[float]:
    fn()  # warm-up
    t0 = time.perf_counter()
    fn()
    one = time.perf_counter() - t0
    inner = max(1, min(2000, int(2e-3 / max(one, 1e-7))))
    samples = []
    deadline = time.perf_counter() + budget_s
    for k in range(repeat):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        samples.append((time.perf_counter() - t0) / inner)
        if k >= 2 and time.perf_counter() > deadline:
            break
    return samples


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True, help="the build's name (e.g. base-5336bc7), kept in the profile")
    ap.add_argument("--sizes", nargs="+", default=["small", "medium", "large"])
    ap.add_argument("--only", nargs="*", default=[], help="groups: elementwise products reductions "
                    "indexing linalg causal")
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--budget", type=float, default=6.0, help="seconds per case, at least 3 samples")
    ap.add_argument("--past-ram", default=None, metavar="DIR")
    ap.add_argument("--limit-mb", type=int, default=256)
    ap.add_argument("--disk-mbs", default="", help="the disk's measured speed next to this run (write/read MB/s)")
    add_arguments(ap)
    a = ap.parse_args()
    settings = {"build": a.label, "pycauset": os.path.dirname(pc.__file__), "threads": pc.get_num_threads()}
    if a.past_ram:
        os.makedirs(a.past_ram, exist_ok=True)
        pc.set_backing_dir(a.past_ram)
        pc.set_memory_limit(a.limit_mb << 20)
        a.sizes = ["past"]
        settings.update(past_ram=True, memory_limit_mb=a.limit_mb, disk_mbs=a.disk_mbs)
    run = Run("ab_sweep", a, settings=settings)
    rng = np.random.default_rng(7)
    for size in a.sizes:
        n, nc, cs = cases(size, rng)
        for group, name, fn in cs:
            if a.only and group not in a.only:
                continue
            try:
                s = time_case(fn, a.repeat, a.budget)
            except Exception as e:  # a case one build cannot run is reported, not fatal
                print(f"{size:6s} {group:11s} {name:28s} ERROR {type(e).__name__}: {e}", flush=True)
                continue
            run.add(name, s, group=group, params={"size": size, "n": nc if group == "causal" else n},
                    build=a.label)
            med = sorted(s)[len(s) // 2]
            print(f"{size:6s} {group:11s} {name:28s} {med * 1e3:10.4f} ms", flush=True)
        run.save()
    print(run.save())


if __name__ == "__main__":
    main()
