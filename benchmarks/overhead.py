"""The cost of the machine-headroom checks in normal use (no memory pressure): the write gate of
every element write, a loaded file's first write, the long loops' pause check, the disk-reserve
check of a save, the export guard, the planned eigensolvers and the integer product.

    python benchmarks/overhead.py [--label L] [--repeat R]

Run it once per build (PYTHONPATH picks the build; `--label` names it in the run's profile) and
compare the medians. Each call is timed `--repeat` times; the first, warm-up call is not kept.
`--one-value`: only the reads and writes of one element, per call, for each storage that answers them.
`--small`: only calls on 4 x 4 and 32 x 32 matrices, and copies of narrow stored ones, per call.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time

import pycauset as pc  # noqa: I001 (before NumPy)

import numpy as np  # noqa: E402
from benchdb import Run, add_arguments


def one_value(run: Run, repeat: int, calls: int = 2000) -> None:
    """One element read or written by an index, per call: a sample is the mean of `calls` calls."""
    a = np.random.default_rng(0).random((40, 40))
    M, B, Z = pc.matrix(a), pc.matrix(a > 0.5), pc.matrix(a + 1j * a)
    V, W = pc.vector(a[0]), pc.vector(a[0] > 0.5)
    reads = {"float64": M, "bool": B, "complex128": Z, "float32": pc.matrix(a.astype("f4")), "transposed": M.T,
             "scaled": 2 * M, "causal": pc.causal_matrix(np.triu(a > 0.5, 1)), "identity": pc.identity(40)}
    ops = {f"read {k}": (lambda x: lambda: x[3, 7])(x) for k, x in reads.items()}
    ops |= {f"read vector {k}": (lambda x: lambda: x[5])(x) for k, x in (("float64", V), ("bool", W))}
    for k, x, at, value in (("float64", M, (3, 7), 1.5), ("bool", B, (3, 7), True), ("complex128", Z, (3, 7), 1j),
                            ("vector float64", V, 5, 1.5)):
        ops[f"write {k}"] = (lambda x, at, value: lambda: x.__setitem__(at, value))(x, at, value)
    per_call(run, ops, "one value", repeat, calls)


def small_calls(run: Run, repeat: int, calls: int = 2000) -> None:
    """Calls on small matrices, as people make them in loops: a sample is the mean of `calls` calls."""
    a = np.random.default_rng(0).standard_normal((4, 4))
    M, N = pc.matrix(a), pc.matrix((a * 4).astype("i8"))
    v, w, B = pc.vector(a[0]), pc.vector((a[0] * 4).astype("i8")), pc.matrix(np.eye(8))
    exports = {"dense": M, "transpose": M.T, "window": B[1:5, 2:6], "triangle": pc.triu(M)}
    ops = {"A @ v float64": lambda: M @ v, "A @ v int64": lambda: N @ w}
    ops |= {f"np.asarray {k}": (lambda x: lambda: np.asarray(x))(x) for k, x in exports.items()}
    per_call(run, ops, "4 x 4", repeat, calls)
    # What a call costs beside its arithmetic (it weighs no plan: small_call, EntryPlan.cpp).
    for n in (4, 32):
        x = np.random.default_rng(1).random((n, n))
        A, C, D = pc.matrix(x), pc.matrix(x + n * np.eye(n)), pc.diag(pc.vector(x[0]))
        lazy = {"A + A.T": lambda: A + A.T, "A @ A": lambda: A @ A, "D @ D": lambda: D @ D}
        ops = {k: (lambda f: lambda: pc.materialize(f()))(f) for k, f in lazy.items()}
        ops |= {"norm(A)": lambda: pc.norm(A), "A[1:3]": lambda: A[1:3], "A.copy()": A.copy}
        ops |= {"solve(C, A)": lambda: pc.solve(C, A)}
        per_call(run, ops, f"{n} x {n}, its own work", repeat, calls)
    narrow = {f"{m} x {n} {t}": pc.matrix(np.ones((m, n), t))
              for m, n in ((65536, 1), (1, 65536), (16384, 4)) for t in ("int8", "float64")}
    per_call(run, {f"copy {k}": m.copy for k, m in narrow.items()}, "narrow copies", repeat, calls // 4)


def per_call(run: Run, ops: dict, group: str, repeat: int, calls: int) -> None:
    for name, op in ops.items():
        samples = []
        for _ in range(repeat + 1):
            t0 = time.perf_counter()
            for _ in range(calls):
                op()
            samples.append((time.perf_counter() - t0) / calls)
        run.add(name, samples[1:], group=group)
    run.save()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", default="", help="the build's name, kept in the run's profile")
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--one-value", action="store_true", help="only single-element reads and writes, per call")
    ap.add_argument("--small", action="store_true", help="only calls on small and narrow matrices, per call")
    add_arguments(ap)
    a = ap.parse_args()
    run = Run("overhead", a, settings={"build": a.label, "pycauset": os.path.dirname(pc.__file__)})
    if a.one_value:
        return one_value(run, a.repeat)
    if a.small:
        return small_calls(run, a.repeat)
    rng = np.random.default_rng(7)
    tmp = tempfile.mkdtemp(prefix="pycauset-overhead-")
    pc.set_backing_dir(tmp)

    W = pc.zeros((1000, 1000))
    idx = rng.integers(0, 1000, (20000, 2)).tolist()

    def writes():
        for i, j in idx:
            W[i, j] = 1.0

    path = os.path.join(tmp, "m.pycauset")
    pc.save(pc.matrix(rng.standard_normal((2000, 2000))), path)

    def loaded_first_write():
        L = pc.load(path)
        L[0, 0] = 1.0
        L[1, 1] = 2.0

    A = pc.matrix(rng.standard_normal((4000, 4000)))
    B = pc.matrix(rng.standard_normal((2000, 2000)))
    N = pc.matrix(rng.integers(-1000, 1000, (800, 800)), dtype="int64")
    X = rng.standard_normal((500, 500))
    S = pc.matrix(X - X.T)  # skew-symmetric
    cases = [
        ("element writes x20000", writes),
        ("loaded file: load + first writes", loaded_first_write),
        ("A + A.T n=4000", lambda: pc.materialize(A + A.T)),
        ("A @ B n=2000", lambda: pc.materialize(B @ B)),
        ("int64 A @ B n=800", lambda: pc.materialize(N @ N)),
        ("save n=4000 (128 MB)", lambda: pc.save(A, os.path.join(tmp, "s.pycauset"))),
        ("to NumPy n=4000", lambda: np.asarray(A)),
        ("eigvals_skew n=500", lambda: pc.eigvals_skew(S, 500)),
    ]
    for name, fn in cases:
        fn()  # warm-up
        samples = []
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            fn()
            samples.append(time.perf_counter() - t0)
        run.add(name, samples, group="overhead", build=a.label)
        print(f"{name:36s} median {sorted(samples)[len(samples) // 2] * 1e3:9.2f} ms", flush=True)
    print(run.save())


if __name__ == "__main__":
    main()
