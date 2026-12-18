"""The speed gate: instructions per call of a fixed set of operations, under callgrind.

Wall-clock time on a shared machine moves by 10-20% between runs; an instruction count moves by
well under 1%. Each case runs single-threaded on fresh operands (no derived-value cache hits)
twice under callgrind, once with the operation applied `reps` times and once without, and the
difference divided by `reps` is the operation's cost. Two builds are compared case by case.

    python tools/speed_gate.py BASE_PYTHONPATH NEW_PYTHONPATH [--cases substr,...] [--jobs 4]

    python tools/speed_gate.py --base-run latest NEW_PYTHONPATH

The second form compares against counts an earlier run recorded in the benchmark database
(benchmarks/benchdb.py; `latest`: the newest `speed_gate` run there, or a run's file or name).
Every run records the new build's counts there (`--no-record`, `--db`, `--profile` as in
benchdb): the batch benchmark (.github/workflows/batch-bench.yml) commits them for the next one.

Fails (exit 1) when a case costs more than 2% more instructions in the new build. A case over the
limit is measured again, alone, and each build keeps its lower count: the engine's idle threads
spin-wait for a while before they sleep, and how long depends on the machine's load (a loaded
machine moved a few cases by 3-10%; alone they agree to 0.01%). Threaded and
memory-bound behaviour (page faults, bandwidth) is not visible here: time those cases with
interleaved runs and list what is waved through as noise on the re-check list.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks"))
import benchdb  # noqa: E402

N = 1024
REPS = 6

# name -> (setup building one fresh operand set `o` from rng, the operation on `o`)
DENSE = "pc.matrix(rng.integers(0, 100, (N, N)).astype('{dt}'))"
CASES: dict[str, tuple[str, str]] = {}
DTYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "float32", "float64",
          "complex64", "complex128")
for dt in DTYPES:
    m = DENSE.format(dt=dt)
    CASES[f"{dt} A+B"] = (f"({m}, {m})", "o[0] + o[1]")
    CASES[f"{dt} A*B"] = (f"({m}, {m})", "o[0] * o[1]")
    CASES[f"{dt} A+1"] = (f"({m},)", "o[0] + 1")
    CASES[f"{dt} A<B"] = (f"({m}, {m})", "o[0] < o[1]")
    CASES[f"{dt} sum"] = (f"({m},)", "pc.sum(o[0])")
    CASES[f"{dt} sum axis0"] = (f"({m},)", "pc.sum(o[0], axis=0)")
    CASES[f"{dt} sum axis1"] = (f"({m},)", "pc.sum(o[0], axis=1)")
    CASES[f"{dt} max"] = (f"({m},)", "pc.max(o[0])")
    CASES[f"{dt} A.T+1"] = (f"({m},)", "o[0].T + 1")
    CASES[f"{dt} astype f64"] = (f"({m},)", "o[0].astype('float64')")
for dt in ("float32", "float64"):
    m = DENSE.format(dt=dt)
    CASES[f"{dt} exp"] = (f"({m},)", "pc.exp(o[0])")
    CASES[f"{dt} A@x"] = (f"({m}, pc.vector(rng.random(N)))", "o[0] @ o[1]")
    CASES[f"{dt} triu+1"] = (f"(pc.matrix(np.triu(rng.random((N, N)).astype('{dt}'))),)", "o[0] + 1")
BITS = "pc.matrix(np.triu(rng.random((N, N)) < 0.3, 1))"
CASES.update({
    "bits C+C": (f"({BITS}, {BITS})", "o[0] + o[1]"),
    "bits C&C": (f"({BITS}, {BITS})", "o[0] & o[1]"),
    "bits C+1": (f"({BITS},)", "o[0] + 1"),
    "bits 2.5*C+1": (f"({BITS},)", "2.5 * o[0] + 1"),
    "bits C-C.T": (f"({BITS},)", "o[0] - o[0].T"),
    "bits sum": (f"({BITS},)", "pc.sum(o[0])"),
    "bits sum axis0": (f"({BITS},)", "pc.sum(o[0], axis=0)"),
    "bits sum axis1": (f"({BITS},)", "pc.sum(o[0], axis=1)"),
    "bits C@x": (f"({BITS}, pc.vector(rng.random(N)))", "o[0] @ o[1]"),
    "bits asarray": (f"({BITS},)", "np.asarray(o[0])"),
    "diag D+D": ("(pc.matrix(np.diag(rng.random(N))),) * 2", "o[0] + o[1]"),
    "sym S*2+1": ("(pc.matrix((lambda a: a + a.T)(rng.random((N, N)))),)", "o[0] * 2 + 1"),
})

IDX = "np.random.default_rng(1).integers(0, N, N // 2)"
for dt in ("int8", "float16", "float32", "float64", "complex128"):
    m = DENSE.format(dt=dt)
    CASES[f"{dt} A[idx]"] = (f"({m}, {IDX})", "o[0][o[1]]")
    CASES[f"{dt} A.T[idx]"] = (f"({m}, {IDX})", "o[0].T[o[1]]")
    CASES[f"{dt} trace"] = (f"({m},)", "pc.trace(o[0])")
CASES.update({
    "float64 S[idx]": ("(pc.matrix((lambda a: a + a.T)(rng.random((N, N)))), " + IDX + ")", "o[0][o[1]]"),
    "float64 U[a:b, c:d]": ("(pc.matrix(np.triu(rng.random((N, N)))),)", "o[0][10:500, 20:900]"),
    "int32 2*U[idx]": ("(pc.matrix(np.triu(rng.integers(0, 9, (N, N)).astype('int32'))), " + IDX + ")",
                       "(2 * o[0])[o[1]]"),
    "bits C[idx]": (f"({BITS}, {IDX})", "o[0][o[1]]"),
    "bits 2.5*C[idx]": (f"({BITS}, {IDX})", "(2.5 * o[0])[o[1]]"),
})

# Linear algebra (the BLAS / LAPACK calls) at n = 128, every BLAS type.
SQ = "pc.matrix((lambda a: a @ a.conj().T + 128 * np.eye(128))(rng.random((128, 128)) + {im}).astype('{dt}'))"
for dt, im in (("float32", "0"), ("float64", "0"), ("complex64", "1j * rng.random((128, 128))"),
               ("complex128", "1j * rng.random((128, 128))")):
    m = SQ.format(dt=dt, im=im)
    CASES[f"{dt} A@B"] = (f"({m}, {m})", "o[0] @ o[1]")
    for op in ("solve", "lstsq"):
        CASES[f"{dt} {op}"] = (f"({m}, {m})", f"pc.{op}(o[0], o[1])")
    for op in ("inv", "det", "eigh", "eigvals", "svd", "qr", "cholesky"):
        CASES[f"{dt} {op}"] = (f"({m},)", f"pc.{op}(o[0])")
    CASES[f"{dt} triu inv"] = (f"(pc.matrix(np.triu({m}.__array__())),)", "pc.inv(o[0])")

OBJECTS = re.compile(r"_pycauset|libm\.so|openblas|libgomp|libstdc\+\+")

SCRIPT = """
import numpy as np, pycauset as pc
pc.set_num_threads(1)
rng = np.random.default_rng(0)
N = {n}
sets = [{setup} for _ in range({reps})]
for o in sets[:{apply}]:
    r = {op}
"""


def instructions(pythonpath: str, setup: str, op: str, apply: int) -> int:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(SCRIPT.format(n=N, setup=setup, reps=REPS, apply=apply, op=op))
        path = f.name
    try:
        env = dict(os.environ, PYTHONPATH=pythonpath, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        out = path + ".cg"
        r = subprocess.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={out}", sys.executable, path],
                           env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"callgrind failed: {r.stderr[-2000:]}")
        ann = subprocess.run(["callgrind_annotate", "--threshold=100", out], capture_output=True, text=True).stdout
        # The engine and the native libraries it calls; not the interpreter nor libc (Python's
        # allocator and collector run there and move by a few hundred thousand instructions
        # between identical runs; the engine's memcpy / memset are left out with them).
        total = 0
        for line in ann.splitlines():
            m = re.match(r"\s*([\d,]+)\s.*\[(.*)\]\s*$", line)
            if m and OBJECTS.search(m.group(2)):
                total += int(m.group(1).replace(",", ""))
        os.unlink(out)
        return total
    finally:
        os.unlink(path)


def per_call(pythonpath: str, case: str) -> float:
    setup, op = CASES[case]
    return (instructions(pythonpath, setup, op, REPS) - instructions(pythonpath, setup, op, 0)) / REPS


def base_counts(spec: str, db, profile: str) -> dict[str, float]:
    if spec == "latest":  # the newest speed_gate run made under this run's profile
        found = [p for p in benchdb.runs(db) if p.name.endswith("_speed_gate.json")
                 and benchdb.load(p).get("profile", {}).get("name") == profile]  # (benchdb.py latest)
        if not found:
            print(f"no speed_gate run of profile {profile} in the database: nothing to compare with", file=sys.stderr)
            return {}
        spec = str(found[-1])
    run = benchdb.load(benchdb.find(spec, db))
    print(f"base: {run['commit_info']['id'][:8]} ({run['datetime'][:19]})\n")
    return {b["name"]: b["stats"]["min"] for b in run["benchmarks"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="BASE_PYTHONPATH NEW_PYTHONPATH, or NEW_PYTHONPATH with --base-run")
    ap.add_argument("--base-run", help="base counts from the benchmark database: `latest` or a run")
    ap.add_argument("--cases", default="")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=float, default=1.02)
    benchdb.add_arguments(ap)
    args = ap.parse_args()
    if len(args.paths) != (1 if args.base_run else 2):
        ap.error("give BASE_PYTHONPATH NEW_PYTHONPATH, or --base-run latest NEW_PYTHONPATH")
    new_path = args.paths[-1]
    names = [c for c in CASES if not args.cases or any(s in c for s in args.cases.split(","))]
    saved = base_counts(args.base_run, args.db or benchdb.DB, args.profile) if args.base_run else None
    with ThreadPoolExecutor(args.jobs) as pool:
        new = dict(zip(names, pool.map(lambda c: per_call(new_path, c), names)))
        if saved is None:
            base = dict(zip(names, pool.map(lambda c: per_call(args.paths[0], c), names)))
    if saved is not None:
        names = [c for c in names if c in saved]  # a case added since has nothing to compare with
        base = {c: saved[c] for c in names}
    for c in [c for c in names if new[c] > args.limit * base[c]]:
        if saved is None:
            base[c] = min(base[c], per_call(args.paths[0], c))
        new[c] = min(new[c], per_call(new_path, c))
    rec = benchdb.Run("speed_gate", args, settings={"tool": "valgrind callgrind", "threads": 1, "n": N, "reps": REPS,
                                                     "build": new_path or "installed"})
    for c in new:
        rec.add(c, new[c], group="instructions", unit="instructions")
    rec.save()
    bad = []
    print("| case | base | new | new / base |\n|---|---|---|---|")
    for c in names:
        ratio = new[c] / base[c] if base[c] > 0 else float("inf")
        flag = " **slower**" if ratio > args.limit else ""
        print(f"| {c} | {base[c]:,.0f} | {new[c]:,.0f} | {ratio:.3f}{flag} |")
        if ratio > args.limit:
            bad.append(c)
    if bad:
        print(f"\n{len(bad)} case(s) above {args.limit:.2f}x: {', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
