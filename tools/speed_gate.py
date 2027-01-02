"""The speed gate: instructions per call of a fixed set of operations, under callgrind.

Wall-clock time on a shared machine moves by 10-20% between runs; an instruction count moves by
well under 1%. Each case runs single-threaded on fresh operands (no derived-value cache hits)
under callgrind, which counts the calling thread call by call, between marks (MARKS): start-up, the
operands and the engine's background thread are not in the count. (It was the difference of two
whole runs, with and without the calls: their start-ups differ by more than a small case costs, so
cheap cases came out at or below zero, catalog 869.) The case's cost is the cheapest of `reps`
calls, each begun with a fresh reading of the machine's memory: a call that finds the last one
older than 50 ms takes its own, about 12,000 instructions, and how often depends on the machine's
load. A result that would be lazy is computed; a case that leaves one uncomputed is an error, since
it would count only the building of the expression. Two builds are compared case by case.

    python tools/speed_gate.py BASE_PYTHONPATH NEW_PYTHONPATH [--cases substr,...] [--jobs 4]

    python tools/speed_gate.py --base-run latest NEW_PYTHONPATH

The second form compares against counts an earlier run recorded in the benchmark database
(benchmarks/benchdb.py; `latest`: the newest `speed_gate` run there, or a run's file or name).
Every run records the new build's counts there (`--no-record`, `--db`, `--profile` as in
benchdb): the batch benchmark (.github/workflows/batch-bench.yml) commits them for the next one.

Fails (exit 1) when a case costs more than 2% more instructions in the new build. A case over the
limit is measured again, alone, and each build keeps its lower count (a call long enough to take a
reading of the memory takes more of them on a loaded machine). A case with no base count, or one
that is not above zero, cannot be judged: it is listed as "not judged" with its numbers, neither a
pass nor a regression. Threaded and
memory-bound behaviour (page faults, bandwidth) is not visible here: time those cases with
interleaved runs and list what is waved through as noise on the re-check list.
"""
from __future__ import annotations

import argparse
import atexit
import functools
import os
import re
import shutil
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
COMPUTED = "pc._native.materialize({})"  # a lazy result, computed
CASES: dict[str, tuple[str, str]] = {}
DTYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "float32", "float64",
          "complex64", "complex128")
for dt in DTYPES:
    m = DENSE.format(dt=dt)
    lazy = dt in ("int64", "float32", "float64", "complex64", "complex128")  # (the others are computed at once)
    for op in "+*":
        CASES[f"{dt} A{op}B" + ", computed" * lazy] = (f"({m}, {m})", COMPUTED.format(f"o[0] {op} o[1]") if lazy
                                                       else f"o[0] {op} o[1]")
    CASES[f"{dt} A+1"] = (f"({m},)", "o[0] + 1")
    CASES[f"{dt} A<B"] = (f"({m}, {m})", "o[0] < o[1]")
    CASES[f"{dt} sum"] = (f"({m},)", "pc.sum(o[0])")
    CASES[f"{dt} sum axis0"] = (f"({m},)", "pc.sum(o[0], axis=0)")
    CASES[f"{dt} sum axis1"] = (f"({m},)", "pc.sum(o[0], axis=1)")
    CASES[f"{dt} max"] = (f"({m},)", "pc.max(o[0])")
    CASES[f"{dt} A.T+1"] = (f"({m},)", "o[0].T + 1")
    CASES[f"{dt} astype f64" + ", computed" * (dt != "float64")] = (
        f"({m},)", COMPUTED.format("o[0].astype('float64')") if dt != "float64" else "o[0].astype('float64')")
for dt in ("float32", "float64"):
    m = DENSE.format(dt=dt)
    CASES[f"{dt} exp"] = (f"({m},)", "pc.exp(o[0])")
    CASES[f"{dt} A@x"] = (f"({m}, pc.vector(rng.random(N)))", "o[0] @ o[1]")
    CASES[f"{dt} triu+1"] = (f"(pc.matrix(np.triu(rng.random((N, N)).astype('{dt}'))),)", "o[0] + 1")
# Narrow matrices, where what a column walk does once a row is most of the time.
for rows, cols in ((1 << 18, 1), (1 << 16, 4)):
    m = f"pc.matrix(rng.random(({rows}, {cols})) + 0.1)"
    for op, call in (("any", "o[0].any(axis=0)"), ("all", "o[0].all(axis=0)"), ("nanmean", "pc.nanmean(o[0], axis=0)"),
                     ("sum", "pc.sum(o[0], axis=0)"), ("max", "pc.max(o[0], axis=0)")):
        CASES[f"float64 {op} axis0 of {rows} x {cols}"] = (f"({m},)", call)
    for dt in ("complex64", "complex128"):
        CASES[f"{dt} sum axis0 of {rows} x {cols}"] = (
            f"(pc.matrix((rng.random(({rows}, {cols})) + 0.1).astype('{dt}')),)", "pc.sum(o[0], axis=0)")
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
    "diag D+D, computed": ("(pc.matrix(np.diag(rng.random(N))),) * 2", COMPUTED.format("o[0] + o[1]")),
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

# Narrow matrices, 65,536 values: a cost for each stored row shows here and not on a square. As they are and turned, in
# memory and from a file.
for rows, cols in ((1 << 16, 1), (1 << 14, 4), (1, 1 << 16)):
    for dt in ("int8", "float64"):
        m = f"pc.matrix(rng.integers(0, 100, ({rows}, {cols})).astype('{dt}'))"
        for where, one in (("memory", m), ("file", f"saved({m})")):
            for turned in ("", ".T"):
                name = f"{dt} {rows}x{cols}{turned} in {where}"
                CASES[f"{name}: copy"] = (f"({one},)", f"o[0]{turned}.copy()")
                CASES[f"{name}: +1"] = (f"({one},)", COMPUTED.format(f"o[0]{turned} + 1"))
                CASES[f"{name}: astype f32"] = (f"({one},)", COMPUTED.format(f"o[0]{turned}.astype('float32')"))

# Small assignments, which people make in loops: their cost is their setup.
for dt in ("bool", "float64"):
    m = f"pc.matrix((rng.random((32, 32)) * 2).astype('{dt}'))"
    for name, key, values in (
        ("whole", "slice(None)", m),
        ("window", "(slice(1, None), slice(1, None))", m + "[1:, 1:].copy()"),
        ("rows", "np.arange(0, 32, 2)", m + "[::2].copy()"),
        ("cols", "(slice(None), np.arange(0, 32, 2))", m + "[:, ::2].copy()"),
        ("mask", "pc.matrix(np.arange(1024).reshape(32, 32) % 2 == 0)", m + "[:16].reshape(512).copy()"),
        ("pairs", "(np.arange(32), np.arange(32))", m + "[0].copy()"),
        ("one value", "(3, 4)", "True"),
    ):
        CASES[f"{dt} 32x32 A[{name}] = B"] = (f"({m}, {key}, {values})", "o[0].__setitem__(o[1], o[2])")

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

MARKS = """
#include <valgrind/callgrind.h>
void start(void) { CALLGRIND_ZERO_STATS; }
void stop(void) { CALLGRIND_DUMP_STATS; }
"""

SCRIPT = """
import ctypes, itertools, tempfile
import numpy as np, pycauset as pc
marks = ctypes.CDLL({marks!r})
pc.set_num_threads(1)
native = pc._native
native._set_available_override(8 << 30)  # (a machine with this much free, whatever the neighbours take)
native._set_pressure_override(0)
rng = np.random.default_rng(0)
N = {n}
folder, files = tempfile.TemporaryDirectory(prefix="speed_gate_"), itertools.count()
def saved(m):  # (the matrix, read from a file)
    path = f"{{folder.name}}/{{next(files)}}.pycauset"
    pc.save(m, path)
    return pc.load(path)
sets = [{setup} for _ in range({reps} + 1)]
o = sets.pop()
r = {op}  # (once uncounted: what only the first call does)
if hasattr(r, "is_lazy") and native._storage_key(r) is None:  # (None: its storage is still pending)
    raise SystemExit("the result is not computed: the case counts its building only (wrap the operation in COMPUTED)")
r = None
for o in sets:
    native._memory_pressure()  # (a fresh reading, kept for 50 ms: a short call takes none of its own)
    marks.start()
    r = {op}
    r = None
    marks.stop()
"""


@functools.cache
def marks_library() -> str:
    """The two callgrind marks as a library ctypes loads (built once a run: the engine's compiler
    and valgrind's own header are there wherever this gate runs)."""
    folder = tempfile.mkdtemp(prefix="speed_gate_")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    source, library = os.path.join(folder, "marks.c"), os.path.join(folder, "marks.so")
    with open(source, "w") as f:
        f.write(MARKS)
    subprocess.run([os.environ.get("CC", "cc"), "-shared", "-fPIC", "-O1", "-o", library, source], check=True)
    return library


def per_call(pythonpath: str, case: str) -> float:
    setup, op = CASES[case]
    with tempfile.TemporaryDirectory(prefix="speed_gate_") as folder:
        path, out = os.path.join(folder, "case.py"), os.path.join(folder, "out")
        with open(path, "w") as f:
            f.write(SCRIPT.format(n=N, setup=setup, reps=REPS, op=op, marks=marks_library()))
        env = dict(os.environ, PYTHONPATH=pythonpath, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        r = subprocess.run(["valgrind", "--tool=callgrind", "--separate-threads=yes", f"--callgrind-out-file={out}",
                            sys.executable, path], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{case}: callgrind failed: {r.stderr[-2000:]}")
        return min(engine_instructions(f"{out}.{k}-01") for k in range(1, REPS + 1))  # (-01: the calling thread)


def engine_instructions(dump: str) -> int:
    """The engine's and its native libraries' part of one dump; not the interpreter nor libc (Python's
    allocator and collector run there and move by a few hundred thousand instructions
    between identical runs; the engine's memcpy / memset are left out with them)."""
    ann = subprocess.run(["callgrind_annotate", "--threshold=100", dump], capture_output=True, text=True,
                         check=True).stdout
    total = 0
    for line in ann.splitlines():
        m = re.match(r"\s*([\d,]+)\s.*\[(.*)\]\s*$", line)
        if m and OBJECTS.search(m.group(2)):
            total += int(m.group(1).replace(",", ""))
    return total


def judge(base: float | None, new: float, limit: float) -> tuple[str, bool | None]:
    """The row's ratio as text, and whether it is over the limit (None: it cannot be judged)."""
    if base is None or base <= 0 or new <= 0:
        return "not judged", None
    return f"{new / base:.3f}", new > limit * base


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
        base = {c: saved.get(c) for c in names}
    for c in [c for c in names if judge(base[c], new[c], args.limit)[1]]:
        if saved is None:
            base[c] = min(base[c], per_call(args.paths[0], c))
        new[c] = min(new[c], per_call(new_path, c))
    rec = benchdb.Run("speed_gate", args, settings={"tool": "valgrind callgrind", "threads": 1, "n": N, "reps": REPS,
                                                     "build": new_path or "installed"})
    for c in new:
        rec.add(c, new[c], group="instructions", unit="instructions")
    rec.save()
    print("| case | base | new | new / base |\n|---|---|---|---|")
    bad, unjudged = [], []
    for c in names:
        text, over = judge(base[c], new[c], args.limit)
        old = "none" if base[c] is None else f"{base[c]:,.0f}"
        print(f"| {c} | {old} | {new[c]:,.0f} | {text}{' **slower**' if over else ''} |")
        if over is None:
            unjudged.append(c)
        elif over:
            bad.append(c)
    if unjudged:
        print(f"\n{len(unjudged)} case(s) not judged (no base count above zero): {', '.join(unjudged)}")
    if bad:
        print(f"\n{len(bad)} case(s) above {args.limit:.2f}x: {', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
