"""Save crash safety on this system: a pc.save killed at a random moment (TerminateProcess on
Windows, SIGKILL elsewhere) leaves the file as it was or as saved, never torn, and the next save
sweeps the killed save's staging file.

    python kill_save.py TREE --dir D [--n 16000] [--trials 12]

Each trial: a child makes an n x n float64 matrix of the value v (a file past nothing: the
default placement) and saves it over D/target.pycauset, which holds the previous trial's value;
the parent kills the child at a uniform random moment of the save (timed once, unkilled, first).
A fresh process then loads the file: its sum must be n*n*v for the old or the new v, nothing
else. Any other file left in D after the next completed save is a leak. Exit 1 on any problem.
"""

import argparse
import os
import random
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("tree")
ap.add_argument("--dir", required=True)
ap.add_argument("--n", type=int, default=16000)
ap.add_argument("--trials", type=int, default=12)
ap.add_argument("--child", help=argparse.SUPPRESS)  # save | sum
ap.add_argument("--v", type=float, default=0)
a = ap.parse_args()
d = os.path.abspath(a.dir)
target = os.path.join(d, "target.pycauset")
py = os.path.join(os.path.abspath(a.tree), "python")

if a.child:
    sys.path.insert(0, py)
    import pycauset as pc

    pc.set_backing_dir(os.path.join(d, "backing"))
    if a.child == "save":
        M = pc.materialize(pc.zeros((a.n, a.n), dtype=pc.float64) + a.v)
        print("SAVING", flush=True)
        pc.save(M, target)
        print("DONE", flush=True)
    else:
        try:
            M = pc.load(target)
            print("SUM", float(pc.sum(M)), flush=True)
        except Exception as e:  # noqa: BLE001
            print("LOADFAIL", type(e).__name__, str(e)[:300], flush=True)
    sys.exit(0)

os.makedirs(os.path.join(d, "backing"), exist_ok=True)
base = [sys.executable, __file__, a.tree, "--dir", d, "--n", str(a.n)]


def save(v, kill_after=None):
    p = subprocess.Popen(base + ["--child", "save", "--v", str(v)], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "SAVING"
    t0 = time.perf_counter()
    if kill_after is None:
        line = p.stdout.readline().strip()
        p.wait()
        return time.perf_counter() - t0, line == "DONE" and p.returncode == 0
    try:
        p.wait(timeout=kill_after)
        return time.perf_counter() - t0, True  # finished before the kill
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        return time.perf_counter() - t0, False


def loaded_sum():
    out = subprocess.run(base + ["--child", "sum"], capture_output=True, text=True).stdout.strip()
    return out


def others():
    return sorted(f for f in os.listdir(d) if f not in ("target.pycauset", "backing"))


problems = []
nn = a.n * a.n
secs, ok = save(1.0)
print(
    f"n = {a.n:,} ({8 * nn / 2**30:.2f} GiB): an unkilled save takes {secs:.2f} s, ok={ok}; {loaded_sum()}", flush=True
)
cur = 1.0
rng = random.Random(2026)
for t in range(a.trials):
    v = cur + 1.0
    at = rng.uniform(0.0, secs * 1.1)
    took, finished = save(v, kill_after=at)
    s = loaded_sum()
    left = others()
    want = {f"SUM {float(nn * cur)}", f"SUM {float(nn * v)}"}
    verdict = "ok" if s in want else "PROBLEM"
    print(
        f"trial {t}: killed at {at:.2f} s (finished={finished}); file now {s}; old {nn * cur:.0f} new {nn * v:.0f}; "
        f"left beside it: {left} -> {verdict}",
        flush=True,
    )
    if verdict != "ok":
        problems.append((t, s))
    if s == f"SUM {float(nn * v)}":
        cur = v
# A save that completes sweeps the killed saves' staging files.
cur += 1.0
_, ok = save(cur)
left = others()
print(f"after a completed save: ok={ok}, {loaded_sum()}, other files left: {left}")
if left or not ok:
    problems.append(("leftovers", left))
print(f"{len(problems)} problems: {problems}")
sys.exit(1 if problems else 0)
