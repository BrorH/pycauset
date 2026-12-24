"""Part J of K of the atlas's past-memory column, in P processes (tests/atlas/past_memory.py).

    python pm_part.py J K P [--bits] [--subset] [--stop-minutes M]     (cwd: the tree to test)

The ops are dealt into K parts by their cell counts (largest first, to the lightest part), and a
part's ops again into P processes. Each process's output is OUT/pm_J_p.log. Prints every problem
line and the column's own tallies. Exit 1 on any problem, 2 if stopped at the time cap.
"""

import os
import subprocess
import sys
import time

J, K, P = (int(x) for x in sys.argv[1:4])
flags = [a for a in sys.argv[4:] if a in ("--subset", "--bits")]
stop = float(sys.argv[sys.argv.index("--stop-minutes") + 1]) if "--stop-minutes" in sys.argv else 1e9
repo = os.getcwd()
out = os.environ.get("OUT", ".")
env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(repo, "python"), repo]))
sys.path[:0] = [os.path.join(repo, "python"), repo]
from tests.atlas import past_memory as PM  # noqa: E402


def deal(items, n):
    bins, load = [[] for _ in range(n)], [0] * n
    for op, k in sorted(items, key=lambda t: -t[1]):
        i = load.index(min(load))
        bins[i].append((op, k))
        load[i] += k
    return bins


counts = {}
for c in PM.cells(full="--subset" not in flags):
    counts[c.op] = counts.get(c.op, 0) + 1
part = deal(counts.items(), K)[J]
shards = [s for s in deal(part, P) if s]  # (an empty list of ops would mean every op)
if not shards:
    sys.exit(f"part {J}/{K} has no ops")
P = len(shards)
print(
    f"part {J}/{K}: {sum(k for _, k in part)} of {sum(counts.values())} cells, "
    f"{len(part)} ops, in {P} processes {[sum(k for _, k in s) for s in shards]}",
    flush=True,
)
procs = []
for i, s in enumerate(shards):
    f = open(os.path.join(out, f"pm_{J}_{i}.log"), "w")
    ops = [op for op, _ in s]
    procs.append(
        (
            subprocess.Popen(
                [sys.executable, "-m", "tests.atlas.past_memory", *ops, *flags],
                cwd=repo,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
            ),
            f,
        )
    )
t0, stopped, last = time.time(), False, 0
while any(p.poll() is None for p, _ in procs):
    if time.time() - t0 > stop * 60:
        stopped = True
        for p, _ in procs:
            if p.poll() is None:
                p.kill()
        break
    if time.time() - last > 600:
        last = time.time()
        print(
            f"  {int((time.time() - t0) / 60)} min: "
            f"{[os.path.getsize(os.path.join(out, f'pm_{J}_{i}.log')) for i in range(P)]} log bytes",
            flush=True,
        )
    time.sleep(10)
bad = 0
for i, (p, f) in enumerate(procs):
    p.wait()
    f.close()
    lines = open(os.path.join(out, f"pm_{J}_{i}.log"), errors="replace").read().splitlines()
    tail = [ln for ln in lines[-8:] if ln.strip()]
    print(f"--- process {i}: exit {p.returncode}")
    for ln in tail:
        print("   ", ln)
    if p.returncode != 0:
        bad += 1
        probs = [
            ln
            for ln in lines
            if ln.strip() and not ln.startswith("note") and not ln.split(" ")[0].replace("/", "").isdigit()
        ][:200]
        print("   problem lines (first 200):")  # (progress lines left out)
        for ln in probs:
            print("     ", ln)
print(f"part {J}/{K}: {int((time.time() - t0) / 60)} min, {bad} processes with problems, stopped={stopped}")
sys.exit(2 if stopped else (1 if bad else 0))
