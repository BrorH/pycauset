"""driver.py START END [BATCH] [NPROC] [TAG]: runs fz.py batches in subprocesses with a timeout; attributes crashes and hangs to a seed."""
import subprocess, sys, os, time, json
start, end = int(sys.argv[1]), int(sys.argv[2])
batch = int(sys.argv[3]) if len(sys.argv) > 3 else 250
nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 3
tag = sys.argv[5] if len(sys.argv) > 5 else "run"
TIMEOUT = 420
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, tag), exist_ok=True)
jobs = [(s, min(s + batch, end)) for s in range(start, end, batch)]
running = []
crashlog = open(os.path.join(here, tag, "crashes.jsonl"), "a")
def launch(a, b):
    out = os.path.join(here, tag, "out_%d.jsonl" % a); prog = os.path.join(here, tag, "prog_%d.txt" % a)
    err = open(os.path.join(here, tag, "err_%d.txt" % a), "ab")
    p = subprocess.Popen([sys.executable, os.path.join(here, os.environ.get("FZ_SCRIPT", "fz.py")), str(a), str(b), out, prog], stdout=err, stderr=err, cwd=os.path.join(here, tag))
    return {"p": p, "a": a, "b": b, "t": time.time(), "prog": prog, "err": err}
t0 = time.time()
while jobs or running:
    while jobs and len(running) < nproc:
        a, b = jobs.pop(0); running.append(launch(a, b))
    time.sleep(0.5)
    for r in list(running):
        rc = r["p"].poll()
        hung = rc is None and time.time() - r["t"] > TIMEOUT
        if rc is None and not hung: continue
        running.remove(r); r["err"].close()
        try: cur = open(r["prog"]).read().strip()
        except Exception: cur = "?"
        if hung:
            r["p"].kill(); r["p"].wait()
        if cur != "done":
            kind = "hang" if hung else "crash"
            rec = {"kind": kind, "seed": cur, "returncode": rc, "batch": [r["a"], r["b"]]}
            print(rec, flush=True); crashlog.write(json.dumps(rec) + "\n"); crashlog.flush()
            if cur.isdigit() and int(cur) + 1 < r["b"]:
                jobs.insert(0, (int(cur) + 1, r["b"]))
print("done in %.0f s" % (time.time() - t0))
