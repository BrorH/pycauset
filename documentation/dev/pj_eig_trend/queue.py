"""Queue of eigvals_skew trend cases, one process each, appended to one log, with a timeout."""
import subprocess, sys, time, datetime
import psutil

PY = r"C:\Users\ireal\AppData\Local\Programs\Python\Python312\python.exe"
TREE = r"C:\Users\ireal\Documents\Projects\pc_776"
LOG = r"C:\scratch\eigtrend\trend_log.txt"
ERR = r"C:\scratch\eigtrend\trend_err.txt"
REF = r"C:\scratch\eigtrend\vals"
OTHER = ("residency.py", "io_column", "io_ledger", "pj_run2", "pj_run.py", "pj100.py")

CASES = [  # (n, k, timeout s)
    (1_000_000, 1000, 7200),
    (1_000_000, 10, 900), (1_000_000, 30, 900), (1_000_000, 100, 1200), (1_000_000, 300, 2400),
    (300_000, 10, 900), (300_000, 30, 900), (300_000, 100, 900), (300_000, 300, 1800), (300_000, 1000, 3000),
    (100_000, 10, 600), (100_000, 30, 600), (100_000, 100, 600), (100_000, 300, 900), (100_000, 1000, 2400),
    (3_000_000, 10, 1200), (3_000_000, 30, 1200), (3_000_000, 100, 2400),
]


def note(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.datetime.now():%H:%M:%S}] {m}\n")


def others():
    out = []
    for p in psutil.process_iter(["cmdline"]):
        cl = " ".join(p.info["cmdline"] or [])
        if any(o in cl for o in OTHER) and "eigtrend" not in cl:
            out.append(p.pid)
    return out


def kill_tree(p):
    try:
        for ch in psutil.Process(p.pid).children(recursive=True):
            ch.kill()
    except psutil.Error:
        pass
    p.kill()


def main():
    sel = sys.argv[1:]  # optional "n:k" filters
    for n, k, to in CASES:
        if sel and f"{n}:{k}" not in sel:
            continue
        while others():
            note(f"waiting: another timed run is in progress {others()}")
            time.sleep(60)
        note(f"START n={n:,} k={k} (timeout {to // 60} min)")
        with open(LOG, "a", encoding="utf-8") as lo, open(ERR, "a", encoding="utf-8") as er:
            p = subprocess.Popen([PY, "-u", r"benchmarks\pj_eig_trend.py", "--n", str(n), "--k", str(k), "--ref", REF],
                                 cwd=TREE, stdout=lo, stderr=er)
            try:
                rc = p.wait(timeout=to)
                note(f"END n={n:,} k={k} rc={rc}")
            except subprocess.TimeoutExpired:
                kill_tree(p)
                note(f"TIMEOUT n={n:,} k={k}: stopped after {to // 60} min")
        time.sleep(20)
    note("ALL DONE")


if __name__ == "__main__":
    main()
