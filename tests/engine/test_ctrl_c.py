"""Ctrl-C from another process on one long call of each kind, on one thread and on all of them.

The promise (core/LongRun.hpp): a call says it is stopping within 1 s of Ctrl-C and has stopped within 5 s. A call that
is one LAPACK routine (LAPACK below) says within 1 s that it stops when that routine ends, and does.

Each case is a child process (this file run as a script): it grows its operand until the call lasts TARGET
seconds, makes a fresh one (no kept answer), and is interrupted at 30% of the time. A call that stays too
quick at its largest size is skipped with its time, never passed; one that is known not to keep the promise
(KNOWN) is reported as an expected failure with its times, never passed either.
"""
import os
import signal
import subprocess
import sys
import threading
import time

TARGET = float(os.environ.get("PYCAUSET_CTRL_C_TARGET", "0.8"))  # seconds a call lasts; longer for a look at real sizes
SAID, STOPPED = 1.0, 5.0
WINDOWS = os.name == "nt"
# Ctrl-C into the child's own console (CREATE_NEW_CONSOLE); prints when.
PRESS = """import ctypes, sys, time
k = ctypes.windll.kernel32
k.FreeConsole()
ok = k.AttachConsole(int(sys.argv[1]))
k.SetConsoleCtrlHandler(None, 1)
sent = k.GenerateConsoleCtrlEvent(0, 0)
print(time.time(), flush=True)
time.sleep(0.2)
sys.exit(0 if ok and sent else 3)"""


def cases(np, pc, path):
    """name: (first n, largest n, the operand of order n, the call)."""
    r = np.random.default_rng(0)

    def dense(n):
        return pc.matrix(r.standard_normal((n, n)))

    def causal(n):
        return pc.spacetime.MinkowskiDiamond(2).sprinkle(n, seed=1).C.copy()

    def symmetric(n):
        a = r.standard_normal((n, n))
        return pc.matrix(a + a.T)

    def positive(n):
        a = np.full((n, n), 0.1)
        np.fill_diagonal(a, n)
        return pc.matrix(a)

    def rhs(a):
        return pc.matrix(np.ones((a.shape[0], 64)))

    def order(a):
        return r.permutation(a.shape[0])

    mat = pc.materialize
    return {
        "C @ C": (4000, 60000, causal, lambda a: mat(a @ a)),
        "A @ A": (2000, 14000, dense, lambda a: mat(a @ a)),
        "wide @ square": (4000, 24000, lambda n: pc.matrix(np.ones((n, n), "float32")), lambda a: mat(a[:500] @ a)),
        "int @ int": (1000, 9000, lambda n: pc.matrix(r.integers(0, 9, (n, n))), lambda a: mat(a @ a)),
        "triangular solve": (4000, 20000, lambda n: pc.triu(positive(n)), lambda a: pc.solve(a, rhs(a))),
        "lower triangular solve": (4000, 20000, lambda n: pc.tril(positive(n)), lambda a: pc.solve(a, rhs(a))),
        "eigh": (1000, 6000, symmetric, pc.eigh),
        "eigvalsh k": (3000, 14000, symmetric, lambda a: pc.eigvalsh(a, k=10, tol=1e-12)),
        "svd": (700, 5000, dense, pc.svd),
        "qr": (1500, 9000, dense, pc.qr),
        "inv": (2000, 12000, dense, pc.inv),
        "det": (2500, 14000, dense, pc.det),
        "cholesky": (3000, 16000, positive, pc.cholesky),
        "expm": (800, 6000, lambda n: pc.matrix(r.standard_normal((n, n)) / n**0.5), pc.expm),
        "cumsum": (8000, 20000, dense, lambda a: pc.cumsum(a, axis=0)),
        "sin": (6000, 20000, dense, lambda a: mat(pc.sin(a))),
        "add": (8000, 20000, dense, lambda a: mat(a + a.T)),
        "norm": (10000, 20000, dense, lambda a: pc.norm(a, 3, axis=1)),
        "gather": (6000, 18000, dense, lambda a: a[order(a)][:, order(a)].copy()),
        "transpose": (8000, 20000, dense, lambda a: a.T.copy()),
        "nonzero": (6000, 16000, dense, pc.nonzero),
        "kron": (80, 160, dense, lambda a: mat(pc.kron(a, a))),
        "intervals": (4000, 60000, causal, lambda a: pc.causet(a, validate=False).interval_abundances()),
        "links": (8000, 90000, causal, lambda a: pc._native._transitive_reduction(a)),
        "save": (8000, 20000, dense, lambda a: pc.save(a, path)),
    }


LAPACK = {"eigh", "svd", "qr"}
KNOWN = {"wide @ square": "a product of fewer than 512 rows is one BLAS call, which runs to its end (cleanup step 6)"}


def child(name, threads, path):
    if WINDOWS:  # (a background shell ignores Ctrl-C, and a child process inherits that)
        __import__("ctypes").windll.kernel32.SetConsoleCtrlHandler(None, 0)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    import pycauset as pc

    import numpy as np

    if threads != "all":
        pc.set_num_threads(int(threads))
    n, largest, make, call = cases(np, pc, path)[name]
    while True:
        a = make(n)
        t = time.perf_counter()
        call(a)
        full = time.perf_counter() - t
        if full >= TARGET or n >= largest:
            break
        n = min(largest, int(n * min(2.0, max(1.15, (1.4 * TARGET / max(full, 1e-3)) ** 0.4))))
    if full < 0.35:
        return print("QUICK", f"{full:.2f}", n, flush=True)
    a = make(n)
    print("GO", full, n, flush=True)
    how, end = "stopped", None
    try:
        try:
            call(a)
            how, end = "ran-on", time.time()
        except KeyboardInterrupt:
            end = time.time()
        time.sleep(0.5)  # (a Ctrl-C that comes once the call is over)
    except KeyboardInterrupt:
        pass
    print("END", how, end, flush=True)


def interrupted_call(name, threads, path):
    """(the call's own seconds, n, "stopped" or "ran-on", seconds from Ctrl-C to its end, to the notice or None)."""
    options = {}
    if WINDOWS:
        hidden = subprocess.STARTUPINFO()
        hidden.dwFlags, hidden.wShowWindow = subprocess.STARTF_USESHOWWINDOW, 0
        options = {"creationflags": subprocess.CREATE_NEW_CONSOLE, "startupinfo": hidden}
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), name, threads, path], env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
    said, errors = [], []

    def listen():
        for line in p.stderr:
            errors.append(line)
            if "stopping" in line:
                said.append((time.time(), line))

    listener = threading.Thread(target=listen, daemon=True)
    listener.start()
    try:
        full = n = sent = None
        for line in p.stdout:
            word, *rest = line.split()
            if word == "QUICK":
                return float(rest[0]), int(rest[1]), None, None, None
            if word == "GO":
                full, n = float(rest[0]), int(rest[1])
                time.sleep(min(0.3 * full, 2.0))
                if WINDOWS:
                    press = subprocess.run([sys.executable, "-c", PRESS, str(p.pid)], stdout=subprocess.PIPE, text=True,
                                           creationflags=subprocess.CREATE_NO_WINDOW, check=True)
                    sent = float(press.stdout)
                else:
                    sent = time.time()
                    p.send_signal(signal.SIGINT)
            if word == "END":
                p.wait()
                listener.join(5)
                return full, n, rest[0], float(rest[1]) - sent, (said[0][0] - sent, said[0][1]) if said else None
        p.wait()
        listener.join(5)
        raise AssertionError(f"{name}: the child died\n{''.join(errors[-20:])}")
    finally:
        p.kill()
        p.wait()


if __name__ == "__main__":
    child(*sys.argv[1:4])
else:
    import pytest

    @pytest.mark.timed
    @pytest.mark.parametrize("threads", ["1", "all"])
    @pytest.mark.parametrize("name", list(cases(__import__("numpy"), __import__("pycauset"), "")))
    def test_a_long_call_says_it_stops_and_stops(name, threads, tmp_path):
        full, n, how, ended, notice = interrupted_call(name, threads, str(tmp_path / "a.pycauset"))
        what = f"{name} at n = {n} on {threads} thread(s), {full:.2f} s uninterrupted"
        if how is None:
            pytest.skip(f"{what}: too quick to interrupt")
        print(f"{what}: said after {notice and round(notice[0], 2)}, {how} after {ended:.2f} s")
        if name in KNOWN:
            pytest.xfail(f"{KNOWN[name]}; {what}: said after {notice and round(notice[0], 2)}, over after {ended:.2f}")
        assert how == "stopped", f"{what}: ran on to its end, {ended:.2f} s after Ctrl-C"
        # (A Ctrl-C between two engine calls is Python's own: no notice, and the call has stopped.)
        answered = min(notice[0], ended) if notice else ended
        assert answered <= SAID, f"{what}: answered {answered:.2f} s after Ctrl-C"
        if name in LAPACK and notice and "step ends" in notice[1]:
            return  # (it said what it waits for)
        assert ended <= STOPPED, f"{what}: stopped {ended:.2f} s after Ctrl-C"
