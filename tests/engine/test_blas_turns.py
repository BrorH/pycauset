"""The turn factorizations and products from several Python threads take (BlasTurn, BlasGuard.cpp)
never deadlocks: a fork while another thread is in its turn, a Python signal handler that calls a
factorization inside one (review of PR 598). Each case runs in a subprocess with a time limit."""
import os
import subprocess
import sys

import pytest

import pycauset

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="fork and setitimer are POSIX")

FORK = """
import os, threading, numpy as np, pycauset as pc
r = np.random.default_rng(0)
A = pc.matrix(r.standard_normal((1500, 1500))); S = pc.matrix(r.standard_normal((300, 300)))
t = threading.Thread(target=lambda: [pc.inv(A.copy()) for _ in range(3)]); t.start()
for _ in range(4):
    pid = os.fork()
    if pid == 0:
        pc.det(S.copy())  # takes the child's turn: the parent's holder is not in the child
        os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0
t.join()
print("ok")
"""

SIGNAL = """
import signal, numpy as np, pycauset as pc
r = np.random.default_rng(0)
A = pc.matrix(r.standard_normal((1500, 1500))); S = pc.matrix(r.standard_normal((300, 300)))
hits = []
signal.signal(signal.SIGALRM, lambda *_: hits.append(pc.det(S.copy())))
signal.setitimer(signal.ITIMER_REAL, 0.05, 0.05)
pc.inv(A.copy())
signal.setitimer(signal.ITIMER_REAL, 0)
print("ok", len(hits))
"""


@pytest.mark.parametrize("script", [FORK, SIGNAL], ids=["fork", "signal"])
def test_turn_never_deadlocks(script):
    pc_threads = "import pycauset as pc; pc.set_num_threads(max(2, pc.get_num_threads()))\n"
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", pc_threads + script], capture_output=True,
                         text=True, timeout=120,
                         env=dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(pycauset.__file__))))
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.startswith("ok")
