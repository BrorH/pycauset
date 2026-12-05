# Speed of products with diagonal / identity operands, vector slices and other selections at n = 4000.
import warnings; warnings.simplefilter("ignore")
import time
import pycauset as pc, numpy as np
rng = np.random.default_rng(0)
n = 4000
a = rng.standard_normal((n, n)); d = rng.standard_normal(n); A = pc.matrix(a); D = pc.diag(pc.vector(d))
ai = rng.integers(-3, 4, (n, n)).astype(np.int32); AI = pc.matrix(ai)
I = pc.identity(n); I8 = pc.identity(n, dtype="int8")
def best(f, r=3):
    b = 9e9
    for _ in range(r):
        t0 = time.perf_counter(); x = f(); x = np.asarray(x) if isinstance(x, (pc.MatrixBase, pc.VectorBase)) else x
        b = min(b, time.perf_counter() - t0); del x
    return b
rows = [
    ("D @ A (diag float64)", lambda: D @ A, lambda: d[:, None] * a),
    ("A @ D", lambda: A @ D, lambda: a * d[None, :]),
    ("D @ D", lambda: D @ D, lambda: d * d),
    ("I @ A", lambda: I @ A, lambda: a.copy()),
    ("A @ I", lambda: A @ I, lambda: a.copy()),
    ("I8 @ AI (int)", lambda: I8 @ AI, lambda: ai.copy()),
    ("A @ identity((n, n+7))", lambda: A @ pc.identity((n, n + 7)), lambda: np.hstack([a, np.zeros((n, 7))])),
    ("A + D", lambda: A + D, lambda: a + np.diag(d)),
    ("A * D (elementwise)", lambda: A * D, lambda: np.diag(np.diag(a) * d)),
    ("D @ x", lambda: D @ pc.vector(d), lambda: d * d),
]
for lab, fp, fn in rows:
    for th in (20, 1):
        pc.set_num_threads(th)
        tp = best(fp)
        if th == 20: tp20 = tp
    pc.set_num_threads(20)
    tn = best(fn)
    print("%-28s pc %.3f s (1 thread %.3f s)  numpy %.3f s  x%.1f" % (lab, tp20, tp, tn, tp20 / tn), flush=True)
