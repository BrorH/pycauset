# Speed of dense linear algebra vs NumPy (fresh operand each call: no derived-value cache), 20 threads
# and 1 thread. float64 Gaussian matrices.   python p03_la_speed.py [ops...]
import warnings; warnings.simplefilter("ignore")
import sys, time
import pycauset as pc, numpy as np
rng = np.random.default_rng(0)
g = rng.standard_normal((3000, 3000)); x = rng.standard_normal(3000)
def t_pc(f, mk, reps=2):
    b = 9e9
    for _ in range(reps):
        M = mk(); t0 = time.perf_counter(); r = f(M); b = min(b, time.perf_counter() - t0); del r, M
    return b
def t_np(f, reps=2):
    b = 9e9
    for _ in range(reps):
        t0 = time.perf_counter(); r = f(); b = min(b, time.perf_counter() - t0); del r
    return b
n = 1000; a = g[:n, :n].copy(); s = a + a.T; spd = a @ a.T + n * np.eye(n)
a15 = g[:1500, :1500].copy(); tall = g[:3000, :1000].copy()
OPS = {
    "svd 1500": (lambda M: pc.svd(M), lambda: pc.matrix(a15), lambda: np.linalg.svd(a15)),
    "svd 1500 (full_matrices=False)": (lambda M: pc.svd(M, full_matrices=False), lambda: pc.matrix(a15), lambda: np.linalg.svd(a15, full_matrices=False)),
    "svdvals 1500": (lambda M: pc.svdvals(M), lambda: pc.matrix(a15), lambda: np.linalg.svd(a15, compute_uv=False)),
    "pinv 1500": (lambda M: pc.pinv(M), lambda: pc.matrix(a15), lambda: np.linalg.pinv(a15)),
    "lstsq 3000x1000": (lambda M: pc.lstsq(M, pc.vector(x)), lambda: pc.matrix(tall), lambda: np.linalg.lstsq(tall, x, rcond=None)),
    "eigvals 1000": (lambda M: pc.eigvals(M), lambda: pc.matrix(a), lambda: np.linalg.eigvals(a)),
    "eig 1000": (lambda M: pc.eig(M), lambda: pc.matrix(a), lambda: np.linalg.eig(a)),
    "eigh 1000": (lambda M: pc.eigh(M), lambda: pc.matrix(s), lambda: np.linalg.eigh(s)),
    "inv 1500": (lambda M: pc.inv(M), lambda: pc.matrix(a15), lambda: np.linalg.inv(a15)),
    "det 1500": (lambda M: pc.det(M), lambda: pc.matrix(a15), lambda: np.linalg.det(a15)),
    "qr 1500": (lambda M: pc.qr(M), lambda: pc.matrix(a15), lambda: np.linalg.qr(a15)),
    "cholesky 1000": (lambda M: pc.cholesky(M), lambda: pc.matrix(spd), lambda: np.linalg.cholesky(spd)),
    "matrix_rank 1500": (lambda M: pc.matrix_rank(M), lambda: pc.matrix(a15), lambda: np.linalg.matrix_rank(a15)),
    "cond 1500": (lambda M: pc.cond(M), lambda: pc.matrix(a15), lambda: np.linalg.cond(a15)),
}
sel = sys.argv[1:] or list(OPS)
for name in OPS:
    if not any(k in name for k in sel): continue
    f, mk, fn = OPS[name]
    tn = t_np(fn)
    row = []
    for th in (20, 1):
        pc.set_num_threads(th); row.append(t_pc(f, mk))
    pc.set_num_threads(20)
    print("%-32s pc %7.2f s (1 thread %7.2f s)  numpy %6.2f s  x%5.1f" % (name, row[0], row[1], tn, row[0] / tn), flush=True)
