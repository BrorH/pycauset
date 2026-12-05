# qr / eigh / svd get much SLOWER as pc.set_num_threads grows (fresh operand per call).
import warnings; warnings.simplefilter("ignore")
import sys, time
import pycauset as pc, numpy as np
rng = np.random.default_rng(0)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
a = rng.standard_normal((n, n)); s = a + a.T
def best(f, mk, r=2):
    b = 9e9
    for _ in range(r):
        M = mk(); t0 = time.perf_counter(); x = f(M); b = min(b, time.perf_counter() - t0); del x, M
    return b
t0 = time.perf_counter(); np.linalg.qr(a); tq = time.perf_counter() - t0
t0 = time.perf_counter(); np.linalg.eigh(s); te = time.perf_counter() - t0
print("n=%d numpy: qr %.2f s, eigh %.2f s" % (n, tq, te), flush=True)
for th in [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else "1,2,4,8,12,16,20".split(","))]:
    pc.set_num_threads(th)
    q = best(lambda M: pc.qr(M), lambda: pc.matrix(a)); e = best(lambda M: pc.eigh(M), lambda: pc.matrix(s))
    m = best(lambda M: M @ M, lambda: pc.matrix(a))
    print("threads %2d: qr %6.2f s  eigh %6.2f s  (matmul %5.2f s)" % (th, q, e, m), flush=True)
pc.set_num_threads(20)
