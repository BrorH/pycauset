# Speed of vector slices (documented as copies) at 3e7 float64 elements, 20 threads, vs NumPy's copy.
import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np, time
v = np.random.default_rng(0).standard_normal(30_000_000); V = pc.vector(v)
def best(f, r=3):
    b = 9e9
    for _ in range(r):
        t0 = time.perf_counter(); x = f(); b = min(b, time.perf_counter() - t0); del x
    return b
for t in (1, 20):
    pc.set_num_threads(t)
    for lab, fp, fn in (("v[1:]", lambda: V[1:], lambda: v[1:].copy()), ("v[::-1]", lambda: V[::-1], lambda: v[::-1].copy()),
                        ("v[::2]", lambda: V[::2], lambda: v[::2].copy()), ("v[::-3]", lambda: V[::-3], lambda: v[::-3].copy()),
                        ("v.copy()", lambda: V.copy(), lambda: v.copy())):
        tp, tn = best(fp), best(fn)
        print("threads %2d %-10s pc %.3f s  numpy copy %.3f s  x%.1f" % (t, lab, tp, tn, tp / tn), flush=True)
pc.set_num_threads(20)
n = 4000; a = np.random.default_rng(1).standard_normal((n, n)); A = pc.matrix(a)
for lab, fp, fn in (("A[::-1, ::-1]", lambda: np.asarray(A[::-1, ::-1]), lambda: a[::-1, ::-1].copy()), ("A[::2, ::2]", lambda: np.asarray(A[::2, ::2]), lambda: a[::2, ::2].copy()),
                    ("A[:, ::-1]", lambda: np.asarray(A[:, ::-1]), lambda: a[:, ::-1].copy())):
    tp, tn = best(fp), best(fn)
    print("matrix 4000 %-14s pc %.3f s numpy %.3f s x%.1f" % (lab, tp, tn, tp / tn), flush=True)
