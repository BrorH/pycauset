import sys; sys.path.insert(0, '.')
from lib import *
pc.set_num_threads(2)
rng = np.random.default_rng(0)
n = 256
# replay lazyops' construction order up to complex_float64 tri@dense
for dt in ("float64", "float32", "complex_float64"):
    for lcls, rcls in (("dense", "dense"), ("sym", "dense"), ("tri", "dense"), ("dense", "lower"), ("dense", "herm" if kind(dt) == "c" else "sym"), ("diag", "dense")):
        L, la, _ = build(rng, lcls, n, dt, "spd" if lcls in ("dense", "sym") else "normal")
        R, ra, _ = build(rng, rcls, n, dt, "spd" if rcls in ("dense", "sym", "herm") else "normal")
        if dt == "complex_float64" and lcls == "tri":
            P = L @ R
            pa = np.asarray(P)
            print("type", type(P).__name__, "cond", np.linalg.cond(pa))
            print("pc.det(P)           ", pc.det(P))
            print("numpy det(export P) ", np.linalg.det(pa))
            print("pc.det(L)*pc.det(R) ", pc.det(L) * pc.det(R))
            print("numpy det(L)*det(R) ", np.linalg.det(la) * np.linalg.det(ra))
            print("pc.det(dense copy)  ", pc.det(pc.matrix(pa)))
            print("pc.slogdet(P)", pc.slogdet(P), " numpy", np.linalg.slogdet(pa))
            print("pc.det(L)", pc.det(L), " prod diag", np.prod(np.diag(la)), " numpy", np.linalg.det(la))
            sys.exit()
