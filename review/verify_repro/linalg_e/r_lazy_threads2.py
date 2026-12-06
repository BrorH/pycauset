import pycauset as pc, numpy as np
n = 257
for seed in range(3):
    rng = np.random.default_rng(seed)
    A = pc.matrix(rng.standard_normal((n, n)))
    B = pc.matrix(rng.standard_normal((n, n)))
    x = pc.vector(rng.standard_normal(n))
    for name, f in [("sum(A@B)", lambda: pc.sum(A @ B)), ("(A@B)@x", lambda: np.asarray((A @ B) @ x).tobytes()),
                    ("x@(A@B)", lambda: np.asarray(x @ (A @ B)).tobytes()), ("(A@B).sum(0)", lambda: np.asarray((A @ B).sum(axis=0)).tobytes()),
                    ("A@B", lambda: np.asarray(A @ B).tobytes())]:
        r = {}
        for t in (1, 2, 4, 1, 3):
            pc.set_num_threads(t); r.setdefault(t, set()).add(f())
        print(seed, "%-14s" % name, "same" if len(set().union(*r.values())) == 1 else "DIFFERS %s" % {t: len(v) for t, v in r.items()})
