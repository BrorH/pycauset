import pycauset as pc, numpy as np
rng = np.random.default_rng(1)
n = 257
A = pc.matrix(rng.standard_normal((n, n)))
B = pc.matrix(rng.standard_normal((n, n)))
x = pc.vector(rng.standard_normal(n))
for name, f in [("sum(A@B)", lambda: pc.sum(A @ B)), ("trace(A@B)", lambda: pc.trace(A @ B)),
                ("(A@B)@x", lambda: tuple(np.asarray((A @ B) @ x)[:2])), ("x@(A@B)", lambda: tuple(np.asarray(x @ (A @ B))[:2])),
                ("(A@B).sum(axis=0)", lambda: tuple(np.asarray((A @ B).sum(axis=0))[:2])),
                ("sum(materialized A@B)", lambda: pc.sum(pc.materialize(A @ B))), ("A@(B@x)", lambda: tuple(np.asarray(A @ (B @ x))[:2]))]:
    r = {}
    for t in (1, 2, 4):
        pc.set_num_threads(t); r[t] = f()
    print("%-22s" % name, "same" if r[1] == r[2] == r[4] else "DIFFERS", r[1], r[2], r[4])
