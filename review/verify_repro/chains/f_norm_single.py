import numpy as np, pycauset as pc
rng = np.random.default_rng(1)
a = rng.standard_normal((31, 31)).astype(np.float32)
for o in [2, -2, "nuc", "fro"]:
    p = pc.norm(pc.matrix(a), o)
    exact = np.linalg.norm(a.astype(np.float64), o)   # the norm of the float32 values, in double
    print("ord=%-5s pc=%.17g  double=%.17g  rel.err=%.1e" % (o, p, exact, abs(p - exact) / exact))
