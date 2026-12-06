import pycauset as pc, numpy as np
rng = np.random.default_rng(1)
n = 255
a = np.triu(rng.standard_normal((n, n))) + 3 * np.eye(n)
T = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True); T[:, :] = a
exact = float(np.prod(np.diag(a)))
print("prod(diag)      ", exact)
print("det(T)          ", pc.det(T))
print("det(T.T)        ", pc.det(T.T))
print("numpy det(a.T)  ", np.linalg.det(a.T))
print("slogdet(T.T)    ", pc.slogdet(T.T))
print("det(dense copy of T.T)", pc.det(pc.matrix(a.T)))
