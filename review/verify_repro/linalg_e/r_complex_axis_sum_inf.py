import pycauset as pc, numpy as np
a = np.array([[np.inf + 0j, 1], [2, 3]])
M = pc.matrix(a)
print("pc   sum(axis=0)", np.asarray(M.sum(axis=0)), " sum(axis=1)", np.asarray(M.sum(axis=1)), " mean(axis=0)", np.asarray(M.mean(axis=0)))
print("numpy sum(axis=0)", a.sum(axis=0), " sum(axis=1)", a.sum(axis=1), " mean(axis=0)", a.mean(axis=0))
print("pc sum()", M.sum(), " numpy", a.sum(), "; trace", pc.trace(M), np.trace(a))
H = pc.HermitianMatrix(2, dtype="complex_float64"); H[0, 0] = np.inf; H[0, 1] = 1 + 1j; H[1, 1] = 2
print("Hermitian: pc", np.asarray(H.sum(axis=0)), " numpy", np.asarray(H).sum(axis=0))
D = pc.diag(pc.vector(np.array([np.inf + 0j, 1])))
print("Diagonal:  pc", np.asarray(D.sum(axis=0)), " numpy", np.asarray(D).sum(axis=0))
v = pc.vector(np.array([np.inf + 0j, 1]))
print("vector sum: pc", v.sum(), v.sum(axis=0) if True else None, " numpy", np.asarray(v).sum())
