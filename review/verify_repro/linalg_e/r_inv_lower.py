import pycauset as pc, numpy as np
rng = np.random.default_rng(0)
n = 80
a = np.triu(rng.integers(-5, 6, (n, n))).astype(np.int32); a[np.arange(n), np.arange(n)] = 1
T = pc.TriangularMatrix(n, dtype="int32", has_diagonal=True); T[:, :] = a
# exact integer inverse of the unit upper triangular a (back substitution in Python ints)
A = a.astype(object); X = np.zeros((n, n), dtype=object)
for j in range(n):
    X[j, j] = 1
    for i in range(j - 1, -1, -1):
        X[i, j] = -sum(A[i, k] * X[k, j] for k in range(i + 1, j + 1))
Xf = X.astype(np.float64)
def err(M, E):
    M = np.asarray(M, np.float64); return np.abs(M - E).max() / np.abs(E).max()
print("max |inverse entry| %.3g" % np.abs(Xf).max())
print("upper  T  : pc relerr %.2g  numpy %.2g   class %s" % (err(pc.inv(T), Xf), err(np.linalg.inv(a.astype(float)), Xf), type(pc.inv(T)).__name__))
print("lower  T.T: pc relerr %.2g  numpy %.2g   class %s" % (err(pc.inv(T.T), Xf.T), err(np.linalg.inv(a.T.astype(float)), Xf.T), type(pc.inv(T.T)).__name__))
print("dense a.T : pc relerr %.2g" % err(pc.inv(pc.matrix(a.T)), Xf.T))
print("solve(T.T, e_last): pc %.2g numpy %.2g" % (err(pc.solve(T.T, pc.vector(np.eye(n)[-1])), Xf.T[:, -1]), err(np.linalg.solve(a.T.astype(float), np.eye(n)[-1]), Xf.T[:, -1])))
