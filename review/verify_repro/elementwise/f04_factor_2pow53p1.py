import pycauset as pc, numpy as np
k = 2**53 + 1
A = pc.matrix(np.array([[1, 3]], np.int64))
print(np.asarray(A * k).tolist(), "exact", [k, 3 * k], (A * k).is_lazy, (A * k).scalar)
print(np.asarray(pc.vector([True, False]) * k).tolist(), "exact", [k, 0])
C = pc.causal_matrix(np.array([[0, 1], [0, 0]], bool))
print((k * C)[0, 1], "exact", k)
print(np.asarray(pc.matrix(np.array([[1]], np.uint64)) * k).tolist(), np.asarray(pc.matrix(np.array([[1]], np.int32)) * k).tolist())
print("k+2:", np.asarray(A * (2**53 + 3)).tolist(), "exact", [2**53 + 3, 3 * (2**53 + 3)])
