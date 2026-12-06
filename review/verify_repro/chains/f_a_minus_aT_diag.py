import numpy as np, pycauset as pc
a = np.array([[np.inf, 1.0], [2.0, np.nan]])
A = pc.matrix(a)
D = A - A.T
print(type(D).__name__, np.asarray(D).tolist())   # AntiSymmetricMatrix [[0.0, -1.0], [1.0, 0.0]]
print("numpy:", (a - a.T).tolist())               # [[nan, -1.0], [1.0, nan]]
print("(A - A.T)[0, 0] =", D[0, 0], " vs  A[0, 0] - A.T[0, 0] =", A[0, 0] - A.T[0, 0])
print("sum:", pc.sum(D), np.sum(a - a.T))
