import numpy as np, pycauset as pc
a = np.array([[1.0, 2.0], [2.0, 1.0]])
A = pc.matrix(a)
D = A - A.T
print(type(D).__name__, np.asarray(D).tolist())        # AntiSymmetricMatrix [[0.0, 0.0], [-0.0, 0.0]]
print("numpy:", (a - a.T).tolist())                    # [[0.0, 0.0], [0.0, 0.0]]
print("D[1, 0] =", D[1, 0], " 1 / D[1, 0] =", 1 / np.asarray(D)[1, 0])
