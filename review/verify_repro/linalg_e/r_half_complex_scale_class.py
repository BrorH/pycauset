import pycauset as pc, numpy as np
for dt in ("float16", "float32"):
    T = pc.TriangularMatrix(3, dtype=dt, has_diagonal=True); T[:, :] = np.triu([[1, 2, 3], [0, 5, 6], [0, 0, 9]])
    D = pc.diag(pc.vector([1.0, 2.0], dtype=dt)); S = pc.SymmetricMatrix(2, dtype=dt); I = pc.identity(2, dtype=dt)
    print(dt, [type(1j * X).__name__ for X in (T, D, S, I)], " eigvals(1j*T.T):", np.asarray(pc.eigvals(1j * T.T)).tolist())
