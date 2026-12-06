import numpy as np, pycauset as pc, warnings
warnings.simplefilter("ignore"); pc.set_num_threads(2)
for dt in ["float16", "complex_float16", "float32", "float64", "uint8", "uint64", "int8"]:
    U = pc.TriangularMatrix(3, dt, has_diagonal=True)
    for i in range(3):
        for j in range(i, 3): U[i, j] = 1 + i + j
    I = pc.identity(3, dtype=dt)
    print("11", dt, type(U+I).__name__, type(U-I).__name__, type(I-U).__name__, type(U*I).__name__, type(I*U).__name__, type(U+U.T).__name__)
T = pc.TriangularMatrix(2, "float64", has_diagonal=True); T[0,0]=5.0; T[0,1]=2.0; T[1,1]=-3.0
print("13", np.asarray(pc.AntiSymmetricMatrix.from_triangular(T)).tolist())
try: pc.antisymmetric(np.array([[5.0,2.0],[-2.0,-3.0]])); print("13 pc.antisymmetric accepted")
except Exception as e: print("13 pc.antisymmetric", type(e).__name__)
M = pc.causal_matrix(50, seed=1); print("7", str(M)[:60].replace("\n"," "))
