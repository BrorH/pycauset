import numpy as np, pycauset as pc
M = 2**63 - 1
v = np.array([0, M, M, -M - 1], dtype=np.int64)     # 1 + 2 + 3 = M + M - 2**63 = 2**63 - 2 ... too big; use below
v = np.array([0, M, M, -M], dtype=np.int64)          # exact row sum M + M - M = M: fits int64
c = np.zeros((4, 4), bool); c[0, 1:] = True           # element 0 precedes 1, 2, 3
C = pc.causal_matrix(c)
exact = [sum(int(x) for x, r in zip(v, row) if r) for row in c]
print("exact C @ v:", exact)
for name, A in [("causal", C), ("dense bool", pc.matrix(c)), ("dense int64", pc.matrix(c.astype(np.int64))), ("int8", pc.matrix(c.astype(np.int8)))]:
    try:
        print(name, "->", np.asarray(A @ pc.vector(v)).tolist())
    except OverflowError as e:
        print(name, "-> OverflowError:", e)
try:
    print("vector dot:", pc.vector(np.array([1, 1, 1], dtype=np.int64)) @ pc.vector(np.array([M, M, -M], dtype=np.int64)))
except OverflowError as e:
    print("vector dot -> OverflowError:", e)
try:
    print("matmul:", np.asarray(pc.matrix(np.ones((1, 3), np.int64)) @ pc.matrix(np.array([[M], [M], [-M]], np.int64))).tolist())
except OverflowError as e:
    print("matrix @ matrix -> OverflowError:", e)
