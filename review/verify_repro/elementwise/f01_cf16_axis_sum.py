import pycauset as pc, numpy as np
a = np.array([[complex(np.nan, 1)], [2 + 0j]], np.complex64)
M = pc.matrix(a, dtype="complex_float16")
print(np.asarray(M.sum(axis=0)), np.asarray(M.mean(axis=0)), "| numpy:", a.sum(axis=0), a.mean(axis=0))
b = np.array([[np.inf + 0j], [1 + 0j]], np.complex64)
B = pc.matrix(b, dtype="complex_float16")
print(np.asarray(B.sum(axis=0)), np.asarray(B.sum(axis=1)), "| numpy:", b.sum(axis=0), b.sum(axis=1))
print("whole sum:", M.sum(), B.sum())
