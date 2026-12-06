import pycauset as pc, numpy as np
a = np.array([5, 2**64 - 1, 0], np.uint64); b = np.array([1, 0, 0], np.uint64)
print("numpy:", (a - b).tolist())
try: print(np.asarray(pc.vector(a) - pc.vector(b)).tolist())
except Exception as e: print("pc uint64 - uint64:", type(e).__name__, e)
A = pc.matrix(np.array([[0, 2**62 + 1], [2**62, 2**63 - 1]], np.int64))
try: print(np.asarray(A + A.T).tolist())
except Exception as e: print("pc int64 A + A.T (largest element 2**64 - 2):", type(e).__name__, e)
