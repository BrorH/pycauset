import pycauset as pc, numpy as np
d = np.diag([1.0, 0.0])
print("tol=-1: pc", pc.matrix_rank(pc.matrix(d), tol=-1.0), " numpy", np.linalg.matrix_rank(d, tol=-1.0))
for f in (lambda: pc.matrix_rank(pc.vector([1.0, 2.0])), lambda: pc.norm([3.0, 4.0], 1)):
    try: print(f())
    except Exception as e: print(type(e).__name__, e)
print("numpy:", np.linalg.matrix_rank(np.array([1.0, 2.0])), np.linalg.norm([3.0, 4.0], 1))
