import numpy as np, pycauset as pc
pc.set_num_threads(2)
M = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
for label, f in [("matrix_power(M, nan)", lambda: pc.matrix_power(M, float("nan"))),
                 ("matrix_power(vector([1,2,3]), 2)", lambda: pc.matrix_power(pc.vector([1.0, 2.0, 3.0]), 2)),
                 ("matrix_power([2.0], 2)", lambda: pc.matrix_power([2.0], 2)),
                 ("matrix_power(M, np.array([2]))", lambda: pc.matrix_power(M, np.array([2])))]:
    try: r = f(); print(label, "->", r if not isinstance(r, pc.MatrixBase) else pc.to_numpy(r).tolist())
    except Exception as e: print(label, "-> raises", type(e).__name__, e)
