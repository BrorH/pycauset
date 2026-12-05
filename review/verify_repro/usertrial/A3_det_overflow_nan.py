import pycauset as pc
import numpy as np
a = np.random.default_rng(0).standard_normal((400, 400))
print("pc.det:", pc.det(pc.matrix(a)), " np.linalg.det:", np.linalg.det(a), " slogdet pc:", pc.slogdet(pc.matrix(a)), "np:", tuple(np.linalg.slogdet(a)))
print("pc.det(diag 1e200,1e200) dense:", pc.det(pc.matrix(np.diag([1e200, 1e200]))))
b = np.diag([1e200, 1e200, 1e-200, 1e-200, 3.0]); print("finite det, intermediate overflow: pc", pc.det(pc.matrix(b)), "np", np.linalg.det(b))
