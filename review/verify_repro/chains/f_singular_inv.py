import numpy as np, pycauset as pc
a = np.array([[4.0, -1.0, -10.0], [-4.0, 2.0, 8.0], [-2.0, 3.0, 0.0]])   # column 2 = -3 col0 - 2 col1: exactly singular
try:
    np.linalg.inv(a)
except np.linalg.LinAlgError as e:
    print("numpy inv:", e)                                   # Singular matrix
X = pc.inv(pc.matrix(a))
print("pc inv max |x| =", np.abs(np.asarray(X)).max())       # ~5.6e15, no error
print("pc det =", pc.det(pc.matrix(a)), " numpy det(a) =", np.linalg.det(a), " numpy det(a.T) =", np.linalg.det(a.T))
try:
    print("pc solve:", np.asarray(pc.solve(pc.matrix(a), pc.vector([1.0, 1.0, 1.0]))))
except np.linalg.LinAlgError as e:
    print("pc solve raised", e)
