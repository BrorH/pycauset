import warnings; warnings.simplefilter("ignore")
import numpy as np, pycauset as pc
A = pc.matrix(np.array([[1, 2], [3, 4]], dtype=np.int8))
B = pc.matrix(np.array([[True, False]]))
print("int8 / int8 matrix   :", (A / A).dtype)          # float32 (documented)
print("int8 / np.int8(3)    :", (A / np.int8(3)).dtype)  # float32 (documented)
print("int8 / 3 (Python int):", (A / 3).dtype)           # float64 -- divide doc: float32, "a scalar divisor included"
print("3 / int8             :", (3 / A).dtype)
print("pc.divide(int8, 3)   :", pc.divide(A, 3).dtype)
print("bool / 2             :", (B / 2).dtype)
