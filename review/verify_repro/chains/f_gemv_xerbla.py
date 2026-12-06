import numpy as np, pycauset as pc
# a real float matrix with no columns times an empty vector: correct result, but OpenBLAS prints an error
r = pc.zeros((3, 0)) @ pc.zeros(0)
print(np.asarray(r))          # [0. 0. 0.]   (NumPy: the same, no message)
r = pc.zeros((0, 0), dtype="float32") @ pc.zeros(0, dtype="float32")
print(np.asarray(r))
