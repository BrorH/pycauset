import warnings; warnings.simplefilter("ignore")
import numpy as np, pycauset as pc
for d in [complex(np.inf, 0), complex(np.nan, 0), complex(0, np.inf), complex(np.nan, np.nan)]:
    k = np.array([[d, 1], [2, 3]], dtype=np.complex128)
    K = pc.matrix(k)
    D = K - K.T
    print("K[0,0]=%-10s pc: %s %r   numpy: %r" % (d, type(D).__name__, np.asarray(D)[0, 0], (k - k.T)[0, 0]))
# the real case is right (dense, nan):
a = np.array([[np.inf, 1], [2, 3]]); A = pc.matrix(a)
print("float64:", type(A - A.T).__name__, np.asarray(A - A.T)[0, 0])
# complex_float32 too
k = np.array([[complex(np.inf, 0), 1], [2, 3]], dtype=np.complex64); K = pc.matrix(k)
print("complex64:", type(K - K.T).__name__, np.asarray(K - K.T)[0, 0], (k - k.T)[0, 0])
