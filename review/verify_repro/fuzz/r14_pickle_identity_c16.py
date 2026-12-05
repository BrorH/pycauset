from _h import *
import pickle
I = pc.identity(3, dtype="complex_float16")
show("dtype before", lambda: I.dtype)
show("dtype after pickle round trip", lambda: pickle.loads(pickle.dumps(I)).dtype)
show("DenseMatrix complex_float16 after pickle", lambda: pickle.loads(pickle.dumps(pc.zeros((2, 2), dtype="complex_float16"))).dtype)
