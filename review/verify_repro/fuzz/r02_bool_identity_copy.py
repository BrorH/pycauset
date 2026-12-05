from _h import *
I = pc.identity(3, dtype="bool")
show("pc.identity(3, dtype='bool').copy()", lambda: I.copy())
show("pc.identity((2,3), dtype='bool').copy()", lambda: pc.identity((2, 3), dtype="bool").copy())
show("pc.identity(3, dtype='int8').copy()", lambda: pc.identity(3, dtype="int8").copy())
show("numpy: np.eye(3, dtype=bool).copy().dtype", lambda: np.eye(3, dtype=bool).copy().dtype)
