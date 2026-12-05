from _h import *
B = np.ones((2, 3), bool)
v8 = np.full(3, 100, np.int8)
show("bool(2,3) @ int8 vector [100,100,100]  (exact: [300, 300])", lambda: pc.matrix(B) @ pc.vector(v8))
show("bool(2,3) @ ndarray int8", lambda: pc.matrix(B) @ v8)
show("bool(2,3) @ int8 (3,1) matrix", lambda: pc.matrix(B) @ pc.matrix(v8.reshape(3, 1)))
show("uint8 ones(2,3) @ int8 vector", lambda: pc.matrix(B.astype(np.uint8)) @ pc.vector(v8))
show("bool(2,3) @ uint32 vector 4e9", lambda: pc.matrix(B) @ pc.vector(np.full(3, 4_000_000_000, np.uint32)))
show("bool(2,3) @ int8 vector [1,1,1]", lambda: pc.matrix(B) @ pc.vector(np.ones(3, np.int8)))
