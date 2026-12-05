from _h import *
v = pc.vector(np.zeros(3, np.uint64))
v[:] = [2**64 - 1, 2**63 + 5, 7]
show("v[:] = [2**64-1, 2**63+5, 7]   (uint64 vector)", lambda: v)
v[0] = 2**64 - 1
show("v[0] = 2**64-1                 (scalar write is right)", lambda: v)
M = pc.zeros((1, 3), dtype="uint64"); M[0, :] = [2**64 - 1, 2**63 + 5, 7]
show("matrix row M[0, :] = [...]     (right)", lambda: M)
show("pc.vector([...], dtype='uint64') (right)", lambda: pc.vector([2**64 - 1, 2**63 + 5, 7], dtype="uint64"))
w = pc.vector(np.zeros(3, np.uint64)); w[[0, 1]] = [2**64 - 1, 2**63 + 5]
show("w[[0, 1]] = [2**64-1, 2**63+5]", lambda: w)
x = pc.vector(np.zeros(3, np.uint64)); x[:] = np.array([2**64 - 1, 2**63 + 5, 7], dtype=np.uint64)
show("x[:] = ndarray uint64", lambda: x)
