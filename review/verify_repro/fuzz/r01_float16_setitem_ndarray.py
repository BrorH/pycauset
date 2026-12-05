from _h import *
# Assigning a NumPy array into a slice of a float16 / complex_float16 DenseMatrix raises RuntimeError.
for dt in ["float16", "complex_float16", "float32"]:
    M = pc.zeros((2, 2), dtype=dt)
    show("%s  M[:, :] = np.ones((2,2), np.float32)" % dt, lambda: M.__setitem__((slice(None), slice(None)), np.ones((2, 2), np.float32)))
    show("%s  M[0] = np.ones(2)" % dt, lambda: M.__setitem__(0, np.ones(2)))
    show("%s  M[0, :] = [1.0, 2.0]   (list)" % dt, lambda: M.__setitem__((0, slice(None)), [1.0, 2.0]))
    show("%s  M[:, :] = pc.matrix(ones)" % dt, lambda: M.__setitem__((slice(None), slice(None)), pc.matrix(np.ones((2, 2)))))
v = pc.zeros(3, dtype="float16")
show("float16 vector v[:] = np.ones(3, np.float16)", lambda: v.__setitem__(slice(None), np.ones(3, np.float16)))
# NumPy: a = np.zeros((2,2), np.float16); a[:, :] = np.ones((2,2), np.float32) works.
