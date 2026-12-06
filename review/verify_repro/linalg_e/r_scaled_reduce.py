import pycauset as pc, numpy as np
A = pc.matrix(np.array([[1.0, -2.0], [3.0, 4.0]], np.float32))
V = 1e300 * A                     # a float32 view: every element is +-inf once rounded
print("dtype", V.dtype, "export", np.asarray(V).tolist(), "V[0,1]", V[0, 1], "max", V.max())
print("sum   pc", V.sum(), " numpy on export", np.asarray(V).sum())
print("sum0  pc", np.asarray(V.sum(axis=0)), " numpy", np.asarray(V).sum(axis=0))
print("mean  pc", V.mean(), " numpy", np.asarray(V).mean())
print("norm  pc", pc.norm(V), " numpy", np.linalg.norm(np.asarray(V)))
print("trace pc", pc.trace(V), " numpy", np.trace(np.asarray(V)))
W = 1e-300 * A                    # every element rounds to 0 in float32
print("W export", np.asarray(W).tolist(), "W.max()", W.max())
print("sum  pc", W.sum(), " numpy", np.asarray(W).sum())
print("norm pc", pc.norm(W), pc.norm(W, 1), pc.norm(W, 'nuc'), " numpy", np.linalg.norm(np.asarray(W)))
print("trace pc", pc.trace(W), " det", pc.det(W), " numpy det", np.linalg.det(np.asarray(W)))
I = pc.identity(3, dtype="float32")
print("norm(1e-300 * I32)", pc.norm(1e-300 * I), "export", np.asarray(1e-300 * I).max())
X = 2.5 * pc.matrix(np.array([[0.1, 0.7]], np.float32))
print("norm(2.5*X) pc %.17g numpy %.17g" % (pc.norm(X), np.linalg.norm(np.asarray(X).astype(np.float64))))
