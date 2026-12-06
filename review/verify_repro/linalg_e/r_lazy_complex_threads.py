import pycauset as pc, numpy as np
rng = np.random.default_rng(3)
n = 257
a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
b = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
A, B = pc.matrix(a), pc.matrix(b)
H = pc.hermitian(a + a.conj().T)
x = pc.vector(rng.standard_normal(n) + 1j * rng.standard_normal(n))
cases = [("sum(A@B)", lambda: pc.sum(A @ B)), ("trace(H@B)", lambda: pc.trace(H @ B)),
         ("(H@B)@x", lambda: np.asarray((H @ B) @ x).tobytes()), ("x@A", lambda: np.asarray(x @ A).tobytes()),
         ("A.sum(axis=0)", lambda: np.asarray(A.sum(axis=0)).tobytes()), ("A.sum()", lambda: pc.sum(A)), ("H@x", lambda: np.asarray(H @ x).tobytes())]
for name, f in cases:
    r = {}
    for t in (1, 2, 4):
        pc.set_num_threads(t); r[t] = f()
    print("%-14s" % name, "same" if len(set(r.values())) == 1 else "DIFFERS", *(r[t] if not isinstance(r[t], bytes) else "" for t in (1, 2, 4)))
