from _h import *
# ~B (or bitwise_not / nand / nor / xnor) of a bit-packed matrix, then a product with its transpose: wrong counts.
z = np.zeros((2, 7), bool)
B = pc.matrix(z)
N = ~B                                   # all True, 2 x 7
show("np.asarray(~B)", lambda: N)
show("(~B) @ (~B).T        (expected [[7, 7], [7, 7]])", lambda: N @ N.T)
show("numpy", lambda: (~z).astype(int) @ (~z).T.astype(int))
show("(~B) @ pc.matrix((~z).T)   (fresh right operand)", lambda: N @ pc.matrix((~z).T.copy()))
show("pc.matrix(~z) @ pc.matrix(~z).T   (no pc NOT involved)", lambda: pc.matrix(~z) @ pc.matrix(~z).T)
show("(~B).sum(), pc.sum(~B, axis=1)", lambda: (N.sum(), np.asarray(pc.sum(N, axis=1)).tolist()))
show("(~B).T @ (~B)        (expected 7x7 of 2)", lambda: np.asarray(N.T @ N).tolist()[0])
show("(~B) @ ones vector   (expected [7, 7])", lambda: N @ pc.vector(np.ones(7, np.int32)))
for name in ["bitwise_nand", "bitwise_nor", "bitwise_xnor"]:
    X = getattr(pc, name)(B, B)
    show("X = pc.%s(B, B);  X @ X.T" % name, lambda: X @ X.T)
C = pc.matrix(np.zeros((3, 3), bool))
show("3x3: (~C) @ (~C).T   (expected all 3)", lambda: (~C) @ (~C).T)
show("3x3: (~C) @ (~C)", lambda: (~C) @ (~C))
v = pc.vector(np.zeros(5, bool))
show("vector: (~v) @ (~v)  (expected 5)", lambda: (~v) @ (~v))
show("vector: (~v).sum()", lambda: (~v).sum())
