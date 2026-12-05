from _h import *
# A real dense matrix times inf / nan (a lazy factor view): axis sums, axis means and matrix-vector products raise.
a = np.arange(1.0, 7.0).reshape(2, 3)
M = pc.matrix(a)
V = M * float("inf")
show("np.asarray(M * inf)", lambda: V)
show("(M*inf).sum()            (works)", lambda: V.sum())
show("(M*inf).sum(axis=1)      (numpy [inf, inf])", lambda: V.sum(axis=1))
show("(M*inf).mean(axis=0)     (numpy [inf, inf, inf])", lambda: V.mean(axis=0))
show("(M*inf) @ ones(3)        (numpy [inf, inf])", lambda: V @ pc.vector(np.ones(3)))
show("(M*nan).sum(axis=0)      (numpy [nan, nan, nan])", lambda: (M * float("nan")).sum(axis=0))
show("pc.materialize(M*inf).sum(axis=1)   (works)", lambda: pc.materialize(V).sum(axis=1))
show("(M*2.0).sum(axis=1)      (finite factor works)", lambda: (M * 2.0).sum(axis=1))
