from _h import *
# Documented: a structural zero under an inf / nan factor is 0 "whichever way it is read".
# Row reads, column reads, non-principal slices and iteration give nan instead.
I = pc.identity(3) * float("inf")
show("np.asarray(I)[1]", lambda: np.asarray(I)[1])
show("I[1, 0]", lambda: I[1, 0])
show("I[1]                (row read)", lambda: I[1])
show("list(I)[1]          (iteration)", lambda: list(I)[1])
show("I[:, 0]             (column read)", lambda: I[:, 0])
show("I[0:2, 0:3]         (non-principal slice)", lambda: I[0:2, 0:3])
T = pc.TriangularMatrix(3, dtype="float64"); T[0, 1] = 1.0; T[0, 2] = 2.0; T[1, 2] = 3.0
V = T * float("nan")
show("np.asarray(T*nan)", lambda: V)
show("(T*nan)[2]", lambda: V[2])
