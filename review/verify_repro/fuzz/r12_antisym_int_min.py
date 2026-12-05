from _h import *
# Writing the most negative integer into an AntiSymmetricMatrix: the mirrored element (+128) does not fit int8.
A = pc.AntiSymmetricMatrix(2, dtype="int8")
show("A[0, 1] = -128   (expected OverflowError: +128 is not an int8)", lambda: A.__setitem__((0, 1), -128))
show("np.asarray(A)    (A[1,0] reads -128: not antisymmetric)", lambda: A)
show("A - 1            (here A[1,0] counts as +128)", lambda: A - 1)
show("-A", lambda: -A)
show("A.max(), A.value_bounds, A.sum()", lambda: (A.max(), A.value_bounds, A.sum()))
