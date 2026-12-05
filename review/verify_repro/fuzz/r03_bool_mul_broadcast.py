from _h import *
A = pc.matrix(np.ones((3, 3), bool)); col = pc.matrix(np.ones((3, 1), bool)); row = pc.matrix(np.ones((1, 3), bool))
show("bool(3,3) * bool(3,1)", lambda: A * col)
show("bool(3,3) * bool(1,3)", lambda: A * row)
show("bool(3,3) * bool vector(3)", lambda: A * pc.vector(np.ones(3, bool)))
show("bool(3,3) * bool(3,3)", lambda: A * A)
show("bool(3,3) + bool(3,1)", lambda: A + col)
show("int8(3,3) * int8(3,1)", lambda: pc.matrix(np.ones((3, 3), np.int8)) * pc.matrix(np.ones((3, 1), np.int8)))
show("numpy bool(3,3) * bool(3,1)", lambda: np.ones((3, 3), bool) * np.ones((3, 1), bool))
