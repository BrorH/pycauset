from _h import *
# Documented: norm of a float32 operand accumulates in double and "stays finite where NumPy's float32 square sum
# overflows (norm([3e19, 4e19]) is 5e19)". True below 32 elements; from 32 elements the result is inf.
for n in [2, 31, 32, 100]:
    a = np.zeros(n, np.float32); a[0] = 3e19; a[1] = 4e19
    show("n=%3d  pc.norm(float32 [3e19, 4e19, 0, ...])" % n, lambda: pc.norm(pc.vector(a)))
    show("       pc.norm of the same as a 1 x n matrix", lambda: pc.norm(pc.matrix(a.reshape(1, -1))))
a = np.zeros(32, np.complex64); a[0] = 3e19; a[1] = 4e19j
show("complex64, n=32", lambda: pc.norm(pc.vector(a)))
