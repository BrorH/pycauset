# Finding A1: the last element of a large float64 matrix silently becomes 0.0
import os, sys
import pycauset as pc
import numpy as np
if len(sys.argv) > 1: pc.set_num_threads(int(sys.argv[1]))
print("pycauset", pc.__version__, "numpy", np.__version__, "threads", pc.get_num_threads(), "cpus", os.cpu_count())
n = 1547
a = np.arange(1.0, n * n + 1).reshape(n, n)          # no zeros anywhere
for trial in range(3):
    A = pc.matrix(a)
    out = np.asarray(A)
    print(f"trial {trial}: A[-1,-1] read by index = {A[n-1, n-1]}   np.asarray(A)[-1,-1] = {out[-1, -1]}   expected {a[-1, -1]}"
          f"   wrong elements in export: {int((out != a).sum())}   A.sum()==a.sum(): {A.sum() == a.sum()}")
n = 2000
a = np.arange(1.0, n * n + 1).reshape(n, n)
A = pc.matrix(a)
print("n=2000 full export wrong elements:", int((np.asarray(A) != a).sum()))
W = A[1:, 1:]
out = np.asarray(W)
print("n=2000 window A[1:,1:]: wrong elements:", int((out != a[1:, 1:]).sum()), " exported last =", out[-1, -1], " W[-1,-1] by index =", W[1998, 1998], " expected", a[-1, -1])
print("copy of window last:", np.asarray(W.copy())[-1, -1], "  (W*1.5) last:", np.asarray(W * 1.5)[-1, -1], " expected", a[-1,-1]*1.5)
