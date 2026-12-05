import pycauset as pc
import numpy as np, sys
fails = []
for n in list(range(2, 2300)):
    a = np.ones((n, n))
    out = np.asarray(pc.matrix(a)[1:, 1:])
    k = int((out != 1).sum())
    if k: fails.append((n, k, np.argwhere(out != 1)[:2].tolist(), float(out[out != 1][0])))
print("failing n count:", len(fails)); print(fails[:25]); print([f[0] for f in fails][:200])
# rectangular / offset windows around a failing size
n = fails[0][0] if fails else 2000
a = np.ones((n, n)); A = pc.matrix(a)
for key in [(slice(1,None),slice(1,None)), (slice(2,None),slice(2,None)), (slice(0,-1),slice(0,-1)), (slice(1,None),slice(0,-1)), (slice(0,-2),slice(0,-2)), (slice(1,None), slice(2,None))]:
    out = np.asarray(A[key]); print(n, key, out.shape, int((out != 1).sum()), np.argwhere(out != 1)[:3].tolist())
pc.set_num_threads(1)
out = np.asarray(pc.matrix(a)[1:, 1:]); print("1 thread:", int((out != 1).sum()))
