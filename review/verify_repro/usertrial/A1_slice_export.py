import pycauset as pc
import numpy as np
print(pc.__version__, np.__version__)
for n in (511, 512, 513, 724, 725, 1000, 1024, 1025, 2000):
    a = np.arange(n * n, dtype=np.float64).reshape(n, n)
    A = pc.matrix(a)
    out = np.asarray(A[1:, 1:]); ref = a[1:, 1:]
    bad = np.argwhere(out != ref)
    print(n, "equal:", bad.size == 0, "n wrong:", len(bad), "first wrong:", bad[:1].tolist(), "rows wrong:", np.unique(bad[:,0])[:5].tolist() if len(bad) else "", np.unique(bad[:,0])[-2:].tolist() if len(bad) else "")
    if len(bad):
        i, j = bad[0]; print("   out, ref at first wrong:", out[i, j], ref[i, j], " -> out value sits in a at", divmod(int(out[i,j]), n), " A[1:,1:][i,j] =", A[1:, 1:][int(i), int(j)])
