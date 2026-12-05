import pycauset as pc
import numpy as np
def nbad(a, key, how):
    A = pc.matrix(a); S = A[key]; ref = a[key]
    if how == "asarray": out = np.asarray(S)
    elif how == "to_numpy": out = pc.to_numpy(S)
    elif how == "copy": out = np.asarray(S.copy())
    elif how == "+0": out = np.asarray(S + 0)
    elif how == "*1.5": out = np.asarray(S * 1.5); ref = ref * 1.5
    elif how == "sum": return int(S.sum() != ref.sum())
    elif how == "tolist": out = np.array(S.tolist())
    elif how == "matmul": v = np.ones(ref.shape[1]); return int(not np.allclose(np.asarray(S @ pc.vector(v)), ref @ v))
    elif how == "save": pc.save(S, "sl.pycauset"); out = np.asarray(pc.load("sl.pycauset"))
    b = np.argwhere(out != ref); return len(b), (b[:3].tolist() if len(b) else "")
lo, hi = 1025, 2000
while hi - lo > 1:
    mid = (lo + hi) // 2
    a = np.arange(mid * mid, dtype=np.float64).reshape(mid, mid) + 1
    if nbad(a, (slice(1, None), slice(1, None)), "asarray")[0]: hi = mid
    else: lo = mid
print("smallest failing n (not nec. monotone):", hi, "elements", (hi-1)**2, "bytes", (hi-1)**2*8)
n = 2000; a = np.arange(n * n, dtype=np.float64).reshape(n, n) + 1
for how in ("asarray", "to_numpy", "copy", "+0", "*1.5", "sum", "tolist", "matmul", "save"):
    print(how, nbad(a, (slice(1, None), slice(1, None)), how))
for key in [(slice(1,None), slice(None)), (slice(None), slice(1,None)), (slice(0,-1), slice(0,-1)), (slice(1,-1), slice(1,-1)), (slice(3,1500), slice(7,1900)), (slice(None), slice(0,-1)), (slice(0,-1), slice(None)), (slice(None), slice(None))]:
    print(key, nbad(a, key, "asarray"))
for dt in (np.float32, np.int32, np.int64, np.complex128, np.int8, np.bool_):
    b = (np.arange(n*n).reshape(n,n) % 100 + 1).astype(dt); print(np.dtype(dt), nbad(b, (slice(1,None), slice(1,None)), "asarray"))
for n2, m2 in ((1500, 3000), (3000, 1500), (1449, 1449), (1450,1450), (3000,3000), (4000, 4000)):
    b = np.arange(n2*m2, dtype=np.float64).reshape(n2, m2) + 1; print((n2, m2), nbad(b, (slice(1,None), slice(1,None)), "asarray"), nbad(b, (slice(5,None), slice(3,None)), "asarray"))
