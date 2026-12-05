import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np, time
rng = np.random.default_rng(1)
for (n, dt, lim) in ((1000, np.int32, 2**25), (1537, np.int64, 2**26), (700, np.uint32, 2**26), (1025, np.int16, 2**14), (1300, np.int32, 2**22), (513, np.int8, 100)):
    a = rng.integers(-lim if dt != np.uint32 else 0, lim, (n, n)).astype(dt); b = rng.integers(-lim if dt != np.uint32 else 0, lim, (n, n)).astype(dt)
    t0 = time.time(); ref = a.astype(np.int64) @ b.astype(np.int64); tn = time.time() - t0
    for t in (1, 7, 20):
        pc.set_num_threads(t); t0 = time.time()
        try:
            R = pc.matrix(a) @ pc.matrix(b); r = np.asarray(R)
            print(n, np.dtype(dt).name, t, R.dtype, "exact" if np.array_equal(r.astype(np.int64), ref) else "WRONG %d" % int((r.astype(np.int64) != ref).sum()), "pc %.2fs np-int64 %.2fs" % (time.time() - t0, tn), flush=True)
        except Exception as e: print(n, np.dtype(dt).name, t, "RAISED", type(e).__name__, str(e)[:80], flush=True)
    v = rng.integers(-lim if dt != np.uint32 else 0, lim, n).astype(dt)
    r = np.asarray(pc.matrix(a) @ pc.vector(v)); print("  matvec", "exact" if np.array_equal(r.astype(np.int64), a.astype(np.int64) @ v.astype(np.int64)) else "WRONG", flush=True)
