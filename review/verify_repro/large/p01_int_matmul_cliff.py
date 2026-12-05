# Integer matmul whose products can pass 2**53 (exact int64 path): ~100-1000x slower than the
# small-value path, and it does not speed up with threads.  n = 1000, int32.
import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np, time
rng = np.random.default_rng(1)
n = 1000
for lim in (2**10, 2**20, 2**21, 2**22, 2**25):
    a = rng.integers(-lim, lim, (n, n)).astype(np.int32); b = rng.integers(-lim, lim, (n, n)).astype(np.int32)
    A, B = pc.matrix(a), pc.matrix(b)
    _ = A.value_bounds; _ = B.value_bounds
    row = []
    for t in (1, 4, 20):
        pc.set_num_threads(t); t0 = time.perf_counter(); R = A @ B; r = np.asarray(R); row.append("%2d thr %6.2f s" % (t, time.perf_counter() - t0))
    t0 = time.perf_counter(); ref = a.astype(np.int64) @ b.astype(np.int64); tn = time.perf_counter() - t0
    t0 = time.perf_counter(); _ = a.astype(np.float64) @ b.astype(np.float64); tf = time.perf_counter() - t0
    print("values < 2**%d  result %s  %s | numpy int64 %.2f s, numpy float64 BLAS %.3f s  exact=%s" % (
        int(np.log2(lim)), R.dtype, " | ".join(row), tn, tf, np.array_equal(r.astype(np.int64), ref)), flush=True)
pc.set_num_threads(20)
