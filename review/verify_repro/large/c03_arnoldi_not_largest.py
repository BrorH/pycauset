# eigvals_arnoldi on a general (non-symmetric) real matrix returns values that are not the k of largest
# magnitude: a pair is skipped / an inaccurate value is returned without an error.
import warnings; warnings.simplefilter("ignore")
import sys, pycauset as pc, numpy as np
n = int(sys.argv[1]) if len(sys.argv) > 1 else 511
for seed in range(6):
    rng = np.random.default_rng(seed)
    d = rng.integers(-32, 33, (n, n)) / 8.0
    ev = np.linalg.eigvals(d); order = np.argsort(-np.abs(ev)); top = ev[order]
    for k in (2, 4, 6):
        try:
            w = np.asarray(pc.eigvals_arnoldi(pc.matrix(d), k))
        except Exception as e:
            print("seed", seed, "k", k, "raised", type(e).__name__, str(e)[:80]); continue
        # distance of each returned value to the nearest true eigenvalue, and to the true top-k set
        dist_any = np.abs(w[:, None] - ev[None, :]).min(axis=1).max()
        missing = [complex(np.round(t, 5)) for t in top[:k] if np.abs(w - t).min() > 1e-4 * abs(top[0])]
        print("seed %d k=%d |returned| = %s\n          true top |ev| = %s   max distance of a returned value to ANY eigenvalue: %.2e   true top-k values not returned: %d" % (
            seed, k, np.round(np.abs(w), 5).tolist(), np.round(np.abs(top[:k + 2]), 5).tolist(), dist_any, len(missing)))
