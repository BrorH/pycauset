# One Python thread keeps calling pc.set_num_threads(k) with random k while others compute
# large operations and compare with precomputed answers. Looks for wrong values, crashes, hangs.
#   python p_setthreads_race.py SECONDS SEED
import warnings; warnings.simplefilter("ignore")
import sys, threading, time
import pycauset as pc, numpy as np
secs = float(sys.argv[1]) if len(sys.argv) > 1 else 60
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng = np.random.default_rng(seed)
n = 1537
a = rng.integers(-4, 5, (n, n)).astype(np.float64); b = rng.integers(-4, 5, (n, n)).astype(np.float64)
ai = a.astype(np.int16); bb = rng.random((n, n + 61)) < 0.3
v = rng.integers(-4, 5, 10_000_003).astype(np.int32)
A, B, AI, BB, V = pc.matrix(a), pc.matrix(b), pc.matrix(ai), pc.matrix(bb), pc.vector(v)
refs = {
    "A+B": a + b, "A@B": a @ b, "AI.T.copy": ai.T.copy(), "AI.sum0": ai.astype(np.int64).sum(axis=0),
    "BB@BB.T": np.round(bb.astype(np.float64) @ bb.T.astype(np.float64)).astype(np.int64),
    "V.sum": np.int64(v.astype(np.int64).sum()), "V[::-1].copy": v[::-1].copy(), "A.copy": a.copy(),
    "export BB": bb.copy(), "A>B": a > b,
}
ops = {
    "A+B": lambda: A + B, "A@B": lambda: A @ B, "AI.T.copy": lambda: AI.T.copy(), "AI.sum0": lambda: AI.sum(axis=0),
    "BB@BB.T": lambda: BB @ BB.T, "V.sum": lambda: V.sum(), "V[::-1].copy": lambda: V[::-1].copy(), "A.copy": lambda: A.copy(),
    "export BB": lambda: BB, "A>B": lambda: A > B,
}
stop = False; errors = []; counts = {k: 0 for k in ops}


def setter():
    r = np.random.default_rng(seed + 1)
    while not stop:
        pc.set_num_threads(int(r.integers(1, 21)))
        time.sleep(float(r.random()) * 0.003)


def worker(wid):
    r = np.random.default_rng(seed + 100 + wid)
    keys = list(ops)
    while not stop:
        k = keys[int(r.integers(len(keys)))]
        try:
            g = np.asarray(pc.to_numpy(ops[k](), allow_huge=True)) if k not in ("V.sum",) else np.asarray(ops[k]())
            ref = refs[k]
            ok = np.array_equal(g.astype(np.int64) if g.dtype.kind in "iu" else g, ref) if g.dtype.kind != "f" else np.array_equal(g, ref)
            if not ok:
                errors.append("WRONG %s (worker %d): %d differ" % (k, wid, int(np.sum(np.asarray(g != ref)))))
        except Exception as e:
            errors.append("RAISED %s: %s %s" % (k, type(e).__name__, str(e)[:80]))
        counts[k] += 1


ths = [threading.Thread(target=setter)] + [threading.Thread(target=worker, args=(i,)) for i in range(3)]
for t in ths: t.start()
time.sleep(secs); stop = True
for t in ths: t.join()
pc.set_num_threads(20)
print("ops run:", counts)
print("errors:", len(errors)); [print(" ", e) for e in sorted(set(errors))[:30]]
