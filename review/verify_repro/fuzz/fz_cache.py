"""Targeted randomized test of derived values (det, inv, eigvalsh, norms, bounds, ...) across writes and views.
usage: python fz_cache.py START END"""
import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np, sys, os, collections
start, end = int(sys.argv[1]), int(sys.argv[2])
fails = collections.OrderedDict()
def F(sig, detail, seed):
    if sig not in fails: fails[sig] = (seed, detail); print("FAIL", sig, "| seed", seed, "|", detail[:300], flush=True)
FUNCS = {
 "det": (lambda p: pc.det(p), lambda n: np.linalg.det(n)),
 "slogdet": (lambda p: pc.slogdet(p)[1], lambda n: np.linalg.slogdet(n)[1]),
 "inv": (lambda p: np.asarray(pc.inv(p)), lambda n: np.linalg.inv(n)),
 "eigvalsh": (lambda p: np.asarray(pc.eigvalsh(p)), lambda n: np.linalg.eigvalsh(n)),
 "svdvals": (lambda p: np.asarray(pc.svdvals(p)), lambda n: np.linalg.svd(n, compute_uv=False)),
 "norm": (lambda p: pc.norm(p), lambda n: np.linalg.norm(n)),
 "norm1": (lambda p: pc.norm(p, 1), lambda n: np.linalg.norm(n, 1)),
 "norm2": (lambda p: pc.norm(p, 2), lambda n: np.linalg.norm(n, 2)),
 "trace": (lambda p: pc.trace(p), lambda n: np.trace(n)),
 "sum": (lambda p: pc.sum(p), lambda n: n.sum()),
 "max": (lambda p: p.max(), lambda n: n.max()),
 "min": (lambda p: p.min(), lambda n: n.min()),
 "bounds": (lambda p: np.array(p.value_bounds), lambda n: np.array([n.min(), n.max()])),
 "rank": (lambda p: pc.matrix_rank(p), lambda n: np.linalg.matrix_rank(n)),
 "eigvals": (lambda p: np.sort_complex(np.asarray(pc.eigvals(p))), lambda n: np.sort_complex(np.linalg.eigvals(n))),
 "solve": (lambda p: np.asarray(pc.solve(p, pc.vector(np.ones(p.shape[0])))), lambda n: np.linalg.solve(n, np.ones(n.shape[0]))),
 "pinv": (lambda p: np.asarray(pc.pinv(p)), lambda n: np.linalg.pinv(n)),
 "cond": (lambda p: pc.cond(p), lambda n: np.linalg.cond(n)),
 "qr_r": (lambda p: np.abs(np.asarray(pc.qr(p, mode="r"))), lambda n: np.abs(np.linalg.qr(n, mode="r"))),
 "chol": (lambda p: np.asarray(pc.cholesky(p)), lambda n: np.linalg.cholesky(n)),
 "eigh_v": (lambda p: np.abs(np.asarray(pc.eigh(p)[1])), lambda n: np.abs(np.linalg.eigh(n)[1])),
 "lu_u": (lambda p: np.abs(np.asarray(pc.lu(p)[2])), None),
}
ROBUST = ("trace", "sum", "norm", "norm1", "max", "min", "bounds", "svdvals", "norm2")
def check(tag, p, n, names, seed, tol=1e-6):
    try: c_ = np.linalg.cond(n)
    except Exception: c_ = np.inf
    if not (c_ < 1e5): names = [x for x in names if x in ROBUST]
    if tag != "fresh" and tag != "again": names = [x for x in names if x not in ("eigh_v", "chol")]
    for nm in names:
        fp, fn = FUNCS[nm]
        if fn is None: continue
        try: N = fn(n)
        except Exception as e: N = e
        try: P = fp(p)
        except Exception as e: P = e
        if isinstance(N, Exception) or isinstance(P, Exception):
            if isinstance(N, Exception) != isinstance(P, Exception) and nm not in ("chol",):
                F("exc|%s|%s" % (tag, nm), "pc=%r np=%r" % (P, N), seed)
            continue
        P = np.asarray(P, dtype=np.complex128); N = np.asarray(N, dtype=np.complex128)
        if P.shape != N.shape: F("shape|%s|%s" % (tag, nm), "%s %s" % (P.shape, N.shape), seed); continue
        sc = max(np.abs(N).max() if N.size else 0, 1e-12)
        if nm in ("eigvals",): t = 1e-4
        else: t = tol
        if N.size and not np.all(np.abs(P - N) <= t * sc):
            F("value|%s|%s" % (tag, nm), "max err %.3g scale %.3g" % (np.abs(P - N).max(), sc), seed)
            if os.environ.get("DBG"): print("  n=", repr(n), "P=", P, "N=", N, "fresh pc:", np.asarray(fp(pc.matrix(n)), dtype=np.complex128), sep=chr(10))
WRITES = ["elem", "set", "col", "row", "mask", "fill", "slice2", "fancy", "iadd"]
def do_write(rng, p, n, how):
    k = n.shape[0]; i, j = int(rng.integers(0, k)), int(rng.integers(0, k)); val = float(rng.integers(2, 9)) + 0.5
    if how == "elem": p[i, j] = val; n[i, j] = val
    elif how == "set": p.set(i, j, val); n[i, j] = val
    elif how == "col": c = rng.standard_normal(k); p[:, j] = c; n[:, j] = c
    elif how == "row": c = rng.standard_normal(k); p[i] = c; n[i] = c
    elif how == "mask": m = rng.random((k, k)) < 0.3; p[m] = val; n[m] = val
    elif how == "fill": p.fill(val); n[...] = val; n[...] = val
    elif how == "slice2": blk = rng.standard_normal((k - k // 2, k)); p[k // 2:, :] = blk; n[k // 2:, :] = blk
    elif how == "fancy": idx = [i, j]; c = rng.standard_normal(k); p[idx, :] = c; n[idx, :] = c
    return p
for seed in range(start, end):
    rng = np.random.default_rng(seed)
    k = int(rng.choice([2, 3, 4, 5, 8, 33]))
    dt = str(rng.choice(["float64", "float64", "float32", "complex_float64"]))
    a = rng.standard_normal((k, k)) + (1j * rng.standard_normal((k, k)) if dt.startswith("c") else 0)
    a = a + a.conj().T + 2 * k * np.eye(k)     # Hermitian positive definite: every function is well conditioned
    a = a.astype({"float64": np.float64, "float32": np.float32, "complex_float64": np.complex128}[dt])
    tol = 2e-3 if dt == "float32" else 1e-7
    names = list(FUNCS)
    if dt.startswith("c"): names = [x for x in names if x not in ("max", "min", "bounds")]
    rng.shuffle(names); sub = names[: int(rng.integers(3, 9))]
    try:
        p = pc.matrix(a); n = a.copy()
        mode = str(rng.choice(["write", "write", "view", "saveload", "copy", "inplace_alias"]))
        check("fresh", p, n, sub, seed, tol)
        check("again", p, n, sub, seed, tol)            # second call: cached
        if mode == "write":
            for _ in range(int(rng.integers(1, 4))):
                how = str(rng.choice(WRITES[:-1]))
                if dt.startswith("c") and how in ("col", "row", "slice2", "fancy"): how = "elem"
                do_write(rng, p, n, how)
                # keep it well conditioned & hermitian-ish irrelevant: functions compared on same array
                check("after_" + how, p, n, [x for x in sub if x not in ("chol", "eigh_v", "eigvalsh", "inv", "solve", "pinv", "cond", "rank", "slogdet", "det", "eigvals", "qr_r") or how in ("elem", "set")], seed, tol * 100)
        elif mode == "view":
            vw = str(rng.choice(["T", "H", "conj", "scale", "neg", "slice", "scaleT"]))
            f = {"T": lambda q: q.T, "H": lambda q: q.H, "conj": lambda q: q.conj(), "scale": lambda q: 2.5 * q, "neg": lambda q: -q, "slice": lambda q: q[:, :], "scaleT": lambda q: (0.5 * q).T}[vw]
            g = {"T": lambda q: q.T, "H": lambda q: q.conj().T, "conj": lambda q: q.conj(), "scale": lambda q: 2.5 * q, "neg": lambda q: -q, "slice": lambda q: q.copy(), "scaleT": lambda q: (0.5 * q).T}[vw]
            v = f(p); vn = g(n).copy()
            vsub = [x for x in sub if not (vw == "neg" and x in ("chol",))]
            check("view_" + vw, v, vn, vsub, seed, tol)
            how = str(rng.choice(["elem", "set", "mask", "fill"]))
            do_write(rng, p, n, how)
            check("view_%s_after_source_write" % vw, v, vn, [x for x in vsub if x != "chol"], seed, tol)      # the view is a value
            check("source_after_write_with_view", p, n, [x for x in sub if x in ("trace", "sum", "norm", "norm1", "max", "min", "bounds", "svdvals", "norm2")], seed, tol * 100)
            v2 = f(p); check("new_view_%s_after_write" % vw, v2, g(n), [x for x in sub if x in ("trace", "sum", "norm", "norm1", "max", "min", "bounds", "svdvals", "norm2")], seed, tol * 100)
            if rng.random() < 0.5:
                try:
                    v[0, 0] = 77.0; vn[0, 0] = 77.0
                    check("view_%s_after_own_write" % vw, v, vn, [x for x in sub if x in ("trace", "sum", "norm", "norm1", "max", "min", "bounds", "svdvals", "norm2")], seed, tol * 100)
                    check("source_after_view_write", p, n, [x for x in sub if x in ("trace", "sum", "norm", "norm1", "max", "min", "bounds", "svdvals", "norm2")], seed, tol * 100)
                except Exception as e:
                    F("exc|write_into_view_" + vw, repr(e), seed)
        elif mode == "saveload":
            fpath = "cache_%d.pycauset" % os.getpid()
            pc.save(p, fpath); q = pc.load(fpath)
            check("loaded", q, n, sub, seed, tol)
            qn = n.copy(); do_write(rng, q, qn, "elem")
            check("loaded_after_write", q, qn, sub, seed, tol * 100)
            check("original_after_loaded_write", p, n, sub, seed, tol)
            r = pc.load(fpath); check("reloaded", r, n, sub, seed, tol)
            del q, r
        elif mode == "copy":
            c = p.copy(); cn = n.copy(); do_write(rng, c, cn, "elem")
            check("copy_after_write", c, cn, sub, seed, tol * 100); check("orig_after_copy_write", p, n, sub, seed, tol)
        else:
            alias = p; p += 1.0; n2 = n + 1.0
            check("iadd_new", p, n2, [x for x in sub if x in ("trace", "sum", "norm", "norm1", "max", "min", "bounds")], seed, tol); check("iadd_old", alias, n, sub, seed, tol)
    except Exception as e:
        import traceback
        F("harness|%s" % type(e).__name__, traceback.format_exc()[-400:], seed)
print("done", start, end, "distinct failures:", len(fails))
