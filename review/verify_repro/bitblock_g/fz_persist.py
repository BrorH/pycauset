"""persistence / copies fuzzer. fz_persist.py SEED NCASES THREADS [file]"""
import sys, os, time, collections, pickle, copy, hashlib, shutil, gc
sys.path.insert(0, "/tmp/claude-0/s/420303154837/scratchpad/testG")
from plib import *

SEED = int(sys.argv[1]); NC = int(sys.argv[2]); TH = int(sys.argv[3])
FILE = "file" in sys.argv
WD = f"/tmp/claude-0/s/420303154837/scratchpad/testG/p_{SEED}"
shutil.rmtree(WD, ignore_errors=True); os.makedirs(WD + "/back", exist_ok=True)
pc.set_backing_dir(WD + "/back")
if FILE:
    pc.set_memory_threshold(1)
pc.set_num_threads(TH)
rng = np.random.default_rng(SEED)
SIZES = [1, 2, 3, 5, 8, 63, 64, 65, 129, 200]
issues = collections.Counter(); ex = {}


def note(key, msg):
    issues[key] += 1
    if key not in ex:
        ex[key] = msg
        print("NEW", key, msg[:500], flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def cmpvals(route, tag, got, E, key_extra=()):
    if bits_equal(got, E):
        return True
    g = np.asarray(got)
    if g.shape == E.shape and g.dtype == E.dtype and nan_payload_only(g, E):
        note((route, "nan-payload") + key_extra, tag); return False
    if g.shape != E.shape or g.dtype != E.dtype:
        note((route, "shape/dtype") + key_extra, tag + f" got {g.shape} {g.dtype} want {E.shape} {E.dtype}"); return False
    if g.dtype.kind in "fc" and np.array_equal(g, E, equal_nan=True):
        bad = np.argwhere((np.signbit(g.real) != np.signbit(E.real)) | (np.signbit(g.imag) != np.signbit(E.imag)) if g.dtype.kind == "c" else (np.signbit(g) != np.signbit(E)))
        note((route, "signbit") + key_extra, tag + f" n={len(bad)} at {bad[:2].tolist()} got {g[tuple(bad[0])] if len(bad) else ''} want {E[tuple(bad[0])] if len(bad) else ''}"); return False
    bad = np.argwhere(~((g == E) | (np.isnan(g) & np.isnan(E)) if g.dtype.kind in "fc" else (g == E)))
    note((route, "value") + key_extra, tag + f" n={len(bad)} at {bad[:2].tolist()} got {g[tuple(bad[0])]!r} want {E[tuple(bad[0])]!r}"); return False


def meta_cmp(route, tag, d0, d1, cls):
    if d0 != d1:
        diff = {k: (d0.get(k), d1.get(k)) for k in set(d0) | set(d1) if d0.get(k) != d1.get(k)}
        note((route, "meta", cls, tuple(sorted(diff))), tag + f" {diff}")


def astype_oracle(E, tgt):
    with np.errstate(all="ignore"):
        if tgt == "complex_float16":
            c = E.astype(np.complex64) if E.dtype.kind != "b" else E.astype(np.complex64)
            out = np.empty(E.shape, np.complex64)
            out.real = c.real.astype(np.float16).astype(np.float32); out.imag = c.imag.astype(np.float16).astype(np.float32)
            return out
        if tgt == "bool":
            return E != 0
        return E.astype(NPD[tgt])


count = 0; t0 = time.time()
for case in range(NC):
    cls = str(rng.choice(CLASSES)); dt = str(rng.choice(ALLDT))
    if not supported(cls, dt):
        continue
    n = int(rng.choice(SIZES))
    if cls in ("herm", "skewherm", "diag") and n > 65:
        n = 65
    try:
        base, a = make(cls, dt, n, rng)
    except ValueError as e:
        if str(e) == "skip":
            continue
        note(("make", cls, dt, str(e)[:50]), f"n={n} {e!r}"); continue
    except Exception as e:
        note(("make", cls, dt, type(e).__name__, str(e)[:50]), f"n={n} {e!r}"); continue
    v = str(rng.choice(VIEWS))
    try:
        o = view(base, v)
    except ValueError as e:
        continue
    except (TypeError, OverflowError) as e:
        continue
    tag = f"seed={SEED} case={case} {cls} {dt} n={n} view={v} file={FILE} th={TH}"
    try:
        E = exp(o)
    except Exception as e:
        note(("export", cls, v, type(e).__name__, str(e)[:60]), tag + repr(e)); continue
    if a is not None and v == "plain":
        aa = a.astype(E.dtype) if dt != "complex_float16" else a
        if not bits_equal(E, aa) and not nan_payload_only(E, aa):
            note(("make-vs-export", cls, dt), tag)
    d0 = describe(o)
    count += 1
    # --- save / load
    p = f"{WD}/o{case}.pycauset"
    try:
        pc.save(o, p)
        h0 = sha(p)
        verify = bool(rng.integers(2))
        L = pc.load(p, verify=verify)
        cmpvals("load", tag + f" verify={verify}", exp(L), E, (cls,))
        meta_cmp("load", tag, d0, describe(L), cls)
        # second save of the loaded object elsewhere: same bytes?
        p2 = f"{WD}/o{case}_b.pycauset"
        pc.save(L, p2)
        L2 = pc.load(p2)
        cmpvals("load2", tag, exp(L2), E, (cls,))
        meta_cmp("load2", tag, d0, describe(L2), cls)
        # write into the loaded object: file unchanged
        if isinstance(L, pc.MatrixBase) and L.shape[0] and L.shape[1] if len(L.shape) == 2 else (len(L.shape) == 1 and L.shape[0]):
            try:
                idx = (0, 0) if len(L.shape) == 2 else (0,)
                cur = L[idx]
                L[idx] = 0 if not isinstance(cur, (bool, np.bool_)) else (not cur)
            except Exception:
                pass
            if sha(p) != h0:
                note(("load-write-changed-file", cls), tag)
            L3 = pc.load(p)
            cmpvals("reload-after-write", tag, exp(L3), E, (cls,))
            del L3
        # re-save the loaded (mapped) object onto its own path
        if rng.random() < 0.3:
            L4 = pc.load(p)
            pc.save(L4, p)
            cmpvals("resave-same-path-obj", tag, exp(L4), E, (cls,))
            cmpvals("resave-same-path-file", tag, exp(pc.load(p)), E, (cls,))
            del L4
        del L, L2
    except Exception as e:
        note(("saveload-exc", cls, v, type(e).__name__, str(e)[:60]), tag + repr(e))
    # --- pickle / copy / deepcopy / .copy()
    for how in ("pickle5", "pickle2", "copy", "deepcopy", "dotcopy"):
        if rng.random() < 0.4:
            continue
        try:
            if how == "pickle5": r = pickle.loads(pickle.dumps(o, protocol=5))
            elif how == "pickle2": r = pickle.loads(pickle.dumps(o, protocol=2))
            elif how == "copy": r = copy.copy(o)
            elif how == "deepcopy": r = copy.deepcopy(o)
            else: r = o.copy()
        except Exception as e:
            note((how, "raises", cls, v, type(e).__name__, str(e)[:60]), tag + repr(e)); continue
        cmpvals(how, tag, exp(r), E, (cls, v) if how == "dotcopy" else (cls,))
        d1 = describe(r)
        if True:
            # copy: class and dtype kept; flags may be materialized
            if d1["cls"] != d0["cls"] or d1["dtype"] != d0["dtype"] or d1["shape"] != d0["shape"]:
                note((how, "class/dtype", cls, v, d0["cls"], d1["cls"]), tag + f" {d0} -> {d1}")
    # --- astype
    if rng.random() < 0.6:
        tgt = dt if rng.random() < 0.3 else str(rng.choice(ALLDT))
        try:
            r = o.astype(tgt)
            want = astype_oracle(E, tgt)
            got = exp(r)
            if str(r.dtype) != tgt:
                note(("astype-dtype", dt, tgt, str(r.dtype)), tag)
            if not bits_equal(got, want):
                ub = E.dtype.kind in "fc" and (isi(tgt)) and (~np.isfinite(E)).any() or (E.dtype.kind in "fc" and isi(tgt))
                if E.dtype.kind == "c" and tgt != "bool" and not isc(tgt):
                    ub = ub or False
                k = "UB?" if ub else "strict"
                if ub:
                    # only report finite in-range values
                    with np.errstate(all="ignore"):
                        info = np.iinfo(NPD[tgt]); re = E.real
                        ok = np.isfinite(re) & (re > info.min - 1) & (re < info.max + 1)
                    if np.array_equal(got[ok], want[ok]):
                        k = None
                if k:
                    cmpvals("astype", tag + f" -> {tgt}", got, want, (k, dt, tgt))
            rc = type(r).__name__
            if rc != type(o).__name__ and not (type(o).__name__ == "IdentityMatrix"):
                issues[("astype-class(known)",)] += 1; ex.setdefault(("astype-class(known)",), tag)
        except Exception as e:
            note(("astype-exc", cls, dt, tgt, type(e).__name__, str(e)[:60]), tag + f" -> {tgt} {e!r}")
    # --- npy / npz / convert
    if rng.random() < 0.4:
        try:
            q = f"{WD}/o{case}.npy"; pc.save_npy(o, q)
            arr = np.load(q)
            cmpvals("save_npy", tag, arr, E, (cls,))
            Lq = pc.load_npy(q)
            cmpvals("load_npy", tag, exp(Lq), arr, (cls,))
            z = f"{WD}/o{case}.npz"; pc.save_npz(o, z, key="k")
            cmpvals("save_npz", tag, np.load(z)["k"], E, (cls,))
            cmpvals("load_npz", tag, exp(pc.load_npz(z)), E.astype(arr.dtype), (cls,))
            c1 = f"{WD}/o{case}_c.npy"; pc.convert_file(p, c1)
            cmpvals("convert->npy", tag, np.load(c1), E, (cls,))
            c2 = f"{WD}/o{case}_c.pycauset"; pc.convert_file(c1, c2)
            cmpvals("convert->pycauset", tag, exp(pc.load(c2)), arr, (cls,))
            del Lq
        except Exception as e:
            note(("npy-exc", cls, v, type(e).__name__, str(e)[:60]), tag + repr(e))
    # --- independence: write into the original, copies unchanged
    for f in os.listdir(WD):
        fp = os.path.join(WD, f)
        if os.path.isfile(fp):
            os.remove(fp)
    del o, base
    if case % 50 == 0:
        gc.collect()

gc.collect()
left = os.listdir(WD + "/back")
print(f"done seed={SEED} threads={TH} file={FILE} cases={count} t={time.time()-t0:.0f}s backing-left={len(left)}")
for k, c in issues.most_common():
    print(c, k, "\n    ", ex[k][:600])
