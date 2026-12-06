"""BlockMatrix fuzzer: fz_block.py SEED NCASES THREADS"""
import sys, collections, time, os, shutil, operator
sys.path.insert(0, "/tmp/claude-0/s/420303154837/scratchpad/testG")
from glib import *

SEED = int(sys.argv[1]); NC = int(sys.argv[2]); TH = int(sys.argv[3])
pc.set_num_threads(TH)
rng = np.random.default_rng(SEED)
WD = f"/tmp/claude-0/s/420303154837/scratchpad/testG/blk_{SEED}"
os.makedirs(WD, exist_ok=True)
DTS = ["float64", "float32", "complex_float64", "complex_float32", "int8", "int16", "int32", "int64", "bool", "uint8"]
issues = collections.Counter(); ex = {}


NPN = {"complex_float32": "complex64", "complex_float64": "complex128", "complex_float16": "complex64"}


def note(key, msg):
    issues[key] += 1
    if key not in ex:
        ex[key] = msg
        print("NEW", key, msg[:600], flush=True)


def rvals(shape, dt):
    if dt == "bool":
        return rng.random(shape) < 0.5
    if dt.startswith("int") or dt.startswith("uint"):
        lo = 0 if dt.startswith("uint") else -9
        return rng.integers(lo, 10, size=shape).astype(NPD[dt])
    if dt.startswith("float"):
        return np.round(rng.standard_normal(shape) * 4, 2).astype(NPD[dt])
    return (np.round(rng.standard_normal(shape), 2) + 1j * np.round(rng.standard_normal(shape), 2)).astype(NPD[dt])


def leaf(r, c, dt):
    """a random pc matrix of shape (r, c) and its numpy values"""
    kinds = ["dense", "denseT", "scaled"]
    if r == c and r > 0:
        kinds += ["tri", "diag", "ident", "sym", "causal"]
    k = str(rng.choice(kinds))
    if k == "causal" and dt != "bool":
        k = "dense"
    if k == "dense":
        a = rvals((r, c), dt); return pc.matrix(a, dtype=dt), a, k
    if k == "denseT":
        a = rvals((c, r), dt); return pc.matrix(a, dtype=dt).T, a.T, k
    if k == "scaled":
        a = rvals((r, c), dt)
        if dt in ("bool", "uint8"):
            return pc.matrix(a, dtype=dt), a, "dense"
        f = 2 if dt.startswith("int") else (-1.5 if not dt.startswith("complex") else 1j)
        m = pc.matrix(a, dtype=dt) * f
        return m, exp(m), k
    if k == "tri":
        a = np.triu(rvals((r, r), dt)); T = pc.TriangularMatrix(r, dt, has_diagonal=True); T[:, :] = a; return T, a, k
    if k == "diag":
        d = rvals((r,), dt); D = pc.DiagonalMatrix(r, dt); D[:, :] = np.diag(d); return D, np.diag(d), k
    if k == "ident":
        return pc.identity(r, dtype=dt), np.eye(r, dtype=NPD[dt]), k
    if k == "sym":
        a = rvals((r, r), dt); a = np.triu(a) + np.triu(a, 1).T if dt != "bool" else (np.triu(a) | np.triu(a, 1).T)
        return pc.symmetric(a), a, k
    if k == "causal":
        a = np.triu(rng.random((r, r)) < 0.5, 1); return pc.causal_matrix(a), a, k


def partition(total, nb, allow_empty=True):
    cuts = sorted(rng.integers(0, total + 1, size=nb - 1).tolist())
    p = [0] + cuts + [total]
    if not allow_empty:
        p = sorted(set(p))
    return p


def grid(rows_p, cols_p, dt, square_diag=False):
    prec_seen = set()
    blocks = []; arr = np.zeros((rows_p[-1], cols_p[-1]), dtype=NPD[dt]); kinds = []
    for i in range(len(rows_p) - 1):
        row = []
        for j in range(len(cols_p) - 1):
            r = rows_p[i + 1] - rows_p[i]; c = cols_p[j + 1] - cols_p[j]
            bdt = dt if rng.random() < 0.7 else str(rng.choice(DTS))
            prec = {"float64": 64, "complex_float64": 64, "float32": 32, "complex_float32": 32}
            if bdt in prec:
                if prec_seen and prec[bdt] not in prec_seen:
                    bdt = {64: "float64", 32: "float32"}[next(iter(prec_seen))]
                prec_seen.add(prec[bdt])
            m, a, k = leaf(r, c, bdt)
            row.append(m); kinds.append(k)
            arr = arr.astype(np.result_type(arr, a)) if np.result_type(arr, a) != arr.dtype else arr
            arr[rows_p[i]:rows_p[i + 1], cols_p[j]:cols_p[j + 1]] = a
        blocks.append(tuple(row))
    BM = pc.matrix(tuple(blocks))
    return BM, arr, kinds


def close(x, y, dt):
    x = np.asarray(x); y = np.asarray(y)
    if x.shape != y.shape:
        return False
    if x.dtype.kind in "fc" or y.dtype.kind in "fc":
        tol = 1e-4 if ("32" in str(dt) or "16" in str(dt) or "64" == str(dt)[-2:] and "complex" in str(dt) and "128" not in str(dt)) else 1e-9
        sc = max(1.0, float(np.nanmax(np.abs(y[np.isfinite(y)]))) if y.size and np.isfinite(y).any() else 1.0)
        return np.allclose(x.astype(complex), y.astype(complex), rtol=tol, atol=tol * sc * 10, equal_nan=True)
    return np.array_equal(x.astype(object), y.astype(object))


def dense_of(a):
    return pc.matrix(a)


count = 0; t0 = time.time()
for case in range(NC):
    dt = str(rng.choice(DTS))
    R = int(rng.choice([1, 2, 3, 5, 8, 13, 40, 64, 65, 130]))
    C = R if rng.random() < 0.6 else int(rng.choice([1, 2, 4, 7, 33, 64]))
    nbr = int(rng.integers(1, 4)); nbc = int(rng.integers(1, 4))
    rp = partition(R, nbr, rng.random() < 0.3); cp = partition(C, nbc, rng.random() < 0.3) if C != R or rng.random() < 0.5 else list(rp)
    tag = f"seed={SEED} case={case} dt={dt} shape=({R},{C}) rp={rp} cp={cp}"
    try:
        BM, A, kinds = grid(rp, cp, dt)
    except Exception as e:
        note(("construct", type(e).__name__, str(e)[:60]), tag + repr(e)); continue
    tag += f" kinds={kinds}"
    count += 1
    try:
        E = exp(BM)
    except Exception as e:
        note(("export", type(e).__name__, str(e)[:60]), tag + repr(e)); continue
    if E.shape != A.shape or not close(E, A.astype(E.dtype) if E.dtype.kind in 'fc' else A, E.dtype):
        bad = np.argwhere(E != A) if E.shape == A.shape else []
        b0 = tuple(bad[0]) if len(bad) else None
        note(("export-value",), tag + f" nbad={len(bad)} at {b0} pc={E[b0] if b0 else ''} np={A[b0] if b0 else ''} Edt={E.dtype} Adt={A.dtype} {BM!r}"); continue
    A = E
    # element access
    for _ in range(3):
        i = int(rng.integers(-R, R)); j = int(rng.integers(-C, C))
        try:
            x = BM[i, j]
            if not close(np.array(x), np.array(A[i, j]), dt):
                note(("elem",), tag + f" [{i},{j}] pc={x!r} np={A[i,j]!r}")
        except Exception as e:
            note(("elem-exc", type(e).__name__, str(e)[:60]), tag + f" [{i},{j}] {e!r}")
    # slicing
    r0 = int(rng.integers(0, R + 1)); r1 = int(rng.integers(r0, R + 1)); c0 = int(rng.integers(0, C + 1)); c1 = int(rng.integers(c0, C + 1))
    if r1 > r0 and c1 > c0:
        try:
            S = BM[r0:r1, c0:c1]
            if not close(exp(S), A[r0:r1, c0:c1], dt):
                es = exp(S); bad = np.argwhere(es != A[r0:r1, c0:c1]) if es.shape == A[r0:r1, c0:c1].shape else [(0, 0)]
                note(("slice",), tag + f" [{r0}:{r1},{c0}:{c1}] Sdt={S.dtype} esdt={es.dtype} shape {es.shape} nbad={len(bad)} {es[tuple(bad[0])]!r} {A[r0:r1, c0:c1][tuple(bad[0])]!r}")
            if type(S).__name__ != "BlockMatrix":
                note(("slice-class", type(S).__name__), tag)
        except Exception as e:
            note(("slice-exc", type(e).__name__, str(e)[:60]), tag + f" [{r0}:{r1},{c0}:{c1}] {e!r}")
    # unary
    for nm, f, g in [("T", lambda m: m.T, lambda a: a.T), ("conj", lambda m: m.conj(), np.conj), ("H", lambda m: m.H, lambda a: a.conj().T),
                     ("neg", lambda m: -m, lambda a: -a.astype(object) if a.dtype.kind in "iub" else -a)]:
        if rng.random() < 0.5:
            continue
        if nm == "neg" and str(BM.dtype) in ("bool", "uint8", "uint16", "uint32", "uint64"):
            continue
        try:
            r = f(BM); e = exp(r)
            if not close(e, g(A), dt):
                note(("unary", nm), tag)
        except Exception as e:
            note(("unary-exc", nm, type(e).__name__, str(e)[:60]), tag + repr(e))
    # binary with another block matrix / plain matrix / scalar
    op = str(rng.choice(["+", "-", "*", "/", "@", "==", "<", ">=", "!="]))
    kind = str(rng.choice(["bm", "bm", "dense", "scalar"]))
    dt2 = dt if rng.random() < 0.6 else str(rng.choice(DTS))
    if op == "@":
        K = int(rng.choice([1, 3, C, 17])) if rng.random() < 0.5 else C
        shape2 = (C, int(rng.choice([1, 2, 5, 64])))
    else:
        shape2 = (R, C)
    try:
        if kind == "bm":
            rp2 = partition(shape2[0], int(rng.integers(1, 4))) if rng.random() < 0.5 else (list(cp) if op == "@" else list(rp))
            cp2 = partition(shape2[1], int(rng.integers(1, 4))) if rng.random() < 0.5 or op == "@" else list(cp)
            O, B, _ = grid(rp2, cp2, dt2)
        elif kind == "dense":
            B = rvals(shape2, dt2); O = pc.matrix(B, dtype=dt2)
        else:
            if op == "@":
                continue
            s = rng.choice([2, -3, 0.5, 1.5j, True]) if not dt.startswith("int") else rng.choice([2, -3, 0.5])
            s = s.item() if hasattr(s, "item") else s
            O = s; B = s
    except Exception as e:
        note(("operand", type(e).__name__, str(e)[:60]), tag + repr(e)); continue
    tag2 = tag + f" op={op} other={kind}:{dt2}"
    left = kind == "scalar" and rng.random() < 0.5
    try:
        r = eval(f"O {op} BM") if left else eval(f"BM {op} O")
        pexc = None
    except Exception as e:
        r = None; pexc = e
    # oracle 1: same op on the assembled pc matrix
    try:
        Ad = pc.matrix(E)
        Bd = pc.matrix(exp(O)) if kind != "scalar" else O
        rd = eval(f"Bd {op} Ad") if left else eval(f"Ad {op} Bd")
        dexc = None
    except Exception as e:
        rd = None; dexc = e
    if pexc is not None or dexc is not None:
        if (pexc is None) != (dexc is None):
            note(("raise-diff", op, kind, type(pexc).__name__, type(dexc).__name__, str(pexc or dexc)[:60]), tag2 + f" block={pexc!r} dense={dexc!r}")
        continue
    if type(r).__name__ != "BlockMatrix":
        note(("result-class", op, kind, type(r).__name__), tag2)
    try:
        er = exp(r)
    except Exception as e:
        note(("result-export", op, type(e).__name__, str(e)[:60]), tag2 + repr(e)); continue
    ed = exp(rd)
    if er.shape != ed.shape:
        note(("result-shape", op), tag2 + f" {er.shape} {ed.shape}"); continue
    if str(er.dtype) != str(ed.dtype) and not (er.dtype.kind in "iu" and ed.dtype.kind in "iu"):
        note(("result-dtype", op, kind, str(er.dtype), str(ed.dtype)), tag2)
    exact = op != "@" or er.dtype.kind in "iub"
    ok = (np.array_equal(er, ed, equal_nan=True) if er.dtype.kind in "fc" else np.array_equal(er.astype(object), ed.astype(object))) if exact else close(er, ed, er.dtype)
    if not ok:
        bad = np.argwhere(~np.isclose(er.astype(complex), ed.astype(complex), equal_nan=True)) if er.dtype.kind in "fcb" or ed.dtype.kind in "fc" else np.argwhere(er != ed)
        if not len(bad):
            bad = np.argwhere(er != ed)
        b0 = tuple(int(t) for t in bad[0]) if len(bad) else None
        note(("result-value", op, kind, str(er.dtype)), tag2 + f" nbad={len(bad)} at {b0} block={er[b0] if b0 else ''!r} dense={ed[b0] if b0 else ''!r} blockdt={[str(O.get_block(i,j).dtype) for i in range(O.block_rows) for j in range(O.block_cols)] if kind=='bm' else ''} Edt={E.dtype}")
    # result dtype attribute vs export dtype
    try:
        if NPN.get(str(r.dtype), str(r.dtype)) != str(er.dtype):
            note(("dtype-attr-vs-export", op, str(r.dtype), str(er.dtype)), tag2)
    except Exception as e:
        note(("dtype-attr-exc", type(e).__name__), tag2 + repr(e))
    # element access of result
    try:
        i = int(rng.integers(er.shape[0])); j = int(rng.integers(er.shape[1]))
        x = r[i, j]
        if not close(np.array(x), np.array(er[i, j]), er.dtype):
            note(("result-elem", op), tag2 + f" [{i},{j}] {x!r} {er[i,j]!r}")
    except Exception as e:
        note(("result-elem-exc", op, type(e).__name__, str(e)[:60]), tag2 + repr(e))
    # save / load
    if rng.random() < 0.3:
        p = os.path.join(WD, f"c{case}.pycauset")
        try:
            pc.save(r, p)
            L = pc.load(p)
            el = exp(L)
            if type(L).__name__ != "BlockMatrix":
                note(("load-class", type(L).__name__), tag2)
            if str(el.dtype) != str(er.dtype) or not (np.array_equal(el, er, equal_nan=True) if el.dtype.kind in "fc" else np.array_equal(el, er)):
                note(("load-value", op, str(el.dtype), str(er.dtype)), tag2)
            if str(L.dtype) != str(r.dtype):
                note(("load-dtype-attr", str(L.dtype), str(r.dtype)), tag2)
            if L.row_partitions != r.row_partitions or L.col_partitions != r.col_partitions:
                note(("load-partitions",), tag2 + f" {L.row_partitions} {r.row_partitions}")
            del L
        except Exception as e:
            note(("saveload-exc", type(e).__name__, str(e)[:60]), tag2 + repr(e))
        for f in os.listdir(WD):
            fp = os.path.join(WD, f)
            shutil.rmtree(fp) if os.path.isdir(fp) else os.remove(fp)
    if op == "@" and kind == "bm" and rng.random() < 0.3 and r.shape[0] == r.shape[1] and r.shape[0] == R and R == C:
        try:
            k = int(rng.integers(0, 4))
            P = pc.matrix_power(BM, k)
            Pd = pc.matrix_power(pc.matrix(E), k)
            if not close(exp(P), exp(Pd), dt):
                note(("matrix_power", k), tag2)
        except Exception as e:
            note(("matrix_power-exc", type(e).__name__, str(e)[:60]), tag2 + repr(e))

print(f"done seed={SEED} threads={TH} cases={count} t={time.time()-t0:.0f}s")
for k, c in issues.most_common():
    print(c, k, "\n    ", ex[k][:700])
