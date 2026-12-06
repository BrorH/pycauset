"""Bitwise fuzzer. usage: fz_bit.py SEED NCASES THREADS [bigsizes]"""
import sys, collections, traceback, time
sys.path.insert(0, "/tmp/claude-0/s/420303154837/scratchpad/testG")
from glib import *

SEED = int(sys.argv[1]); NC = int(sys.argv[2]); TH = int(sys.argv[3])
BIG = "big" in sys.argv
pc.set_num_threads(TH)
if 'file' in sys.argv:
    import os; os.makedirs('/tmp/claude-0/s/420303154837/scratchpad/testG/bitback', exist_ok=True); pc.set_backing_dir('/tmp/claude-0/s/420303154837/scratchpad/testG/bitback'); pc.set_memory_threshold(1)
rng = np.random.default_rng(SEED)
SIZES = [1, 2, 3, 5, 63, 64, 65, 127, 128, 129, 255, 256, 257] + ([1000, 4097] if BIG else [])
OPS = ["and", "or", "xor", "nand", "nor", "xnor", "not"]
NPOP = {"and": np.bitwise_and, "or": np.bitwise_or, "xor": np.bitwise_xor}
PCOP = {"and": pc.bitwise_and, "or": pc.bitwise_or, "xor": pc.bitwise_xor, "nand": pc.bitwise_nand,
        "nor": pc.bitwise_nor, "xnor": pc.bitwise_xnor}
SYM = {"and": "&", "or": "|", "xor": "^"}
issues = collections.Counter(); ex = {}


def note(key, msg):
    issues[key] += 1
    if key not in ex:
        ex[key] = msg
        print("NEW", key, msg[:600], flush=True)


def npres(op, a, b):
    if op in NPOP:
        return NPOP[op](a, b)
    base = {"nand": np.bitwise_and, "nor": np.bitwise_or, "xnor": np.bitwise_xor}[op](a, b)
    return np.invert(base)


def to_pcdt(o, av):
    """the operand's values in pc's reported dtype (exactly)"""
    d = NPD[str(o.dtype)]
    if av.dtype == object:
        c = av.astype(d)
        if not np.array_equal(c.astype(object), av):
            raise AssertionError(f"pc dtype {o.dtype} cannot hold its values")
        return c
    if av.dtype != d:
        c = av.astype(d)
        return c
    return av


def pick_operand(rng, shape, dt_hint):
    kind = rng.choice(["struct", "struct", "dense", "pyint", "pybool", "npscalar", "ndarray", "row", "col", "list"])
    dt = dt_hint if rng.random() < 0.5 else str(rng.choice(BITDT))
    if kind == "struct" and len(shape) == 2 and shape[0] == shape[1]:
        k = shape[0]
        cls = str(rng.choice(["dense", "tri", "tridiag", "causal", "sym", "anti", "diag", "ident"]))
        if not supported(cls, dt):
            cls = "dense"
        how = rng.integers(3)
        if how == 0 or k + 2 > 300:
            o, a = make(cls, dt, k, rng)
        elif how == 1:
            o, a = make(cls, dt, k, rng); o, a = o.T, a.T
        else:
            o, a = make(cls, dt, k + 2, rng); o, a = o[1:k + 1, 1:k + 1], a[1:k + 1, 1:k + 1]
        return "struct:" + cls, o, a
    if kind in ("struct", "dense"):
        a = rand_bits(rng, shape, dt)
        if len(shape) == 1:
            return "vec", pc.vector(a, dtype=dt), a
        if rng.random() < 0.3:
            return "denseT", pc.matrix(np.ascontiguousarray(a.T), dtype=dt).T, a
        return "dense", pc.matrix(a, dtype=dt), a
    if kind == "pyint":
        d = NPD[dt_hint] if dt_hint != "bool" else np.int64
        info = np.iinfo(d)
        if rng.random() < 0.85:
            k = int(rng.integers(info.min, info.max, endpoint=True, dtype=d))
        else:
            k = int(rng.choice([info.max + 1, info.min - 1, -1, 2**64, 2**63]))
        return "pyint", k, k
    if kind == "pybool":
        b = bool(rng.integers(2)); return "pybool", b, b
    if kind == "npscalar":
        d = NPD[dt]; v = rand_bits(rng, (1,), dt)[0]
        return "npscalar:" + dt, v, v
    if kind == "list":
        a = rand_bits(rng, shape, dt)
        return "list", a.tolist(), a
    if kind in ("row", "col") and len(shape) == 2:
        if kind == "row":
            a = rand_bits(rng, (shape[1],), dt)
            if rng.random() < 0.5:
                return "rowvec", pc.vector(a, dtype=dt), a
            return "rowmat", pc.matrix(a[None, :], dtype=dt), a[None, :]
        a = rand_bits(rng, (shape[0], 1), dt)
        return "colmat", pc.matrix(a, dtype=dt), a
    a = rand_bits(rng, shape, dt)
    return "ndarray:" + dt, a, a


count = 0; t0 = time.time()
for case in range(NC):
    cls = str(rng.choice(CLASSES)); dt = str(rng.choice(BITDT))
    if not supported(cls, dt):
        continue
    n = int(rng.choice(SIZES))
    if cls in ("vec", "unitvec") and rng.random() < 0.3:
        n = int(rng.choice([4097, 1000, 100000 + int(rng.integers(130))]))
    try:
        base, a = make(cls, dt, n, rng)
    except Exception as e:
        note(("make", cls, dt, type(e).__name__), f"n={n} {e!r}"); continue
    v = str(rng.choice(views_for(a)))
    try:
        o, av = view(base, a, v)
    except ValueError as e:
        if str(e) == "skip":
            continue
        note(("view", cls, v, type(e).__name__, str(e)[:50]), f"{dt} n={n} {e!r}"); continue
    except OverflowError:
        continue
    except Exception as e:
        note(("view", cls, v, type(e).__name__, str(e)[:50]), f"{dt} n={n} {e!r}"); continue
    if 0 in av.shape:
        continue
    try:
        aa = to_pcdt(o, av)
    except AssertionError as e:
        note(("viewdtype", cls, v), f"{dt} n={n} {e}"); continue
    op = str(rng.choice(OPS))
    tag = f"seed={SEED} case={case} {cls} {dt} n={n} view={v} op={op}"
    if op == "not":
        form = rng.integers(3)
        try:
            r = ~o if form == 0 else (pc.bitwise_not(o) if form == 1 else pc.invert(o))
            exc = None
        except Exception as e:
            r = None; exc = e
        want = np.invert(aa)
        bkind = "-"; bb = None
    else:
        shape = aa.shape
        bkind, b, bv = pick_operand(rng, shape, str(o.dtype))
        if isinstance(b, (pc.MatrixBase, pc.VectorBase) if hasattr(pc, "VectorBase") else pc.MatrixBase):
            bb = to_pcdt(b, bv)
        else:
            bb = bv
        tag += f" b={bkind}"
        left = rng.random() < 0.3
        form = rng.integers(2) if op in SYM else 1
        try:
            if form == 0 and bkind != "list":
                r = eval(f"b {SYM[op]} o") if left else eval(f"o {SYM[op]} b")
            else:
                r = PCOP[op](b, o) if left else PCOP[op](o, b)
            exc = None
        except Exception as e:
            r = None; exc = e
        try:
            with np.errstate(all="ignore"):
                if bkind == "pyint" or bkind == "pybool":
                    want = npres(op, bb, aa) if left else npres(op, aa, bb)
                elif bkind == "list":
                    L = np.asarray(bv.tolist()); want = npres(op, L, aa) if left else npres(op, aa, L)
                else:
                    want = npres(op, bb, aa) if left else npres(op, aa, bb)
        except Exception as e:
            want = e
    count += 1
    if isinstance(want, Exception):
        if exc is None:
            note(("np-raises-pc-not", bkind.split(":")[0], type(want).__name__), tag + f" np={want!r} pc={type(r).__name__} {getattr(r,'dtype',None)}")
        elif type(exc) is not type(want):
            note(("errtype", bkind.split(":")[0], type(want).__name__, type(exc).__name__, str(exc)[:40]), tag + f" np={want!r} pc={exc!r}")
        continue
    if exc is not None:
        note(("pc-raises", cls, bkind.split(":")[0], type(exc).__name__, str(exc)[:60]), tag + f" {exc!r} np dtype={want.dtype}")
        continue
    try:
        e = exp(r)
    except Exception as ee:
        note(("export", type(ee).__name__), tag + repr(ee)); continue
    want = np.asarray(want)
    if str(r.dtype) != str(want.dtype):
        note(("dtype", op, cls, bkind.split(":")[0]), tag + f" pc={r.dtype} np={want.dtype}")
    if e.shape != want.shape:
        note(("shape", cls, v, bkind.split(":")[0]), tag + f" pc={e.shape} np={want.shape}")
        continue
    if not np.array_equal(e, want.astype(e.dtype) if e.dtype != want.dtype else want):
        bad = np.argwhere(e != want)
        note(("value", op, cls, v, bkind.split(":")[0], str(r.dtype)), tag + f" nbad={len(bad)} first={bad[:3].tolist()} pc={e[tuple(bad[0])]} np={want[tuple(bad[0])]}")
        continue
    # element reads
    try:
        if e.ndim == 2:
            for _ in range(4):
                i = int(rng.integers(e.shape[0])); j = int(rng.integers(e.shape[1]))
                x = r[i, j]
                if x != want[i, j] or (e.dtype == np.bool_) != isinstance(x, (bool, np.bool_)):
                    note(("elemread", type(r).__name__, str(r.dtype)), tag + f" [{i},{j}] pc={x!r} np={want[i,j]!r}")
                    break
            # row read
            i = int(rng.integers(e.shape[0]))
            rowv = np.asarray(r[i])
            if not np.array_equal(rowv.ravel(), want[i]):
                note(("rowread", type(r).__name__), tag + f" row {i}")
        else:
            i = int(rng.integers(e.shape[0]))
            if r[i] != want[i]:
                note(("elemread-v",), tag + f" [{i}]")
    except Exception as ee:
        note(("read-exc", type(r).__name__, type(ee).__name__, str(ee)[:50]), tag + repr(ee))
    # consumers that might read padding
    try:
        s = r.sum()
        ws = int(want.astype(object).sum()) if want.dtype != np.bool_ else int(want.sum())
        if int(s) != ws:
            note(("sum", type(r).__name__, str(r.dtype)), tag + f" pc={s} np={ws}")
        if want.dtype == np.bool_:
            if bool(r.any()) != bool(want.any()) or bool(r.all()) != bool(want.all()):
                note(("anyall", type(r).__name__), tag + f" any pc={r.any()} np={want.any()} all pc={r.all()} np={want.all()}")
            if isinstance(r, pc.MatrixBase) and max(e.shape) <= 300 and rng.random() < 0.3:
                p = exp(r @ r.T); wp = want.astype(np.int64) @ want.T.astype(np.int64)
                if not np.array_equal(p, wp):
                    note(("bool-matmul-pad", type(r).__name__), tag + " r @ r.T")
        if isinstance(r, pc.MatrixBase) and rng.random() < 0.3:
            e2 = exp(r.T)
            if not np.array_equal(e2, want.T):
                note(("resultT", type(r).__name__), tag)
    except Exception as ee:
        note(("consumer-exc", type(r).__name__, type(ee).__name__, str(ee)[:50]), tag + repr(ee))

print(f"done seed={SEED} threads={TH} cases={count} t={time.time()-t0:.0f}s")
for k, c in issues.most_common():
    print(c, k, "\n    ", ex[k][:700])
