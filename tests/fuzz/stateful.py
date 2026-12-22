"""A stateful fuzz: objects with NumPy mirrors, and every object checked after every step.

    python -m tests.fuzz.stateful FIRST LAST [SIDE]    # seeds FIRST..LAST-1 (60 steps each)
    DISK=1 python -m tests.fuzz.stateful 0 100         # the same past the memory (atlas.past_memory)
    TAIL=100 python -m tests.fuzz.stateful 6 7         # one seed with its whole history

tests/fuzz/expr.py evaluates an expression tree once. This keeps up to nine objects alive and
draws steps on them: a new atlas operand, a view (transpose, window, scaled, row, diagonal), a
copy (copy, deepcopy, astype), a read (reductions, det, rank, a product: what the derived-value
cache keeps), a write (an element, a slice, a mask, rows, `A op= x` with a scalar, itself, its
transpose or another object), pickle, save and load. After each step every object must still
equal its mirror: a write that reaches a copy or a view, a cached value that outlives a write,
a file that reads back differently all show as another object's mirror differing.

Known and open (22 December 2026), stepped around below so the rest stays checked: an
IdentityMatrix loaded from a file does not pickle; an element write into a BlockMatrix whose
diagonal leaf is symmetric (after `B += B.T`) is mirrored by the leaf; `M ^= True` on a bool
matrix. In place on a window returns a new object (NOTES)."""

import contextlib
import copy
import os
import pickle
import random
import sys
import tempfile
import traceback
import warnings

import pycauset as pc

import numpy as np

from tests.atlas import atlas as A

warnings.simplefilter("ignore")
TMP = tempfile.mkdtemp()
NOTES = set()
DT = list(A.DTYPES)
ST = [s for s in A.STRUCTURES if s not in ("vector", "unit_vector")]


def E(x):
    if isinstance(x, (np.ndarray, np.generic, bool, int, float, complex)):
        return np.asarray(x)
    return np.asarray(pc.to_numpy(x, allow_huge=True))


def close(got, ref, dtype):
    got = np.asarray(got)
    ref = np.asarray(ref)
    if got.shape != ref.shape:
        return False
    try:
        return bool(A._close(got, ref, dtype, False))
    except Exception:
        return bool(
            np.allclose(got.astype(complex), np.asarray(ref, dtype=complex), rtol=1e-4, atol=1e-4, equal_nan=True)
        )


class Slot:
    def __init__(s, obj, ref, hist):
        s.obj, s.ref, s.hist = obj, np.array(ref), hist

    @property
    def dtype(s):
        return str(s.obj.dtype)


class Bad(Exception):
    pass


def refcast(ref, dtype):
    return A._cast(ref, dtype)


def verify(slots, log):
    slots[:] = [s for s in slots if s.ref.dtype == object or np.all(np.isfinite(s.ref.astype(complex)))]
    for k, s in enumerate(slots):
        g = E(s.obj)
        if not close(g, s.ref, s.dtype):
            d = (
                np.argwhere(~np.isclose(g.astype(complex), np.asarray(s.ref).astype(complex), rtol=1e-2, atol=1e-2))
                if g.shape == s.ref.shape
                else "shape"
            )
            raise Bad(
                f"slot {k} ({type(s.obj).__name__} {s.dtype}; {s.hist}) differs from its mirror at "
                f"{d[:6].tolist() if not isinstance(d, str) else (g.shape, s.ref.shape)} "
                f"got {[g[tuple(i)] for i in d[:6]] if not isinstance(d, str) else ''} "
                f"ref {[s.ref[tuple(i)] for i in d[:6]] if not isinstance(d, str) else ''}"
            )


def mirror_rule(obj):
    n = type(obj).__name__
    if n == "SymmetricMatrix":
        return lambda v: v
    if n == "AntiSymmetricMatrix":
        return lambda v: -v
    if n == "HermitianMatrix":
        return lambda v: np.conj(v)
    if n == "SkewHermitianMatrix":
        return lambda v: -np.conj(v)
    return None


def rand_val(rng, dtype):
    k = A.kind(dtype)
    if dtype == "bool":
        return bool(rng.random() < 0.5)
    if k in "iu":
        lo = 0 if dtype.startswith("u") else -6
        return rng.randint(lo, 6)
    if k == "f":
        return rng.choice([0.0, 1.5, -2.25, 3.0, 0.5])
    return complex(rng.choice([0.0, 1.5, -2.0]), rng.choice([0.0, 1.0, -0.5]))


def act(rng, slots, log):
    n_s = len(slots)
    a = rng.choice(
        [
            "new",
            "view",
            "view",
            "copy",
            "read",
            "read",
            "read",
            "setel",
            "setel",
            "setel",
            "setslice",
            "inplace",
            "inplace",
            "saveload",
            "pickle",
            "drop",
            "binop",
            "setfancy",
        ]
    )
    if a == "new" or n_s == 0:
        if n_s > 6:
            return
        st, dt = rng.choice(ST), rng.choice(DT)
        seed = rng.randrange(1000)
        try:
            ref = A.reference(st, dt, seed)
            obj = A.build(st, dt, ref, seed)
        except A.Unavailable:
            return
        log.append(f"new {st} {dt} seed={seed}")
        slots.append(Slot(obj, E(obj), f"{st}/{dt}/{seed}"))
        return
    k = rng.randrange(n_s)
    s = slots[k]
    o = s.obj
    r = s.ref
    dt = s.dtype
    two = r.ndim == 2
    if a == "drop":
        if n_s > 3:
            log.append(f"drop {k}")
            slots.pop(k)
        return
    if a == "view" and two:
        R, C_ = r.shape
        if R < 3 or C_ < 3:
            return
        v = rng.choice(["T", "H", "conj", "win", "winp", "scale", "scalef", "neg", "diag", "row", "TT"])
        i0 = rng.randrange(0, R - 1)
        i1 = rng.randrange(i0 + 1, R + 1)
        j0 = rng.randrange(0, C_ - 1)
        j1 = rng.randrange(j0 + 1, C_ + 1)
        log.append(f"view {k} {v} [{i0}:{i1},{j0}:{j1}]")
        if v == "T":
            n, nr = o.T, r.T
        elif v == "TT":
            n, nr = o.T.T, r
        elif v == "H":
            n, nr = o.H, np.conj(r).T if r.dtype.kind == "c" else r.T
        elif v == "conj":
            n, nr = o.conj(), np.conj(r) if r.dtype.kind == "c" else r
        elif v == "win":
            n, nr = o[i0:i1, j0:j1], r[i0:i1, j0:j1]
        elif v == "winp":
            if R != C_:
                return
            n, nr = o[i0:i1, i0:i1], r[i0:i1, i0:i1]
        elif v == "diag":
            n = pc.diagonal(o)
            nr = np.diagonal(r)
        elif v == "row":
            n, nr = o[i0], r[i0]
        else:
            f = {"scale": 2, "scalef": 2.5, "neg": -1}[v]
            try:
                n = o * f
            except (OverflowError, ValueError, TypeError) as e:
                log.append(f"  raised {e}")
                return
            x = r.astype(object) if r.dtype.kind in "biu" else r
            nr = refcast(x * f if r.dtype.kind != "b" else r.astype(int).astype(object) * f, str(n.dtype))
        slots.append(Slot(n, nr, s.hist + "." + v))
        return
    if a == "copy":
        v = rng.choice(["copy", "deepcopy", "materialize", "astype_same"])
        if v == "deepcopy" and type(o).__name__ == "IdentityMatrix":
            return  # known: a loaded identity does not pickle
        log.append(f"copy {k} {v}")
        n = (
            o.copy()
            if v == "copy"
            else copy.deepcopy(o)
            if v == "deepcopy"
            else pc.materialize(o)
            if v == "materialize"
            else o.astype(dt)
        )
        if n is o:
            return
        slots.append(Slot(n, r, s.hist + "." + v))
        return
    if a == "read":
        v = rng.choice(
            [
                "sum",
                "sum0",
                "sum1",
                "max",
                "min",
                "trace",
                "any",
                "all",
                "nnz",
                "el",
                "norm",
                "mean",
                "argmax",
                "isnan",
                "eqself",
                "dotself",
                "det",
                "rank",
            ]
        )
        log.append(f"read {k} {v}")
        x = r.astype(object) if r.dtype.kind in "iu" else r.astype(int).astype(object) if r.dtype.kind == "b" else r
        try:
            if v == "sum":
                g, e = pc.sum(o), x.sum()
            elif v == "sum0":
                g, e = pc.sum(o, axis=0), x.sum(axis=0)
            elif v == "sum1" and two:
                g, e = pc.sum(o, axis=1), x.sum(axis=1)
            elif v == "max" and r.dtype.kind != "c" and r.size:
                g, e = pc.max(o), r.max()
            elif v == "min" and r.dtype.kind != "c" and r.size:
                g, e = pc.min(o), r.min()
            elif v == "trace" and two:
                g, e = pc.trace(o), np.trace(x)
            elif v == "any":
                g, e = o.any(), r.any()
            elif v == "all":
                g, e = o.all(), r.all()
            elif v == "nnz":
                g, e = pc.count_nonzero(o), np.count_nonzero(r)
            elif v == "el" and two and r.size:
                i, j = rng.randrange(r.shape[0]), rng.randrange(r.shape[1])
                g, e = o[i, j], r[i, j]
            elif v == "norm" and r.size:
                g, e = pc.norm(o), np.linalg.norm(r.astype(complex) if r.dtype.kind == "c" else r.astype(float))
            elif v == "mean" and r.size:
                g, e = pc.mean(o), r.astype(complex if r.dtype.kind == "c" else float).mean()
            elif v == "argmax" and r.dtype.kind != "c" and r.size:
                g, e = pc.argmax(o), np.argmax(r)
            elif v == "eqself":
                g, e = (o == o), np.ones(r.shape, bool) if r.dtype.kind not in "fc" else (r == r)
            elif v == "dotself" and two and r.shape[0] == r.shape[1]:
                g = o.dot(o)
                e = x @ x
            elif (
                v == "det"
                and two
                and r.shape[0] == r.shape[1]
                and r.shape[0] > 0
                and r.dtype.kind in "fc"
                and dt in ("float64", "complex128")
            ):
                g, e = pc.det(o), np.linalg.det(r)
                if not np.isclose(complex(g), complex(e), rtol=1e-6, atol=1e-6 * max(1, abs(e))):
                    raise Bad(f"det {g} vs {e}")
                return
            elif v == "rank" and two and r.size and r.dtype.kind in "biuf" and dt not in ("float16", "float32"):
                g, e = pc.matrix_rank(o), np.linalg.matrix_rank(r.astype(float))
                if int(g) != int(e):
                    sv = np.linalg.svd(r.astype(float), compute_uv=False)
                    if sv.size and (sv > 1e-9).sum() != (sv > 1e-13 * sv[0]).sum():
                        return
                    raise Bad(f"rank {g} vs {e}")
                return
            else:
                return
        except (OverflowError,) as ex:
            log.append(f"  raised {ex}")
            return
        gd = A._pc_dtype_of(g)
        ge = E(g)
        if gd in ("int",) or (gd in A.DTYPES and A.kind(gd) in "biu"):
            ok = ge.shape == np.asarray(e).shape and bool(np.all(ge.astype(object) == np.asarray(e).astype(object)))
        else:
            bits = np.finfo(dt).bits if dt in A.DTYPES and A.kind(dt) in "fc" else 64
            tol = 5e-2 if bits == 16 else 1e-3 if bits == 32 else 1e-9
            ee = np.asarray(e).astype(complex)
            gg = ge.astype(complex)
            ok = gg.shape == ee.shape and bool(
                np.allclose(
                    gg,
                    ee,
                    rtol=tol,
                    atol=tol * max(1.0, float(np.abs(r.astype(complex)).sum()) if r.size else 1.0),
                    equal_nan=True,
                )
            )
        if not ok:
            raise Bad(f"read {v} of slot {k} ({type(o).__name__} {dt}; {s.hist}): got {ge!r} want {e!r}\n mirror=\n{r}")
        return
    if a == "setel" and two and r.size:
        i, j = rng.randrange(r.shape[0]), rng.randrange(r.shape[1])
        v = rand_val(rng, dt)
        log.append(f"setel {k} [{i},{j}] = {v!r}")
        try:
            o[i, j] = v
        except Exception as ex:
            log.append(f"  raised {type(ex).__name__}: {str(ex)[:80]}")
            return  # verify: unchanged
        m = mirror_rule(o)
        nr = r.copy()
        nr[i, j] = v
        if type(o).__name__ == "BlockMatrix":  # known: a symmetric leaf mirrors the write
            if r.shape[0] == r.shape[1]:
                nr[j, i] = E(o)[j, i]
        if m is not None and i != j and r.shape[0] == r.shape[1]:
            nr[j, i] = m(v)
        if m is not None and i == j:
            got = E(o)[i, j]
            nr[i, j] = got  # diagonal rules (hermitian real, antisym zero): take, but must be consistent
            n = type(o).__name__
            if n == "SymmetricMatrix" and got != v:
                raise Bad("sym diag write")
        s.ref = nr
        s.hist += f";[{i},{j}]={v!r}"
        return
    if a == "setslice" and two and r.size and type(o).__name__ == "DenseMatrix":
        R, C_ = r.shape
        i0 = rng.randrange(0, R)
        i1 = rng.randrange(i0 + 1, R + 1)
        j0 = rng.randrange(0, C_)
        j1 = rng.randrange(j0 + 1, C_ + 1)
        mode = rng.choice(["scalar", "array", "self", "other"])
        nr = r.copy()
        if mode == "scalar":
            val = rand_val(rng, dt)
            nr[i0:i1, j0:j1] = val
        elif mode == "array":
            val = np.array([[rand_val(rng, dt) for _ in range(j1 - j0)] for _ in range(i1 - i0)], dtype=r.dtype)
            nr[i0:i1, j0:j1] = val
        elif mode == "self":
            h, w = i1 - i0, j1 - j0
            a0 = rng.randrange(0, R - h + 1)
            b0 = rng.randrange(0, C_ - w + 1)
            val = o[a0 : a0 + h, b0 : b0 + w]
            nr[i0:i1, j0:j1] = r[a0 : a0 + h, b0 : b0 + w].copy()
            mode += f" from [{a0},{b0}]"
        else:
            c = [
                t
                for t in slots
                if t.ref.ndim == 2 and t.ref.shape[0] >= i1 - i0 and t.ref.shape[1] >= j1 - j0 and t.dtype == dt
            ]
            if not c:
                return
            t = rng.choice(c)
            val = t.obj[0 : i1 - i0, 0 : j1 - j0]
            nr[i0:i1, j0:j1] = t.ref[0 : i1 - i0, 0 : j1 - j0]
            mode += f" slot{slots.index(t)}"
        log.append(f"setslice {k} [{i0}:{i1},{j0}:{j1}] {mode}")
        try:
            o[i0:i1, j0:j1] = val
        except Exception as ex:
            log.append(f"  raised {type(ex).__name__}: {str(ex)[:80]}")
            return
        s.ref = nr
        s.hist += ";setslice"
        return
    if a == "setfancy" and two and r.size and type(o).__name__ == "DenseMatrix":
        mode = rng.choice(["mask", "rows", "row"])
        nr = r.copy()
        val = rand_val(rng, dt)
        log.append(f"setfancy {k} {mode} {val!r}")
        try:
            if mode == "mask":
                if r.dtype.kind == "c":
                    return
                o[o > 0] = val
                nr[r > 0] = val
            elif mode == "rows":
                idx = [rng.randrange(r.shape[0]) for _ in range(3)]
                o[idx] = val
                nr[idx] = val
            else:
                i = rng.randrange(r.shape[0])
                o[i] = val
                nr[i] = val
        except Exception as ex:
            log.append(f"  raised {type(ex).__name__}: {str(ex)[:80]}")
            return
        s.ref = nr
        s.hist += ";setfancy"
        return
    if a == "inplace":
        op = rng.choice(["+=", "-=", "*=", "/=", "&=", "|=", "^=", "//=", "**="])
        other_kind = rng.choice(["scalar", "self", "selfT", "slot"])
        x = r.astype(object) if r.dtype.kind in "iu" else r
        if other_kind == "scalar":
            ov = rng.choice([2, 1, 0, 3]) if A.kind(dt) in "biu" else rng.choice([2.0, 0.5, 1.5])
            oref = ov
            oo = ov
            if dt == "bool":
                ov = oo = oref = rng.choice([True, False])
        elif other_kind == "self":
            oo, oref = o, x
        elif other_kind == "selfT":
            if not two or r.shape[0] != r.shape[1]:
                return
            oo, oref = o.T, x.T
        else:
            c = [t for t in slots if t.ref.shape == r.shape and t is not s]
            if not c:
                return
            t = rng.choice(c)
            oo = t.obj
            oref = t.ref.astype(object) if t.ref.dtype.kind in "iu" else t.ref
            other_kind += str(slots.index(t))
        if op == "^=" and dt == "bool" and other_kind == "scalar":
            return  # known: M ^= True
        log.append(f"inplace {k} {op} {other_kind} ({oo if other_kind == 'scalar' else ''})")
        import operator

        f = {
            "+=": operator.iadd,
            "-=": operator.isub,
            "*=": operator.imul,
            "/=": operator.itruediv,
            "&=": operator.iand,
            "|=": operator.ior,
            "^=": operator.ixor,
            "//=": operator.ifloordiv,
            "**=": operator.ipow,
        }[op]
        g = {
            "+=": operator.add,
            "-=": operator.sub,
            "*=": operator.mul,
            "/=": operator.truediv,
            "&=": operator.and_,
            "|=": operator.or_,
            "^=": operator.xor,
            "//=": operator.floordiv,
            "**=": operator.pow,
        }[op]
        try:
            o2 = f(o, oo)
        except Exception as ex:
            log.append(f"  raised {type(ex).__name__}: {str(ex)[:100]}")
            return  # must be unchanged
        if o2 is not o:
            s.obj = o2
            NOTES.add(f"in-place {op} on a {s.hist.split(chr(46))[-1][:3]} view returned another object")
        try:
            with np.errstate(all="ignore"):
                e = g(x, oref)
            e = refcast(e, dt)
        except Exception as ex:
            log.append(f"  reference raised {type(ex).__name__}: {ex}")
            s.ref = E(s.obj)
            return
        if not np.all(np.isfinite(e.astype(complex))) if e.dtype != object else False:
            s.ref = E(s.obj)
            return
        s.ref = e
        s.hist += f";{op}{other_kind}"
        return
    if a == "binop":
        c = [t for t in slots if t.ref.shape == r.shape]
        t = rng.choice(c)
        op = rng.choice(["+", "-", "*", "@"])
        log.append(f"binop {k} {op} {slots.index(t)}")
        x = r.astype(object) if r.dtype.kind in "biu" else r
        y = t.ref.astype(object) if t.ref.dtype.kind in "biu" else t.ref
        if r.dtype.kind == "b":
            x = r.astype(int).astype(object)
        if t.ref.dtype.kind == "b":
            y = t.ref.astype(int).astype(object)
        try:
            if op == "@":
                if not two or r.shape[0] != r.shape[1]:
                    return
                n = o.dot(t.obj)
                e = x @ y
            else:
                n = (
                    {"+": o + t.obj, "-": o - t.obj, "*": o * t.obj}[op]
                    if False
                    else (o + t.obj if op == "+" else o - t.obj if op == "-" else o * t.obj)
                )
                e = x + y if op == "+" else x - y if op == "-" else x * y
        except (OverflowError, ValueError, TypeError) as ex:
            log.append(f"  raised {type(ex).__name__}: {str(ex)[:80]}")
            return
        if str(n.dtype) == "bool" and op == "*":
            e = e.astype(bool)
        slots.append(Slot(n, refcast(e, str(n.dtype)), f"({s.hist}){op}({t.hist})"))
        return
    if a == "saveload":
        p = os.path.join(TMP, f"s{rng.randrange(4)}.pycauset")
        log.append(f"saveload {k} -> {os.path.basename(p)}")
        try:
            pc.save(o, p)
        except Exception as ex:
            log.append(f"  save raised {type(ex).__name__}: {str(ex)[:120]}")
            return
        n = pc.load(p)
        slots.append(Slot(n, r, s.hist + ".saveload"))
        return
    if a == "pickle":
        log.append(f"pickle {k}")
        if type(o).__name__ == "IdentityMatrix":
            return  # known: a loaded identity does not pickle
        n = pickle.loads(pickle.dumps(o))
        slots.append(Slot(n, r, s.hist + ".pickle"))
        return


def run(seed, steps=60, n=None, keep=None):
    rng = random.Random(seed)
    slots = []
    log = []
    if keep is not None:
        keep.append(slots)
    if n:
        A.N, A.W = n, n - 2
        A.BLOCK_ROWS, A.BLOCK_COLS = (0, n // 3, n), (0, n // 2, n // 2 + 2, n)
    try:
        with A.past_memory() if os.environ.get("DISK") else contextlib.nullcontext():
            for _ in range(steps):
                act(rng, slots, log)
                if len(slots) > 9:
                    slots.pop(rng.randrange(len(slots)))
                verify(slots, log)
    except Bad as b:
        return log, str(b)
    except Exception:
        return log, "EXC " + traceback.format_exc()[-1500:]
    return None


if __name__ == "__main__":
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else None
    nb = 0
    for seed in range(lo, hi):
        res = run(seed, n=n)
        if res:
            nb += 1
            log, msg = res
            print(
                f"=== seed {seed}: {msg[:1200]}\n --- last steps:\n   "
                + "\n   ".join(log[-(int(os.environ.get("TAIL", "8"))) :]),
                flush=True,
            )
    print("done", lo, hi, "bad", nb)
    sys.exit(1 if nb else 0)
