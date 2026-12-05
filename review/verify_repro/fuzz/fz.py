"""Independent randomized differential tester: PyCauset vs NumPy.

Usage (worker):  python fz.py START END OUTFILE PROGRESSFILE
Replay one seed: python fz.py --seed N        (prints the trace and any failure)
No plotting / display functions are used anywhere.
"""
import warnings
warnings.simplefilter("ignore")
import pycauset as pc
import numpy as np
import sys, os, json, pickle, hashlib, operator, math, traceback, random

LinAlgError = np.linalg.LinAlgError
DTYPES = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
          "float16", "float32", "float64", "complex_float16", "complex_float32", "complex_float64"]
NPD = {"bool": np.bool_, "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
       "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32, "uint64": np.uint64,
       "float16": np.float16, "float32": np.float32, "float64": np.float64,
       "complex_float16": np.complex64, "complex_float32": np.complex64, "complex_float64": np.complex128}
TOL = {16: 4e-3, 32: 2e-5, 64: 1e-11}
SIZES_SMALL = [0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 5, 6, 7]
SIZES_EDGE = [63, 64, 65, 127, 129]
SIZES_BIG = [255, 257]
SIZES_HUGE = [1023, 1025]


def kind(d):
    d = str(d)
    if d == "bool": return "b"
    if d.startswith("int"): return "i"
    if d.startswith("uint"): return "u"
    if d.startswith("float"): return "f"
    return "c"


def bits(d):
    d = str(d)
    if d == "bool": return 1
    return int("".join(ch for ch in d if ch.isdigit()))


def is_int(d): return kind(d) in "biu"


def round_half_complex(a):
    a = np.asarray(a)
    with np.errstate(all="ignore"):
        return (a.real.astype(np.float16).astype(np.float32) + 1j * a.imag.astype(np.float16).astype(np.float32)).astype(np.complex64)


def ex(p):
    """export a pc object (or scalar) to numpy"""
    if isinstance(p, (pc.MatrixBase, pc.VectorBase)):
        return np.asarray(p)
    return p


def desc_obj(p):
    if isinstance(p, (pc.MatrixBase, pc.VectorBase)):
        f = ""
        try:
            if p.is_transposed(): f += "T"
            if p.is_conjugated(): f += "C"
            s = p.scalar
            if s != 1: f += "s"
            if getattr(p, "is_lazy", False): f += "L"
            if getattr(p, "has_diagonal", False): f += "d"
        except Exception as e:
            f += "?"
        return "%s[%s]%s%s" % (type(p).__name__.replace("Matrix", "").replace("Vector", "Vec"), p.dtype, tuple(p.shape), ("/" + f) if f else "")
    if isinstance(p, np.ndarray):
        return "nd[%s]%s" % (p.dtype, p.shape)
    if isinstance(p, np.generic):
        return "np.%s(%r)" % (type(p).__name__, p.item())
    return "py:%r" % (p,)


class Val:
    def __init__(self, p, n=None):
        self.p = p
        self.n = ex(p) if n is None else n
        self.is_pc = isinstance(p, (pc.MatrixBase, pc.VectorBase))
        self.dt = str(p.dtype) if self.is_pc else None
        self.isvec = isinstance(p, pc.VectorBase)

    def d(self):
        return desc_obj(self.p)

    def structured(self):
        return self.is_pc and not isinstance(self.p, (pc.DenseMatrix, pc.DenseVector))


class Fail(Exception):
    pass


# ---------------------------------------------------------------- value generation
def gen_values(rng, dt, shape, flavor=None):
    k = kind(dt); b = bits(dt)
    nd = NPD[dt]
    size = int(np.prod(shape))
    if flavor is None:
        flavor = rng.choice(["small"] * 9 + ["normal"] * 4 + ["extreme"] * 4 + ["zeros"] + ["wide"] * 2)
    if k == "b":
        p = {"small": 0.5, "normal": 0.3, "extreme": 0.9, "zeros": 0.0, "wide": 0.1}[flavor]
        return (rng.random(shape) < p)
    if k in "iu":
        info = np.iinfo(nd)
        if flavor == "small":
            lo, hi = (0, 4) if k == "u" else (-3, 4)
            return rng.integers(lo, hi, size=shape).astype(nd)
        if flavor == "normal":
            lo, hi = (0, 100) if k == "u" else (-100, 100)
            return rng.integers(lo, hi, size=shape).astype(nd)
        if flavor == "zeros":
            return np.zeros(shape, nd)
        if flavor == "extreme":
            cands = [info.min, info.max, 0, 1, info.max - 1, info.min + 1] + ([-1] if k == "i" else [2])
            idx = rng.integers(0, len(cands), size=size)
            return np.array([cands[i] for i in idx], dtype=nd).reshape(shape)
        return rng.integers(info.min, info.max, size=shape, dtype=nd, endpoint=True)
    # float / complex
    fb = b
    fd = {16: np.float16, 32: np.float32, 64: np.float64}[fb]

    def real_part():
        if flavor == "small":
            return (rng.integers(-6, 7, size=shape) / 2.0)
        if flavor == "normal":
            return rng.standard_normal(shape) * 10.0 ** rng.integers(-2, 3)
        if flavor == "zeros":
            return np.zeros(shape)
        if flavor == "extreme":
            fi = np.finfo(fd)
            cands = [0.0, -0.0, 1.0, -1.0, np.nan, np.inf, -np.inf, float(fi.max), -float(fi.max), float(fi.tiny),
                     float(fi.smallest_subnormal), -float(fi.smallest_subnormal), 0.5, 3.0, float(fi.eps)]
            idx = rng.integers(0, len(cands), size=size)
            return np.array([cands[i] for i in idx], dtype=np.float64).reshape(shape)
        return rng.standard_normal(shape) * 10.0 ** rng.integers(-6, 7, size=shape)
    with np.errstate(all="ignore"):
        if k == "f":
            return real_part().astype(fd)
        re = real_part().astype(fd); im = real_part().astype(fd)
        if flavor == "small" and rng.random() < 0.3:
            im = np.zeros(shape, fd)
        out = np.empty(shape, NPD[dt])
        out.real = re; out.imag = im
        return out


CLASSES = ["dense"] * 10 + ["tri"] * 3 + ["trid"] * 2 + ["causal"] * 2 + ["diag"] * 2 + ["sym"] * 3 + ["asym"] * 2 + ["herm"] * 2 + ["skew"] * 1 + ["ident"] * 2


def pick_size(rng):
    r = rng.random()
    if r < 0.86: return int(rng.choice(SIZES_SMALL))
    if r < 0.96: return int(rng.choice(SIZES_EDGE))
    if r < 0.993: return int(rng.choice(SIZES_BIG))
    return int(rng.choice(SIZES_HUGE))


def make_matrix(rng, shape=None, dt=None, cls=None, flavor=None, square=False):
    """returns (pc object, description). shape None -> random."""
    if cls is None:
        cls = rng.choice(CLASSES)
    if shape is not None and shape[0] != shape[1] and cls != "ident":
        cls = "dense"
    if shape is None:
        n = pick_size(rng)
        if cls in ("dense", "ident") and not square and rng.random() < 0.5:
            m = pick_size(rng)
            if max(n, m) > 300: m = min(m, 7)
            shape = (n, m)
        else:
            shape = (n, n)
    n = shape[0]
    if dt is None:
        dt = rng.choice(DTYPES)
    if cls == "causal": dt = "bool"
    if cls == "asym" and kind(dt) in "bu":
        dt = rng.choice(["int8", "int16", "int32", "int64", "float16", "float32", "float64", "complex_float32", "complex_float64", "complex_float16"])
    if cls in ("herm", "skew") and kind(dt) != "c":
        dt = rng.choice(["complex_float16", "complex_float32", "complex_float64"])
    a = gen_values(rng, dt, shape, flavor)
    if dt == "complex_float16":
        a = round_half_complex(a)
    how = ""
    if cls == "dense":
        r = rng.random()
        if r < 0.07:
            p = pc.matrix(a, dtype=dt, storage="disk"); how = "matrix(a, storage=disk)"
        elif r < 0.6:
            p = pc.matrix(a, dtype=dt) if dt == "complex_float16" else pc.matrix(a); how = "matrix(a)"
        elif r < 0.75:
            p = pc.matrix(np.asfortranarray(a), dtype=dt); how = "matrix(F-order)"
        elif r < 0.85:
            big = np.zeros((shape[0] * 2, shape[1] * 3), a.dtype); big[::2, ::3] = a
            p = pc.matrix(big[::2, ::3], dtype=dt); how = "matrix(strided)"
        elif r < 0.93:
            p = pc.asarray(a, dtype=dt); how = "asarray"
        else:
            p = pc.zeros(shape, dtype=dt)
            try:
                if a.size: p[:, :] = a
            except Exception as e:
                raise Fail("setslice_ctor|%s|%s" % (type(e).__name__, dt if bits(dt) == 16 and kind(dt) in "fc" else "other"), "zeros(%s, dtype=%s)[:, :] = ndarray(%s) raised %s: %s" % (shape, dt, a.dtype, type(e).__name__, e))
            how = "zeros+setslice"
    elif cls == "ident":
        p = pc.identity(shape if shape[0] != shape[1] else (n if rng.random() < 0.5 else (n, n)), dtype=dt); how = "identity"
        a = np.eye(shape[0], shape[1]).astype(a.dtype)
    elif cls == "diag":
        v = np.diag(a).copy() if n else a.reshape(0)
        a = np.diag(v) if n else a
        if rng.random() < 0.5:
            p = pc.diag(pc.vector(v, dtype=dt)); how = "diag(vec)"
        else:
            p = pc.DiagonalMatrix(n, dtype=dt)
            for i in range(n): p.set_diagonal(i, v[i].item())
            how = "DiagonalMatrix+set"
    elif cls in ("tri", "trid", "causal"):
        hd = cls == "trid"
        a = np.triu(a, 0 if hd else 1)
        if cls == "causal" and rng.random() < 0.7:
            p = pc.causal_matrix(a); how = "causal_matrix(a)"
        else:
            p = pc.TriangularMatrix(n, dtype=dt, has_diagonal=hd)
            if n: p[:, :] = a
            how = "Triangular+setslice"
    else:
        u = np.triu(a)
        if cls == "sym":
            a = u + np.triu(u, 1).T; C = pc.SymmetricMatrix
        elif cls == "asym":
            u = np.triu(a, 1)
            with np.errstate(all="ignore"):
                if kind(dt) == "i":   # avoid -min
                    u = np.where(u == np.iinfo(u.dtype).min, np.iinfo(u.dtype).max, u).astype(u.dtype)
                a = u - u.T
            C = pc.AntiSymmetricMatrix
        elif cls == "herm":
            u = u.copy()
            if n:
                dg = np.zeros(n, u.dtype); dg.real = np.diag(u).real; u[np.arange(n), np.arange(n)] = dg
            a = u + np.triu(u, 1).conj().T; C = pc.HermitianMatrix
        else:
            u = u.copy()
            if n:
                dg = np.zeros(n, u.dtype); dg.imag = np.diag(u).imag; u[np.arange(n), np.arange(n)] = dg
            a = u - np.triu(u, 1).conj().T; C = pc.SkewHermitianMatrix
        p = C(n, dtype=dt)
        if n: p[:, :] = a
        how = C.__name__ + "+setslice"
    # verify construction
    got = np.asarray(p)
    exp = a
    if got.shape != tuple(shape) or str(p.dtype) != dt or not np.array_equal(got, exp.astype(got.dtype), equal_nan=True):
        raise Fail("construct|%s|%s" % (cls, how), "constructed object differs from source array: cls=%s dt=%s how=%s shape=%s\nsrc=%r\ngot=%r" % (cls, dt, how, shape, exp, got))
    return p, "%s:%s" % (cls, how)


def make_vector(rng, n=None, dt=None, flavor=None):
    if n is None: n = pick_size(rng)
    if dt is None: dt = rng.choice(DTYPES)
    if rng.random() < 0.08 and n > 0:
        i = int(rng.integers(0, n))
        p = pc.UnitVector(n, i, dtype=dt)
        return p, "unit(%d)" % i
    a = gen_values(rng, dt, (n,), flavor)
    if dt == "complex_float16": a = round_half_complex(a)
    p = pc.vector(a, dtype=dt, storage="disk") if rng.random() < 0.06 else pc.vector(a, dtype=dt)
    got = np.asarray(p)
    if got.shape != (n,) or str(p.dtype) != dt or not np.array_equal(got, a.astype(got.dtype), equal_nan=True):
        raise Fail("construct|vector", "vector differs from source: dt=%s src=%r got=%r" % (dt, a, got))
    return p, "vector"


def apply_view(rng, p):
    """random O(1) view chain"""
    names = []
    for _ in range(int(rng.integers(0, 3))):
        r = rng.choice(["T", "H", "conj", "scal", "neg", "slice"])
        try:
            if r == "T": p = p.T
            elif r == "H": p = p.H
            elif r == "conj": p = p.conj()
            elif r == "scal":
                kdt = kind(p.dtype)
                s = rng.choice([2, -1, 3, 0.5, -2.0, 4.0]) if kdt in "fc" else rng.choice([2, -1, 3, 1])
                s = s.item()
                p = s * p; r = "scal(%r)" % s
            elif r == "neg": p = -p
            elif r == "slice":
                if isinstance(p, pc.MatrixBase) and min(p.shape) > 1:
                    a = int(rng.integers(0, 2)); p = p[a:, a:]; r = "slice[%d:,%d:]" % (a, a)
                else:
                    continue
        except (TypeError, OverflowError):
            continue
        names.append(r)
    return p, ".".join(names)


# ---------------------------------------------------------------- comparison
def fbits(dt):
    return bits(dt) if kind(dt) in "fc" else 64


def cmp_float(P, N, dt, scale=None, tolmul=1.0, lenient=False):
    """P: pc export, N: reference. returns None or message"""
    P = np.asarray(P); N = np.asarray(N)
    fb = fbits(dt)
    tol = TOL[fb] * tolmul
    fd = {16: np.float16, 32: np.float32, 64: np.float64}[fb]
    fi = np.finfo(fd)
    with np.errstate(all="ignore"):
        if np.iscomplexobj(P) or np.iscomplexobj(N):
            P = P.astype(np.complex128); Nc = N.astype(np.complex128)
            if fb < 64:
                Nc = Nc.real.astype(fd).astype(np.float64) + 1j * Nc.imag.astype(fd).astype(np.float64)
            pf = np.isfinite(P); nf = np.isfinite(Nc)
            both = pf & nf
            mag = np.maximum(np.abs(Nc), np.abs(P))
            mag = np.where(both, mag, 0)
            if scale is not None: mag = np.maximum(mag, np.where(np.isfinite(scale), scale, 0))
            bad = both & (np.abs(P - Nc) > tol * mag + 8 * float(fi.smallest_subnormal))
            # non-finite: lenient -- one finite & other not is bad unless near overflow
            nearover = np.maximum(np.abs(np.where(pf, P, 0)), np.abs(np.where(nf, Nc, 0))) > 0.2 * float(fi.max)
            bad |= (pf != nf) & ~nearover
            if not lenient:
                # nan pattern of non-finite elements is not compared for complex (C99 vs naive products)
                pass
        else:
            P = P.astype(np.float64); Nc = N.astype(fd).astype(np.float64) if fb < 64 else N.astype(np.float64)
            pf = np.isfinite(P); nf = np.isfinite(Nc)
            both = pf & nf
            mag = np.where(both, np.maximum(np.abs(Nc), np.abs(P)), 0)
            if scale is not None: mag = np.maximum(mag, np.where(np.isfinite(scale), scale, 0))
            bad = both & (np.abs(P - Nc) > tol * mag + 8 * float(fi.smallest_subnormal))
            nearover = np.maximum(np.abs(np.where(pf, P, 0)), np.abs(np.where(nf, Nc, 0))) > 0.2 * float(fi.max)
            nonf = ~both
            same_nonf = (np.isnan(P) & np.isnan(Nc)) | ((P == Nc) & ~np.isnan(P) & ~np.isnan(Nc))
            if lenient:
                bad |= (pf != nf) & ~nearover
            else:
                bad |= nonf & ~same_nonf & ~nearover
    if np.any(bad):
        idx = tuple(int(i) for i in np.argwhere(bad)[0]) if bad.ndim else ()
        return {"nbad": int(np.sum(bad)), "of": int(bad.size), "idx": idx, "pc": repr(P[idx] if bad.ndim else P),
                "np": repr(Nc[idx] if bad.ndim else Nc), "P": P, "N": Nc, "bad": bad}
    return None


def cmp_exact(P, N):
    P = np.asarray(P); N = np.asarray(N)
    if P.dtype == object or N.dtype == object or P.dtype.kind != N.dtype.kind:
        if P.dtype.kind in "fc" or N.dtype.kind in "fc":
            bad = ~((P == N) | ((P != P) & (N != N)))
        else:
            bad = np.asarray(P.astype(object) != N.astype(object)).astype(bool)
    else:
        if P.dtype.kind in "fc":
            bad = ~((P == N) | (np.isnan(P) & np.isnan(N)))
        else:
            bad = P != N
    bad = np.asarray(bad)
    if np.any(bad):
        idx = tuple(int(i) for i in np.argwhere(bad)[0]) if bad.ndim else ()
        return {"nbad": int(np.sum(bad)), "of": int(bad.size), "idx": idx, "pc": repr(P[idx] if bad.ndim else P),
                "np": repr(N[idx] if bad.ndim else N), "P": P, "N": N, "bad": bad}
    return None


def to_obj(a):
    a = np.asarray(a)
    if a.dtype == object: return a
    if a.dtype.kind == "b": a = a.astype(np.int8)
    return a.astype(object)


def maxabs(a):
    a = np.asarray(a)
    if a.size == 0: return 0
    if a.dtype == object:
        return max(abs(int(x)) for x in a.flat)
    return max(abs(int(a.max())), abs(int(a.min())))


def iexact(op, a, b):
    """exact integer arithmetic. a, b numpy int/bool arrays or scalars. returns int64 or object array"""
    a = np.asarray(a); b = np.asarray(b)
    ma, mb = maxabs(a), maxabs(b)
    if op in ("+", "-"): bound = ma + mb
    elif op == "*": bound = ma * mb
    else:
        kdim = a.shape[-1] if a.ndim else 1
        bound = ma * mb * max(kdim, 1)
    if bound < 2 ** 62 and ma < 2 ** 62 and mb < 2 ** 62:
        A = a.astype(np.int64); B = b.astype(np.int64)
    else:
        A = to_obj(a); B = to_obj(b)
    if op == "+": return A + B
    if op == "-": return A - B
    if op == "*": return A * B
    return A @ B


def int_range(E):
    E = np.asarray(E)
    if E.size == 0: return 0, 0
    if E.dtype == object:
        return min(int(x) for x in E.flat), max(int(x) for x in E.flat)
    return int(E.min()), int(E.max())


def dtype_holds(dt, lo, hi):
    k = kind(dt)
    if k == "b": return lo >= 0 and hi <= 1
    if k == "i": return lo >= -(2 ** (bits(dt) - 1)) and hi < 2 ** (bits(dt) - 1)
    if k == "u": return lo >= 0 and hi < 2 ** bits(dt)
    return True


def np_name(nd):
    """numpy dtype -> pc name"""
    nd = np.dtype(nd)
    return {"bool": "bool", "complex64": "complex_float32", "complex128": "complex_float64"}.get(nd.name, nd.name)


def float_rule(dts):
    """documented PyCauset promotion for float-involving arithmetic (DType System §2-4)"""
    fl = [d for d in dts if kind(d) in "fc"]
    it = [d for d in dts if kind(d) in "biu"]
    if not fl: return None
    prec = min(bits(d) for d in fl)
    for d in it:
        need = 16 if bits(d) <= 8 else (32 if bits(d) == 16 else 64)
        prec = max(prec, need)
    cx = any(kind(d) == "c" for d in fl)
    return ("complex_float%d" if cx else "float%d") % prec


# ---------------------------------------------------------------- context
class Ctx:
    def __init__(self, seed, verbose=False, tmpdir="."):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.trace = []
        self.fails = []
        self.docs = {}     # documented differences observed: name -> count
        self.digest = hashlib.sha1()
        self.verbose = verbose
        self.tmpdir = tmpdir
        self.cover = {}

    def log(self, s):
        self.trace.append(s)
        if self.verbose: print("   ", s, flush=True)

    def doc(self, name):
        self.docs[name] = self.docs.get(name, 0) + 1

    def fail(self, kind_, sig, detail, operands=()):
        rec = {"seed": self.seed, "step": len(self.trace), "kind": kind_, "sig": "%s|%s" % (kind_, sig),
               "detail": str(detail)[:1500], "operands": [o if isinstance(o, str) else desc_obj(o) for o in operands],
               "trace": list(self.trace)}
        self.fails.append(rec)
        if self.verbose:
            print("   !!! FAIL", rec["sig"], "\n      ", rec["detail"], "\n       operands:", rec["operands"], flush=True)

    def dig(self, x):
        try:
            a = ex(x)
            if isinstance(a, np.ndarray):
                self.digest.update(str(a.dtype).encode()); self.digest.update(str(a.shape).encode())
                self.digest.update(np.ascontiguousarray(a).tobytes())
            elif isinstance(a, tuple):
                for y in a: self.dig(y)
            else:
                self.digest.update(repr(a).encode())
        except Exception as e:
            self.digest.update(("exc:" + type(e).__name__).encode())


def structured_any(vals):
    return any(isinstance(v, Val) and v.structured() for v in vals)


def half_scaled(vals):
    for v in vals:
        if isinstance(v, Val) and v.is_pc and v.dt in ("float16", "complex_float16"):
            try:
                if v.p.scalar != 1: return True
            except Exception:
                pass
    return False


def has_scalar_view(vals):
    for v in vals:
        if isinstance(v, Val) and v.is_pc:
            try:
                if v.p.scalar != 1 or getattr(v.p, "is_lazy", False): return True
            except Exception:
                pass
    return False


def check_inputs_unchanged(ctx, opname, vals):
    for v in vals:
        if isinstance(v, Val) and v.is_pc:
            try:
                now = ex(v.p)
            except Exception as e:
                ctx.fail("input_unreadable", opname, "input cannot be exported after op: %s: %s" % (type(e).__name__, e), [v.p]); continue
            if now.shape != v.n.shape or now.dtype != v.n.dtype or not np.array_equal(now, v.n, equal_nan=True):
                ctx.fail("input_modified", opname, "operand changed by operation\nbefore=%r\nafter=%r" % (v.n, now), [v.p])
                v.n = now


def call2(f_pc, f_np):
    pexc = nexc = None; P = N = None
    try:
        with np.errstate(all="ignore"):
            N = f_np()
    except Exception as e:
        nexc = e
    try:
        P = f_pc()
    except Exception as e:
        pexc = e
    return P, pexc, N, nexc


def excsig(e):
    return type(e).__name__


def shape_of(x):
    return tuple(np.shape(x))


def finish_result(ctx, opname, P, N, vals, mode="exact", scale=None, tolmul=1.0, dtype_expect=None, E=None, lenient=False, allow_shape=None):
    """compare pc result P with numpy reference N. mode: exact | float | intexact(E)
    dtype_expect: None -> numpy's dtype of N; 'skip'; or callable(pcdt, npdt) -> 'same'|'doc:..'|'flag'
    returns Val or None"""
    ops = [v.p if isinstance(v, Val) else v for v in vals]
    if isinstance(P, (pc.MatrixBase, pc.VectorBase)):
        try:
            Pn = ex(P)
        except Exception as e:
            ctx.fail("export_exc", opname, "result cannot be exported: %s: %s" % (type(e).__name__, e), ops)
            return None
        pdt = str(P.dtype)
    else:
        Pn = P; pdt = None
    ctx.dig(Pn)
    ref = E if E is not None else N
    ps, ns = shape_of(Pn), shape_of(ref)
    if ps != ns:
        if allow_shape and allow_shape(ps, ns):
            Pn2 = np.asarray(Pn).reshape(ns) if np.size(Pn) == np.size(ref) else Pn
            ctx.doc("vector orientation/shape convention (%s)" % opname)
        else:
            ctx.fail("shape", opname + "|pc%s|np%s" % (len(ps), len(ns)), "shape pc=%s numpy=%s" % (ps, ns), ops)
            return Val(P) if pdt else None
    else:
        Pn2 = Pn
    # python scalar type check
    if pdt is None:
        if isinstance(P, tuple):
            ctx.fail("type", opname, "unexpected tuple result", ops); return None
        rk = np.asarray(ref).dtype.kind
        if rk == "O": rk = "i"
        pk = {bool: "b", int: "i", float: "f", complex: "c"}.get(type(P), "?")
        okk = (pk == rk) or (rk in "iu" and pk == "i") or (rk == "b" and pk in "bi" and mode == "intexact")
        if not okk:
            ctx.fail("scalar_type", "%s|pc=%s|np=%s" % (opname, type(P).__name__, np.asarray(ref).dtype.kind), "python scalar type %s for numpy %s" % (type(P).__name__, np.asarray(N if N is not None else ref).dtype), ops)
    # values
    if mode == "exact":
        m = cmp_exact(Pn2, ref)
    elif mode == "intexact":
        m = cmp_exact(Pn2, ref)
    else:
        fdt_ = pdt if (pdt and kind(pdt) in "fc") else None
        if fdt_ is None:
            fl = [bits(odt(v)) for v in vals if kind(odt(v)) in "fc" and not odt(v).startswith("py")]
            fdt_ = "float%d" % (min(fl) if fl else 64)
        if half_scaled(vals): fdt_ = "float16"
        for v_ in vals:
            if isinstance(v_, Val) and v_.is_pc and kind(v_.dt) in "fc" and bits(v_.dt) < fbits(fdt_) and v_.p.scalar != 1:
                fdt_ = "float%d" % bits(v_.dt)
        m = cmp_float(Pn2, ref, fdt_, scale=scale, tolmul=tolmul, lenient=lenient)
    fscaled = [v for v in vals if isinstance(v, Val) and v.is_pc and kind(v.dt) in "fc" and bits(v.dt) < 64 and v.p.scalar != 1]
    if m is not None and mode == "exact" and fscaled and np.asarray(ref).dtype.kind in "fc":
        m2 = cmp_float(Pn2, ref, fscaled[0].dt)
        if m2 is None:
            ctx.fail("note", "scaled float16/float32 view read without rounding to the dtype (%s)" % opname.split("|")[0], "pc=%s export-of-operand-based=%s" % (m["pc"], m["np"]), ops)
            m = None
    if m is not None:
        # documented: structural zero stays 0
        cls = None
        if mode == "float":
            Pm, Nm, bad = m["P"], m["N"], m["bad"]
            with np.errstate(all="ignore"):
                sz = bad & (Pm == 0) & ~np.isfinite(Nm)
                if np.all(bad == sz) and (structured_any(vals) or (pdt and not isinstance(P, (pc.DenseMatrix, pc.DenseVector)))):
                    cls = "structural zero stays 0 under inf/nan"
                elif (has_scalar_view(vals) or (pdt and has_scalar_view([Val(P, Pn)]))) and np.all(~bad | ~np.isfinite(Nm) | (Nm == 0) | ~np.isfinite(Pm)):
                    cls = "lazy factor folding: overflow/underflow of an intermediate step"
        if cls:
            ctx.doc(cls)
        else:
            at = []
            for v in vals:
                try:
                    arr = np.asarray(onp(v))
                    at.append(repr(np.broadcast_to(arr, m["bad"].shape)[m["idx"]]) if arr.ndim else repr(arr))
                except Exception:
                    at.append("?")
            if ctx.verbose:
                try:
                    np.savez("dbg_%d_%d.npz" % (ctx.seed, len(ctx.trace)), P=m["P"], N=m["N"], **{"op%d" % i_: np.asarray(onp(v)) for i_, v in enumerate(vals)})
                except Exception as e_:
                    print("dbg save failed", e_)
            ctx.fail("value", opname, "%d of %d elements differ; first at %s: pc=%s numpy=%s (result dtype pc=%s); operand elements there: %s" % (m["nbad"], m["of"], m["idx"], m["pc"], m["np"], pdt, at), ops)
    # dtype
    if pdt is not None and dtype_expect != "skip":
        nname = np_name(np.asarray(N).dtype) if N is not None else None
        if callable(dtype_expect):
            verdict = dtype_expect(pdt, nname)
        else:
            c16 = any(isinstance(v, Val) and v.dt == "complex_float16" for v in vals)
            if pdt == nname: verdict = "same"
            elif c16 and pdt == "complex_float16" and nname == "complex_float32": verdict = "same"
            else: verdict = "flag"
        if verdict == "flag":
            ctx.fail("dtype", "%s|pc=%s|np=%s" % (opname, pdt, nname), "result dtype pc=%s numpy=%s; operand dtypes %s" % (pdt, nname, [v.dt if isinstance(v, Val) else desc_obj(v) for v in vals]), ops)
        elif verdict != "same":
            ctx.doc(verdict[4:])
    return Val(P) if pdt else None


def exc_compare(ctx, opname, P, pexc, N, nexc, vals, np_ok_doc=None, pc_ok_doc=None):
    """returns True if comparison should continue (both succeeded)"""
    ops = [v.p if isinstance(v, Val) else v for v in vals]
    if pexc is None and nexc is None:
        return True
    if pexc is not None and nexc is not None:
        ctx.dig("exc")
        return False
    if pexc is not None:
        ctx.dig("exc")
        d = np_ok_doc(pexc) if np_ok_doc else None
        if d: ctx.doc(d)
        else:
            ctx.fail("pc_raises", "%s|%s" % (opname, excsig(pexc)), "PyCauset raised %s: %s ; NumPy succeeded" % (type(pexc).__name__, str(pexc)[:300]), ops)
        return False
    d = pc_ok_doc(nexc) if pc_ok_doc else None
    if d:
        ctx.doc(d)
        return "pc_only"
    ctx.dig(P)
    ctx.fail("np_raises", "%s|%s" % (opname, excsig(nexc)), "NumPy raised %s: %s ; PyCauset returned %s" % (type(nexc).__name__, str(nexc)[:200], desc_obj(P) if isinstance(P, (pc.MatrixBase, pc.VectorBase)) else repr(P)[:100]), ops)
    return False


# ---------------------------------------------------------------- operand helpers
def new_val(ctx, **kw):
    rng = ctx.rng
    if kw.pop("vec", False):
        p, how = make_vector(rng, **kw)
    else:
        p, how = make_matrix(rng, **kw)
    if rng.random() < 0.35:
        base = p
        p2, vw = apply_view(rng, p)
        if vw:
            # verify view chain against numpy step by step is done inside the program normally; here check export consistency
            n = ex(base)
            try:
                exp = apply_view_np(n, vw, isinstance(base, pc.VectorBase))
            except Exception:
                exp = None
            v = Val(p2)
            if exp is not None:
                m = None
                if exp.shape != v.n.shape:
                    ctx.fail("shape", "view:" + strip_args(vw), "view shape pc=%s np=%s" % (v.n.shape, exp.shape), [base])
                else:
                    if kind(v.dt) in "fc":
                        m = cmp_float(v.n, exp, v.dt)
                    else:
                        m = cmp_exact(v.n.astype(object), to_obj(exp)) if np.asarray(exp).dtype.kind in "biuO" else cmp_exact(v.n, exp)
                    if m is not None:
                        if kind(v.dt) in "fc" and structured_any([Val(base, n)]) and False:
                            pass
                        ctx.fail("value", "view:" + strip_args(vw), "view chain %s: %d differ, first %s pc=%s np=%s" % (vw, m["nbad"], m["idx"], m["pc"], m["np"]), [base, p2])
            ctx.log("new %s <- %s .%s" % (v.d(), how, vw))
            return v
    v = Val(p)
    ctx.log("new %s <- %s" % (v.d(), how))
    return v


def strip_args(vw):
    import re
    return re.sub(r"\(.*?\)|\[.*?\]", "", vw)


def apply_view_np(n, vw, isvec):
    import re
    shape1d = isvec
    for part in re.findall(r"scal\([^)]*\)|slice\[[^\]]*\]|[A-Za-z]+", vw):
        if part == "T":
            if n.ndim == 1: n = n.reshape(1, -1)
            elif isvec and n.shape[0] == 1: n = n.reshape(-1)
            else: n = n.T
        elif part == "H":
            if n.ndim == 1: n = n.reshape(1, -1).conj()
            elif isvec and n.shape[0] == 1: n = n.reshape(-1).conj()
            else: n = n.conj().T
        elif part == "conj": n = n.conj()
        elif part == "neg":
            n = -to_obj(n) if n.dtype.kind in "biu" else -n
        elif part.startswith("scal"):
            s = eval(part[5:-1])
            with np.errstate(all="ignore"):
                n = to_obj(n) * s if (n.dtype.kind in "biuO" and isinstance(s, int)) else (n.astype(np.float64) * s if n.dtype.kind in "biu" else n * s)
        elif part.startswith("slice"):
            a = int(part[6]); n = n[a:, a:]
    return n


def partner(ctx, v, how):
    """generate an operand compatible with v for elementwise ops"""
    rng = ctx.rng
    sh = v.n.shape
    if how == "same":
        return v
    if how == "val":
        if len(sh) == 1:
            return new_val(ctx, vec=True, n=sh[0])
        r = rng.random()
        if r < 0.75 or v.isvec:
            return new_val(ctx, shape=sh)
        if r < 0.85:
            return new_val(ctx, shape=(1, sh[1]), cls="dense")
        if r < 0.93:
            return new_val(ctx, shape=(sh[0], 1), cls="dense")
        return new_val(ctx, vec=True, n=sh[1])
    if how == "nparray":
        dt = rng.choice(DTYPES[:-3] + ["complex_float32", "complex_float64"])
        a = gen_values(rng, dt, sh)
        ctx.log("nparray %s%s" % (a.dtype, a.shape))
        return a
    return rand_scalar(ctx, v.dt, how)


def rand_scalar(ctx, dt, how):
    rng = ctx.rng
    if how == "pyint":
        s = int(rng.choice([0, 1, -1, 2, 3, -2, 7, 100, 127, 128, 255, 256, 300, -129, 32767, 65536, 2 ** 31, -2 ** 31 - 1, 2 ** 40, 2 ** 63 - 1]))
        if rng.random() < 0.7: s = int(rng.choice([0, 1, -1, 2, 3, -2]))
    elif how == "pyfloat":
        s = float(rng.choice([0.0, 1.0, -1.0, 0.5, 2.0, 0.1, -3.25, 1e10, 1e-20, np.inf, np.nan, -0.0, 4.0, 3.0, 1e300]))
    elif how == "pycomplex":
        s = complex(rng.choice([1j, 2 + 0j, 0.5 - 1.5j, -1 + 0j, 0j, 1 + 1j]))
    elif how == "pybool":
        s = bool(rng.random() < 0.5)
    else:
        sdt = rng.choice(DTYPES[:-3] + ["complex_float32", "complex_float64"])
        a = gen_values(rng, sdt, (1,), rng.choice(["small", "small", "normal", "extreme"]))
        s = a[0]
    return s


def pick(ctx, pool, pred=None):
    c = [v for v in pool if pred is None or pred(v)]
    if not c: return None
    return c[int(ctx.rng.integers(0, len(c)))]


def put(ctx, pool, old, new):
    if new is None or not new.is_pc: return
    if any(v.p is new.p for v in pool): return
    if new.n.size > 1200000 or (new.n.ndim == 1 and new.n.size > 70000): return      # keep dense shadows small (memory)
    if old is not None and old in pool and ctx.rng.random() < 0.6:
        pool[pool.index(old)] = new
    else:
        pool.append(new)
        if len(pool) > 4: pool.pop(0)


OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv, "@": operator.matmul,
       "==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
       "&": operator.and_, "|": operator.or_, "^": operator.xor}
IOPS = {"+": operator.iadd, "-": operator.isub, "*": operator.imul, "/": operator.itruediv, "@": operator.imatmul,
        "&": operator.iand, "|": operator.ior, "^": operator.ixor}


def odt(x):
    """pc-style dtype name of an operand (Val, numpy array/scalar, python scalar)"""
    if isinstance(x, Val): return x.dt
    if isinstance(x, (np.ndarray, np.generic)): return np_name(x.dtype)
    if isinstance(x, bool): return "pybool"
    if isinstance(x, int): return "pyint"
    if isinstance(x, float): return "pyfloat"
    return "pycomplex"


def onp(x):
    return x.n if isinstance(x, Val) else x


def opc(x):
    return x.p if isinstance(x, Val) else x


def weak_dt(x, other_dt):
    d = odt(x)
    if d == "pybool": return "bool"
    if d == "pyint": return other_dt if kind(other_dt) != "b" else "int8"
    if d == "pyfloat": return other_dt if kind(other_dt) in "fc" else "float64"
    if d == "pycomplex":
        return ("complex_float%d" % bits(other_dt)) if kind(other_dt) in "fc" else "complex_float64"
    return d


# ---------------------------------------------------------------- op families
def op_arith(ctx, pool):
    rng = ctx.rng
    a = pick(ctx, pool)
    op = str(rng.choice(["+", "-", "*", "/", "+", "-", "*"]))
    how = str(rng.choice(["val"] * 8 + ["same"] * 2 + ["pyint"] * 3 + ["pyfloat"] * 2 + ["pycomplex", "pybool"] + ["npscalar"] * 3 + ["nparray"] * 2))
    b = partner(ctx, a, how)
    rev = rng.random() < 0.4
    x, y = (b, a) if rev else (a, b)
    form = str(rng.choice(["op"] * 6 + ["func"] * 2 + ["inplace"] * 2))
    if form == "inplace" and not isinstance(x, Val): form = "op"
    name = "arith" + op
    ctx.log("%s  %s %s %s  [%s]" % (name, desc_obj(opc(x)), op, desc_obj(opc(y)), form))
    dx, dy = odt(x), odt(y)
    wx = weak_dt(x, dy if not dy.startswith("py") else "int32"); wy = weak_dt(y, dx if not dx.startswith("py") else "int32")
    intop = is_int(wx) and is_int(wy) and op != "/"
    nx, ny = onp(x), onp(y)
    alias = None
    if form == "op": f_pc = lambda: OPS[op](opc(x), opc(y))
    elif form == "func":
        fn = {"+": pc.add, "-": pc.subtract, "*": pc.multiply, "/": pc.divide}[op]
        f_pc = lambda: fn(opc(x), opc(y))
    else:
        alias = x.p

        def f_pc():
            t = x.p
            t = IOPS[op](t, opc(y))
            return t
    P, pexc, N, nexc = call2(f_pc, lambda: OPS[op](nx, ny))
    vals = [x, y]
    E = None
    if intop:
        try:
            E = iexact(op, nx, ny)
        except Exception as e:
            E = None
    if intop and E is not None:
        lo, hi = int_range(E)
        need_overflow = lo < -2 ** 63 or hi >= 2 ** 64 or (lo < 0 and hi >= 2 ** 63)
        may_overflow = lo < -2 ** 63 or hi >= 2 ** 63
        if pexc is not None:
            if isinstance(pexc, OverflowError) and may_overflow:
                ctx.doc("integer result past 64 bits raises OverflowError"); ctx.dig("exc")
            elif nexc is not None and not isinstance(nexc, OverflowError) and type(nexc) == type(pexc):
                ctx.dig("exc")
            elif nexc is not None and isinstance(nexc, (TypeError, ValueError)) and isinstance(pexc, (TypeError, ValueError)):
                ctx.dig("exc")
            else:
                ctx.fail("pc_raises", "%s|%s|int" % (name, excsig(pexc)), "PyCauset raised %s: %s ; exact result range [%d, %d]; numpy: %s" % (type(pexc).__name__, str(pexc)[:300], lo, hi, "raised " + type(nexc).__name__ if nexc is not None else "ok"), [opc(x), opc(y)])
            check_inputs_unchanged(ctx, name, vals)
            return
        if need_overflow:
            ctx.fail("no_overflow_error", name, "exact result range [%d, %d] does not fit 64 bits but PyCauset returned %s" % (lo, hi, desc_obj(P)), [opc(x), opc(y)])
            return
        if nexc is not None:
            if isinstance(nexc, OverflowError): ctx.doc("Python int outside the dtype widens (NumPy raises OverflowError)")
            elif op == "-" and wx == "bool" and wy == "bool": ctx.doc("bool - bool counts in int8 (NumPy raises TypeError)")
            elif isinstance(nexc, ValueError):
                ctx.fail("np_raises", "%s|ValueError" % name, "NumPy raised %s ; PyCauset returned %s" % (str(nexc)[:200], desc_obj(P)), [opc(x), opc(y)],)
                return
            else:
                ctx.fail("np_raises", "%s|%s" % (name, excsig(nexc)), "NumPy raised %s: %s ; PyCauset returned %s" % (type(nexc).__name__, str(nexc)[:200], desc_obj(P)), [opc(x), opc(y)])
                return

        def dexp(pdt, nname):
            if not is_int(pdt): return "flag"
            if not dtype_holds(pdt, lo, hi): return "flag"
            if wx == "bool" and wy == "bool":
                if op == "*": return "same" if pdt == "bool" else "flag"
                return "doc:bool +/- bool counts into int8" if pdt == "int8" else "flag"
            if pdt == nname: return "same"
            if "bool" in (wx, wy) and (dx.startswith("py") or dy.startswith("py")):
                return "doc:Python int with a bool matrix takes the smallest dtype"
            if nname is None: return "doc:integer result dtype chosen by value bounds (NumPy raised)"
            if kind(nname) == "f":
                return "doc:uint64 with signed integer computed exactly (NumPy float64)" if pdt in ("int64", "uint64") else "flag"
            if bits(pdt) > bits(nname) or (kind(pdt) == "i" and kind(nname) == "u" and bits(pdt) >= bits(nname)):
                # wider: must be justified by interval bounds
                try:
                    ax, bx = int_range(to_obj(nx) if np.asarray(nx).size < 5000 else np.asarray(nx)), int_range(to_obj(ny) if np.asarray(ny).size < 5000 else np.asarray(ny))
                    if op == "+": cands = [ax[0] + bx[0], ax[1] + bx[1]]
                    elif op == "-": cands = [ax[0] - bx[1], ax[1] - bx[0]]
                    else: cands = [ax[0] * bx[0], ax[0] * bx[1], ax[1] * bx[0], ax[1] * bx[1]]
                    if not dtype_holds(nname, min(cands), max(cands)):
                        return "doc:integer result widened by value bounds (NumPy wraps)"
                except Exception:
                    pass
                return "flag"
            return "flag"
        r = finish_result(ctx, name, P, None, vals, mode="intexact", E=E, dtype_expect=(lambda pdt, _n: dexp(pdt, np_name(N.dtype) if nexc is None else None)),
                          allow_shape=lambda ps, ns: sorted(d for d in ps if d != 1) == sorted(d for d in ns if d != 1))
    else:
        cont = exc_compare(ctx, name, P, pexc, N, nexc, vals)
        if not cont:
            check_inputs_unchanged(ctx, name, vals); return
        pred = float_rule([wx, wy])
        if op == "/" and is_int(wx) and is_int(wy):
            small = lambda d, o: (bits(d) <= 16 and (not o.startswith("py") or o == "pybool"))
            pred = "float32" if (small(wx, dx) and small(wy, dy)) else "float64"

        def dexp(pdt, nname):
            if pdt == nname: return "same"
            if pdt == pred:
                return "doc:float under-promotion / documented promotion rule (pc %s, NumPy %s)" % (pdt, nname)
            return "flag"
        lenient = kind(wx) == "c" or kind(wy) == "c"
        sc_ = None
        if half_scaled(vals) and op in "+-":
            with np.errstate(all="ignore"):
                sc_ = np.maximum(np.abs(np.asarray(nx)).astype(np.float64), np.abs(np.asarray(ny)).astype(np.float64))
        if isinstance(P, (pc.MatrixBase, pc.VectorBase)) and kind(P.dtype) in "fc" and isinstance(N, np.ndarray) and N.dtype.kind in "fc":
            pdt_ = str(P.dtype)
            if bits(pdt_) < N.dtype.itemsize * (4 if N.dtype.kind == "c" else 8):
                try:
                    with np.errstate(all="ignore"):
                        N2 = OPS[op](cast_compute(x, pdt_), cast_compute(y, pdt_))
                    N, which = pick_ref(P, [N, N2], pdt_, scale=sc_, lenient=lenient)
                    if which == 1: ctx.doc("under-promotion: operands are converted to the narrower compute dtype first (values outside its range become inf / 0)")
                except Exception:
                    pass
        r = finish_result(ctx, name, P, N, vals, mode="float", dtype_expect=dexp, lenient=lenient, scale=sc_,
                          allow_shape=lambda ps, ns: sorted(d for d in ps if d != 1) == sorted(d for d in ns if d != 1))
    check_inputs_unchanged(ctx, name, vals)
    if r is not None and rng.random() < 0.5:
        independence(ctx, name, a, r)
    put(ctx, pool, a, r)


def op_compare(ctx, pool):
    rng = ctx.rng
    a = pick(ctx, pool)
    op = str(rng.choice(["==", "!=", "<", "<=", ">", ">="]))
    how = str(rng.choice(["val"] * 6 + ["same"] + ["pyint"] * 2 + ["pyfloat"] * 2 + ["pycomplex", "pybool"] + ["npscalar"] * 2 + ["nparray"] * 2))
    b = partner(ctx, a, how)
    rev = rng.random() < 0.3
    x, y = (b, a) if rev else (a, b)
    name = "cmp" + op
    ctx.log("%s  %s %s %s" % (name, desc_obj(opc(x)), op, desc_obj(opc(y))))
    P, pexc, N, nexc = call2(lambda: OPS[op](opc(x), opc(y)), lambda: OPS[op](onp(x), onp(y)))
    if exc_compare(ctx, name, P, pexc, N, nexc, [x, y]):
        if isinstance(P, (pc.MatrixBase, pc.VectorBase)) and (isinstance(opc(x), float) or isinstance(opc(y), float)) and isinstance(N, np.ndarray):
            # NumPy 2 converts a Python float to the array's float16 / float32 first; PyCauset compares in float64
            try:
                with np.errstate(all="ignore"):
                    cv = lambda q: (np.asarray(q).astype(np.float64) if np.asarray(q).dtype.kind in "fbiu" else np.asarray(q)) if not isinstance(q, float) else q
                    N64 = OPS[op](cv(onp(x)), cv(onp(y)))
                Pn_ = np.asarray(ex(P))
                if N64.shape == Pn_.shape == N.shape and not np.array_equal(N64, N):
                    if np.array_equal(Pn_, N64): ctx.fail("note", "comparison with a Python float is exact (NumPy 2 rounds the float to the array's float16/float32 first)", "pc equals the float64 comparison, NumPy differs in %d elements" % int((N64 != N).sum()), [opc(x), opc(y)])
                    N = N64 if np.array_equal(Pn_, N64) else N
            except Exception:
                pass
        r = finish_result(ctx, name, P, N, [x, y], mode="exact",
                          allow_shape=lambda ps, ns: sorted(d for d in ps if d != 1) == sorted(d for d in ns if d != 1))
        put(ctx, pool, None, r)
    check_inputs_unchanged(ctx, name, [x, y])


def op_bitwise(ctx, pool):
    rng = ctx.rng
    a = pick(ctx, pool, lambda v: is_int(v.dt)) if rng.random() < 0.9 else pick(ctx, pool)
    if a is None:
        a = new_val(ctx, dt=rng.choice(DTYPES[:9])); pool.append(a)
    op = str(rng.choice(["&", "|", "^", "~", "nand", "nor", "xnor", "&", "|", "^"]))
    name = "bit" + op
    if op == "~":
        form = rng.random() < 0.5
        ctx.log("%s %s" % (name, a.d()))
        P, pexc, N, nexc = call2((lambda: ~a.p) if form else (lambda: pc.bitwise_not(a.p)), lambda: ~a.n)
        vals = [a]
    else:
        how = str(rng.choice(["val"] * 6 + ["same"] + ["pyint"] * 2 + ["pybool"] + ["npscalar"] * 2 + ["nparray"]))
        if how == "val":
            sh = a.n.shape
            b = new_val(ctx, vec=True, n=sh[0], dt=rng.choice(DTYPES[:9] + ["float32"])) if len(sh) == 1 else new_val(ctx, shape=sh, dt=rng.choice(DTYPES[:9] + ["float64"]))
        else:
            b = partner(ctx, a, how)
        rev = rng.random() < 0.3
        x, y = (b, a) if rev else (a, b)
        ctx.log("%s  %s %s %s" % (name, desc_obj(opc(x)), op, desc_obj(opc(y))))
        if op in "&|^":
            if rng.random() < 0.5:
                f_pc = lambda: OPS[op](opc(x), opc(y))
            else:
                fn = {"&": pc.bitwise_and, "|": pc.bitwise_or, "^": pc.bitwise_xor}[op]
                f_pc = lambda: fn(opc(x), opc(y))
            f_np = lambda: OPS[op](onp(x), onp(y))
        else:
            fn = {"nand": pc.bitwise_nand, "nor": pc.bitwise_nor, "xnor": pc.bitwise_xnor}[op]
            base = {"nand": operator.and_, "nor": operator.or_, "xnor": operator.xor}[op]
            f_pc = lambda: fn(opc(x), opc(y))
            f_np = lambda: ~base(onp(x), onp(y))
        P, pexc, N, nexc = call2(f_pc, f_np)
        vals = [x, y]
    if exc_compare(ctx, name, P, pexc, N, nexc, vals):
        r = finish_result(ctx, name, P, N, vals, mode="exact",
                          allow_shape=lambda ps, ns: sorted(d for d in ps if d != 1) == sorted(d for d in ns if d != 1))
        put(ctx, pool, None, r)
    check_inputs_unchanged(ctx, name, vals)


def independence(ctx, name, src, res):
    """write into src: res must not change; write into res: src must not change"""
    rng = ctx.rng
    if src is None or res is None or not (src.is_pc and res.is_pc) or res.p is src.p: return
    for w, o, tag in ((src, res, "result changed when its source was written afterwards"), (res, src, "source changed when the result was written")):
        if not isinstance(w.p, (pc.DenseMatrix, pc.DenseVector)) or w.n.size == 0: continue
        if w.isvec and w.n.ndim == 2: continue
        if rng.random() < 0.5: continue
        before = ex(o.p)
        idx = tuple(int(rng.integers(0, s_)) for s_ in w.n.shape)
        newv = {"b": not bool(w.n[idx]), "i": 1 if w.n[idx] != 1 else 0, "u": 1 if w.n[idx] != 1 else 0, "f": 2.5, "c": 2.5}[kind(w.dt)]
        try:
            w.p[idx if len(idx) > 1 else idx[0]] = newv
        except Exception as e:
            ctx.fail("pc_raises", "write_after|%s|%s" % (name.split("|")[0], excsig(e)), "%s: %s writing %r at %s" % (type(e).__name__, e, newv, idx), [w.p]); continue
        ctx.log("   (independence: %s%s = %r)" % (w.d(), idx, newv))
        exp = w.n.copy(); exp[idx] = newv
        now = ex(w.p)
        if w.dt == "complex_float16" or (kind(w.dt) in "fc" and bits(w.dt) == 16 and half_scaled([w])):
            okw = cmp_float(now, exp, "float16") is None
        else:
            okw = np.array_equal(now, exp, equal_nan=True)
        if not okw:
            mm_ = cmp_exact(now, exp)
            ctx.fail("value", "write_into|" + name.split("|")[0], "scalar write of %r at %s gave a wrong array: %d elements differ, first %s pc=%s expected=%s" % (newv, idx, mm_["nbad"], mm_["idx"], mm_["pc"], mm_["np"]), [w.p])
        w.n = now
        after = ex(o.p)
        if not np.array_equal(before, after, equal_nan=True):
            ctx.fail("alias", name.split("|")[0], tag, [src.p, res.p])
            o.n = after


def np_T(v):
    n = v.n
    if v.isvec:
        return n.reshape(1, -1) if n.ndim == 1 else n.reshape(-1)
    return n.T


def op_unary(ctx, pool):
    rng = ctx.rng
    a = pick(ctx, pool)
    op = str(rng.choice(["neg", "pos", "T", "H", "conj", "conjugate", "transpose", "copy", "materialize", "astype", "astype", "T", "neg"]))
    name = "un:" + op
    vals = [a]
    mode = "exact"; E = None; dexp = None
    if op == "astype":
        tgt = str(rng.choice(DTYPES))
        name = "astype"
        ctx.log("astype %s -> %s" % (a.d(), tgt))
        sk, tk = kind(a.dt), kind(tgt)
        n = a.n
        # only well-defined casts
        if sk in "fc" and tk in "iu":
            if sk == "c": return
            if n.size and (not np.all(np.isfinite(n)) or not dtype_holds(tgt, math.floor(float(n.min())), math.ceil(float(n.max())))):
                return
        if sk == "c" and tk in "bf":
            if tk == "f": return
        if sk in "iu" and tk in "iu" and n.size and not dtype_holds(tgt, int(n.min()), int(n.max())):
            return
        if sk == "f" and tk == "b" and False: return

        def f_np():
            if tgt == "complex_float16":
                return round_half_complex(n.astype(np.complex128))
            r = n.astype(NPD[tgt])
            return r
        P, pexc, N, nexc = call2(lambda: a.p.astype(tgt), f_np)

        def dexp(pdt, nname): return "same" if pdt == tgt else "flag"
        ndoc = None
        if isinstance(a.p, pc.AntiSymmetricMatrix) and tk in "bu":
            ndoc = lambda e: "astype: antisymmetric to unsigned raises" if tk == "u" else None
        if exc_compare(ctx, name, P, pexc, N, nexc, vals, np_ok_doc=ndoc):
            if tk in "fc" and bits(tgt) < 64:
                r = finish_result(ctx, name, P, N, vals, mode="float", dtype_expect=dexp, tolmul=0.0 if False else 1.0)
            else:
                r = finish_result(ctx, name, P, N, vals, mode="exact", dtype_expect=dexp)
            put(ctx, pool, a, r)
        check_inputs_unchanged(ctx, name, vals)
        return
    ctx.log("%s %s" % (name, a.d()))
    if op == "neg":
        f_pc = lambda: -a.p
        if is_int(a.dt) and a.dt != "bool":
            E = -(a.n.astype(np.int64) if maxabs(a.n) < 2 ** 62 else to_obj(a.n))
            f_np = lambda: -a.n
            mode = "intexact"
            lo, hi = int_range(E)

            def dexp(pdt, nname):
                if pdt == a.dt: return "same" if dtype_holds(pdt, lo, hi) else "flag"
                if is_int(pdt) and dtype_holds(pdt, lo, hi) and bits(pdt) >= bits(a.dt):
                    return "doc:-A widens / unsigned negation is signed (NumPy wraps)"
                return "flag"
        else:
            f_np = lambda: -a.n
    elif op == "pos":
        f_pc = lambda: +a.p; f_np = lambda: +a.n
    elif op in ("T", "transpose"):
        f_pc = (lambda: a.p.T) if op == "T" else (lambda: a.p.transpose()); f_np = lambda: np_T(a)
    elif op == "H":
        f_pc = lambda: a.p.H; f_np = lambda: np_T(a).conj()
    elif op == "conj":
        f_pc = lambda: a.p.conj(); f_np = lambda: a.n.conj()
    elif op == "conjugate":
        f_pc = lambda: a.p.conjugate(); f_np = lambda: a.n.conj()
    elif op == "copy":
        f_pc = lambda: a.p.copy(); f_np = lambda: a.n.copy()
    else:
        f_pc = lambda: pc.materialize(a.p); f_np = lambda: a.n.copy()
    P, pexc, N, nexc = call2(f_pc, f_np)
    if mode == "intexact":
        lo, hi = int_range(E)
        if pexc is not None:
            if isinstance(pexc, OverflowError) and (hi >= 2 ** 63 or lo < -2 ** 63):
                ctx.doc("integer result past 64 bits raises OverflowError")
            else:
                ctx.fail("pc_raises", "%s|%s" % (name, excsig(pexc)), "%s: %s" % (type(pexc).__name__, pexc), [a.p])
            return
        r = finish_result(ctx, name, P, N, vals, mode="intexact", E=E, dtype_expect=dexp)
    else:
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals):
            return

        def dsame(pdt, nname): return "same" if pdt == a.dt else "flag"
        r = finish_result(ctx, name, P, N, vals, mode="exact", dtype_expect=dsame)
        if r is not None and op in ("copy",) and type(P) is not type(a.p):
            herm_view = isinstance(a.p, (pc.HermitianMatrix, pc.SkewHermitianMatrix))
            unit = isinstance(a.p, pc.UnitVector)
            if herm_view and op == "copy": ctx.doc("copy of a Hermitian/skew-Hermitian view is dense")
            elif not unit:
                ctx.fail("class", "%s|%s->%s" % (name, type(a.p).__name__, type(P).__name__), "class changed by %s: %s -> %s" % (op, a.d(), desc_obj(P)), [a.p])
    check_inputs_unchanged(ctx, name, vals)
    independence(ctx, name, a, r)
    put(ctx, pool, a, r)


def op_reduce(ctx, pool):
    rng = ctx.rng
    a = pick(ctx, pool)
    op = str(rng.choice(["sum", "sum", "max", "min", "mean", "any", "all", "trace", "norm", "norm", "diagonal", "diag", "value_bounds", "len", "tolist", "getitem_scalar", "bool"]))
    name = "red:" + op
    n = a.n; p = a.p
    if a.isvec and n.ndim == 2:
        n = n.reshape(-1)
        if op in ("len", "tolist"): return
    vals = [a]
    isint = is_int(a.dt)
    if op in ("sum", "mean", "any", "all"):
        axis = rng.choice([None, None, 0, 1, -1]) if n.ndim == 2 else rng.choice([None, None, 0])
        axis = None if axis is None else int(axis)
        form = int(rng.integers(0, 3))
        ctx.log("%s(%s, axis=%s) form%d" % (op, a.d(), axis, form))
        if form == 0: f_pc = lambda: getattr(p, op)(axis) if axis is not None else getattr(p, op)()
        elif form == 1: f_pc = lambda: getattr(np, op)(p, axis=axis)
        else: f_pc = (lambda: pc.sum(p, axis=axis)) if op == "sum" else (lambda: getattr(p, op)(axis=axis))
        if op == "sum" and isint:
            E = to_obj(n).sum(axis=axis) if n.size < 70000 else n.astype(np.int64 if a.dt != "uint64" else np.uint64).sum(axis=axis)
            if n.size >= 70000 and bits(a.dt) == 64: return
            E = np.asarray(E, dtype=object) if not isinstance(E, np.ndarray) else E
            P, pexc, N, nexc = call2(f_pc, lambda: n.sum(axis=axis))
            lo, hi = int_range(E)
            if pexc is not None:
                if isinstance(pexc, OverflowError) and axis is not None and (hi >= 2 ** 63 or lo < -2 ** 63):
                    ctx.doc("axis sum beyond 64 bits raises OverflowError (NumPy wraps)")
                elif nexc is not None: pass
                else: ctx.fail("pc_raises", "%s|%s" % (name, excsig(pexc)), "%s: %s" % (type(pexc).__name__, pexc), [p])
                return
            if nexc is not None:
                ctx.fail("np_raises", "%s|%s" % (name, excsig(nexc)), str(nexc), [p]); return
            r = finish_result(ctx, name, P, N, vals, mode="intexact", E=E,
                              dtype_expect=lambda pdt, nn: "same" if pdt == nn else "flag")
        else:
            P, pexc, N, nexc = call2(f_pc, lambda: getattr(n, op)(axis=axis))
            if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
            if op in ("any", "all"):
                r = finish_result(ctx, name, P, N, vals, mode="exact")
            else:
                with np.errstate(all="ignore"):
                    sc = np.abs(n.astype(np.complex128) if kind(a.dt) == "c" else n.astype(np.float64)).sum(axis=axis)
                    if op == "mean": sc = sc / max(1, (n.size if axis is None else n.shape[axis]))
                with np.errstate(all="ignore"):
                    fmax_ = float(np.finfo({16: np.float16, 32: np.float32, 64: np.float64}[fbits(a.dt)]).max)
                    if (not np.all(np.isfinite(sc)) or np.any(sc > 0.2 * fmax_)) and np.all(np.isfinite(n.astype(np.complex128))):
                        ctx.dig("skip"); return
                r = finish_result(ctx, name, P, N, vals, mode="float", scale=sc, tolmul=4.0, lenient=kind(a.dt) == "c",
                                  dtype_expect=(lambda pdt, nn: "same" if (pdt == nn or (a.dt == "complex_float16" and pdt == a.dt)) else "flag"))
    elif op in ("max", "min"):
        form = int(rng.integers(0, 3))
        ctx.log("%s(%s) form%d" % (op, a.d(), form))
        f_pc = [lambda: getattr(p, op)(), lambda: getattr(pc, op)(p), lambda: getattr(np, op)(p)][form]
        P, pexc, N, nexc = call2(f_pc, lambda: getattr(n, op)())
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
        finish_result(ctx, name, P, N, vals, mode="exact")
    elif op == "trace":
        if n.ndim != 2: return
        ctx.log("trace(%s)" % a.d())
        f_pc = (lambda: p.trace()) if rng.random() < 0.5 else (lambda: pc.trace(p))
        if isint:
            E = np.asarray(to_obj(n).trace() if min(n.shape) else 0, dtype=object)
            P, pexc, N, nexc = call2(f_pc, lambda: n.trace())
            if pexc is not None:
                ctx.fail("pc_raises", "%s|%s" % (name, excsig(pexc)), "%s: %s" % (type(pexc).__name__, pexc), [p]); return
            finish_result(ctx, name, P, N, vals, mode="intexact", E=E)
        else:
            P, pexc, N, nexc = call2(f_pc, lambda: n.trace())
            if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
            with np.errstate(all="ignore"):
                sc = np.abs(n).trace()
            finish_result(ctx, name, P, N, vals, mode="float", scale=sc, tolmul=4.0, lenient=kind(a.dt) == "c")
    elif op == "norm":
        if n.ndim == 2 and not a.isvec:
            ord_ = rng.choice([None, "fro", "nuc", 1, -1, 2, -2, np.inf, -np.inf], )
        else:
            ord_ = rng.choice([None, 1, 2, 3, 0.5, np.inf, -np.inf, 0, -1, -2])
        if ord_ is not None and not isinstance(ord_, str):
            ord_ = ord_.item() if hasattr(ord_, "item") else ord_
            if isinstance(ord_, float) and abs(ord_) < 10 and ord_ == int(ord_): ord_ = int(ord_)
        elif isinstance(ord_, str): ord_ = str(ord_)
        ctx.log("norm(%s, %r)" % (a.d(), ord_))
        nn = n if not (a.isvec and n.ndim == 2) else n.reshape(-1)
        if kind(a.dt) in "fc" and nn.size and (not np.all(np.isfinite(nn))) and ord_ in ("nuc", 2, -2) and nn.ndim == 2:
            f64 = None
        nref = nn.astype(np.float64) if kind(a.dt) in "biuf" else nn.astype(np.complex128)
        P, pexc, N, nexc = call2(lambda: pc.norm(p) if ord_ is None else pc.norm(p, ord_), lambda: np.linalg.norm(nref, ord_))
        nonfin = nref.size and not np.all(np.isfinite(nref))
        if nonfin and nref.ndim == 2 and ord_ in ("nuc", 2, -2):
            ctx.dig("skip"); return
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
        if not isinstance(P, float):
            ctx.fail("scalar_type", name + "|" + type(P).__name__, "norm returned %r" % (P,), [p]); return
        big = nref.size and np.nanmax(np.abs(nref)) > 1e150
        tiny = nref.size and np.any((np.abs(nref) < 1e-150) & (nref != 0))
        if (big or tiny) and ord_ in (None, "fro", 2, -2, "nuc", 3, 0.5, -1, -2):
            # numpy's naive sum of squares overflows / underflows in float64; pc scaling may be more accurate
            ctx.dig("skip"); return
        svdord = nref.ndim == 2 and ord_ in (2, -2, "nuc")
        with np.errstate(all="ignore"):
            fro = float(np.linalg.norm(nref.ravel())) if nref.size else 0.0
        m = cmp_float(np.float64(P), np.float64(N), "float64", tolmul=(1e7 if fbits(a.dt) < 64 or is_int(a.dt) and False else 1e3) if svdord else 1e4, scale=(fro if svdord else None))
        ctx.dig(P)
        if m is not None:
            ctx.fail("value", name + "|ord=%r" % (ord_,), "norm pc=%r numpy=%r" % (P, N), [p])
    elif op in ("diagonal", "diag"):
        if n.ndim != 2 or a.isvec:
            if op == "diag" and n.ndim == 1 and n.size <= 1100:
                ctx.log("diag(%s)" % a.d())
                P, pexc, N, nexc = call2(lambda: pc.diag(p), lambda: np.diag(n))
                if exc_compare(ctx, name, P, pexc, N, nexc, vals):
                    r = finish_result(ctx, name + "1d", P, N, vals, mode="exact", dtype_expect=lambda pdt, nn: "same" if pdt == a.dt else "flag")
                    put(ctx, pool, None, r)
                check_inputs_unchanged(ctx, name, vals)
            return
        k = int(rng.integers(-n.shape[0] - 1, n.shape[1] + 2)) if rng.random() < 0.7 else 0
        ctx.log("%s(%s, %d)" % (op, a.d(), k))
        form = int(rng.integers(0, 2))
        if op == "diagonal":
            f_pc = (lambda: p.diagonal(k)) if form else (lambda: pc.diagonal(p, k))
        else:
            f_pc = lambda: pc.diag(p, k)
        P, pexc, N, nexc = call2(f_pc, lambda: np.diagonal(n, k).copy())
        if exc_compare(ctx, name, P, pexc, N, nexc, vals):
            r = finish_result(ctx, name, P, N, vals, mode="exact", dtype_expect=lambda pdt, nn: "same" if pdt == a.dt else "flag")
            put(ctx, pool, None, r)
    elif op == "value_bounds":
        ctx.log("value_bounds(%s)" % a.d())
        try:
            vb = p.value_bounds
        except Exception as e:
            ctx.fail("pc_raises", name + "|" + excsig(e), str(e), [p]); return
        ctx.dig(repr(vb))
        if kind(a.dt) == "c" or n.size == 0 or (kind(a.dt) == "f" and np.isnan(n).any()):
            exp = None
        else:
            exp = (n.min().item(), n.max().item())
        if (vb is None) != (exp is None) or (vb is not None and not (vb[0] == exp[0] and vb[1] == exp[1])):
            ctx.fail("value", name, "value_bounds pc=%r expected=%r" % (vb, exp), [p])
    elif op == "len":
        ctx.log("len(%s)" % a.d())
        P, pexc, N, nexc = call2(lambda: len(p), lambda: len(n))
        if exc_compare(ctx, name, P, pexc, N, nexc, vals) and P != N:
            if a.isvec and n.ndim == 2: ctx.doc("vector orientation/shape convention (len of row vector)")
            else: ctx.fail("value", name, "len pc=%r np=%r" % (P, N), [p])
    elif op == "tolist":
        if n.size > 5000: return
        ctx.log("tolist(%s)" % a.d())
        P, pexc, N, nexc = call2(lambda: p.tolist(), lambda: n.tolist())
        if exc_compare(ctx, name, P, pexc, N, nexc, vals):
            pa = np.array(P, dtype=n.dtype) if n.size else np.array(P).reshape(n.shape) if np.array(P).size == 0 else np.array(P)
            if pa.shape != n.shape or not np.array_equal(pa, n, equal_nan=True):
                ctx.fail("value", name, "tolist differs: pc=%r np=%r" % (str(P)[:200], str(N)[:200]), [p])
    elif op == "getitem_scalar":
        if n.size == 0: return
        idx = tuple(int(rng.integers(-s, s)) for s in n.shape)
        ctx.log("scalar read %s%s" % (a.d(), idx))
        if a.isvec and a.n.ndim == 2:
            return
        form = rng.random() < 0.5
        P, pexc, N, nexc = call2((lambda: p[idx] if len(idx) > 1 else p[idx[0]]) if form else (lambda: p.get(*[i % s for i, s in zip(idx, n.shape)])), lambda: n[idx])
        if exc_compare(ctx, name, P, pexc, N, nexc, vals):
            finish_result(ctx, name, P, N, vals, mode="exact")
    elif op == "bool":
        ctx.log("bool(%s)" % a.d())
        P, pexc, N, nexc = call2(lambda: bool(p), lambda: bool(n))
        if exc_compare(ctx, name, P, pexc, N, nexc, vals) and P != N:
            ctx.fail("value", name, "bool pc=%r np=%r" % (P, N), [p])
    check_inputs_unchanged(ctx, name, vals)


def cast_compute(v, pdt):
    """operand as PyCauset's documented compute dtype for a result of dtype pdt (float32 for half)"""
    arr = np.asarray(onp(v))
    b_ = 32 if bits(pdt) <= 32 else 64
    with np.errstate(all="ignore"):
        if arr.dtype.kind == "c": return arr.astype(np.complex64 if b_ == 32 else np.complex128)
        return arr.astype(np.float32 if b_ == 32 else np.float64)


def pick_ref(P, refs, pdt, **kw):
    """first reference that P matches; refs[0] when none does"""
    try:
        Pn = np.asarray(ex(P))
    except Exception:
        return refs[0], 0
    for i_, r_ in enumerate(refs):
        try:
            if np.shape(r_) != Pn.shape and np.size(r_) == Pn.size: r2_ = np.asarray(r_).reshape(Pn.shape)
            else: r2_ = r_
            if np.shape(r2_) == Pn.shape and cmp_float(Pn, r2_, pdt, **kw) is None: return r_, i_
        except Exception:
            pass
    return refs[0], 0


def absprod(A, B):
    with np.errstate(all="ignore"):
        fa = np.abs(np.asarray(A)).astype(np.float64); fb = np.abs(np.asarray(B)).astype(np.float64)
        fa = np.where(np.isnan(fa), np.inf, fa); fb = np.where(np.isnan(fb), np.inf, fb)
        # inf*0 = nan in matmul -> treat as inf
        r = np.asarray(fa @ fb)
        return np.where(np.isnan(r), np.inf, r)


def mm_operand(ctx, rows, vec_ok=True, dt=None):
    rng = ctx.rng
    if vec_ok and rng.random() < 0.3:
        return new_val(ctx, vec=True, n=rows, dt=dt)
    if rng.random() < 0.5:
        return new_val(ctx, shape=(rows, rows), dt=dt)
    c = pick_size(rng)
    if c > 70: c = int(rng.choice([1, 2, 3, 65]))
    return new_val(ctx, shape=(rows, c), cls="dense", dt=dt)


def op_matmul(ctx, pool):
    rng = ctx.rng
    a = pick(ctx, pool)
    op = str(rng.choice(["@"] * 8 + ["dot", "dot", "vecdot", "outer", "cross", "power", "power", "nparr", "self"]))
    name = "mm:" + op
    n = a.n
    if max(n.shape, default=0) > 1100: return      # a partner of this size would not fit in memory
    if n.size > 300 * 300: op = "@"
    if op == "power":
        if n.ndim != 2 or a.isvec: return
        k = int(rng.choice([0, 1, 2, 3, 4, 5, -1, -2, 7]))
        if n.shape[0] > 70: k = min(abs(k), 3)
        ctx.log("matrix_power(%s, %d)" % (a.d(), k))
        isint = is_int(a.dt)
        if n.shape[0] != n.shape[1]:
            P, pexc, N, nexc = call2(lambda: pc.matrix_power(a.p, k), lambda: np.linalg.matrix_power(n, k))
            exc_compare(ctx, name, P, pexc, N, nexc, [a]); return
        if isint and k >= 0:
            if n.shape[0] > 40: return
            E = np.array([[int(i == j) for j in range(n.shape[0])] for i in range(n.shape[0])], dtype=object).reshape(n.shape)
            o = to_obj(n)
            inter_over = False
            for _ in range(k):
                E = E @ o if E.size else E
                lo_, hi_ = int_range(E)
                inter_over |= lo_ < -2 ** 63 or hi_ >= 2 ** 63
            sq_ = o
            for _ in range(3):
                sq_ = sq_ @ sq_ if sq_.size else sq_
                lo_, hi_ = int_range(sq_)
                inter_over |= (lo_ < -2 ** 63 or hi_ >= 2 ** 63) and k >= 4
            try: P = pc.matrix_power(a.p, k); pexc = None
            except Exception as e: P = None; pexc = e
            lo, hi = int_range(E)
            if pexc is not None:
                if isinstance(pexc, OverflowError) and (lo < -2 ** 63 or hi >= 2 ** 63 or inter_over): ctx.doc("integer result past 64 bits raises OverflowError")
                else: ctx.fail("pc_raises", "%s|%s|int" % (name, excsig(pexc)), "%s: %s (k=%d, exact range [%d,%d])" % (type(pexc).__name__, pexc, k, lo, hi), [a.p])
                return
            if lo < -2 ** 63 or hi >= 2 ** 64:
                ctx.fail("no_overflow_error", name, "exact range [%d,%d]" % (lo, hi), [a.p]); return
            r = finish_result(ctx, name, P, None, [a], mode="intexact", E=E,
                              dtype_expect=lambda pdt, nn: ("same" if pdt == a.dt else "doc:integer power dtype by value bounds") if (is_int(pdt) and dtype_holds(pdt, lo, hi) and (bits(pdt) >= bits(a.dt) or k == 0)) else "flag")
        else:
            nref = n.astype(np.float64) if isint else n
            if a.dt == "float16": nref = n.astype(np.float32)
            P, pexc, N, nexc = call2(lambda: pc.matrix_power(a.p, k), lambda: np.linalg.matrix_power(nref, k))
            fin = np.all(np.isfinite(nref))
            if k < 0:
                # inverse: conditioning
                try:
                    c = np.linalg.cond(nref.astype(np.complex128)) if fin and n.size else 1.0
                except Exception: c = np.inf
                lim = 1e3 if fbits(a.dt) < 64 and not isint else 1e8
                if not fin or not np.isfinite(c) or c > lim:
                    ctx.dig("skip"); return
                if not exc_compare(ctx, name, P, pexc, N, nexc, [a]): return
                r = finish_result(ctx, name, P, N, [a], mode="float", tolmul=c ** abs(k) * 100, scale=np.abs(N).max() if N.size else None, dtype_expect="skip")
            else:
                if not exc_compare(ctx, name, P, pexc, N, nexc, [a]): return
                with np.errstate(all="ignore"):
                    sc = np.linalg.matrix_power(np.where(np.isfinite(nref), np.abs(nref), np.inf).astype(np.float64), k) if k > 0 else None
                    if sc is not None: sc = np.where(np.isnan(sc), np.inf, sc)
                if not fin:
                    ctx.dig("skip"); return
                r = finish_result(ctx, name, P, N, [a], mode="float", scale=sc, tolmul=8 * max(1, k), lenient=True,
                                  dtype_expect=lambda pdt, nn: "same" if (pdt == a.dt or (isint and pdt == "float64")) else "flag")
        check_inputs_unchanged(ctx, name, [a])
        put(ctx, pool, a, r)
        return
    if op == "cross":
        dt2 = rng.choice(DTYPES)
        x = new_val(ctx, vec=True, n=3); y = new_val(ctx, vec=True, n=3, dt=dt2)
        ctx.log("cross(%s, %s)" % (x.d(), y.d()))
        if is_int(x.dt) and is_int(y.dt):
            ox, oy = to_obj(x.n.reshape(-1)), to_obj(y.n.reshape(-1))
            E = np.array([ox[1] * oy[2] - ox[2] * oy[1], ox[2] * oy[0] - ox[0] * oy[2], ox[0] * oy[1] - ox[1] * oy[0]], dtype=object)
            try: P = pc.cross(x.p, y.p)
            except Exception as e:
                lo, hi = int_range(E)
                if isinstance(e, OverflowError) and (lo < -2 ** 63 or hi >= 2 ** 63): ctx.doc("integer result past 64 bits raises OverflowError")
                elif x.dt == "bool" and y.dt == "bool": ctx.doc("cross of two bool vectors raises")
                else: ctx.fail("pc_raises", "%s|%s|int" % (name, excsig(e)), str(e), [x.p, y.p])
                return
            finish_result(ctx, name, P, None, [x, y], mode="intexact", E=E, dtype_expect="skip",
                          allow_shape=lambda ps, ns: sorted(d for d in ps if d != 1) == sorted(d for d in ns if d != 1))
        else:
            P, pexc, N, nexc = call2(lambda: pc.cross(x.p, y.p), lambda: np.cross(x.n.reshape(-1), y.n.reshape(-1)))
            if exc_compare(ctx, name, P, pexc, N, nexc, [x, y]):
                with np.errstate(all="ignore"):
                    fin = np.all(np.isfinite(x.n.astype(np.complex128))) and np.all(np.isfinite(y.n.astype(np.complex128)))
                    sc = np.abs(x.n).astype(np.float64).max() * np.abs(y.n).astype(np.float64).max() if fin else None
                if fin:
                    finish_result(ctx, name, P, N, [x, y], mode="float", scale=sc, tolmul=4, lenient=True, dtype_expect="skip",
                                  allow_shape=lambda ps, ns: sorted(d for d in ps if d != 1) == sorted(d for d in ns if d != 1))
        return
    if op in ("outer", "vecdot"):
        x = pick(ctx, pool, lambda v: v.isvec) or new_val(ctx, vec=True)
        y = new_val(ctx, vec=True, n=(x.n.size if (op == "vecdot" or rng.random() < 0.5) else None))
        if x.n.size > 300 or y.n.size > 300: return
        ctx.log("%s(%s, %s)" % (op, x.d(), y.d()))
        xn, yn = x.n.reshape(-1), y.n.reshape(-1)
        isint = is_int(x.dt) and is_int(y.dt)
        if op == "outer":
            f_pc = lambda: pc.outer(x.p, y.p)
            f_np = lambda: np.outer(xn, yn)
            Ef = lambda: np.outer(to_obj(xn), to_obj(yn)).reshape(xn.size, yn.size)
        else:
            f_pc = lambda: pc.vecdot(x.p, y.p)
            f_np = lambda: np.vecdot(xn, yn)
            Ef = lambda: np.asarray(sum((int(u) * int(v) for u, v in zip(xn, yn)), 0), dtype=object)
        P, pexc, N, nexc = call2(f_pc, f_np)
        if isint:
            E = Ef(); lo, hi = int_range(E)
            if pexc is not None:
                if isinstance(pexc, OverflowError) and (lo < -2 ** 63 or hi >= 2 ** 63): ctx.doc("integer result past 64 bits raises OverflowError")
                elif isinstance(pexc, ValueError) and "uint64" in (x.dt, y.dt): ctx.doc("uint64 @ signed product needs both operands in one type (ValueError)")
                else: ctx.fail("pc_raises", "%s|%s|int" % (name, excsig(pexc)), str(pexc), [x.p, y.p])
                return
            r = finish_result(ctx, name, P, None, [x, y], mode="intexact", E=E, dtype_expect="skip")
        else:
            if not exc_compare(ctx, name, P, pexc, N, nexc, [x, y]): return
            with np.errstate(all="ignore"):
                sc = np.outer(np.abs(xn), np.abs(yn)).astype(np.float64) if op == "outer" else np.abs(xn).astype(np.float64) @ np.abs(yn).astype(np.float64)
                sc = np.where(np.isnan(sc), np.inf, sc)
                ok = np.all(np.isfinite(sc))
            if op == "vecdot" and not ok: ctx.dig("skip"); return
            r = finish_result(ctx, name, P, N, [x, y], mode="float", scale=sc, tolmul=8, lenient=True, dtype_expect="skip")
        check_inputs_unchanged(ctx, name, [x, y])
        put(ctx, pool, None, r)
        return
    # general product
    an = a.n
    if op == "self":
        b = a
        if an.ndim == 2 and an.shape[0] != an.shape[1]:
            b = Val(a.p.T) if not a.isvec else a
    else:
        inner = an.shape[-1] if an.ndim == 2 else an.shape[0]
        if a.isvec and an.ndim == 1:
            # column vector on the left: v@v, v@M (numpy treats as row), v @ v.T (outer)
            r = rng.random()
            if r < 0.4: b = new_val(ctx, vec=True, n=inner)
            else: b = mm_operand(ctx, inner, vec_ok=False)
        else:
            b = mm_operand(ctx, inner)
        if op == "nparr":
            b = b.n if rng.random() < 0.7 else Val(b.p)
    left = rng.random() < 0.75 or op == "self"
    x, y = (a, b) if left else (b, a)
    if not left:
        # need shapes compatible the other way: regenerate partner for left side
        rows = an.shape[0]
        if a.isvec and an.ndim == 1:
            x = new_val(ctx, shape=(pick_size(rng) % 8, rows), cls="dense") if rng.random() < 0.6 else new_val(ctx, vec=True, n=rows)
        else:
            if rng.random() < 0.5: x = new_val(ctx, shape=(rows, rows))
            else:
                x = new_val(ctx, shape=(int(rng.choice([1, 2, 3, 5])), rows), cls="dense")
        if op == "nparr": x = x.n
        y = a
    xn, yn = onp(x), onp(y)
    if np.size(xn) * np.size(yn) > 3e7 and (np.ndim(xn) == 1 or np.ndim(yn) == 1 or (isinstance(x, Val) and x.isvec) or (isinstance(y, Val) and y.isvec)):
        return
    if np.size(xn) > 70000 and np.size(yn) > 70000 and (is_int(odt(x)) or is_int(odt(y))) and min(np.shape(xn) + np.shape(yn)) > 300:
        return
    form = str(rng.choice(["@", "@", "@", "matmul", "dot", "mdot"])) if op != "dot" else "dot"
    ctx.log("%s  %s @ %s [%s]" % (name, desc_obj(opc(x)), desc_obj(opc(y)), form))
    xp, yp = opc(x), opc(y)
    if form == "@": f_pc = lambda: xp @ yp
    elif form == "matmul": f_pc = lambda: pc.matmul(xp, yp)
    elif form == "dot": f_pc = lambda: pc.dot(xp, yp)
    else:
        f_pc = (lambda: xp.dot(yp)) if isinstance(xp, pc.MatrixBase) else (lambda: xp @ yp)
    xv = isinstance(x, Val) and x.isvec; yv = isinstance(y, Val) and y.isvec
    orient_doc = None
    # vector conventions (documented in the Vector Guide)
    rx, ry = xn, yn
    if xv and yv and xn.ndim == 1 and yn.ndim == 2:
        f_np = lambda a_=None: np.outer(xn, yn.reshape(-1)); orient_doc = "column @ row is the outer product"
        Eop = lambda: np.outer(to_obj(xn), to_obj(yn.reshape(-1))).reshape(xn.size, yn.size)
        scf = lambda: np.outer(np.abs(xn).astype(np.float64), np.abs(yn.reshape(-1)).astype(np.float64))
    elif xv and yv and xn.ndim == 2 and yn.ndim == 1:
        rx = xn.reshape(-1)
        f_np = lambda: np.dot(rx, yn); orient_doc = "row @ column is a scalar"
        Eop = lambda: np.asarray(iexact("@", rx, yn), dtype=object)
        scf = lambda: absprod(rx, yn)
    elif xv and yv and xn.ndim == 2 and yn.ndim == 2:
        f_np = lambda: xn @ yn
        Eop = lambda: iexact("@", xn, yn)
        scf = lambda: absprod(xn, yn)
    else:
        f_np = lambda: xn @ yn
        Eop = lambda: iexact("@", xn, yn)
        scf = lambda: absprod(xn, yn)
    if form == "dot" and xv and yv and xn.size == yn.size:
        fx, fy = xn.reshape(-1), yn.reshape(-1)
        f_np = lambda: np.dot(fx, fy); orient_doc = None
        Eop = lambda: np.asarray(iexact("@", fx, fy), dtype=object)
        scf = lambda: absprod(fx, fy)
    P, pexc, N, nexc = call2(f_pc, f_np)
    vals = [x, y]
    dx, dy = odt(x), odt(y)
    isint = is_int(dx) and is_int(dy)
    sameflat = lambda ps, ns: sorted(d for d in ps if d != 1) == sorted(d for d in ns if d != 1)
    # optional: mutate an operand before the (possibly lazy) product is read
    mutated = False
    if pexc is None and nexc is None and isinstance(P, pc.MatrixBase) and rng.random() < 0.3:
        src = x if isinstance(x, Val) else y
        if isinstance(src, Val) and isinstance(src.p, pc.DenseMatrix) and src.n.size and y is not x:
            i, j = int(rng.integers(0, src.n.shape[0])), int(rng.integers(0, src.n.shape[1]))
            newv = {"b": True, "i": 1, "u": 1, "f": 2.5, "c": 2.5}[kind(src.dt)]
            try:
                src.p[i, j] = newv
                src.n = ex(src.p)
                ctx.log("   (operand %s[%d,%d] = %r written before the product is read)" % (src.d(), i, j, newv))
                mutated = True
            except Exception as e:
                ctx.fail("pc_raises", "setitem_before_read|" + excsig(e), str(e), [src.p])
    if isint:
        if nexc is not None and pexc is not None:
            ctx.dig("exc"); return
        if nexc is not None and pexc is None and (xv or yv) and any(isinstance(q, Val) and q.isvec and q.n.ndim == 2 for q in (x, y)):
            ctx.fail("np_raises", "mm|row-vector orientation ignored", "NumPy (on the exported shapes %s @ %s) raises; PyCauset returned %s" % (np.shape(xn), np.shape(yn), desc_obj(P) if hasattr(P, "shape") else repr(P)), [xp, yp]); return
        if nexc is not None and not isinstance(nexc, (TypeError,)) and not (xv and yv):
            exc_compare(ctx, name, P, pexc, N, nexc, vals); return
        try:
            E = Eop()
        except Exception as e:
            if pexc is None:
                ctx.fail("np_raises", "%s|%s" % (name, excsig(e)), "reference raised %s ; pc returned" % e, [xp, yp])
            return
        lo, hi = int_range(E)
        if pexc is not None:
            if isinstance(pexc, OverflowError) and (lo < -2 ** 63 or hi >= 2 ** 63): ctx.doc("integer result past 64 bits raises OverflowError")
            elif isinstance(pexc, ValueError) and "uint64" in (dx, dy) and (kind(dx) == "i" or kind(dy) == "i"): ctx.doc("uint64 @ signed product needs both operands in one type (ValueError)")
            elif isinstance(pexc, ValueError) and any(isinstance(q, Val) and q.isvec and q.n.ndim == 2 for q in (x, y)):
                ctx.fail("pc_raises", "mm|row-vector orientation ignored", "%s ; NumPy on exported shapes %s @ %s succeeds" % (pexc, np.shape(xn), np.shape(yn)), [xp, yp])
            else: ctx.fail("pc_raises", "%s|%s|int" % (name, excsig(pexc)), "%s: %s ; exact range [%d,%d]" % (type(pexc).__name__, str(pexc)[:300], lo, hi), [xp, yp])
            return
        if lo < -2 ** 63 or hi >= 2 ** 64 or (lo < 0 and hi >= 2 ** 63):
            ctx.fail("no_overflow_error", name, "exact range [%d,%d]; pc returned %s" % (lo, hi, desc_obj(P)), [xp, yp]); return
        nname = np_name(N.dtype) if nexc is None else None

        def dexp(pdt, _):
            if not is_int(pdt) or not dtype_holds(pdt, lo, hi): return "flag"
            if dx == "bool" and dy == "bool": return "doc:bool @ bool counts (int32, or by size for causal matrices)" if pdt != "bool" else "flag"
            if pdt == nname: return "same"
            if nname is not None and kind(nname) == "f": return "doc:uint64 with signed integer computed exactly (NumPy float64)"
            if nname is None or bits(pdt) > bits(nname) or kind(pdt) != kind(nname):
                return "doc:integer product widened by value bounds"
            return "flag"
        r = finish_result(ctx, name, P, None, vals, mode="intexact", E=E, dtype_expect=dexp, allow_shape=sameflat)
    else:
        if nexc is not None and pexc is None and any(isinstance(q, Val) and q.isvec and q.n.ndim == 2 for q in (x, y)):
            ctx.fail("np_raises", "mm|row-vector orientation ignored", "NumPy (on the exported shapes %s @ %s) raises; PyCauset returned %s" % (np.shape(xn), np.shape(yn), desc_obj(P) if hasattr(P, "shape") else repr(P)), [xp, yp]); return
        if pexc is not None and nexc is None and isinstance(pexc, ValueError) and any(isinstance(q, Val) and q.isvec and q.n.ndim == 2 for q in (x, y)):
            ctx.fail("pc_raises", "mm|row-vector orientation ignored", "%s ; NumPy on exported shapes %s @ %s succeeds" % (pexc, np.shape(xn), np.shape(yn)), [xp, yp]); return
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals):
            check_inputs_unchanged(ctx, name, vals); return
        if orient_doc: ctx.doc("Vector Guide: " + orient_doc)
        if isinstance(P, (pc.MatrixBase, pc.VectorBase)) and kind(P.dtype) in "fc" and isinstance(N, np.ndarray) and N.dtype.kind in "fc" and bits(P.dtype) < N.dtype.itemsize * (4 if N.dtype.kind == "c" else 8):
            # documented under-promotion: the product is computed in the narrower dtype
            try:
                cx, cy = cast_compute(xn, str(P.dtype)), cast_compute(yn, str(P.dtype))
                with np.errstate(all="ignore"):
                    if xv and yv and xn.ndim == 1 and yn.ndim == 2: N = np.outer(cx, cy.reshape(-1)); scf = lambda: np.outer(np.abs(cx).astype(np.float64), np.abs(cy.reshape(-1)).astype(np.float64))
                    elif N.ndim == 0: N = np.dot(cx.reshape(-1), cy.reshape(-1)); scf = lambda: absprod(cx.reshape(-1), cy.reshape(-1))
                    else: N = cx @ cy; scf = lambda: absprod(cx, cy)
            except Exception:
                pass
        with np.errstate(all="ignore"):
            sc = scf()
        wx = weak_dt(x, dy); wy = weak_dt(y, dx)
        pred = float_rule([wx, wy])

        def dexp(pdt, nname):
            if pdt == nname: return "same"
            if pdt == pred: return "doc:float under-promotion / documented promotion rule (pc %s, NumPy %s)" % (pdt, nname)
            return "flag"
        # compare only where every contributing term is finite
        Pn = None
        if isinstance(P, (pc.MatrixBase, pc.VectorBase)) or np.isscalar(P):
            r = None
            if np.all(np.isfinite(sc)):
                r = finish_result(ctx, name, P, N, vals, mode="float", scale=sc, tolmul=8, lenient=True, dtype_expect=dexp, allow_shape=sameflat)
            else:
                # partial compare on finite-term positions
                try:
                    Pn = np.asarray(ex(P)); ctx.dig(Pn)
                    Nn = np.asarray(N)
                    if Pn.size == Nn.size:
                        Pn = Pn.reshape(Nn.shape); scr = np.asarray(sc).reshape(Nn.shape); fin = np.isfinite(scr)
                        m = cmp_float(np.where(fin, Pn, 0), np.where(fin, Nn, 0), str(P.dtype) if hasattr(P, "dtype") else "float64", scale=np.where(fin, scr, 0), tolmul=8, lenient=True)
                        if m is not None:
                            ctx.fail("value", name + "|nonfinite-inputs", "finite-term positions differ: %d; first %s pc=%s np=%s" % (m["nbad"], m["idx"], m["pc"], m["np"]), [xp, yp])
                    else:
                        ctx.fail("shape", name, "size pc=%s np=%s" % (Pn.shape, Nn.shape), [xp, yp])
                    r = Val(P) if isinstance(P, (pc.MatrixBase, pc.VectorBase)) else None
                except Exception as e:
                    ctx.fail("export_exc", name, "%s: %s" % (type(e).__name__, e), [xp, yp])
        else:
            ctx.fail("type", name, "unexpected result type %s" % type(P).__name__, [xp, yp]); r = None
    if not mutated:
        check_inputs_unchanged(ctx, name, vals)
    put(ctx, pool, a, r)


def rand_axis_key(rng, n, allow_adv=True):
    r = rng.random()
    if r < 0.2 and n > 0:
        return int(rng.integers(-n, n)), "int"
    if r < 0.6:
        def rb():
            return None if rng.random() < 0.4 else int(rng.integers(-n - 2, n + 3))
        step = rng.choice([None, 1, 1, 2, -1, -2, 3])
        step = None if step is None else int(step)
        return slice(rb(), rb(), step), "slice"
    if r < 0.7:
        return slice(None), "slice"
    if not allow_adv:
        return slice(None), "slice"
    if r < 0.85:
        k = int(rng.integers(0, 5))
        idx = [int(i) for i in rng.integers(-n, n, size=k)] if n > 0 else []
        return (np.array(idx, dtype=np.int64) if rng.random() < 0.5 else idx), "arr"
    mask = rng.random(n) < 0.5
    return (mask if rng.random() < 0.6 else [bool(b) for b in mask]), "mask"


def key_str(k):
    if isinstance(k, tuple): return "(" + ", ".join(key_str(x) for x in k) + ")"
    if isinstance(k, np.ndarray): return "np.array(%s, dtype=%s)" % (k.tolist(), "bool" if k.dtype == bool else "np.int64")
    return repr(k)


def op_index(ctx, pool):
    rng = ctx.rng
    a = pick(ctx, pool)
    n = a.n
    if a.isvec and n.ndim == 2:
        return
    setit = rng.random() < 0.45
    kinds = []
    if n.ndim == 1:
        k, kk = rand_axis_key(rng, n.shape[0]); key = k; kinds = [kk]
        if rng.random() < 0.05: key = Ellipsis; kinds = ["ell"]
    else:
        r = rng.random()
        if r < 0.15:
            key, kk = rand_axis_key(rng, n.shape[0]); kinds = [kk, "rowonly"]
        elif r < 0.22 and n.size:
            key = rng.random(n.shape) < 0.4; kinds = ["mask2d"]
            if rng.random() < 0.5:
                thr = n.flat[int(rng.integers(0, n.size))]
                try:
                    with np.errstate(all="ignore"):
                        key = a.p > thr.item(); kinds = ["pcmask2d"]
                        ctx.log("mask = (%s > %r)" % (a.d(), thr.item()))
                except Exception:
                    key = rng.random(n.shape) < 0.4
        elif r < 0.27:
            key = (Ellipsis, rand_axis_key(rng, n.shape[1])[0]); kinds = ["ell"]
        else:
            k0, t0 = rand_axis_key(rng, n.shape[0]); k1, t1 = rand_axis_key(rng, n.shape[1])
            key = (k0, k1); kinds = [t0, t1]
    nkey = key
    if isinstance(key, (pc.MatrixBase, pc.VectorBase)):
        nkey = ex(key)
    ks = key_str(nkey)
    if not setit:
        name = "getitem|" + "+".join(sorted(set(kinds)))
        ctx.log("getitem %s[%s]" % (a.d(), ks))
        P, pexc, N, nexc = call2(lambda: a.p[key], lambda: n[nkey])
        if exc_compare(ctx, name, P, pexc, N, nexc, [a]):
            N2 = N.copy() if isinstance(N, np.ndarray) else N
            r = finish_result(ctx, name, P, N2, [a], mode="exact", dtype_expect=lambda pdt, nn: "same" if pdt == a.dt else "flag")
            if r is not None and r.is_pc and r.n.size and a.n.size and rng.random() < 0.5 and isinstance(a.p, (pc.DenseMatrix, pc.DenseVector)):
                # independence: write to the source, the earlier result must not change
                before = r.n.copy()
                try:
                    idx = tuple(int(rng.integers(0, s)) for s in a.n.shape)
                    newv = {"b": not bool(a.n[idx]), "i": 1 if a.n[idx] != 1 else 0, "u": 1 if a.n[idx] != 1 else 0, "f": 2.5, "c": 2.5}[kind(a.dt)]
                    a.p[idx if len(idx) > 1 else idx[0]] = newv
                    exp = a.n.copy(); exp[idx] = newv
                    now = ex(a.p)
                    ctx.log("   (source %s%s = %r written after the read)" % (a.d(), idx, newv))
                    if not np.array_equal(now, exp, equal_nan=True):
                        ctx.fail("value", "setitem_scalar_after_view", "scalar write gave wrong array: idx=%s value=%r\nexp=%r\ngot=%r" % (idx, newv, exp, now), [a.p])
                    a.n = now
                    after = ex(r.p)
                    if not np.array_equal(before, after, equal_nan=True):
                        ctx.fail("alias", name, "result of getitem changed when its source was written afterwards", [a.p, r.p])
                except Exception as e:
                    ctx.fail("pc_raises", "setitem_after_getitem|" + excsig(e), "%s: %s" % (type(e).__name__, e), [a.p])
            put(ctx, pool, None, r)
        check_inputs_unchanged(ctx, name, [a])
        return
    # ---- setitem
    name = "setitem|" + "+".join(sorted(set(kinds)))
    try:
        target_shape = n[nkey].shape if isinstance(n[nkey], np.ndarray) else ()
    except Exception as e:
        # numpy rejects the key: pc must too
        try:
            a.p[key] = 0
        except Exception:
            return
        now = ex(a.p)
        ctx.fail("np_raises", "%s|%s" % (name, excsig(e)), "NumPy rejects key %s (%s) but PyCauset accepted the assignment" % (ks, e), [a.p])
        a.n = now
        return
    structured = a.structured()
    dt = a.dt
    vkind = str(rng.choice(["scalar", "scalar", "array", "array", "bcast", "list", "pcobj"]))
    flavor = rng.choice(["small", "normal", "extreme"])
    if vkind == "scalar" or target_shape == ():
        val = gen_values(rng, dt, (1,), flavor)[0]
        if dt == "complex_float16": val = round_half_complex(np.array([val]))[0]
        val_np = val; val_pc = val.item() if rng.random() < 0.7 else val
        vs = repr(val_pc)
    else:
        sdt = dt if rng.random() < 0.7 else rng.choice(DTYPES)
        # only safe casts
        if not (sdt == dt or (kind(dt) == "c") or (kind(dt) == "f" and kind(sdt) in "biuf") or (is_int(dt) and is_int(sdt) and False)):
            sdt = dt
        shp = target_shape
        if vkind == "bcast" and len(target_shape) == 2:
            shp = (1, target_shape[1]) if rng.random() < 0.5 else (target_shape[1],)
        val_np = gen_values(rng, sdt, shp, flavor)
        if dt == "complex_float16": val_np = round_half_complex(val_np)
        if sdt != dt and bits(sdt) > bits(dt) and kind(dt) in "fc":
            pass
        if vkind == "list" and val_np.size: val_pc = val_np.tolist()
        elif vkind == "pcobj" and val_np.ndim in (1, 2) and sdt != "complex_float16" and dt != "complex_float16":
            val_pc = pc.matrix(val_np) if val_np.ndim == 2 else pc.vector(val_np)
        else: val_pc = val_np
        vs = "%s %s%s" % (vkind, val_np.dtype, val_np.shape)
    ctx.log("setitem %s[%s] = %s" % (a.d(), ks, vs))
    exp = n.copy()
    nexc = None
    try:
        with np.errstate(all="ignore"):
            if dt == "complex_float16":
                exp[nkey] = val_np; exp = round_half_complex(exp)
            else:
                exp[nkey] = val_np
    except Exception as e:
        nexc = e
    # the old object identity: views of it must not change
    other = None
    if rng.random() < 0.4 and not structured:
        try:
            other = Val(a.p.T if rng.random() < 0.5 else a.p[...] if a.isvec else a.p[:, :])
        except Exception:
            other = None
    pexc = None
    try:
        a.p[key] = val_pc
    except Exception as e:
        pexc = e
    try:
        now = ex(a.p)
    except Exception as e:
        ctx.fail("export_exc", name, "after setitem: %s" % e, [a.p]); return
    if structured or (a.is_pc and a.p.scalar != 1 and False):
        # structured classes: writes outside the structure raise; mirrored writes -- only check consistency
        if pexc is not None:
            if not np.array_equal(now, n, equal_nan=True):
                dm = cmp_exact(now, n)
                ctx.fail("value", "setitem|structured_failed_write_changed", "assignment raised %s (%s) but the matrix changed: %d elements, first %s before=%s after=%s" % (type(pexc).__name__, pexc, dm["nbad"], dm["idx"], dm["np"], dm["pc"]), [a.p])
            ctx.dig("exc")
        else:
            ctx.dig(now)
            # the written positions must hold the value when numpy semantic applies and target is elementwise single
            if nexc is None and target_shape == () :
                idx = nkey
                got = now[idx]
                if not (got == exp[idx] or (got != got and exp[idx] != exp[idx])):
                    ctx.fail("value", name + "|structured_scalar", "wrote %r at %s read back %r" % (val_np, ks, got), [a.p])
        a.n = now
        return
    if pexc is not None and nexc is not None:
        if not np.array_equal(now, n, equal_nan=True):
            ctx.fail("value", name + "|failed_write_changed", "assignment raised %s but the object changed" % type(pexc).__name__, [a.p])
        a.n = now; return
    if pexc is not None:
        nm = "setitem|half-precision ndarray RHS" if "NumPy type info missing" in str(pexc) else name
        ctx.fail("pc_raises", "%s|%s" % (nm, excsig(pexc)), "%s: %s ; numpy accepts (key %s value %s)" % (type(pexc).__name__, str(pexc)[:300], "+".join(kinds), vs), [a.p])
        a.n = now; return
    if nexc is not None:
        ctx.fail("np_raises", "%s|%s" % (name, excsig(nexc)), "numpy: %s ; pc accepted (value %s)" % (str(nexc)[:200], vs), [a.p])
        a.n = now; return
    ctx.dig(now)
    m = cmp_exact(now, exp) if kind(dt) not in "fc" or True else None
    if m is not None and kind(dt) in "fc":
        m = cmp_float(now, exp, dt)
    if m is not None:
        ctx.fail("value", name, "after assignment %d elements differ; first %s pc=%s numpy=%s ; value %s" % (m["nbad"], m["idx"], m["pc"], m["np"], vs), [a.p])
    if str(a.p.dtype) != dt:
        ctx.fail("dtype", name + "|changed", "dtype changed by setitem %s -> %s" % (dt, a.p.dtype), [a.p])
    a.n = now
    if other is not None:
        o2 = ex(other.p)
        if not np.array_equal(o2, other.n, equal_nan=True):
            ctx.fail("alias", name, "a view taken before the write changed with it (views are documented as values)", [a.p, other.p])


def op_roundtrip(ctx, pool):
    rng = ctx.rng
    a = pick(ctx, pool)
    op = str(rng.choice(["save", "save", "npy", "pickle", "numpy", "numpy_dtype", "list", "asarray", "npz", "iter"]))
    name = "rt:" + op
    n = a.n; p = a.p
    ctx.log("%s %s" % (name, a.d()))
    path = os.path.join(ctx.tmpdir, "rt_%d" % os.getpid())
    keepcls = True
    try:
        if op == "save":
            f = path + ".pycauset"
            if rng.random() < 0.5: pc.save(p, f)
            else: p.save(f)
            q = pc.load(f)
        elif op == "npy":
            f = path + ".npy"; pc.save_npy(p, f)
            arr = np.load(f)
            if arr.shape != n.shape or arr.dtype != n.dtype or not np.array_equal(arr, n, equal_nan=True):
                ctx.fail("value", name + "|file", "save_npy file content differs", [p])
            q = pc.load_npy(f); keepcls = False
        elif op == "npz":
            f = path + ".npz"; pc.save_npz(p, f)
            q = pc.load_npz(f); keepcls = False
        elif op == "pickle":
            q = pickle.loads(pickle.dumps(p))
        elif op == "numpy":
            arr = np.array(p) if rng.random() < 0.5 else pc.to_numpy(p)
            q = pc.matrix(arr, dtype=a.dt) if arr.ndim == 2 and not a.isvec else pc.vector(arr.reshape(-1), dtype=a.dt); keepcls = False
            if a.isvec and n.ndim == 2: q = q.T
        elif op == "numpy_dtype":
            tgt = rng.choice([np.float64, np.complex128, np.float32, np.int64])
            if kind(a.dt) == "c" and tgt != np.complex128: return
            if kind(a.dt) == "f" and tgt == np.int64: return
            form = rng.random() < 0.5
            P, pexc, N, nexc = call2((lambda: np.array(p, dtype=tgt)) if form else (lambda: pc.to_numpy(p, dtype=tgt)), lambda: n.astype(tgt))
            if exc_compare(ctx, name, P, pexc, N, nexc, [a]):
                if not isinstance(P, np.ndarray) or P.dtype != N.dtype or P.shape != N.shape or not np.array_equal(P, N, equal_nan=True):
                    ctx.fail("value", name, "np.array(p, dtype=%s) differs: %r vs %r" % (tgt.__name__, P, N), [p])
            return
        elif op == "list":
            if n.size > 4000 or a.dt == "complex_float16": return
            L = p.tolist()
            q = (pc.matrix(L, dtype=a.dt) if n.ndim == 2 and not a.isvec else pc.vector(L if n.ndim == 1 else L[0] if L and isinstance(L[0], list) else L, dtype=a.dt)); keepcls = False
            if a.isvec and n.ndim == 2: q = q.T
            if n.size == 0: return
        elif op == "asarray":
            q = pc.asarray(p)
            if q is not p:
                ctx.fail("value", name, "pc.asarray(pc object) is documented to pass through unchanged", [p])
        else:
            if n.size > 4000 or (a.isvec and n.ndim == 2): return
            rows = list(p)
            exp = list(n)
            if len(rows) != len(exp):
                ctx.fail("value", name, "iteration length %d vs %d" % (len(rows), len(exp)), [p]); return
            for rr, ee in zip(rows, exp):
                ra = np.asarray(ex(rr))
                if ra.shape != np.shape(ee) or not np.array_equal(ra, ee, equal_nan=True):
                    ctx.fail("value", name, "iteration row differs: %r vs %r" % (ra, ee), [p]); break
            return
    except Exception as e:
        ctx.fail("pc_raises", "%s|%s" % (name, excsig(e)), "%s: %s" % (type(e).__name__, str(e)[:300]), [p])
        return
    qn = ex(q)
    ctx.dig(qn)
    if qn.shape != n.shape or not np.array_equal(qn, n, equal_nan=True):
        ctx.fail("value", name, "round trip changed values/shape: before %s %r after %s %r" % (n.shape, n if n.size < 30 else "...", qn.shape, qn if qn.size < 30 else "..."), [p, q])
    elif str(q.dtype) != a.dt:
        if op in ("npy", "npz") and a.dt == "complex_float16": ctx.doc("complex_float16 exports as complex64")
        else: ctx.fail("dtype", name + "|pc=%s|np=%s" % (q.dtype, a.dt), "round trip changed dtype %s -> %s" % (a.dt, q.dtype), [p, q])
    elif keepcls and type(q) is not type(p):
        ctx.fail("class", "%s|%s->%s" % (name, type(p).__name__, type(q).__name__), "round trip changed class", [p, q])
    check_inputs_unchanged(ctx, name, [a])
    qv = Val(q)
    independence(ctx, name, a, qv)
    if op in ("save", "npy", "npz") and rng.random() < 0.5:
        # the file must still hold the original after the loaded object was written
        try:
            q2 = ex(pc.load(f) if op == "save" else pc.load_npy(f) if op == "npy" else pc.load_npz(f))
            if not np.array_equal(q2, n, equal_nan=True):
                ctx.fail("alias", name + "|file", "the saved file changed after the loaded object (or the source) was written", [p])
        except Exception as e:
            ctx.fail("pc_raises", name + "|reload|" + excsig(e), str(e), [p])
    if keepcls or op in ("numpy",):
        put(ctx, pool, a, qv)


# ---------------------------------------------------------------- linear algebra
def lin_matrix(ctx, pool):
    """a square (or rectangular) operand for linalg: from the pool, or a purpose-built one"""
    rng = ctx.rng
    r = rng.random()
    if r < 0.3:
        v = pick(ctx, pool, lambda v: not v.isvec and v.n.ndim == 2 and v.n.shape[0] <= 130)
        if v is not None: return v, "pool"
    n = int(rng.choice([0, 1, 2, 2, 3, 3, 4, 5, 6, 8, 17, 33, 64, 65]))
    dt = str(rng.choice(["float64"] * 5 + ["float32"] * 2 + ["complex_float64"] * 2 + ["complex_float32", "float16", "complex_float16", "int8", "int32", "int64", "uint8", "bool", "uint64", "int16"]))
    flavor = str(rng.choice(["general"] * 4 + ["pivot"] * 2 + ["singular"] * 2 + ["near", "spd", "spd", "sym", "perm", "rect", "rect", "tri", "class"]))
    k = kind(dt)
    nd = NPD[dt]
    if flavor == "class":
        v = new_val(ctx, square=True, flavor=rng.choice(["small", "normal"]))
        return v, "class"
    if flavor == "rect":
        m = int(rng.choice([1, 2, 3, 5, 9]))
        a = gen_values(rng, dt, (n, m), "small" if k in "biu" else "normal")
    elif k in "biu":
        a = gen_values(rng, dt, (n, n), "small")
        if flavor == "singular" and n > 1: a[-1] = a[0]
        if flavor == "pivot" and n > 1: a[0, 0] = 0
        if flavor in ("spd", "sym"): a = (np.triu(a) + np.triu(a, 1).T).astype(nd)
        if flavor == "perm": a = np.eye(n)[rng.permutation(n)].astype(nd)
        if flavor == "tri": a = np.triu(a)
    else:
        a = rng.standard_normal((n, n))
        if k == "c": a = a + 1j * rng.standard_normal((n, n))
        if flavor == "pivot" and n > 1:
            a[0, 0] = 0
            if n > 2: a[1, 1] = 0; a[1, 0] = 0
        elif flavor == "singular" and n > 1:
            a[-1] = a[0] * 2
            if rng.random() < 0.3: a[:, 0] = 0
            if rng.random() < 0.2: a[:] = 0
        elif flavor == "near" and n > 1:
            a[-1] = a[0] + 10.0 ** -int(rng.integers(3, 15)) * rng.standard_normal(n)
        elif flavor == "spd":
            a = a @ a.conj().T + n * np.eye(n)
            if rng.random() < 0.15 and n: a[0, 0] = -1
        elif flavor == "sym":
            a = a + a.conj().T
        elif flavor == "perm":
            a = np.eye(n)[rng.permutation(n)] * (rng.integers(1, 4, size=n))
        elif flavor == "tri":
            a = np.triu(a)
        a = a.astype(nd)
        if dt == "float16": a = a.astype(np.float16)
        if dt == "complex_float16": a = round_half_complex(a)
    p = pc.matrix(a, dtype=dt)
    if flavor in ("sym", "spd") and a.shape[0] == a.shape[1] and rng.random() < 0.5:
        try:
            if k == "c": p = pc.hermitian(a) if dt != "complex_float16" else p
            else: p = pc.symmetric(a) if dt not in ("complex_float16",) else p
        except Exception as e:
            ctx.fail("pc_raises", "ctor_sym|" + excsig(e), "%s: %s for exactly symmetric input dtype %s" % (type(e).__name__, e, dt), [a])
    if flavor == "tri" and rng.random() < 0.6 and a.shape[0]:
        t = pc.TriangularMatrix(a.shape[0], dtype=dt, has_diagonal=True); t[:, :] = a; p = t
    if rng.random() < 0.2:
        p, vw = apply_view(rng, p)
    v = Val(p)
    ctx.log("lin operand %s (%s)" % (v.d(), flavor))
    return v, flavor


def lapack_ref(a_dt, n):
    """numpy array to hand to numpy.linalg for an operand of pc dtype a_dt"""
    if a_dt == "float16": return n.astype(np.float32)
    return n


def lapack_dt(dt):
    if is_int(dt): return "float64"
    if dt in ("float16", "float32"): return "float32"
    if dt in ("complex_float16", "complex_float32"): return "complex_float32"
    return dt


def op_linalg(ctx, pool):
    rng = ctx.rng
    a, flavor = lin_matrix(ctx, pool)
    op = str(rng.choice(["solve", "solve", "inv", "inv", "det", "slogdet", "eigh", "eigvalsh", "svd", "svd", "qr", "qr", "cholesky", "lstsq", "pinv",
                         "lu", "rank", "cond", "eig", "eigvals", "svdvals", "solve_tri", "det", "inv_cache"]))
    name = "la:" + op
    n = a.n; p = a.p
    if n.ndim != 2 or a.isvec: return
    nref = lapack_ref(a.dt, n)
    ld = lapack_dt(a.dt)
    eps = 1.2e-7 if bits(ld) == 32 else 2.2e-16
    with np.errstate(all="ignore"):
        fin = bool(np.all(np.isfinite(nref.astype(np.complex128))))
        amax = float(np.abs(nref.astype(np.complex128)).max()) if n.size else 0.0
    sane = fin and (amax < (1e12 if bits(ld) == 32 else 1e100)) and (amax == 0 or amax > (1e-12 if bits(ld) == 32 else 1e-100))
    sq = n.shape[0] == n.shape[1]
    try:
        with np.errstate(all="ignore"):
            sv = np.linalg.svd(nref.astype(np.complex128) if kind(ld) == "c" else nref.astype(np.float64), compute_uv=False) if (sane and n.size) else np.array([])
    except Exception:
        sv = np.array([]); sane = False
    cond = (sv[0] / sv[-1]) if (sv.size and sv[-1] > 0) else (np.inf if sv.size else 1.0)
    condlim = 1.0 / (eps * 1e4)
    vals = [a]
    ctx.log("%s(%s) flavor=%s cond=%.3g" % (op, a.d(), flavor, cond))
    A64 = nref.astype(np.complex128) if kind(ld) == "c" else nref.astype(np.float64)
    anorm = float(np.linalg.norm(A64)) if (sane and n.size) else 0.0

    def dt_same(pdt, nn):
        if pdt == nn: return "same"
        if a.dt in ("float16", "complex_float16") and pdt == ld: return "doc:linalg on half precision computes in single (NumPy raises/has no such dtype)"
        return "flag"

    def nphalf(e):
        return None

    def run(f_pc, f_np):
        P, pexc, N, nexc = call2(f_pc, f_np)
        return P, pexc, N, nexc

    def need(Pobj, exp_shape, what, exp_dt=None, cls=None):
        if not isinstance(Pobj, (pc.MatrixBase, pc.VectorBase)):
            ctx.fail("type", "%s|%s" % (name, what), "%s is %s" % (what, type(Pobj).__name__), [p]); return None
        arr = ex(Pobj); ctx.dig(arr)
        if tuple(arr.shape) != tuple(exp_shape):
            ctx.fail("shape", "%s|%s" % (name, what), "%s shape %s expected %s" % (what, arr.shape, tuple(exp_shape)), [p]); return None
        if exp_dt and str(Pobj.dtype) != exp_dt:
            ctx.fail("dtype", "%s|%s|pc=%s|np=%s" % (name, what, Pobj.dtype, exp_dt), "%s dtype %s expected %s (operand %s)" % (what, Pobj.dtype, exp_dt, a.dt), [p])
        return arr

    def close(X, Y, tol, what, scale=None):
        X = np.asarray(X); Y = np.asarray(Y)
        with np.errstate(all="ignore"):
            sc = max(float(np.abs(Y).max()) if Y.size else 0.0, scale or 0.0)
            err = float(np.abs(X - Y).max()) if Y.size else 0.0
        if not (err <= tol * max(sc, 1e-300)) :
            ctx.fail("value", "%s|%s" % (name, what), "%s: max abs err %.3g vs tolerance %.3g*%.3g (cond=%.3g, n=%s)" % (what, err, tol, sc, cond, n.shape), [p])
            return False
        return True
    realdt = "float32" if bits(ld) == 32 else "float64"

    if op in ("solve", "solve_tri"):
        if not sq and rng.random() < 0.8: return
        m = n.shape[0]
        if rng.random() < 0.5:
            b = new_val(ctx, vec=True, n=m, dt=rng.choice(["float64", "float64", a.dt, "float32", "int32", "complex_float64"]), flavor="small")
        else:
            b = new_val(ctx, shape=(m, int(rng.choice([0, 1, 2, 3]))), cls="dense", dt=rng.choice(["float64", "float64", a.dt, "float32", "int8", "complex_float64"]), flavor="small")
        if b.isvec and b.n.ndim == 2: return
        bref = lapack_ref(b.dt, b.n)
        if b.dt == "complex_float16" or (is_int(b.dt) and False): pass
        fn = pc.solve if op == "solve" else pc.solve_triangular
        if op == "solve_tri" and not isinstance(p, (pc.TriangularMatrix, pc.DiagonalMatrix, pc.IdentityMatrix)):
            return
        ctx.log("  rhs %s" % b.d())
        P, pexc, N, nexc = run(lambda: fn(p, b.p), lambda: np.linalg.solve(nref, bref))
        vals2 = [a, b]
        if not sane or not np.all(np.isfinite(bref.astype(np.complex128))):
            ctx.dig("skip"); check_inputs_unchanged(ctx, name, vals2); return
        if cond > condlim or (nexc is not None and isinstance(nexc, LinAlgError) and sq) or (pexc is not None and isinstance(pexc, LinAlgError) and cond > condlim / 1e4):
            # singular / near singular: either may raise; but exactly singular must not return silently finite garbage w/o numpy doing the same
            if False:
                ctx.fail("np_raises", name + "|LinAlgError", "NumPy: singular; PyCauset returned a solution (cond=%.3g)" % cond, [p, b.p])
            elif pexc is not None and not isinstance(pexc, LinAlgError) and nexc is None:
                ctx.fail("pc_raises", "%s|%s" % (name, excsig(pexc)), str(pexc), [p, b.p])
            ctx.dig("skip"); check_inputs_unchanged(ctx, name, vals2); return
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals2):
            check_inputs_unchanged(ctx, name, vals2); return
        ld2 = np_name(N.dtype)
        eps2 = 1.2e-7 if bits(ld2) == 32 else 2.2e-16
        arr = need(P, N.shape, "x", ld2)
        if arr is not None:
            close(arr, N, cond * eps2 * 200 + eps2 * 100, "x")
            if isinstance(P, pc.VectorBase) != b.isvec:
                ctx.fail("class", name + "|kind", "result kind differs from b's kind", [p, b.p])
        check_inputs_unchanged(ctx, name, vals2)
    elif op in ("inv", "inv_cache"):
        P, pexc, N, nexc = run(lambda: pc.inv(p), lambda: np.linalg.inv(nref))
        if not sane: ctx.dig("skip"); check_inputs_unchanged(ctx, name, vals); return
        if sq and (cond > condlim or nexc is not None):
            if False:
                ctx.fail("np_raises", name + "|LinAlgError", "NumPy: singular matrix; PyCauset returned an inverse (cond=%.3g)" % cond, [p])
            elif pexc is not None and not isinstance(pexc, LinAlgError):
                ctx.fail("pc_raises", "%s|%s" % (name, excsig(pexc)), str(pexc), [p])
            ctx.dig("skip"); check_inputs_unchanged(ctx, name, vals); return
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals):
            return
        arr = need(P, N.shape, "inv", ld)
        if arr is not None:
            close(arr, N, cond * eps * 200 + eps * 100, "inv")
            if op == "inv_cache" and isinstance(P, pc.DenseMatrix) and arr.size:
                # write into the returned inverse; a second inv() of the same matrix must be unaffected
                try:
                    P[0, 0] = 12345.0
                    P2 = ex(pc.inv(p))
                    ctx.log("   (inverse[0,0] overwritten, inv called again)")
                    if not np.array_equal(P2, arr, equal_nan=True):
                        ctx.fail("alias", name, "writing into the result of inv() changed what a later inv() of the same matrix returns", [p])
                except Exception as e:
                    ctx.fail("pc_raises", name + "|write|" + excsig(e), str(e), [p])
        check_inputs_unchanged(ctx, name, vals)
    elif op in ("det", "slogdet"):
        if op == "det":
            fpc = rng.choice([pc.det, pc.determinant])
            P, pexc, N, nexc = run(lambda: fpc(p), lambda: np.linalg.det(nref))
        else:
            P, pexc, N, nexc = run(lambda: pc.slogdet(p), lambda: tuple(np.linalg.slogdet(nref)))
        if not sane: ctx.dig("skip"); check_inputs_unchanged(ctx, name, vals); return
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
        ctx.dig(P)
        A = A64
        hadamard = float(np.prod(np.linalg.norm(A, axis=0))) if n.size else 1.0
        if op == "det":
            okt = (kind(ld) == "c" and isinstance(P, complex)) or (kind(ld) != "c" and isinstance(P, float))
            if not okt: ctx.fail("scalar_type", name + "|" + type(P).__name__, "det returned %r for %s" % (P, a.dt), [p])
            Nd = complex(N) if kind(ld) == "c" else float(N)
            tol = eps * 1000 * max(n.shape[0], 1) * hadamard
            if np.isfinite(hadamard) and np.isfinite(Nd) and (not np.isfinite(P) or not (abs(P - Nd) <= tol + 1e-300)):
                ctx.fail("value", name, "det pc=%r numpy=%r (Hadamard bound %.3g, cond %.3g)" % (P, Nd, hadamard, cond), [p])
        else:
            if not (isinstance(P, tuple) and len(P) == 2):
                ctx.fail("type", name, "slogdet returned %r" % (P,), [p]); return
            s, l = P; ns, nl = N
            if cond < condlim and n.size:
                if abs(s - complex(ns)) > 1e-3 or abs(l - float(nl)) > max(1e-3 if bits(ld) == 32 else 1e-8, abs(float(nl)) * eps * 1000) * max(1, n.shape[0]):
                    ctx.fail("value", name, "slogdet pc=%r numpy=%r cond=%.3g" % (P, (ns, nl), cond), [p])
            elif n.size == 0:
                if (s, l) != (1.0, 0.0): ctx.fail("value", name + "|empty", "slogdet of 0x0: %r" % (P,), [p])
            elif float(nl) == -np.inf and nexc is None:
                if not (l == -np.inf and s == 0) and cond == np.inf and is_int(a.dt):
                    # exactly singular integer matrix: numpy says exactly singular
                    if not (l < math.log(max(hadamard, 1e-300)) - 20):
                        ctx.fail("value", name + "|singular", "slogdet pc=%r numpy=%r" % (P, (ns, nl)), [p])
        check_inputs_unchanged(ctx, name, vals)
    elif op in ("eigh", "eigvalsh"):
        if op == "eigvalsh":
            P, pexc, N, nexc = run(lambda: pc.eigvalsh(p), lambda: np.linalg.eigvalsh(nref))
        else:
            P, pexc, N, nexc = run(lambda: pc.eigh(p), lambda: np.linalg.eigh(nref))
        if not sane: ctx.dig("skip"); check_inputs_unchanged(ctx, name, vals); return
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
        wN = N if op == "eigvalsh" else N[0]
        if op == "eigh" and not (isinstance(P, tuple) and len(P) == 2):
            ctx.fail("type", name, "eigh returned %s" % type(P).__name__, [p]); return
        wP = P if op == "eigvalsh" else P[0]
        w = need(wP, wN.shape, "w", realdt)
        tol = eps * 100 * max(n.shape[0], 1)
        if w is not None: close(w, wN, tol, "w", scale=anorm)
        if op == "eigh" and w is not None:
            V = need(P[1], n.shape, "v", ld)
            if V is not None and n.size:
                L = np.tril(A64); H = L + np.tril(L, -1).conj().T
                if kind(ld) == "c": H = H - 1j * np.diag(np.diag(H).imag)
                close(H @ V, V * w.astype(np.float64), tol * 10, "A v = v w", scale=anorm)
                close(V.conj().T @ V, np.eye(n.shape[0]), tol * 10, "v orthonormal", scale=1.0)
        check_inputs_unchanged(ctx, name, vals)
    elif op in ("svd", "svdvals", "pinv", "rank", "cond", "lstsq"):
        tol = eps * 100 * max(max(n.shape), 1)
        if op == "svd":
            fm = bool(rng.random() < 0.5); cu = bool(rng.random() < 0.8)
            ctx.log("  full_matrices=%s compute_uv=%s" % (fm, cu))
            P, pexc, N, nexc = run(lambda: pc.svd(p, full_matrices=fm, compute_uv=cu), lambda: np.linalg.svd(nref, full_matrices=fm, compute_uv=cu))
            if not sane: ctx.dig("skip"); check_inputs_unchanged(ctx, name, vals); return
            if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
            if cu:
                if not (isinstance(P, tuple) and len(P) == 3): ctx.fail("type", name, "svd returned %s" % type(P).__name__, [p]); return
                U = need(P[0], N[0].shape, "U", ld); S = need(P[1], N[1].shape, "S", realdt); Vh = need(P[2], N[2].shape, "Vh", ld)
                if U is not None and S is not None and Vh is not None:
                    close(S, N[1], tol, "S", scale=anorm)
                    kk = S.size
                    close((U[:, :kk] * S.astype(np.float64)) @ Vh[:kk], A64, tol * 10, "U S Vh = A", scale=anorm)
                    close(U.conj().T @ U, np.eye(U.shape[1]), tol * 10, "U orthonormal", scale=1.0)
                    close(Vh @ Vh.conj().T, np.eye(Vh.shape[0]), tol * 10, "Vh orthonormal", scale=1.0)
            else:
                S = need(P, N.shape, "S", realdt)
                if S is not None: close(S, N, tol, "S", scale=anorm)
        elif op == "svdvals":
            P, pexc, N, nexc = run(lambda: pc.svdvals(p), lambda: np.linalg.svd(nref, compute_uv=False))
            if not sane: ctx.dig("skip"); return
            if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
            S = need(P, N.shape, "S", realdt)
            if S is not None: close(S, N, tol, "S", scale=anorm)
        elif op == "rank":
            f = rng.choice([pc.matrix_rank, pc.rank])
            P, pexc, N, nexc = run(lambda: f(p), lambda: int(np.linalg.matrix_rank(nref)))
            if not sane or not n.size: ctx.dig("skip"); return
            if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
            ctx.dig(P)
            cut = (sv[0] if sv.size else 0) * max(n.shape) * eps
            clear = not np.any((sv > cut / 50) & (sv < cut * 50))
            if clear and P != N: ctx.fail("value", name, "rank pc=%r numpy=%r sv=%r" % (P, N, sv[:8]), [p])
        elif op == "cond":
            P, pexc, N, nexc = run(lambda: pc.cond(p), lambda: float(np.linalg.cond(nref)))
            if not sane or not n.size: ctx.dig("skip"); return
            if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
            ctx.dig(P)
            if cond < condlim and not (abs(P - N) <= 1e-3 * abs(N)): ctx.fail("value", name, "cond pc=%r numpy=%r" % (P, N), [p])
            if cond == np.inf and np.isfinite(P) and P < 1e3 and is_int(a.dt): ctx.fail("value", name + "|singular", "cond pc=%r numpy=%r" % (P, N), [p])
        elif op == "pinv":
            P, pexc, N, nexc = run(lambda: pc.pinv(p), lambda: np.linalg.pinv(nref.astype(np.float64) if is_int(a.dt) else nref, rtol=None))
            if not sane: ctx.dig("skip"); return
            if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
            cut = (sv[0] if sv.size else 0) * max(n.shape) * eps
            clear = not np.any((sv > cut / 1e3) & (sv < cut * 1e3))
            arr = need(P, N.shape, "pinv", ld)
            if arr is not None and clear:
                svp = sv[sv > cut]
                c = (svp[0] / svp[-1]) if svp.size else 1.0
                close(arr, N, c * eps * 1000 + eps * 100, "pinv (cutoff max(m,n)*eps)")
                try:
                    Ndef = np.linalg.pinv(nref.astype(np.float64) if is_int(a.dt) else nref)
                    if not np.allclose(Ndef, N, rtol=1e-3, atol=1e-6 * (np.abs(N).max() if N.size else 1)):
                        ctx.doc("pinv cutoff is max(m,n)*eps (NumPy's default rcond is 1e-15: differs on rank-deficient input)")
                except Exception:
                    pass
        else:  # lstsq
            m = n.shape[0]
            if rng.random() < 0.5:
                b = new_val(ctx, vec=True, n=m, dt=rng.choice(["float64", a.dt if a.dt != "complex_float16" else "float32"]), flavor="small")
            else:
                b = new_val(ctx, shape=(m, int(rng.choice([1, 2, 3]))), cls="dense", dt=rng.choice(["float64", "float32"]), flavor="small")
            if b.isvec and b.n.ndim == 2: return
            bref = lapack_ref(b.dt, b.n)
            ctx.log("  rhs %s" % b.d())
            P, pexc, N, nexc = run(lambda: pc.lstsq(p, b.p), lambda: np.linalg.lstsq(nref, bref, rcond=None)[0])
            if not sane or not np.all(np.isfinite(bref.astype(np.complex128))): ctx.dig("skip"); return
            if not exc_compare(ctx, name, P, pexc, N, nexc, [a, b]): return
            ld2 = np_name(N.dtype)
            eps2 = 1.2e-7 if bits(ld2) == 32 else 2.2e-16
            cut = (sv[0] if sv.size else 0) * max(n.shape) * eps2
            clear = not np.any((sv > cut / 1e3) & (sv < cut * 1e3))
            arr = need(P, N.shape, "x", ld2)
            if arr is not None and clear:
                svp = sv[sv > cut]
                c = (svp[0] / svp[-1]) if svp.size else 1.0
                close(arr, N, (c ** 2) * eps2 * 1000 + eps2 * 100, "x", scale=float(np.abs(bref).max()) / (svp[-1] if svp.size else 1.0) if bref.size else None)
            check_inputs_unchanged(ctx, name, [a, b])
        check_inputs_unchanged(ctx, name, vals)
    elif op == "qr":
        mode = str(rng.choice(["reduced", "reduced", "complete", "r"]))
        ctx.log("  mode=%s" % mode)
        P, pexc, N, nexc = run(lambda: pc.qr(p, mode=mode) if mode != "reduced" or rng.random() < 0.5 else pc.qr(p), lambda: np.linalg.qr(nref, mode=mode))
        if not sane: ctx.dig("skip"); return
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
        tol = eps * 100 * max(max(n.shape), 1)
        if mode == "r":
            R = need(P, N.shape, "R", ld); Q = None
        else:
            if not (isinstance(P, tuple) and len(P) == 2): ctx.fail("type", name, "qr returned %s" % type(P).__name__, [p]); return
            Q = need(P[0], N[0].shape, "Q", ld); R = need(P[1], N[1].shape, "R", ld)
        if R is not None:
            if np.abs(np.tril(R, -1)).max(initial=0) > tol * max(anorm, 1e-300): ctx.fail("value", name + "|R not upper", "R has entries below the diagonal", [p])
            if Q is not None:
                close(Q @ R, A64, tol * 10, "Q R = A", scale=anorm)
                close(Q.conj().T @ Q, np.eye(Q.shape[1]), tol * 10, "Q orthonormal", scale=1.0)
            NR = N if mode == "r" else N[1]
            if cond < 1e3 and n.shape[0] >= n.shape[1]:
                close(R, NR, tol * 10 * cond, "R equals NumPy's R (signs)", scale=anorm)
        check_inputs_unchanged(ctx, name, vals)
    elif op == "cholesky":
        P, pexc, N, nexc = run(lambda: pc.cholesky(p), lambda: np.linalg.cholesky(nref))
        if not sane: ctx.dig("skip"); return
        # definiteness of the Hermitian matrix defined by the lower triangle
        if sq and n.size:
            L = np.tril(A64); H = L + np.tril(L, -1).conj().T
            if kind(ld) == "c": H = H - 1j * np.diag(np.diag(H).imag)
            ev = np.linalg.eigvalsh(H)
            margin = ev[0] / max(abs(ev[-1]), 1e-300)
        else:
            margin = 1.0; H = A64
        if abs(margin) < eps * 1e4:
            ctx.dig("skip"); return
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
        arr = need(P, N.shape, "L", ld)
        if arr is not None:
            close(arr, N, eps * 1000 / max(margin, 1e-300), "L")
        check_inputs_unchanged(ctx, name, vals)
    elif op == "lu":
        try:
            P = pc.lu(p)
        except Exception as e:
            if sane: ctx.fail("pc_raises", "%s|%s" % (name, excsig(e)), "%s: %s" % (type(e).__name__, e), [p])
            return
        if not sane: ctx.dig("skip"); return
        if not (isinstance(P, tuple) and len(P) == 3): ctx.fail("type", name, "lu returned %r" % type(P).__name__, [p]); return
        m_, n_ = n.shape; k_ = min(m_, n_)
        Pm = need(P[0], (m_, m_), "P"); Lm = need(P[1], (m_, k_), "L", ld); Um = need(P[2], (k_, n_), "U", ld)
        tol = eps * 100 * max(max(n.shape), 1)
        if Pm is not None and Lm is not None and Um is not None:
            close(Pm @ Lm @ Um, A64, tol * 10, "P L U = A", scale=anorm)
            if np.abs(np.triu(Lm, 1)).max(initial=0) > 0 or (k_ and not np.allclose(np.diag(Lm), 1)): ctx.fail("value", name + "|L", "L is not unit lower triangular", [p])
            if np.abs(np.tril(Um, -1)).max(initial=0) > 0: ctx.fail("value", name + "|U", "U is not upper triangular", [p])
            if not (np.all((Pm == 0) | (Pm == 1)) and np.all(Pm.sum(0) == 1) and np.all(Pm.sum(1) == 1)): ctx.fail("value", name + "|P", "P is not a permutation", [p])
            if Lm.size and np.abs(Lm).max() > (1.4143 if kind(ld) == "c" else 1) + 1e-5: ctx.fail("value", name + "|pivoting", "|L| > 1: not partial pivoting", [p])
        check_inputs_unchanged(ctx, name, vals)
    elif op in ("eig", "eigvals"):
        if op == "eig": P, pexc, N, nexc = run(lambda: pc.eig(p), lambda: np.linalg.eig(nref))
        else: P, pexc, N, nexc = run(lambda: pc.eigvals(p), lambda: np.linalg.eigvals(nref))
        if not sane: ctx.dig("skip"); return
        if not exc_compare(ctx, name, P, pexc, N, nexc, vals): return
        cdt = "complex_float32" if bits(ld) == 32 else "complex_float64"
        wP = P if op == "eigvals" else (P[0] if isinstance(P, tuple) and len(P) == 2 else None)
        if wP is None: ctx.fail("type", name, "eig returned %s" % type(P).__name__, [p]); return
        w = need(wP, (n.shape[0],), "w", cdt)
        tol = math.sqrt(eps) * 10
        if w is not None and n.size:
            if abs(w.sum() - np.trace(A64)) > tol * max(anorm, 1e-300) * n.shape[0]:
                ctx.fail("value", name + "|trace", "sum of eigenvalues %r != trace %r" % (w.sum(), np.trace(A64)), [p])
            if op == "eig":
                V = need(P[1], n.shape, "v", cdt)
                if V is not None:
                    close(A64 @ V, V * w.astype(np.complex128), eps * 1000 * n.shape[0], "A v = v w", scale=anorm)
        check_inputs_unchanged(ctx, name, vals)


FAMILIES = [(op_arith, 24), (op_compare, 8), (op_bitwise, 7), (op_unary, 12), (op_reduce, 14), (op_matmul, 14), (op_index, 14), (op_roundtrip, 6), (op_linalg, 14)]


def run_program(seed, verbose=False, tmpdir="."):
    ctx = Ctx(seed, verbose, tmpdir)
    rng = ctx.rng
    try:
        pool = [new_val(ctx, vec=bool(rng.random() < 0.2))]
        nsteps = int(rng.integers(2, 7))
        w = np.array([f[1] for f in FAMILIES], dtype=float); w /= w.sum()
        for _ in range(nsteps):
            fam = FAMILIES[int(rng.choice(len(FAMILIES), p=w))][0]
            ctx.cover[fam.__name__] = ctx.cover.get(fam.__name__, 0) + 1
            try:
                fam(ctx, pool)
            except Fail as e:
                ctx.fail("construct", e.args[0], e.args[1])
            except MemoryError as e:
                ctx.fail("harness_memory", fam.__name__, str(e))
            except Exception as e:
                tb = traceback.format_exc()
                ctx.fail("harness", "%s|%s" % (fam.__name__, type(e).__name__), tb[-1200:])
            if not pool:
                pool.append(new_val(ctx))
    except Fail as e:
        ctx.fail("construct", e.args[0], e.args[1])
    except Exception as e:
        ctx.fail("harness", "setup|%s" % type(e).__name__, traceback.format_exc()[-1200:])
    return ctx


def start_memory_watchdog(limit_gb=4.0):
    """exit the process (code 77) when its committed memory passes limit_gb: one runaway program must not take the machine down"""
    import ctypes, threading, time
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    k32 = ctypes.WinDLL("kernel32"); psapi = ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    h = k32.GetCurrentProcess()

    def loop():
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        while True:
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb) and c.PagefileUsage > limit_gb * 2 ** 30:
                sys.stderr.write("MEMORY WATCHDOG: %.1f GB committed; exiting" % (c.PagefileUsage / 2 ** 30) + chr(10)); sys.stderr.flush()
                os._exit(77)
            time.sleep(0.05)
    threading.Thread(target=loop, daemon=True).start()


def main():
    start_memory_watchdog()
    if sys.argv[1] == "--seed":
        seed = int(sys.argv[2])
        c = run_program(seed, verbose=True)
        print("digest", c.digest.hexdigest(), "fails", len(c.fails), "docs", c.docs)
        return
    start, end, out, prog = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    tmpdir = os.path.dirname(os.path.abspath(out))
    docs = {}; cover = {}
    with open(out, "a", encoding="utf-8") as fo:
        for seed in range(start, end):
            with open(prog, "w") as fp: fp.write(str(seed))
            c = run_program(seed, tmpdir=tmpdir)
            d1 = c.digest.hexdigest()
            for r in c.fails: fo.write(json.dumps(r) + "\n")
            if seed % 2 == 0 and not any(f["kind"] == "harness" for f in c.fails):
                c2 = run_program(seed, tmpdir=tmpdir)
                if c2.digest.hexdigest() != d1:
                    fo.write(json.dumps({"seed": seed, "step": 0, "kind": "nondeterministic", "sig": "nondeterministic|same-process", "detail": "two runs of the same program in one process gave different result bytes", "operands": [], "trace": c.trace}) + "\n")
            for k, v in c.docs.items(): docs[k] = docs.get(k, 0) + v
            for k, v in c.cover.items(): cover[k] = cover.get(k, 0) + v
            fo.write(json.dumps({"seed": seed, "kind": "_digest", "digest": d1, "nsteps": len(c.trace)}) + "\n")
            fo.flush()
        fo.write(json.dumps({"kind": "_summary", "start": start, "end": end, "docs": docs, "cover": cover}) + "\n")
    with open(prog, "w") as fp: fp.write("done")


if __name__ == "__main__":
    main()
