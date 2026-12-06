"""Round B: random chained-operation fuzzer, PyCauset vs NumPy (exact arithmetic for integers).

Usage:
  python chain.py START END OUTFILE PROGFILE     (worker: seeds START..END-1)
  python chain.py --seed N [-v]                   (replay one seed with a trace)
Each program: one starting operand built through a random documented constructor, then a chain of
3-6 random operations applied to the "current" value; every step is compared with NumPy computed
from the exported operands (so each failure is localised to one step).
"""
import warnings
warnings.simplefilter("ignore")
import sys, os, json, math, operator, traceback, time
import numpy as np
import pycauset as pc
import ctypes, glob as _glob
try:   # numpy's own OpenBLAS: one thread (the reference side; avoids oversubscription on the shared machine)
    _nl = _glob.glob(os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs", "libscipy_openblas64_*.so"))
    ctypes.CDLL(_nl[0]).scipy_openblas_set_num_threads64_(1)
except Exception as _e:
    print("could not limit numpy threads", _e)

LinAlgError = np.linalg.LinAlgError
DTYPES = ["bool", "int8", "int16", "int32", "int64", "float32", "float64", "complex_float32", "complex_float64"]
if os.environ.get("FZ_INT"):
    DTYPES = ["bool", "int8", "int16", "int32", "int64", "int8", "int64"]
NPD = {"bool": np.bool_, "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
       "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32, "uint64": np.uint64,
       "float16": np.float16, "float32": np.float32, "float64": np.float64,
       "complex_float16": np.complex64, "complex_float32": np.complex64, "complex_float64": np.complex128}
SIZES = [0, 1, 2, 3, 7, 31, 33, 63, 65, 127, 129, 255, 257, 511, 513, 769, 1023, 1025, 1500]
SIZE_W = [6, 7, 8, 8, 9, 5, 5, 5, 5, 4, 4, 2.5, 2.5, 1.5, 1.5, 0.6, 0.5, 0.5, 0.4]
SIZE_P = np.array(SIZE_W) / sum(SIZE_W)
EPS = {32: float(np.finfo(np.float32).eps), 64: float(np.finfo(np.float64).eps)}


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


def fprec(d):
    """float precision (32/64) of a float/complex dtype name"""
    b = bits(d)
    return 32 if b <= 32 and kind(d) == "f" else (32 if kind(d) == "c" and b <= 32 else 64)


def np_name(nd):
    nd = np.dtype(nd)
    return {"bool": "bool", "complex64": "complex_float32", "complex128": "complex_float64"}.get(nd.name, nd.name)


def is_pc(x): return isinstance(x, (pc.MatrixBase, pc.VectorBase))


def ex(p): return np.asarray(p) if is_pc(p) else p


def desc(p):
    if is_pc(p):
        f = ""
        try:
            if p.is_transposed(): f += "T"
            if p.is_conjugated(): f += "C"
            if p.scalar != 1: f += "s(%s)" % (p.scalar,)
            if getattr(p, "is_lazy", False): f += "L"
        except Exception:
            f += "?"
        return "%s[%s]%s%s" % (type(p).__name__, p.dtype, tuple(p.shape), ("/" + f) if f else "")
    if isinstance(p, np.ndarray): return "nd[%s]%s" % (p.dtype, p.shape)
    if isinstance(p, np.generic): return "np.%s(%r)" % (type(p).__name__, p.item())
    return "py:%r" % (p,)


class Fail(Exception):
    pass


# ------------------------------------------------------------------------------------ values
def gen_values(rng, dt, shape, flavor=None):
    k = kind(dt)
    nd = NPD[dt]
    size = int(np.prod(shape)) if len(shape) else 1
    if flavor is None:
        flavor = rng.choice(["small"] * 8 + ["normal"] * 4 + ["extreme"] * 3 + ["mag"] * 3 + ["zeros"])
    if k == "b":
        p = {"small": 0.5, "normal": 0.3, "extreme": 0.9, "zeros": 0.0, "mag": 0.1}[flavor]
        return rng.random(shape) < p
    if k == "i":
        info = np.iinfo(nd)
        if flavor == "small": return rng.integers(-3, 4, size=shape).astype(nd)
        if flavor == "normal": return rng.integers(max(info.min, -100), min(info.max, 100), size=shape).astype(nd)
        if flavor == "zeros": return np.zeros(shape, nd)
        if flavor == "extreme":
            c = np.array([info.min, info.max, 0, 1, -1, info.max - 1, info.min + 1], dtype=nd)
            return c[rng.integers(0, len(c), size=shape)]
        return rng.integers(info.min, info.max, size=shape, dtype=nd, endpoint=True)
    fd = np.float32 if fprec(dt) == 32 else np.float64
    fi = np.finfo(fd)

    def part():
        if flavor == "small": return rng.integers(-6, 7, size=shape) / 2.0
        if flavor == "normal": return rng.standard_normal(shape) * 10.0 ** rng.integers(-2, 3)
        if flavor == "zeros": return np.zeros(shape)
        if flavor == "extreme":
            c = np.array([0.0, -0.0, 1.0, -1.0, np.nan, np.inf, -np.inf, float(fi.max), -float(fi.max), float(fi.tiny),
                          float(fi.smallest_subnormal), -float(fi.smallest_subnormal), 0.5, 3.0, float(fi.eps), 1e-300, 1e300])
            return c[rng.integers(0, len(c), size=shape)]
        lo, hi = (-44, 38) if fd == np.float32 else (-300, 300)
        e = rng.uniform(lo, hi, size=shape)
        return np.where(rng.random(shape) < 0.5, -1.0, 1.0) * 10.0 ** e
    with np.errstate(all="ignore"):
        if k == "f": return part().astype(fd)
        out = np.empty(shape, nd)
        out.real = part().astype(fd)
        out.imag = part().astype(fd) if not (flavor == "small" and rng.random() < 0.3) else 0
        return out


def pick_size(rng, cap=None):
    while True:
        n = int(rng.choice(SIZES, p=SIZE_P))
        if cap is None or n <= cap: return n


CLASSES = ["dense"] * 9 + ["tri"] * 2 + ["trid"] * 2 + ["causal"] * 2 + ["causet"] + ["diag"] * 2 + ["sym"] * 2 + ["asym"] * 2 + ["herm"] * 2 + ["ident"] * 2


def make_matrix(ctx, shape=None, dt=None, cls=None, flavor=None):
    """build a matrix through a random documented constructor; check the construction; return (p, ndarray)"""
    rng = ctx.rng
    if cls is None: cls = str(rng.choice(CLASSES))
    if shape is not None and shape[0] != shape[1] and cls not in ("dense", "ident"): cls = "dense"
    if shape is None:
        n = pick_size(rng)
        if cls in ("dense", "ident") and rng.random() < 0.4:
            m = pick_size(rng, cap=129 if n > 300 else None)
            shape = (n, m)
        else:
            shape = (n, n)
    n = shape[0]
    if dt is None: dt = str(rng.choice(DTYPES))
    if cls in ("causal", "causet"): dt = "bool"
    if cls == "asym" and kind(dt) == "b": dt = str(rng.choice(["int8", "int32", "float64", "complex_float32"]))
    if cls == "herm" and kind(dt) != "c": dt = str(rng.choice(["complex_float32", "complex_float64"]))
    if n > 300 and flavor is None and rng.random() < 0.7: flavor = "small"
    a = gen_values(rng, dt, shape, flavor)
    how = ""
    if cls == "dense":
        r = rng.random()
        if r < 0.25: p = pc.matrix(a); how = "matrix(nd)"
        elif r < 0.35: p = pc.array(a); how = "array(nd)"
        elif r < 0.45: p = pc.asarray(a); how = "asarray(nd)"
        elif r < 0.55 and n <= 300 and shape[1] <= 300 and n > 0 and shape[1] > 0:
            p = pc.matrix(a.tolist(), dtype=dt); how = "matrix(list, dtype)"
        elif r < 0.62 and n <= 300 and n > 0 and shape[1] > 0:
            p = pc.array(a.tolist(), dtype=dt); how = "array(list, dtype)"
        elif r < 0.7: p = pc.matrix(np.asfortranarray(a), dtype=dt); how = "matrix(F, dtype)"
        elif r < 0.78:
            big = np.zeros((shape[0] * 2, shape[1] * 3), a.dtype); big[::2, ::3] = a
            p = pc.matrix(big[::2, ::3]); how = "matrix(strided)"
        elif r < 0.84:
            p = pc.zeros(shape, dtype=dt)
            if a.size: p[:, :] = a
            how = "zeros+setslice"
        elif r < 0.88:
            p = pc.empty(shape, dtype=dt)
            if a.size: p[:, :] = a
            how = "empty+setslice"
        elif r < 0.92:
            c = a.flat[0].item() if a.size else 0
            p = pc.ones(shape, dtype=dt)
            if rng.random() < 0.5:
                a = np.ones(shape, NPD[dt])
                how = "ones"
            else:
                p.fill(c); a = np.full(shape, c, NPD[dt]); how = "ones+fill"
        elif r < 0.96:
            p = pc.matrix(a, storage="disk"); how = "matrix(disk)"
        else:
            p = pc.matrix(a.T.copy()).T; how = "matrix(a.T).T"
    elif cls == "ident":
        r = rng.random()
        a = np.eye(shape[0], shape[1], dtype=NPD[dt])
        if shape[0] == shape[1] and r < 0.3: p = pc.identity(n, dtype=dt); how = "identity(n)"
        elif r < 0.6: p = pc.identity(list(shape), dtype=dt); how = "identity([r,c])"
        elif r < 0.8: p = pc.identity(pc.zeros(shape, dtype="int8"), dtype=dt); how = "identity(matrix)"
        else:
            p = pc.I(*shape) if shape[0] != shape[1] else pc.I(n)
            a = np.eye(shape[0], shape[1]); dt = "float64"; how = "I()"
    elif cls == "diag":
        v = np.diagonal(a).copy()
        a = np.diag(v) if n else np.zeros((0, 0), a.dtype)
        r = rng.random()
        if r < 0.3: p = pc.diag(pc.vector(v, dtype=dt)); how = "diag(vector)"
        elif r < 0.5: p = pc.diag(v); how = "diag(nd)"
        elif r < 0.7 and n and n <= 300 and (kind(dt) != "i" or np.all(np.abs(v.astype(np.float64)) < 2 ** 31)): p = pc.diag(v.tolist()); how = "diag(list)"; a = np.diag(np.asarray(v.tolist()))
        else:
            p = pc.DiagonalMatrix(n, dtype=dt)
            for i in range(n): p.set_diagonal(i, v[i].item())
            how = "DiagonalMatrix+set"
    elif cls in ("tri", "trid"):
        hd = cls == "trid"
        a = np.triu(a, 0 if hd else 1)
        p = pc.TriangularMatrix(n, dtype=dt, has_diagonal=hd)
        if n: p[:, :] = a
        how = "Triangular(hd=%s)+setslice" % hd
    elif cls == "causal":
        r = rng.random()
        if r < 0.5:
            a = np.triu(a, 1); p = pc.causal_matrix(a); how = "causal_matrix(nd)"
        elif r < 0.7 and 0 < n <= 200:
            a = np.triu(a, 1); p = pc.causal_matrix(a.astype(int).tolist()); how = "causal_matrix(list)"
        else:
            s = int(rng.integers(0, 10 ** 6))
            p = pc.causal_matrix(n, seed=s); a = np.asarray(p); how = "causal_matrix(n, seed=%d)" % s
    elif cls == "causet":
        s = int(rng.integers(0, 10 ** 6))
        c = pc.causet(n=n, seed=s); p = c.C; a = np.asarray(p); how = "causet(n, seed=%d).C" % s
    else:
        u = np.triu(a)
        r = rng.random()
        if cls == "sym":
            a = u + np.triu(u, 1).T
            if r < 0.6 and not np.isnan(a).any(): p = pc.symmetric(a); how = "symmetric(nd)"
            else:
                p = pc.SymmetricMatrix(n, dtype=dt)
                if n: p[:, :] = a
                how = "SymmetricMatrix+setslice"
        elif cls == "asym":
            u = np.triu(a, 1)
            if kind(dt) == "i":
                mn = np.iinfo(u.dtype).min
                u = np.where(u == mn, mn + 1, u).astype(u.dtype)
            with np.errstate(all="ignore"):
                a = u - u.T
            if r < 0.6 and not np.isnan(a).any(): p = pc.antisymmetric(a); how = "antisymmetric(nd)"
            else:
                p = pc.AntiSymmetricMatrix(n, dtype=dt)
                if n: p[:, :] = a
                how = "AntiSymmetricMatrix+setslice"
        else:
            u = u.copy()
            if n: u[np.arange(n), np.arange(n)] = u.real[np.arange(n), np.arange(n)]
            a = u + np.triu(u, 1).conj().T
            if r < 0.6 and not np.isnan(a).any(): p = pc.hermitian(a); how = "hermitian(nd)"
            else:
                p = pc.HermitianMatrix(n, dtype=dt)
                if n: p[:, :] = a
                how = "HermitianMatrix+setslice"
    got = np.asarray(p)
    if got.shape != tuple(shape) or not same_values(got, a):
        ctx.fail("construct", "%s|%s" % (cls, how.split("(")[0]), "construction differs: %s dt=%s shape=%s first diff %s" % (how, dt, shape, first_diff(got, a)), [p])
    return p, how


def make_vector(ctx, n=None, dt=None, flavor=None):
    rng = ctx.rng
    if n is None: n = pick_size(rng)
    if dt is None: dt = str(rng.choice(DTYPES))
    if n > 300 and flavor is None and rng.random() < 0.7: flavor = "small"
    a = gen_values(rng, dt, (n,), flavor)
    r = rng.random()
    if r < 0.08 and n > 0:
        i = int(rng.integers(0, n)); p = pc.UnitVector(n, i, dtype=dt); a = np.zeros(n, NPD[dt]); a[i] = 1; how = "UnitVector"
    elif r < 0.35: p = pc.vector(a); how = "vector(nd)"
    elif r < 0.5 and n: p = pc.vector(a.tolist(), dtype=dt); how = "vector(list, dtype)"
    elif r < 0.65: p = pc.array(a); how = "array(nd1)"
    elif r < 0.72: p = pc.asarray(a); how = "asarray(nd1)"
    elif r < 0.8:
        p = pc.zeros(n, dtype=dt)
        if n: p[:] = a
        how = "zeros(n)+setslice"
    elif r < 0.86:
        p = pc.ones(n, dtype=dt); a = np.ones(n, NPD[dt]); how = "ones(n)"
    elif r < 0.92:
        p = pc.vector(a[::-1].copy())[::-1]; how = "vector(rev)[::-1]"
    else:
        p = pc.vector(a, dtype=dt, storage="disk"); how = "vector(disk)"
    got = np.asarray(p)
    if got.shape != (n,) or not same_values(got, a):
        ctx.fail("construct", "vector|%s" % how.split("(")[0], "vector construction differs: %s dt=%s first diff %s" % (how, dt, first_diff(got, a)), [p])
    return p, how


def same_values(x, y):
    x = np.asarray(x); y = np.asarray(y)
    if x.shape != y.shape: return False
    if x.dtype.kind in "fc" or y.dtype.kind in "fc":
        with np.errstate(all="ignore"):
            return bool(np.all((x == y) | (np.isnan(x) & np.isnan(y))))
    return bool(np.all(x.astype(object) == y.astype(object))) if x.size else True


def first_diff(x, y):
    x = np.asarray(x); y = np.asarray(y)
    if x.shape != y.shape: return "shape %s vs %s" % (x.shape, y.shape)
    with np.errstate(all="ignore"):
        if x.dtype.kind in "fc" or y.dtype.kind in "fc": bad = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        else: bad = x.astype(object) != y.astype(object)
    idx = np.argwhere(np.asarray(bad))
    if not len(idx): return "none"
    i = tuple(int(t) for t in idx[0])
    return "%d diffs, at %s pc=%r ref=%r" % (len(idx), i, x[i], y[i])


# ------------------------------------------------------------------------------------ comparison
def to_obj(a):
    a = np.asarray(a)
    if a.dtype == object: return a
    if a.dtype.kind == "b": a = a.astype(np.int8)
    return a.astype(object)


def maxabs_int(a):
    a = np.asarray(a)
    if a.size == 0: return 0
    if a.dtype == object: return max(abs(int(x)) for x in a.flat)
    return max(abs(int(a.max())), abs(int(a.min())))


def exact_matmul(A, B):
    """exact integer product of two int/bool arrays (1-D or 2-D, numpy semantics); int64 or object result"""
    A = np.asarray(A); B = np.asarray(B)
    ma, mb = maxabs_int(A), maxabs_int(B)
    k = A.shape[-1] if A.ndim else 1
    bound = ma * mb * max(k, 1)
    if bound < 2 ** 53:
        r = np.matmul(A.astype(np.float64), B.astype(np.float64))
        return np.asarray(r).astype(np.int64)
    if A.size * (B.shape[-1] if B.ndim == 2 else 1) <= 400000:
        return np.matmul(to_obj(A), to_obj(B))
    # 16-bit limbs through float64 BLAS (exact: limb products < 2^32, k < 2^11)
    def limbs(X):
        X = X.astype(np.int64)
        out = []
        for i in range(4):
            if i < 3:
                out.append((X & 0xFFFF).astype(np.float64)); X = X >> 16
            else:
                out.append(X.astype(np.float64))     # signed top limb
        return out
    LA, LB = limbs(A), limbs(B)
    res = None
    for s in range(7):
        G = None
        for p in range(4):
            q = s - p
            if 0 <= q < 4:
                t = np.matmul(LA[p], LB[q])
                G = t if G is None else G + t
        Go = to_obj(np.asarray(G).astype(np.int64)) * (1 << (16 * s))
        res = Go if res is None else res + Go
    return res


def int_range(E):
    E = np.asarray(E)
    if E.size == 0: return 0, 0
    if E.dtype == object: return min(int(x) for x in E.flat), max(int(x) for x in E.flat)
    return int(E.min()), int(E.max())


def dtype_holds(dt, lo, hi):
    k = kind(dt)
    if k == "b": return lo >= 0 and hi <= 1
    if k == "i": return lo >= -(2 ** (bits(dt) - 1)) and hi < 2 ** (bits(dt) - 1)
    if k == "u": return lo >= 0 and hi < 2 ** bits(dt)
    return True


def cmp_exact(P, E):
    """P, E arrays (P from pc); exact compare incl nan; for floats also signbit of zeros"""
    P = np.asarray(P); E = np.asarray(E)
    if P.shape != E.shape: return "shape pc=%s ref=%s" % (P.shape, E.shape)
    if P.size == 0: return None
    with np.errstate(all="ignore"):
        if P.dtype.kind in "fc" or E.dtype.kind in "fc":
            bad = ~((P == E) | (np.isnan(P) & np.isnan(E)))
        else:
            bad = np.asarray(to_obj(P) != to_obj(E)).astype(bool)
    if np.any(bad):
        i = tuple(int(t) for t in np.argwhere(bad)[0])
        return "%d/%d differ, at %s pc=%r ref=%r" % (int(bad.sum()), bad.size, i, P[i], E[i])
    return None


def signzero_check(P, E):
    P = np.asarray(P); E = np.asarray(E)
    if P.dtype.kind != "f" or E.dtype.kind != "f" or P.shape != E.shape or P.size == 0: return None
    z = (P == 0) & (E == 0)
    bad = z & (np.signbit(P) != np.signbit(E))
    if np.any(bad):
        i = tuple(int(t) for t in np.argwhere(bad)[0])
        return "%d signed zeros differ, at %s pc=%r ref=%r" % (int(bad.sum()), i, P[i], E[i])
    return None


def cmp_tol(P, N, atol, rtol, nonfinite="strict"):
    """elementwise |P-N| <= atol + rtol*|N|; nonfinite: strict (nan/inf pattern equal), loose (both non-finite), skip"""
    P = np.asarray(P); N = np.asarray(N)
    if P.shape != N.shape: return "shape pc=%s ref=%s" % (P.shape, N.shape)
    if P.size == 0: return None
    with np.errstate(all="ignore"):
        Pc = P.astype(np.complex128); Nc = N.astype(np.complex128)
        pf = np.isfinite(Pc); nf = np.isfinite(Nc)
        both = pf & nf
        atol_a = np.broadcast_to(np.nan_to_num(np.asarray(atol, dtype=np.float64), nan=np.inf), P.shape)
        bad = both & ~(np.abs(Pc - Nc) <= atol_a + rtol * np.abs(Nc))
        if nonfinite == "strict":
            if np.iscomplexobj(P) or np.iscomplexobj(N):
                bad |= (pf != nf)
            else:
                Pr = P.astype(np.float64); Nr = N.astype(np.float64)
                same = (np.isnan(Pr) & np.isnan(Nr)) | (Pr == Nr)
                bad |= ~both & ~same
        elif nonfinite == "loose":
            bad |= (pf != nf) & ~np.isfinite(atol_a)
            bad |= (pf != nf) & np.isfinite(atol_a)
    if np.any(bad):
        i = tuple(int(t) for t in np.argwhere(bad)[0])
        return "%d/%d differ, at %s pc=%r ref=%r (atol=%.3g rtol=%.3g)" % (int(bad.sum()), bad.size, i, P[i], N[i], float(atol_a[i]), rtol)
    return None


# ------------------------------------------------------------------------------------ dtype rules
def weak_dt(x, other):
    """dtype name of operand x in pc's promotion, python scalars weak"""
    if isinstance(x, bool): return "bool"
    if isinstance(x, int): return other if is_int(other) and kind(other) != "b" else ("int8" if kind(other) == "b" else other)
    if isinstance(x, float): return other if kind(other) in "fc" else "float64"
    if isinstance(x, complex):
        if kind(other) == "c": return other
        if kind(other) == "f": return "complex_float%d" % bits(other)
        return "complex_float64"
    if isinstance(x, (np.ndarray, np.generic)): return np_name(x.dtype)
    return str(x.dtype)


def float_rule(dts):
    fl = [d for d in dts if kind(d) in "fc"]
    it = [d for d in dts if kind(d) in "biu"]
    if not fl: return None
    prec = min(fprec(d) for d in fl)
    for d in it:
        need = 32 if bits(d) <= 16 else 64
        prec = max(prec, need)
    cx = any(kind(d) == "c" for d in fl)
    return ("complex_float%d" if cx else "float%d") % prec


def odt(x):
    if is_pc(x): return str(x.dtype)
    if isinstance(x, (np.ndarray, np.generic)): return np_name(x.dtype)
    return {bool: "pybool", int: "pyint", float: "pyfloat", complex: "pycomplex"}[type(x)]


# ------------------------------------------------------------------------------------ context
class Ctx:
    def __init__(self, seed, verbose=False):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.trace = []
        self.fails = []
        self.verbose = verbose
        self.steps = 0
        self.cover = {}

    def log(self, s):
        self.trace.append(s)
        if self.verbose: print("   ", s, flush=True)

    def fail(self, kind_, sig, detail, operands=()):
        rec = {"seed": self.seed, "step": len(self.trace), "kind": kind_, "sig": "%s|%s" % (kind_, sig),
               "detail": str(detail)[:1200], "operands": [o if isinstance(o, str) else desc(o) for o in operands],
               "trace": list(self.trace)}
        self.fails.append(rec)
        if self.verbose:
            try:
                np.savez("dbg_%d_%d.npz" % (self.seed, len(self.fails)), **{"op%d" % i: np.asarray(o) for i, o in enumerate(operands) if not isinstance(o, str)})
            except Exception as e:
                print("dbg save failed", e)
            print("   !!! FAIL", rec["sig"], "\n      ", rec["detail"], "\n       operands:", rec["operands"], flush=True)


def call(f):
    try:
        with np.errstate(all="ignore"):
            return f(), None
    except Exception as e:
        return None, e


def structured(p):
    return is_pc(p) and not isinstance(p, (pc.DenseMatrix, pc.DenseVector))


def has_struct_zero_rule(ops):
    return any(structured(o) for o in ops)


# ------------------------------------------------------------------------------------ the operations
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def rand_scalar(rng, cur_dt):
    r = rng.random()
    if r < 0.3:
        return int(rng.choice([0, 1, -1, 2, 3, -2, 7, 100, 127, 128, -129, 255, 300, 32767, 40000, 2 ** 31 - 1, 2 ** 31, -2 ** 31 - 1, 2 ** 40, 2 ** 62, -2 ** 63]))
    if r < 0.55:
        return float(rng.choice([0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 0.1, -3.25, 1e10, 1e-20, np.inf, -np.inf, np.nan, 1e300, 1e-300, 5e-324, 3.4e38, 1e-45]))
    if r < 0.65:
        return complex(rng.choice([1j, 2 + 0j, 0.5 - 1.5j, -1 + 0j, 0j, 1 + 1j, complex(np.inf, 0), complex(0, np.nan), -0.0 + 0j]))
    if r < 0.7:
        return bool(rng.random() < 0.5)
    dt = str(rng.choice(DTYPES))
    v = gen_values(rng, dt, (1,), str(rng.choice(["small", "small", "normal", "extreme", "mag"])))
    return v[0]


def expected_int_dtype_ok(pdt, ndt, lo, hi):
    if not is_int(pdt): return False
    if not dtype_holds(pdt, lo, hi): return False
    if ndt is not None and is_int(ndt) and kind(ndt) != "b" and bits(pdt) < bits(ndt): return False
    return True


def compare_arith(ctx, name, P, x, y, op, xn, yn, ops_desc):
    """P: pc result of x op y. xn, yn: numpy-side values of operands (arrays or scalars)."""
    dx, dy = odt(x), odt(y)
    wx = weak_dt(x, dy if not dy.startswith("py") else "int64")
    wy = weak_dt(y, dx if not dx.startswith("py") else "int64")
    # numpy reference (numpy 2 semantics)
    Nref, nexc = call(lambda: OPS[op](xn, yn))
    pdt = str(P.dtype)
    Pn = np.asarray(P)
    intop = is_int(wx) and is_int(wy) and op != "/"
    if intop:
        if wx == "bool" and wy == "bool" and op == "*":
            E = np.logical_and(xn, yn)
            m = cmp_exact(Pn, E)
            if m: ctx.fail("value", name + "|bool*bool", m, ops_desc)
            if pdt != "bool": ctx.fail("dtype", name + "|bool*bool|" + pdt, "bool*bool gave %s" % pdt, ops_desc)
            return
        A = to_obj(np.asarray(xn)) if not isinstance(xn, (int, bool)) else int(xn)
        B = to_obj(np.asarray(yn)) if not isinstance(yn, (int, bool)) else int(yn)
        E = np.asarray(OPS[op](A, B), dtype=object) if not (isinstance(A, int) and isinstance(B, int)) else None
        if E is None: return
        m = cmp_exact(Pn, E)
        if m: ctx.fail("value", name + "|int", m, ops_desc)
        lo, hi = int_range(E)
        ndt = np_name(Nref.dtype) if Nref is not None and hasattr(Nref, "dtype") else None
        if (wx == "bool" and isinstance(y, int)) or (wy == "bool" and isinstance(x, int)): ndt = None   # documented: smallest dtype for the value
        if not expected_int_dtype_ok(pdt, ndt, lo, hi):
            ctx.fail("dtype", "%s|int|pc=%s|np=%s" % (name, pdt, ndt), "int result dtype %s; numpy %s; exact range [%d,%d]; operands %s %s" % (pdt, ndt, lo, hi, wx, wy), ops_desc)
        return
    # float / complex result
    exp = float_rule([wx, wy]) or "float64"
    if is_int(wx) and is_int(wy) and op == "/":
        # divide doc: float32 for bool / 8 / 16-bit integers, float64 for 32 / 64-bit; (observed: a Python int gives float64)
        ints = [d for d, o in ((wx, x), (wy, y)) if not (isinstance(o, int) and not isinstance(o, bool))]
        exp = "float64" if any(bits(d) >= 32 for d in ints) else "float32"
    ndt = np_name(Nref.dtype) if Nref is not None and hasattr(Nref, "dtype") else None
    if pdt != exp and pdt != ndt:
        ctx.fail("dtype", "%s|pc=%s|rule=%s|np=%s" % (name, pdt, exp, ndt), "float result dtype %s, documented rule %s, numpy %s; operands %s %s" % (pdt, exp, ndt, wx, wy), ops_desc)
    # references: (a) compute in double from exported operands, round to pc dtype; (b) cast operands to pc dtype first
    tgt = NPD.get(pdt, np.complex128)
    hi_t = np.complex128 if kind(pdt) == "c" else np.float64
    def conv(v, t):
        if isinstance(v, (bool, int, float, complex)) and not isinstance(v, np.generic):
            if t in (np.float32, np.float64) and isinstance(v, complex): return v
            return v
        a = np.asarray(v)
        if a.dtype.kind == "c" and np.dtype(t).kind == "f": return a
        return a.astype(t)
    with np.errstate(all="ignore"):
        try:
            Ra = np.asarray(OPS[op](conv(xn, hi_t), conv(yn, hi_t))).astype(tgt)
        except Exception:
            Ra = None
        try:
            xb = conv(xn, tgt); yb = conv(yn, tgt)
            if isinstance(xb, float) and tgt == np.float32: xb = np.float32(xb)
            if isinstance(yb, float) and tgt == np.float32: yb = np.float32(yb)
            Rb = np.asarray(OPS[op](xb, yb)).astype(tgt)
        except Exception:
            Rb = None
    if Ra is None and Rb is None: return
    eps = EPS[fprec(pdt)]
    rtol = 4 * eps
    sub = float(np.finfo(np.float32 if fprec(pdt) == 32 else np.float64).smallest_subnormal)
    struct = has_struct_zero_rule([x, y])
    refs = [np.broadcast_to(R, Pn.shape) for R in (Ra, Rb) if R is not None]
    ok = None
    for R in refs:
        m_ = ok_mask(Pn, R, 4 * sub, rtol, complex_loose=(kind(pdt) == "c"))
        ok = m_ if ok is None else (ok | m_)
    if struct:
        with np.errstate(all="ignore"):
            for R in refs:
                ok |= (Pn == 0) & ~np.isfinite(R)      # documented: structural zero stays 0 under inf / nan
    if not np.all(ok):
        if scaled_low(x) or scaled_low(y):
            ctx.fail("known38", name, report_bad(Pn, refs[0], ok), ops_desc); return
        ctx.fail("value", "%s|%s" % (name, "float" if kind(pdt) == "f" else "complex"), report_bad(Pn, refs[0], ok), ops_desc)
        return
    if kind(pdt) == "f" and not struct and len(refs) == 2 and Pn.size:
        with np.errstate(all="ignore"):
            agree = np.signbit(refs[0]) == np.signbit(refs[1])
        sz = signzero_check(np.where(agree, Pn, np.abs(Pn)), np.where(agree, refs[0], np.abs(refs[0])))
        if sz: ctx.fail("signzero", name, sz, ops_desc)


def scaled_low(o):
    try:
        return is_pc(o) and kind(str(o.dtype)) in "fc" and fprec(str(o.dtype)) == 32 and o.scalar != 1
    except Exception:
        return False


def ok_mask(P, R, atol, rtol, complex_loose=False):
    """per-element: |P-R| <= atol + rtol|R| when both finite; non-finite: same (nan/nan, +-inf equal); complex: both non-finite"""
    P = np.asarray(P); R = np.asarray(R)
    with np.errstate(all="ignore"):
        Pc = P.astype(np.complex128); Rc = R.astype(np.complex128)
        pf = np.isfinite(Pc); rf = np.isfinite(Rc)
        close = pf & rf & (np.abs(Pc - Rc) <= atol + rtol * np.abs(Rc))
        if complex_loose or np.iscomplexobj(P) or np.iscomplexobj(R):
            nonf = ~pf & ~rf
        else:
            Pr = P.astype(np.float64); Rr = R.astype(np.float64)
            nonf = (~pf & ~rf) & ((np.isnan(Pr) & np.isnan(Rr)) | (Pr == Rr))
    return close | nonf


def report_bad(P, R, ok):
    bad = ~np.asarray(ok)
    if bad.ndim == 0:
        return "pc=%r ref=%r" % (P, R)
    i = tuple(int(t) for t in np.argwhere(bad)[0])
    return "%d/%d differ, at %s pc=%r ref=%r" % (int(bad.sum()), bad.size, i, P[i], R[i])


def decorate(ctx, p):
    """random O(1) views on a fresh operand"""
    rng = ctx.rng
    if not is_pc(p) or rng.random() < 0.6: return p
    names = []
    for _ in range(int(rng.integers(1, 3))):
        r = str(rng.choice(["T", "H", "conj", "scal", "neg", "win"]))
        try:
            if r == "T": q = p.T
            elif r == "H": q = p.H
            elif r == "conj": q = p.conj()
            elif r == "neg":
                if kind(str(p.dtype)) == "b": continue
                q = -p
            elif r == "scal":
                k = str(p.dtype)
                sc = rng.choice([2, -1, 3, 0.5, -2.0, 4.0, 0.25]) if kind(k) in "fc" else rng.choice([2, -1, 3])
                q = sc.item() * p; r = "scal(%r)" % sc.item()
            else:
                continue
        except Exception:
            continue
        if tuple(q.shape) != tuple(p.shape):
            continue
        p = q; names.append(r)
    if names: ctx.log("  decorated: .%s" % ".".join(names))
    return p


def partner_operand(ctx, cur, broadcast=True):
    """a fresh operand (pc object of other dtype/class, numpy array, or list) compatible for elementwise ops"""
    rng = ctx.rng
    sh = tuple(cur.shape)
    r = rng.random()
    if len(sh) == 1 or isinstance(cur, pc.VectorBase):
        if len(sh) == 2:  # transposed vector (1, n) etc
            return np.asarray(gen_values(rng, str(rng.choice(DTYPES)), sh)), "nd"
        if r < 0.75:
            p, how = make_vector(ctx, n=sh[0])
            return p, how
        return gen_values(rng, str(rng.choice(DTYPES)), sh), "nd"
    if r < 0.6:
        cls = None if sh[0] == sh[1] else "dense"
        p, how = make_matrix(ctx, shape=sh, cls=cls)
        return decorate(ctx, p), how
    if r < 0.7 and broadcast:
        p, how = make_matrix(ctx, shape=(1, sh[1]), cls="dense"); return p, "row " + how
    if r < 0.78 and broadcast:
        p, how = make_matrix(ctx, shape=(sh[0], 1), cls="dense"); return p, "col " + how
    if r < 0.85 and broadcast:
        p, how = make_vector(ctx, n=sh[1]); return p, "vec " + how
    return gen_values(rng, str(rng.choice(DTYPES)), sh), "nd"


def op_arith(ctx, cur):
    rng = ctx.rng
    op = str(rng.choice(["+", "-", "*", "/", "+", "-", "*"]))
    if rng.random() < 0.45:
        y = rand_scalar(rng, str(cur.dtype)); yhow = "scalar"
    else:
        y, yhow = partner_operand(ctx, cur)
    rev = rng.random() < 0.35
    x, y = (y, cur) if rev else (cur, y)
    form = str(rng.choice(["op"] * 5 + ["func", "inplace"]))
    if form == "inplace" and not is_pc(x): form = "op"
    ctx.log("arith %s %s %s [%s, %s]" % (desc(x), op, desc(y), form, yhow))
    xn, yn = ex(x), ex(y)
    if form == "func":
        fn = {"+": pc.add, "-": pc.subtract, "*": pc.multiply, "/": pc.divide}[op]
        P, pexc = call(lambda: fn(x, y))
    elif form == "inplace":
        def f():
            t = x
            if op == "+": t += y
            elif op == "-": t -= y
            elif op == "*": t *= y
            else: t /= y
            return t
        P, pexc = call(f)
    else:
        P, pexc = call(lambda: OPS[op](x, y))
    N, nexc = call(lambda: OPS[op](xn, yn))
    name = "arith" + op
    if pexc is not None:
        handle_pc_exc(ctx, name, pexc, nexc, [x, y], xn, yn, op)
        return None
    if not is_pc(P):
        ctx.fail("type", name, "result is %s" % type(P).__name__, [x, y]); return None
    exp_shape = np.broadcast_shapes(np.shape(xn), np.shape(yn)) if nexc is None or not isinstance(nexc, ValueError) else None
    if exp_shape is not None and tuple(P.shape) != tuple(exp_shape):
        ctx.fail("shape", name, "pc shape %s numpy %s" % (P.shape, exp_shape), [x, y]); return None
    if nexc is not None and not isinstance(nexc, (OverflowError, TypeError)):
        ctx.fail("np_raises", name + "|" + type(nexc).__name__, "numpy raised %s: %s, pc returned %s" % (type(nexc).__name__, str(nexc)[:200], desc(P)), [x, y])
        return P
    compare_arith(ctx, name, P, x, y, op, xn, yn, [x, y])
    return P


def handle_pc_exc(ctx, name, pexc, nexc, ops, xn=None, yn=None, op=None):
    if nexc is not None:
        return  # both raise
    # integer overflow past 64 bits is allowed (OverflowError)
    if isinstance(pexc, OverflowError) and op in ("+", "-", "*") and xn is not None:
        try:
            A = to_obj(np.asarray(xn)) if not isinstance(xn, (int, bool)) else int(xn)
            B = to_obj(np.asarray(yn)) if not isinstance(yn, (int, bool)) else int(yn)
            E = np.asarray(OPS[op](A, B), dtype=object)
            lo, hi = int_range(E)
            if lo < -2 ** 63 or hi >= 2 ** 63: return
        except Exception:
            pass
    ctx.fail("pc_raises", "%s|%s|%s" % (name, type(pexc).__name__, str(pexc)[:60]), "pc raised %s: %s; numpy succeeded" % (type(pexc).__name__, str(pexc)[:300]), ops)


def op_matmul(ctx, cur):
    rng = ctx.rng
    sh = tuple(cur.shape)
    isvec = isinstance(cur, pc.VectorBase) and len(sh) == 1
    r = rng.random()
    if isvec:
        n = sh[0]
        if r < 0.4:
            m = pick_size(rng, cap=257 if n > 300 else None)
            B, how = make_matrix(ctx, shape=(n, m) if rng.random() < 0.5 or n != m else (n, n), cls=None if rng.random() < 0.5 and m == n else "dense")
            x, y = cur, B
        elif r < 0.7:
            m = pick_size(rng, cap=257 if n > 300 else None)
            B, how = make_matrix(ctx, shape=(m, n), cls="dense" if m != n else None)
            x, y = B, cur
        else:
            B, how = make_vector(ctx, n=n); x, y = cur, B
    else:
        rows, cols = sh
        if r < 0.45:
            m = pick_size(rng, cap=129 if max(rows, cols) > 300 else None)
            if rng.random() < 0.5 and rows == cols: m = cols
            B, how = make_matrix(ctx, shape=(cols, m), cls=None if cols == m else "dense")
            x, y = cur, B
        elif r < 0.65:
            m = pick_size(rng, cap=129 if max(rows, cols) > 300 else None)
            B, how = make_matrix(ctx, shape=(m, rows), cls=None if rows == m else "dense")
            x, y = B, cur
        elif r < 0.82:
            B, how = make_vector(ctx, n=cols); x, y = cur, B
        elif r < 0.92:
            B, how = make_vector(ctx, n=rows); x, y = B, cur
        else:
            B = gen_values(rng, str(rng.choice(DTYPES)), (cols,) if rng.random() < 0.5 else (cols, int(rng.integers(1, 4)))); how = "nd"
            x, y = cur, B
    form = str(rng.choice(["@", "@", "matmul", "dot"]))
    ctx.log("matmul %s @ %s [%s]" % (desc(x), desc(y), form))
    xn, yn = ex(x), ex(y)
    if form == "matmul": P, pexc = call(lambda: pc.matmul(x, y))
    elif form == "dot" and is_pc(x) and isinstance(x, pc.MatrixBase): P, pexc = call(lambda: x.dot(y))
    else: P, pexc = call(lambda: x @ y)
    N, nexc = call(lambda: np.matmul(xn, yn))
    return finish_matmul(ctx, "matmul", P, pexc, N, nexc, x, y, xn, yn)


def tvec(o):
    return isinstance(o, pc.VectorBase) and len(o.shape) == 2


def finish_matmul(ctx, name, P, pexc, N, nexc, x, y, xn, yn):
    dx, dy = odt(x), odt(y)
    if (tvec(x) or tvec(y)) and (pexc is not None or np.shape(np.asarray(P)) != np.shape(N)):
        ctx.fail("known36", name + "|transposed-vector", "pc %s / numpy shape %s" % (pexc if pexc is not None else np.shape(np.asarray(P)), np.shape(N)), [x, y])
        return None
    intop = is_int(dx) and is_int(dy)
    E = None
    if intop and nexc is None:
        E = exact_matmul(xn, yn)
    if pexc is not None:
        if nexc is not None: return None
        if intop and isinstance(pexc, OverflowError):
            lo, hi = int_range(E)
            if lo < -2 ** 63 or hi >= 2 ** 63: return None
            ctx.fail("pc_raises", "%s|OverflowError|fits" % name, "pc raised OverflowError: %s; exact range [%d, %d] fits int64" % (str(pexc)[:200], lo, hi), [x, y])
            return None
        ctx.fail("pc_raises", "%s|%s|%s" % (name, type(pexc).__name__, str(pexc)[:60]), "pc raised %s: %s; numpy ok" % (type(pexc).__name__, str(pexc)[:300]), [x, y])
        return None
    if nexc is not None:
        ctx.fail("np_raises", "%s|%s" % (name, type(nexc).__name__), "numpy raised %s: %s, pc returned %s" % (type(nexc).__name__, str(nexc)[:200], desc(P)), [x, y])
        return None
    Pn = np.asarray(P) if is_pc(P) else np.asarray(P)
    if Pn.shape != np.shape(N):
        # documented: transposed (1,k) vector gives (1,n) row
        ctx.fail("shape", name + "|pc%s|np%s" % (Pn.shape, np.shape(N)), "shape pc=%s numpy=%s" % (Pn.shape, np.shape(N)), [x, y])
        return P if is_pc(P) else None
    if intop:
        if dx == "bool" and dy == "bool" and kind(np_name(np.asarray(N).dtype)) == "b":
            pass
        m = cmp_exact(Pn, E)
        if m: ctx.fail("value", name + "|int", m, [x, y])
        if is_pc(P):
            lo, hi = int_range(E)
            pdt = str(P.dtype)
            ndt = np_name(N.dtype)
            if not is_int(pdt) or not dtype_holds(pdt, lo, hi) or (kind(ndt) == "i" and bits(pdt) < bits(ndt) and not (dx == "bool" and dy == "bool")):
                ctx.fail("dtype", "%s|int|pc=%s|np=%s" % (name, pdt, ndt), "int matmul dtype %s numpy %s range [%d,%d]" % (pdt, ndt, lo, hi), [x, y])
        else:
            if not isinstance(P, int): ctx.fail("type", name + "|scalar", "int dot gives %s" % type(P).__name__, [x, y])
        return P if is_pc(P) else None
    # float
    exp = float_rule([dx, dy])
    pdt = str(P.dtype) if is_pc(P) else exp
    ndt = np_name(np.asarray(N).dtype)
    if is_pc(P) and pdt != exp and pdt != ndt:
        ctx.fail("dtype", "%s|pc=%s|rule=%s|np=%s" % (name, pdt, exp, ndt), "matmul dtype pc %s rule %s numpy %s" % (pdt, exp, ndt), [x, y])
    if not is_pc(P):
        want = complex if kind(exp) == "c" else float
        if type(P) is not want: ctx.fail("type", name + "|scalar", "vector dot gives %s, expected %s" % (type(P).__name__, want.__name__), [x, y])
    hi_t = np.complex128 if (np.iscomplexobj(xn) or np.iscomplexobj(yn)) else np.float64
    lo_t = NPD.get(pdt, np.float64)
    k = np.shape(xn)[-1] if np.ndim(xn) else 1
    eps = EPS[fprec(pdt)] if kind(pdt) in "fc" else EPS[64]
    fi = np.finfo(np.float32 if fprec(pdt) == 32 else np.float64)
    fmax = float(fi.max); sub = float(fi.smallest_subnormal)
    ok = None
    with np.errstate(all="ignore"):
        for route in ("double", "castfirst"):
            if route == "double":
                Xa = np.asarray(xn).astype(hi_t); Ya = np.asarray(yn).astype(hi_t)
            else:
                Xa = np.asarray(xn).astype(lo_t).astype(hi_t) if np.asarray(xn).dtype.kind != "c" or np.dtype(lo_t).kind == "c" else np.asarray(xn).astype(hi_t)
                Ya = np.asarray(yn).astype(lo_t).astype(hi_t) if np.asarray(yn).dtype.kind != "c" or np.dtype(lo_t).kind == "c" else np.asarray(yn).astype(hi_t)
            R = np.matmul(Xa, Ya)
            S = np.matmul(np.abs(Xa), np.abs(Ya))
            atol = (3 * k + 8) * eps * S + 4 * k * sub
            skip = ~np.isfinite(S) | (S > 1e-3 * fmax)       # inf / nan / near-overflow inputs: order-dependent
            m_ = ok_mask(Pn, R, atol, 0.0) | skip
            ok = m_ if ok is None else (ok | m_)
    if not np.all(ok):
        if scaled_low(x) or scaled_low(y):
            ctx.fail("known38", name, report_bad(Pn, R, ok), [x, y])
        else:
            ctx.fail("value", name + "|" + ("complex" if hi_t == np.complex128 else "float"), report_bad(Pn, R, ok), [x, y])
    return P if is_pc(P) else None


def op_view(ctx, cur):
    rng = ctx.rng
    r = str(rng.choice(["T", "T", "H", "conj", "transpose", "neg", "pos_copy"]))
    ctx.log("view %s .%s" % (desc(cur), r))
    n = ex(cur)
    isvec = isinstance(cur, pc.VectorBase)
    if r == "T": P, e = call(lambda: cur.T)
    elif r == "H": P, e = call(lambda: cur.H)
    elif r == "conj": P, e = call(lambda: cur.conj())
    elif r == "transpose": P, e = call(lambda: cur.transpose())
    elif r == "neg": P, e = call(lambda: -cur)
    else: P, e = call(lambda: cur.copy())
    if e is not None:
        if r == "neg" and kind(str(cur.dtype)) == "b": return None   # numpy raises for -bool too
        if r == "neg" and isinstance(e, OverflowError) and str(cur.dtype) == "int64" and n.size and n.min() == np.iinfo(np.int64).min: return None  # documented: no wrap
        ctx.fail("pc_raises", "view|%s|%s" % (r, type(e).__name__), "%s raised %s: %s" % (r, type(e).__name__, e), [cur]); return None
    with np.errstate(all="ignore"):
        if r in ("T", "transpose"):
            E = n.T if n.ndim == 2 else n.reshape(1, -1)
            if isvec and n.ndim == 2 and n.shape[0] == 1: E = n.reshape(-1)
        elif r == "H":
            E = n.conj().T if n.ndim == 2 else n.reshape(1, -1).conj()
            if isvec and n.ndim == 2 and n.shape[0] == 1: E = n.reshape(-1).conj()
        elif r == "conj": E = n.conj()
        elif r == "neg": E = -to_obj(n) if n.dtype.kind in "iub" else -n
        else: E = n
    Pn = np.asarray(P)
    m = cmp_exact(Pn, E)
    if m: ctx.fail("value", "view|" + r, m, [cur])
    elif r == "neg" and not structured(cur):
        s = signzero_check(Pn, E)
        if s: ctx.fail("signzero", "view|neg", s, [cur])
    if r != "neg" and str(P.dtype) != str(cur.dtype):
        ctx.fail("dtype", "view|%s" % r, "dtype changed %s -> %s" % (cur.dtype, P.dtype), [cur])
    return P


def rand_slice(rng, n):
    r = rng.random()
    if n == 0: return slice(None)
    if r < 0.2: return slice(None, None, -1)
    if r < 0.35: return slice(int(rng.integers(-n, n)), None)
    if r < 0.5: return slice(None, int(rng.integers(-n, n + 1)))
    if r < 0.65:
        st = int(rng.choice([2, 3, -2, -3, 5, 7, 64, -65]))
        return slice(int(rng.integers(-n, n)) if rng.random() < 0.5 else None, None, st)
    if r < 0.85:
        a = int(rng.integers(0, n)); b = int(rng.integers(a, n + 1)); return slice(a, b)
    a = int(rng.integers(-n, 0)); return slice(a, None, int(rng.choice([1, 2, -1])))


def op_slice(ctx, cur):
    rng = ctx.rng
    sh = tuple(cur.shape)
    isvec = isinstance(cur, pc.VectorBase)
    if isvec or len(sh) == 1:
        key = rand_slice(rng, sh[-1])
        if len(sh) == 2: key = (slice(None), key)
    else:
        r = rng.random()
        if r < 0.25 and sh[0] == sh[1] and sh[0] > 0:
            a = int(rng.integers(0, sh[0])); b = int(rng.integers(a, sh[0] + 1)); key = (slice(a, b), slice(a, b))
        elif r < 0.35 and sh[0] > 0:
            key = (int(rng.integers(-sh[0], sh[0])), rand_slice(rng, sh[1]))
        elif r < 0.45 and sh[1] > 0:
            key = (rand_slice(rng, sh[0]), int(rng.integers(-sh[1], sh[1])))
        else:
            key = (rand_slice(rng, sh[0]), rand_slice(rng, sh[1]))
    ctx.log("slice %s [%s]" % (desc(cur), key))
    n = ex(cur)
    P, e = call(lambda: cur[key])
    E, ne = call(lambda: n[key])
    if e is not None:
        if ne is None:
            ctx.fail("pc_raises", "slice|%s|%s" % (type(e).__name__, str(e)[:50]), "pc raised %s: %s for key %s" % (type(e).__name__, e, key), [cur])
        return None
    if ne is not None:
        ctx.fail("np_raises", "slice", "numpy raised %s for key %s" % (ne, key), [cur]); return None
    Pn = np.asarray(P)
    m = cmp_exact(Pn, E)
    if m: ctx.fail("value", "slice", m + " key=%s" % (key,), [cur])
    if is_pc(P) and str(P.dtype) != str(cur.dtype):
        ctx.fail("dtype", "slice", "dtype %s -> %s" % (cur.dtype, P.dtype), [cur])
    return P if is_pc(P) else None


def op_compare(ctx, cur):
    rng = ctx.rng
    op = str(rng.choice(["==", "!=", "<", "<=", ">", ">="]))
    if rng.random() < 0.5:
        y = rand_scalar(rng, str(cur.dtype))
    else:
        y, _ = partner_operand(ctx, cur)
    rev = rng.random() < 0.3
    x, y = (y, cur) if rev else (cur, y)
    f = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}[op]
    ctx.log("compare %s %s %s" % (desc(x), op, desc(y)))
    xn, yn = ex(x), ex(y)
    P, e = call(lambda: f(x, y))
    N, ne = call(lambda: f(xn, yn))
    if e is not None:
        if ne is None: ctx.fail("pc_raises", "compare|%s" % type(e).__name__, "pc raised %s: %s" % (type(e).__name__, e), [x, y])
        return None
    if ne is not None or not isinstance(N, np.ndarray):
        if is_pc(P): return None
        return None
    if not is_pc(P):
        ctx.fail("type", "compare", "result %r" % type(P), [x, y]); return None
    # exact reference: numpy compares ints exactly; int vs float: docs say float64 (numpy too)
    m = cmp_exact(np.asarray(P), N)
    if m:
        lowf = [o for o in (x, y) if is_pc(o) and kind(str(o.dtype)) in "fc" and fprec(str(o.dtype)) == 32]
        pyf = [o for o in (x, y) if isinstance(o, (float, complex)) and not isinstance(o, np.generic)]
        if (lowf and pyf and complex(np.complex64(pyf[0])) != complex(pyf[0])) or any(scaled_low(o) for o in (x, y)):
            ctx.fail("known38", "compare" + op, m, [x, y]); return P
        ctx.fail("value", "compare" + op, m, [x, y])
    if str(P.dtype) != "bool": ctx.fail("dtype", "compare", "dtype %s" % P.dtype, [x, y])
    return P


def rel_sum_tol(a, eps, n):
    with np.errstate(all="ignore"):
        return (n + 4) * eps * float(np.sum(np.abs(a.astype(np.complex128)))) + 1e-300


def op_reduce(ctx, cur):
    rng = ctx.rng
    sh = tuple(cur.shape)
    what = str(rng.choice(["sum", "sum", "sumaxis", "max", "min", "mean", "meanaxis", "norm", "trace", "any", "all"]))
    n = ex(cur)
    dt = str(cur.dtype)
    if what == "trace" and (len(sh) != 2 or isinstance(cur, pc.VectorBase)): what = "sum"
    if what == "norm" and tvec(cur): what = "sum"
    if what in ("sumaxis", "meanaxis") and (len(sh) == 1 or isinstance(cur, pc.VectorBase)): what = what[:-4]
    ctx.log("reduce %s %s" % (what, desc(cur)))
    if what == "sum":
        form = rng.random()
        P, e = call(lambda: pc.sum(cur) if form < 0.5 else cur.sum())
        if is_int(dt): E = sum(int(v) for v in n.flat) if n.size else 0; N = None
        else:
            with np.errstate(all="ignore"): N = np.sum(n.astype(np.complex128 if kind(dt) == "c" else np.float64))
    elif what == "sumaxis":
        ax = int(rng.choice([0, 1, -1]))
        P, e = call(lambda: cur.sum(axis=ax))
        with np.errstate(all="ignore"):
            N = np.sum(to_obj(n), axis=ax) if is_int(dt) else np.sum(n.astype(np.complex128 if kind(dt) == "c" else np.float64), axis=ax)
            NN = np.sum(n, axis=ax)
    elif what in ("max", "min"):
        P, e = call(lambda: getattr(pc, what)(cur) if rng.random() < 0.5 else getattr(cur, what)())
        N, ne = call(lambda: getattr(np, what)(n))
        if ne is not None:
            if e is None: ctx.fail("np_raises", what, "numpy raised %s pc gave %r" % (ne, P), [cur])
            return None
    elif what == "mean":
        P, e = call(lambda: cur.mean())
        with np.errstate(all="ignore"):
            N = np.mean(to_obj(n)) if (is_int(dt) and n.size) else np.mean(n.astype(np.complex128 if kind(dt) == "c" else np.float64))
    elif what == "meanaxis":
        ax = int(rng.choice([0, 1]))
        P, e = call(lambda: cur.mean(axis=ax))
        with np.errstate(all="ignore"):
            N = np.mean(n.astype(np.complex128 if kind(dt) == "c" else np.float64), axis=ax)
            NN = np.mean(n, axis=ax)
    elif what == "norm":
        if len(sh) == 2: ordv = rng.choice([None, "fro", 1, -1, np.inf, -np.inf, 2, -2, "nuc"])
        else: ordv = rng.choice([None, 1, 2, 3, 0.5, np.inf, -np.inf, 0])
        if isinstance(ordv, (np.integer, np.floating)): ordv = ordv.item()
        if ordv in (2, -2, "nuc") and len(sh) == 2 and max(sh) > 513: ordv = "fro"
        ctx.log("  ord=%r" % (ordv,))
        if n.size == 0 and ordv in (np.inf, -np.inf): return None   # known 36
        P, e = call(lambda: pc.norm(cur, ordv))
        N, ne = call(lambda: np.linalg.norm(n.astype(np.complex128 if kind(dt) == "c" else np.float64), ordv))
        if ne is not None:
            if e is None: ctx.fail("np_raises", "norm|%r" % (ordv,), "numpy raised %s, pc %r" % (ne, P), [cur])
            return None
    elif what == "trace":
        P, e = call(lambda: pc.trace(cur) if rng.random() < 0.5 else cur.trace())
        if is_int(dt): N = sum(int(v) for v in np.diagonal(n).flat)
        else:
            with np.errstate(all="ignore"): N = np.trace(n.astype(np.complex128 if kind(dt) == "c" else np.float64))
    else:  # any / all
        if tvec(cur): return None
        ax = None if rng.random() < 0.6 or len(sh) == 1 else int(rng.choice([0, 1]))
        P, e = call(lambda: getattr(cur, what)() if ax is None else getattr(cur, what)(axis=ax))
        N = getattr(np, what)(n, axis=ax)
    if e is not None:
        if what in ("max", "min") or (what == "norm"): pass
        if what in ("mean",) and n.size == 0: return None
        if what == "sumaxis" and isinstance(e, OverflowError) and is_int(dt):
            if any(abs(int(v)) >= 2 ** 63 for v in np.asarray(N).flat): return None   # documented OverflowError (its message names matmul)
        if what == "norm" and type(e).__name__ == "LinAlgError" and not np.all(np.isfinite(n)): return None
        ctx.fail("pc_raises", "reduce|%s|%s|%s" % (what, type(e).__name__, str(e)[:50]), "%s raised %s: %s" % (what, type(e).__name__, e), [cur])
        return None
    # compare
    if what in ("sum", "sumaxis") and kind(dt) in "fc" and n.size >= 1000 and e is None:
        # documented: float sums are deterministic for any thread count
        th0 = pc.get_num_threads()
        th1 = 1 if th0 != 1 else 3
        pc.set_num_threads(th1)
        try:
            P2 = cur.sum() if what == "sum" else cur.sum(axis=ax)
        finally:
            pc.set_num_threads(th0)
        a1 = np.asarray(P); a2 = np.asarray(P2)
        if a1.tobytes() != a2.tobytes() and not (np.all(np.isnan(a1) == np.isnan(a2)) and np.array_equal(a1, a2, equal_nan=True)):
            ctx.fail("value", "sum|threads|%s" % dt, "sum differs between %d and %d threads: %r vs %r" % (th0, th1, a1.ravel()[:3], a2.ravel()[:3]), [cur])
    if what == "sum" and is_int(dt):
        if not isinstance(P, int) or isinstance(P, bool) or P != E:
            ctx.fail("value", "sum|int", "pc %r exact %r" % (P, E), [cur])
        return None
    if what in ("sumaxis",):
        Pn = np.asarray(P)
        if is_int(dt):
            m = cmp_exact(Pn, N)
            if m: ctx.fail("value", "sumaxis|int", m, [cur])
            if str(P.dtype) != np_name(NN.dtype): ctx.fail("dtype", "sumaxis|pc=%s|np=%s" % (P.dtype, NN.dtype), "", [cur])
        else:
            eps = EPS[fprec(dt)]
            with np.errstate(all="ignore"):
                At = np.sum(np.abs(n.astype(np.complex128)), axis=ax) * (sh[ax] + 4) * eps + 1e-300
            m = cmp_tol(Pn, N, At, 0, nonfinite="strict" if kind(dt) == "f" else "loose")
            if m: ctx.fail("value", "sumaxis|%s" % dt, m, [cur])
            if str(P.dtype) != np_name(NN.dtype): ctx.fail("dtype", "sumaxis|pc=%s|np=%s" % (P.dtype, NN.dtype), "", [cur])
        return P
    if what in ("max", "min"):
        if is_int(dt):
            if P != N or type(P) not in (int, bool): ctx.fail("value", what + "|int", "pc %r np %r" % (P, N), [cur])
        else:
            ok = (P == N) or (P != P and N != N) or (isinstance(N, complex) or np.iscomplexobj(N)) and np.isnan(N) and P != P
            if not ok: ctx.fail("value", what + "|" + dt, "pc %r np %r" % (P, N), [cur])
        return None
    if what == "any" or what == "all":
        m = cmp_exact(np.asarray(P), np.asarray(N))
        if m: ctx.fail("value", what, m, [cur])
        return P if is_pc(P) else None
    if what == "meanaxis":
        eps = EPS[fprec(dt)] if kind(dt) in "fc" else EPS[64]
        with np.errstate(all="ignore"):
            At = np.mean(np.abs(n.astype(np.complex128)), axis=ax) * (sh[ax] + 4) * eps + 1e-300
        m = cmp_tol(np.asarray(P), N, At, 0, nonfinite="strict" if kind(dt) != "c" else "loose")
        if m: ctx.fail("value", "meanaxis|%s" % dt, m, [cur])
        if str(P.dtype) != np_name(NN.dtype): ctx.fail("dtype", "meanaxis|pc=%s|np=%s" % (P.dtype, NN.dtype), "", [cur])
        return P
    # scalar float results: sum (float), mean, norm, trace
    eps = EPS[fprec(dt)] if kind(dt) in "fc" else EPS[64]
    if what == "norm": eps = EPS[64] if kind(dt) not in "fc" else eps
    tol = rel_sum_tol(n, eps, max(n.size, 1))
    if what == "mean": tol = tol / max(n.size, 1)
    if what == "norm":
        tol = 1e-12 * abs(N) + 1e-300 if ordv not in (2, -2, "nuc") else 1e-10 * float(np.linalg.norm(n.astype(np.complex128), 2) if n.size else 0) * max(sh) + 1e-300
        if kind(dt) in "fc" and fprec(dt) == 32:
            tol = max(tol, 1e-12 * abs(N))
            if ordv in (2, -2, "nuc"):   # finding: computed in single precision (docs: double)
                tol = max(tol, 50 * EPS[32] * max(sh) * float(np.linalg.norm(n.astype(np.complex128), 2) if n.size else 0))
    if what == "trace" and is_int(dt):
        if P != N or not isinstance(P, int): ctx.fail("value", "trace|int", "pc %r exact %r" % (P, N), [cur])
        return None
    m = cmp_tol(np.asarray(P), np.asarray(N), tol, 0, nonfinite="strict" if kind(dt) != "c" else "loose")
    if m and scaled_low(cur):
        ctx.fail("known38", what, m, [cur]); return None
    if m: ctx.fail("value", "%s|%s" % (what if what != "norm" else "norm(%r)" % (ordv,), dt), m, [cur])
    return None


def op_astype(ctx, cur):
    rng = ctx.rng
    tgt = str(rng.choice(DTYPES))
    form = str(rng.choice(["str", "np", "pc"]))
    arg = tgt if form == "str" else (NPD[tgt] if form == "np" else getattr(pc, tgt) if hasattr(pc, tgt) else tgt)
    ctx.log("astype %s -> %s (%s)" % (desc(cur), tgt, form))
    n = ex(cur)
    P, e = call(lambda: cur.astype(arg))
    if e is not None:
        if kind(str(cur.dtype)) == "c" and kind(tgt) != "c": return None  # complex -> real refused (TypeError); acceptable
        if isinstance(cur, pc.AntiSymmetricMatrix) and kind(tgt) in "bu": return None
        ctx.fail("pc_raises", "astype|%s->%s|%s" % (cur.dtype, tgt, type(e).__name__), "%s: %s" % (type(e).__name__, e), [cur]); return None
    if str(P.dtype) != tgt:
        ctx.fail("dtype", "astype|%s" % tgt, "astype(%s) gave %s" % (tgt, P.dtype), [cur])
    with np.errstate(all="ignore"):
        E = n.astype(NPD[tgt]) if not (kind(str(cur.dtype)) == "c" and kind(tgt) != "c") else n.real.astype(NPD[tgt])
        if tgt == "bool": E = n != 0
    Pn = np.asarray(P)
    # undefined: float -> int of nan/inf/out of range
    if kind(tgt) == "i" and kind(str(cur.dtype)) in "fc":
        info = np.iinfo(NPD[tgt])
        with np.errstate(all="ignore"):
            rv = n.real.astype(np.float64)
            undefined = ~np.isfinite(rv) | (rv >= float(info.max) + 1) | (rv <= float(info.min) - 1)
        Pn = np.where(undefined, 0, Pn); E = np.where(undefined, 0, E)
    m = cmp_exact(Pn, E)
    if m: ctx.fail("known38" if scaled_low(cur) else "value", "astype|%s->%s" % (cur.dtype, tgt), m, [cur])
    return P


def op_element(ctx, cur):
    """element / row reads and writes"""
    rng = ctx.rng
    sh = tuple(cur.shape)
    if 0 in sh: return None
    isvec = isinstance(cur, pc.VectorBase) and len(sh) == 1
    n = ex(cur)
    dt = str(cur.dtype)
    r = rng.random()
    if r < 0.35:
        # read
        if isvec: key = int(rng.integers(-sh[0], sh[0]))
        elif rng.random() < 0.6 and len(sh) == 2: key = (int(rng.integers(-sh[0], sh[0])), int(rng.integers(-sh[1], sh[1])))
        else: key = int(rng.integers(-sh[0], sh[0]))
        ctx.log("read %s [%s]" % (desc(cur), key))
        P, e = call(lambda: cur[key])
        if e is not None:
            ctx.fail("pc_raises", "read|%s" % type(e).__name__, "%s: %s" % (type(e).__name__, e), [cur]); return None
        E = n[key]
        Pn = np.asarray(P)
        m = cmp_exact(Pn, E)
        if m: ctx.fail("known38" if scaled_low(cur) else "value", "read", m + " key=%s" % (key,), [cur])
        if not is_pc(P):
            want = {"b": bool, "i": int, "f": float, "c": complex}[kind(dt)]
            if type(P) is not want: ctx.fail("type", "read|%s" % dt, "element read gives %s" % type(P).__name__, [cur])
        return P if is_pc(P) else None
    # write: on a copy-on-write view: make a view first, write into the view; original must not change
    base = cur
    before = n.copy()
    if not isvec and len(sh) == 2 and rng.random() < 0.3 and not structured(cur):
        view = cur[:, :]
    else:
        view = cur
    tgt = view
    vals = gen_values(rng, dt, (1,), str(rng.choice(["small", "normal", "extreme"])))
    v = vals[0].item()
    if kind(dt) == "f" and rng.random() < 0.2: v = float(rng.choice([-0.0, np.nan, np.inf]))
    E = n.copy()
    wr = rng.random()
    try:
        if isvec:
            if wr < 0.5:
                key = int(rng.integers(-sh[0], sh[0])); val = v
            else:
                key = rand_slice(rng, sh[0]); cnt = len(range(*key.indices(sh[0])))
                val = gen_values(rng, str(rng.choice([dt, dt, "int8", "float64"])) if is_int(dt) is False else dt, (cnt,))
        elif wr < 0.45:
            key = (int(rng.integers(-sh[0], sh[0])), int(rng.integers(-sh[1], sh[1]))); val = v
        elif wr < 0.65:
            key = int(rng.integers(-sh[0], sh[0])); val = gen_values(rng, dt, (sh[1],))
            if rng.random() < 0.4: val = val.tolist()
        else:
            k1 = rand_slice(rng, sh[0]); k2 = rand_slice(rng, sh[1])
            c1 = len(range(*k1.indices(sh[0]))); c2 = len(range(*k2.indices(sh[1])))
            key = (k1, k2)
            sdt = dt if rng.random() < 0.6 or kind(dt) in "bi" else str(rng.choice(["float32", "float64", "int16"] if kind(dt) == "f" else ["complex_float32", "float64"]))
            val = gen_values(rng, sdt, (c1, c2))
            if rng.random() < 0.2: val = v
    except Exception:
        return None
    if tvec(cur): return None   # row-vector writes: known 36 family
    ctx.log("write %s [%s] = %s" % (desc(tgt), key, desc(val) if not isinstance(val, list) else "list[%d]" % len(val)))
    # numpy mirror: structured semantics
    struct = structured(cur)
    def np_write(E):
        with np.errstate(all="ignore"):
            E[key] = np.asarray(val).astype(E.dtype) if not np.isscalar(val) else val
    if struct:
        # structured: element write semantics; compute expected by class
        if not (isinstance(key, tuple) and all(isinstance(t, int) for t in key)):
            # slice writes to structured: allow raise, else compare by class reconstruction below
            pass
    _, e = call(lambda: tgt.__setitem__(key, val))
    nexc = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np_write(E)
    except Exception as ee:
        nexc = ee
    if e is not None:
        if nexc is not None: return None
        if struct: return None   # e.g. off-structure write refused (documented ValueError)
        if isinstance(e, OverflowError) and is_int(dt): return None  # python value out of range refused (documented)
        ctx.fail("pc_raises", "write|%s|%s" % (type(e).__name__, str(e)[:50]), "%s: %s" % (type(e).__name__, e), [tgt]); return None
    after = np.asarray(tgt)
    if struct:
        # check: written element(s) read back as the class semantics; verify symmetric relations
        i = key if isinstance(key, tuple) and all(isinstance(t, int) for t in key) else None
        if i is not None:
            exp = E[i]
            got = after[i]
            if not same_values(np.asarray(got), np.asarray(exp).astype(after.dtype)):
                ctx.fail("value", "write|struct|%s" % type(cur).__name__, "wrote %r at %s, reads %r" % (val, key, got), [tgt])
            ii, jj = i
            if isinstance(cur, pc.SymmetricMatrix) and not same_values(np.asarray(after[jj, ii]), np.asarray(got)):
                ctx.fail("value", "write|sym-mirror", "mirror %r vs %r" % (after[jj, ii], got), [tgt])
        return tgt
    if nexc is not None:
        ctx.fail("np_raises", "write|%s" % type(nexc).__name__, "numpy raised %s, pc accepted" % nexc, [tgt]); return None
    # float -> int truncation of nan/inf undefined
    if is_int(dt) and isinstance(val, np.ndarray) and val.dtype.kind in "fc":
        return tgt
    m = cmp_exact(after, E)
    if m: ctx.fail("value", "write|%s" % ("elem" if isinstance(val, (int, float, complex, bool)) else "array"), m + " key=%s" % (key,), [tgt])
    else:
        s = signzero_check(after, E)
        if s: ctx.fail("signzero", "write", s, [tgt])
    if view is not cur:
        now = np.asarray(cur)
        if not same_values(now, before):
            ctx.fail("value", "write|cow", "write into a view changed the source: %s" % first_diff(now, before), [cur])
    return tgt


# ------------------------------------------------------------------------------------ linear algebra
def lapack_dt(dt):
    if kind(dt) in "biu": return "float64"
    if kind(dt) == "f": return "float32" if bits(dt) <= 32 else "float64"
    return "complex_float32" if bits(dt) <= 32 else "complex_float64"


def cond_est(a):
    try:
        with np.errstate(all="ignore"):
            if a.shape[0] <= 600:
                return float(np.linalg.cond(a))
            return float(np.linalg.norm(a, 1) * np.linalg.norm(np.linalg.inv(a), 1))
    except Exception:
        return np.inf


def op_linalg(ctx, cur):
    rng = ctx.rng
    sh = tuple(cur.shape)
    if len(sh) != 2 or isinstance(cur, pc.VectorBase): return None
    n0 = ex(cur)
    dt = str(cur.dtype)
    sq = sh[0] == sh[1]
    choices = ["svdvals", "qr"] + (["inv", "solve", "det", "slogdet", "eigvalsh", "eigvals", "cholesky", "matrix_power", "gram"] * 2 if sq else [])
    what = str(rng.choice(choices))
    big = max(sh) > 513
    if big and what in ("eigvals", "svdvals", "qr"): what = "det" if sq else None
    if what is None: return None
    with np.errstate(all="ignore"):
        A = n0.astype(np.complex128 if kind(dt) == "c" else np.float64)
    finite = bool(np.all(np.isfinite(A)))
    ldt = lapack_dt(dt)
    eps = EPS[32] if ldt in ("float32", "complex_float32") else EPS[64]
    N = sh[0]
    ctx.log("linalg %s %s" % (what, desc(cur)))
    if what == "gram":
        # S = cur @ cur.H + c I : a chain of pc ops, each checked
        P, e = call(lambda: cur @ cur.H)
        Hn = n0.conj().T
        Nm, ne = call(lambda: np.matmul(n0, Hn))
        R = finish_matmul(ctx, "gram@H", P, e, Nm, ne, cur, cur.H, n0, Hn)
        if R is None: return None
        c = float(rng.choice([0, 1, N]))
        ctx.log("  + %r * identity" % c)
        Id = pc.identity(N, dtype=str(R.dtype))
        P2, e = call(lambda: R + c * Id)
        if e is not None:
            ctx.fail("pc_raises", "gram+cI|%s" % type(e).__name__, str(e), [R]); return None
        compare_arith(ctx, "gram+cI", P2, R, c * Id, "+", np.asarray(R), np.asarray(c * Id), [R])
        return P2
    if what == "matrix_power":
        k = int(rng.choice([0, 1, 2, 3, 5, -1, -2, 7]))
        if big and abs(k) > 2: k = 2
        ctx.log("  k=%d" % k)
        P, e = call(lambda: pc.matrix_power(cur, k))
        if is_int(dt) and k >= 0:
            if k == 0: E = np.eye(N, dtype=np.int64)
            else:
                E = to_obj(n0) if maxabs_int(n0) >= 2 ** 20 or N > 129 else n0.astype(np.int64)
                X = n0.astype(np.int64) if N else n0
                E = None
                cur_e = None
                try:
                    cur_e = n0.astype(np.int64)
                    for _ in range(k - 1):
                        cur_e = exact_matmul(cur_e, n0)
                        if maxabs_int(cur_e) >= 2 ** 63 and N > 129: cur_e = None; break
                    E = cur_e
                except Exception:
                    E = None
                if k == 1: E = n0
            if e is not None:
                if E is None and isinstance(e, OverflowError): return None
                if E is not None and isinstance(e, OverflowError):
                    lo, hi = int_range(E)
                    if lo < -2 ** 63 or hi >= 2 ** 63: return None
                    if np.asarray(n0).min(initial=0) < 0: return None   # documented: negative entries may raise on an intermediate
                ctx.fail("pc_raises", "matrix_power|int|%s" % type(e).__name__, "k=%d: %s" % (k, e), [cur]); return None
            if E is None: return P
            m = cmp_exact(np.asarray(P), E)
            if m: ctx.fail("value", "matrix_power|int|k=%d" % k, m, [cur])
            lo, hi = int_range(E)
            if not is_int(str(P.dtype)) or not dtype_holds(str(P.dtype), lo, hi):
                ctx.fail("dtype", "matrix_power|int", "dtype %s range [%d,%d]" % (P.dtype, lo, hi), [cur])
            return P
        Nn, ne = call(lambda: np.linalg.matrix_power(A, k))
        if e is not None:
            if ne is not None or isinstance(e, LinAlgError): return None
            ctx.fail("pc_raises", "matrix_power|%s" % type(e).__name__, "k=%d: %s" % (k, e), [cur]); return None
        if ne is not None:
            return P
        if not finite: return P
        Pn = np.asarray(P)
        if k >= 0:
            S = np.abs(A)
            Sk = np.eye(N) if k == 0 else S
            for _ in range(max(k - 1, 0)): Sk = Sk @ S
            with np.errstate(all="ignore"):
                atol = (k + 1) * (3 * N + 8) * eps * Sk + 1e-300
            own, _e = call(lambda: np.linalg.matrix_power(n0, k))
            if own is None or not np.all(np.isfinite(atol)) or not np.all(np.isfinite(own)) or np.max(np.abs(Sk), initial=0) > 1e-3 * float(np.finfo(np.float32 if eps > 1e-10 else np.float64).max): return P
            m = cmp_tol(Pn, Nn, atol, 0, nonfinite="loose")
        else:
            c = cond_est(A)
            if c > 1e6 if eps > 1e-10 else c > 1e12: return P
            with np.errstate(all="ignore"):
                scale = np.max(np.abs(Nn)) if Nn.size else 0
                atol = 50 * abs(k) * N * eps * c * scale + 1e-300
            m = cmp_tol(Pn, Nn, atol, 0, nonfinite="loose")
        if m: ctx.fail("value", "matrix_power|%s|k=%d" % (dt, k), m, [cur])
        return P
    if not finite:
        # LAPACK on inf/nan: only check no crash
        _ = call(lambda: getattr(pc, {"svdvals": "svdvals", "qr": "qr", "inv": "inv", "solve": "inv", "det": "det", "slogdet": "slogdet",
                                       "eigvalsh": "eigvalsh", "eigvals": "eigvals", "cholesky": "cholesky"}[what])(cur))
        return None
    with np.errstate(all="ignore"):
        normA = float(np.linalg.norm(A)) if A.size else 0.0
    if what == "svdvals":
        P, e = call(lambda: pc.svdvals(cur) if rng.random() < 0.5 else pc.svd(cur, compute_uv=False))
        Nn, ne = call(lambda: np.linalg.svd(A, compute_uv=False))
        if e is not None or ne is not None:
            if (e is None) != (ne is None): ctx.fail("pc_raises" if e else "np_raises", "svdvals", "pc %s np %s" % (e, ne), [cur])
            return None
        m = cmp_tol(np.asarray(P), Nn, 4 * max(sh) * eps * (Nn[0] if Nn.size else 0) + 1e-300, 0)
        if m: ctx.fail("value", "svdvals|%s" % dt, m, [cur])
        if str(P.dtype) not in ("float32", "float64") or (str(P.dtype) == "float64") != (eps < 1e-10):
            ctx.fail("dtype", "svdvals|%s|%s" % (dt, P.dtype), "", [cur])
        return P
    if what == "qr":
        mode = str(rng.choice(["reduced", "complete", "r"]))
        ctx.log("  mode=%s" % mode)
        P, e = call(lambda: pc.qr(cur, mode=mode))
        if e is not None:
            ctx.fail("pc_raises", "qr|%s" % type(e).__name__, str(e), [cur]); return None
        Qn, Rn = np.linalg.qr(A, mode="complete" if mode == "complete" else "reduced")
        if mode == "r":
            R = np.asarray(P); Q = None
        else:
            Q, R = np.asarray(P[0]), np.asarray(P[1])
        tol = 20 * max(sh) * eps * max(normA, 1e-300)
        if R.shape != Rn.shape or (Q is not None and Q.shape != Qn.shape):
            ctx.fail("shape", "qr|%s" % mode, "R %s/%s Q %s/%s" % (R.shape, Rn.shape, None if Q is None else Q.shape, Qn.shape), [cur]); return None
        if Q is not None:
            with np.errstate(all="ignore"):
                res = np.max(np.abs(Q.astype(np.complex128) @ R - A)) if A.size else 0
                orth = np.max(np.abs(Q.conj().T.astype(np.complex128) @ Q - np.eye(Q.shape[1]))) if Q.size else 0
            if not res <= tol: ctx.fail("value", "qr|residual|%s" % dt, "max|QR-A|=%g tol %g" % (res, tol), [cur])
            if not orth <= 20 * max(sh) * eps: ctx.fail("value", "qr|orth|%s" % dt, "max|QhQ-I|=%g" % orth, [cur])
        if np.any(np.abs(np.tril(R, -1)) > 0): ctx.fail("value", "qr|R-not-upper", "R has below-diagonal entries", [cur])
        # NumPy's signs (real only; complex known)
        if kind(dt) != "c" and min(sh) > 0:
            c = cond_est(A[:, :min(sh)]) if sh[0] >= sh[1] else 1e300
            if c < 1e4:
                dP = np.sign(np.real(np.diagonal(R))); dN = np.sign(np.real(np.diagonal(Rn)))
                if np.any((dP != dN) & (np.abs(np.diagonal(Rn)) > 1e3 * eps * normA)):
                    ctx.fail("value", "qr|sign", "R diagonal signs differ from NumPy: pc %s np %s" % (np.diagonal(R)[:6], np.diagonal(Rn)[:6]), [cur])
        return None
    if what == "eigvalsh":
        P, e = call(lambda: pc.eigvalsh(cur))
        L = np.tril(A); Hm = L + np.tril(A, -1).conj().T
        if kind(dt) == "c":
            Hm[np.arange(N), np.arange(N)] = Hm.real[np.arange(N), np.arange(N)]
        Nn, ne = call(lambda: np.linalg.eigvalsh(A))
        if e is not None or ne is not None:
            if (e is None) != (ne is None): ctx.fail("pc_raises" if e else "np_raises", "eigvalsh", "pc %s np %s" % (e, ne), [cur])
            return None
        hn = float(np.linalg.norm(Hm)) if Hm.size else 0
        if eps > 1e-10 and hn > 1e-3 * float(np.finfo(np.float32).max): return None
        m = cmp_tol(np.asarray(P), Nn, 4 * N * eps * hn + 1e-300, 0)
        if m: ctx.fail("value", "eigvalsh|%s|%s" % (dt, type(cur).__name__), m, [cur])
        if str(P.dtype) != ("float32" if eps > 1e-10 else "float64"): ctx.fail("dtype", "eigvalsh|%s|%s" % (dt, P.dtype), "", [cur])
        return P
    if what == "eigvals":
        P, e = call(lambda: pc.eigvals(cur))
        Nn, ne = call(lambda: np.linalg.eigvals(A))
        if e is not None or ne is not None:
            if (e is None) != (ne is None): ctx.fail("pc_raises" if e else "np_raises", "eigvals", "pc %s np %s" % (e, ne), [cur])
            return None
        Pn = np.asarray(P).astype(np.complex128)
        if Pn.shape != Nn.shape: ctx.fail("shape", "eigvals", "%s %s" % (Pn.shape, Nn.shape), [cur]); return None
        if N:
            # greedy matching, tolerance generous (eigenvalue conditioning unknown)
            tol = max(1e3 * N * eps * normA, (eps ** 0.5) * normA * 10) + 1e-300
            if isinstance(cur, (pc.TriangularMatrix, pc.DiagonalMatrix, pc.IdentityMatrix)): tol = 4 * eps * normA + 1e-300
            used = np.zeros(N, bool); worst = 0.0
            ps = sorted(Pn, key=lambda z: (z.real, z.imag))
            for z in ps:
                d = np.abs(Nn - z); d[used] = np.inf
                j = int(np.argmin(d)); used[j] = True; worst = max(worst, float(d[j]))
            if worst > tol:
                # eigenvalue conditioning: NumPy's own answer for A.T (same spectrum) shows the sensitivity
                try:
                    Nt = np.linalg.eigvals(A.T); used2 = np.zeros(N, bool); spread = 0.0
                    for z in sorted(Nt, key=lambda z: (z.real, z.imag)):
                        d = np.abs(Nn - z); d[used2] = np.inf; j = int(np.argmin(d)); used2[j] = True; spread = max(spread, float(d[j]))
                    if eps > 1e-10:
                        Ns = np.linalg.eigvals(A.astype(np.complex64)); used2[:] = False
                        for z in sorted(Ns, key=lambda z: (z.real, z.imag)):
                            d = np.abs(Nn - z); d[used2] = np.inf; j = int(np.argmin(d)); used2[j] = True; spread = max(spread, float(d[j]))
                except Exception:
                    spread = 0.0
                if worst <= 10 * spread + tol: worst = 0.0
            if worst > tol:
                ctx.fail("value", "eigvals|%s|%s" % (dt, type(cur).__name__), "worst match distance %g tol %g (|A|=%g)" % (worst, tol, normA), [cur])
            with np.errstate(all="ignore"):
                if abs(Pn.sum() - np.trace(A)) > 4 * N * eps * float(np.sum(np.abs(Pn))) + 1e3 * N * eps * normA + 1e-300:
                    ctx.fail("value", "eigvals|trace", "sum %r trace %r" % (Pn.sum(), np.trace(A)), [cur])
        if str(P.dtype) != ("complex_float32" if eps > 1e-10 else "complex_float64"):
            ctx.fail("dtype", "eigvals|%s|%s" % (dt, P.dtype), "", [cur])
        return P
    c = cond_est(A) if N else 1.0
    if what == "det":
        P, e = call(lambda: pc.det(cur))
        Nn, ne = call(lambda: np.linalg.det(A))
        if e is not None: ctx.fail("pc_raises", "det|%s" % type(e).__name__, str(e), [cur]); return None
        if not np.isfinite(c):
            return None
        tol = 10 * N * eps * c * abs(Nn) + 1e-300
        if np.isfinite(Nn) and np.isfinite(P):
            if abs(P - Nn) > tol: ctx.fail("value", "det|%s" % dt, "pc %r np %r cond %g" % (P, Nn, c), [cur])
        elif np.isfinite(Nn) != np.isfinite(P) and abs(Nn) < 1e300 and eps < 1e-10:
            ctx.fail("value", "det|nonfinite|%s" % dt, "pc %r np %r" % (P, Nn), [cur])
        want = complex if kind(dt) == "c" else float
        if type(P) is not want: ctx.fail("type", "det|%s" % dt, "det type %s" % type(P).__name__, [cur])
        return None
    if what == "slogdet":
        P, e = call(lambda: pc.slogdet(cur))
        Nn, ne = call(lambda: np.linalg.slogdet(A))
        if e is not None: ctx.fail("pc_raises", "slogdet|%s" % type(e).__name__, str(e), [cur]); return None
        s, l = P
        sn, ln = Nn
        if c < (1e5 if eps > 1e-10 else 1e12):
            if abs(s - sn) > 1e-3 or (np.isfinite(ln) and abs(l - ln) > 10 * N * eps * c + 1e-12):
                ctx.fail("value", "slogdet|%s" % dt, "pc %r np %r cond %g" % (P, (sn, ln), c), [cur])
        return None
    if what == "inv":
        P, e = call(lambda: pc.inv(cur))
        Nn, ne = call(lambda: np.linalg.inv(A))
        if e is not None or ne is not None:
            if (e is None) != (ne is None) and c < 1e8:
                ctx.fail("pc_raises" if e else "np_raises", "inv|%s" % type(cur).__name__, "pc %s np %s cond %g" % (e, ne, c), [cur])
            return None
        if c > (1e5 if eps > 1e-10 else 1e12): return P
        Pn = np.asarray(P)
        scale = np.max(np.abs(Nn)) if Nn.size else 0
        m = cmp_tol(Pn, Nn, 20 * N * eps * c * scale + 1e-300, 0, nonfinite="loose")
        if m: ctx.fail("value", "inv|%s|%s" % (dt, type(cur).__name__), m + " cond %g" % c, [cur])
        if str(P.dtype) != ldt: ctx.fail("dtype", "inv|%s|pc=%s" % (dt, P.dtype), "", [cur])
        return P
    if what == "solve":
        if rng.random() < 0.6:
            b, how = make_vector(ctx, n=N, flavor="normal")
        else:
            b, how = make_matrix(ctx, shape=(N, int(rng.choice([1, 2, 3, 7]))), cls="dense", flavor="normal")
        ctx.log("  b=%s" % desc(b))
        bn = ex(b)
        P, e = call(lambda: pc.solve(cur, b))
        Nn, ne = call(lambda: np.linalg.solve(A, bn.astype(np.complex128 if np.iscomplexobj(bn) else np.float64)))
        if e is not None or ne is not None:
            if (e is None) != (ne is None) and c < 1e8:
                ctx.fail("pc_raises" if e else "np_raises", "solve|%s" % type(cur).__name__, "pc %s np %s cond %g" % (e, ne, c), [cur, b])
            return None
        bdt = str(b.dtype)
        eps2 = max(eps, EPS[32] if lapack_dt(bdt) in ("float32", "complex_float32") else EPS[64])
        if c > (1e5 if eps2 > 1e-10 else 1e12): return P
        Pn = np.asarray(P)
        if Pn.shape != Nn.shape: ctx.fail("shape", "solve", "%s %s" % (Pn.shape, Nn.shape), [cur, b]); return None
        scale = np.max(np.abs(Nn)) if Nn.size else 0
        m = cmp_tol(Pn, Nn, 20 * N * eps2 * c * scale + 1e-300, 0, nonfinite="loose")
        if m: ctx.fail("value", "solve|%s|%s|%s" % (dt, bdt, type(cur).__name__), m + " cond %g" % c, [cur, b])
        return P
    if what == "cholesky":
        P, e = call(lambda: pc.cholesky(cur))
        Nn, ne = call(lambda: np.linalg.cholesky(A))
        if e is not None or ne is not None:
            if (e is None) != (ne is None):
                # borderline: check the smallest eigenvalue of the lower-triangle hermitian matrix
                L = np.tril(A); Hm = L + np.tril(A, -1).conj().T
                try:
                    lam = np.linalg.eigvalsh(Hm)
                    if lam.size and lam[0] > 1e3 * N * eps * max(abs(lam[-1]), 1e-300):
                        ctx.fail("pc_raises" if e else "np_raises", "cholesky|%s" % dt, "pc %s np %s min eig %g" % (e, ne, lam[0]), [cur])
                except Exception:
                    pass
            return None
        Pn = np.asarray(P)
        if c > (1e5 if eps > 1e-10 else 1e12): return P
        scale = np.max(np.abs(Nn)) if Nn.size else 0
        m = cmp_tol(Pn, Nn, 20 * N * eps * c * scale + 1e-300, 0, nonfinite="loose")
        if m: ctx.fail("value", "cholesky|%s" % dt, m + " cond %g" % c, [cur])
        return P
    return None


def op_self(ctx, cur):
    """operations of the current value with itself or its own views (lazy closures: A + A.T, C - C.T, k*C, C + c*I, A @ A)"""
    rng = ctx.rng
    sh = tuple(cur.shape)
    isvec = isinstance(cur, pc.VectorBase)
    sq = len(sh) == 2 and sh[0] == sh[1] and not isvec
    forms = ["x+x", "x-x", "x*x"] + (["x+xT", "x-xT", "kx-kxT", "x@x", "x@xT", "xT@x", "x+cI", "cI-x", "x@xH"] if sq else [])
    f = str(rng.choice(forms))
    k = rng.choice([2, 3, -1, 0.5, 0.5, 1j, 300]) if f in ("kx-kxT",) else None
    c = rng.choice([1, 2, 0.5, -1, 1j]) if f in ("x+cI", "cI-x") else None
    if k is not None: k = k.item() if hasattr(k, "item") else k
    if c is not None: c = c.item() if hasattr(c, "item") else c
    ctx.log("self %s on %s (k=%r c=%r)" % (f, desc(cur), k, c))
    n = ex(cur)
    if f in ("x+x", "x-x", "x*x"):
        op = f[1]
        P, e = call(lambda: OPS[op](cur, cur))
        if e is not None:
            N, ne = call(lambda: OPS[op](n, n))
            handle_pc_exc(ctx, "self" + f, e, ne, [cur], n, n, op); return None
        compare_arith(ctx, "self" + f, P, cur, cur, op, n, n, [cur])
        return P
    if f in ("x+xT", "x-xT"):
        op = f[1]
        P, e = call(lambda: OPS[op](cur, cur.T))
        if e is not None:
            N, ne = call(lambda: OPS[op](n, n.T))
            handle_pc_exc(ctx, "self" + f, e, ne, [cur], n, n.T, op); return None
        compare_arith(ctx, "self" + f, P, cur, cur.T, op, n, n.T, [cur])
        return P
    if f == "kx-kxT":
        K, e = call(lambda: k * cur)
        if e is not None: return None
        Kn = np.asarray(K)
        P, e = call(lambda: K - K.T)
        if e is not None:
            N, ne = call(lambda: Kn - Kn.T)
            handle_pc_exc(ctx, "self" + f, e, ne, [K], Kn, Kn.T, "-"); return None
        compare_arith(ctx, "self" + f, P, K, K.T, "-", Kn, Kn.T, [K])
        return P
    if f in ("x+cI", "cI-x"):
        dt = str(cur.dtype)
        Id = pc.identity(sh[0], dtype=dt if kind(dt) in "fc" else "int8")
        cI, e = call(lambda: c * Id)
        if e is not None: return None
        cIn = np.asarray(cI)
        if f == "x+cI":
            P, e = call(lambda: cur + cI); xx, yy, op = cur, cI, "+"
        else:
            P, e = call(lambda: cI - cur); xx, yy, op = cI, cur, "-"
        if e is not None:
            N, ne = call(lambda: OPS[op](np.asarray(xx), np.asarray(yy)))
            handle_pc_exc(ctx, "self" + f, e, ne, [xx, yy], np.asarray(xx), np.asarray(yy), op); return None
        compare_arith(ctx, "self" + f, P, xx, yy, op, np.asarray(xx), np.asarray(yy), [xx, yy])
        return P
    if f == "x@x": x, y = cur, cur
    elif f == "x@xT": x, y = cur, cur.T
    elif f == "xT@x": x, y = cur.T, cur
    else: x, y = cur, cur.H
    xn, yn = ex(x), ex(y)
    P, e = call(lambda: x @ y)
    N, ne = call(lambda: np.matmul(xn, yn))
    return finish_matmul(ctx, "self" + f, P, e, N, ne, x, y, xn, yn)


FAMILIES = [(op_arith, 22), (op_matmul, 14), (op_view, 8), (op_slice, 10), (op_compare, 7), (op_reduce, 12), (op_astype, 6), (op_element, 10), (op_linalg, 13), (op_self, 10)]
FW = np.array([w for _, w in FAMILIES], float); FW /= FW.sum()


def run_program(seed, verbose=False):
    ctx = Ctx(seed, verbose)
    rng = ctx.rng
    # start operand
    try:
        r0 = rng.random()
        if r0 < 0.15:
            cur, how = make_vector(ctx)
        elif r0 < 0.4:
            n0 = int(rng.choice([31, 33, 63, 64, 65, 127, 129, 255, 257, 511, 513, 769, 1023, 1025, 1500], p=np.array([4, 4, 5, 3, 5, 4, 4, 3, 3, 1.5, 1.5, .6, .5, .5, .4]) / 40))
            cur, how = make_matrix(ctx, shape=(n0, n0), cls=str(rng.choice(["causal", "causet", "tri", "sym", "asym", "herm", "diag"])))
        else:
            cur, how = make_matrix(ctx)
    except Exception as e:
        ctx.fail("crash_py", "construct|%s" % type(e).__name__, traceback.format_exc()[-600:])
        return ctx
    big = max(cur.shape) > 600 if len(cur.shape) else False
    th = int(rng.choice([1, 2, 3, 4] if big else [1, 2, 3]))
    pc.set_num_threads(th)
    ctx.log("threads %d; start %s <- %s" % (th, desc(cur), how))
    nsteps = int(rng.integers(3, 7))
    for i in range(nsteps):
        fam = FAMILIES[int(rng.choice(len(FAMILIES), p=FW))][0]
        if rng.random() < 0.25:
            th = int(rng.choice([1, 2, 3, 4] if big else [1, 2, 3])); pc.set_num_threads(th); ctx.log("threads %d" % th)
        before = None
        try:
            before = np.asarray(cur)
        except Exception as e:
            ctx.fail("export", type(e).__name__, str(e), [cur]); break
        try:
            res = fam(ctx, cur)
        except Fail:
            res = None
        except Exception as e:
            ctx.fail("crash_py", "%s|%s" % (fam.__name__, type(e).__name__), traceback.format_exc()[-900:], [cur])
            res = None
        ctx.steps += 1
        ctx.cover[fam.__name__] = ctx.cover.get(fam.__name__, 0) + 1
        # operand unchanged (except writes, which return the written object)
        if fam is not op_element:
            try:
                now = np.asarray(cur)
                if not same_values(now, before):
                    ctx.fail("input_modified", fam.__name__, first_diff(now, before), [cur])
            except Exception as e:
                ctx.fail("export", "after|%s" % type(e).__name__, str(e), [cur])
        if res is not None and is_pc(res):
            try:
                if np.prod(res.shape) <= 3_000_000 and rng.random() < 0.85:
                    cur = res
            except Exception:
                pass
    return ctx


def main():
    if sys.argv[1] == "--seed":
        seed = int(sys.argv[2])
        ctx = run_program(seed, verbose=True)
        print("fails:", len(ctx.fails))
        return
    a, b, out, prog = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    with open(out, "a") as fo:
        for s in range(a, b):
            with open(prog, "w") as fp: fp.write(str(s))
            t0 = time.time()
            ctx = run_program(s)
            dt = time.time() - t0
            for f in ctx.fails:
                fo.write(json.dumps(f) + "\n")
            fo.write(json.dumps({"seed": s, "done": True, "steps": ctx.steps, "secs": round(dt, 2), "nfail": len(ctx.fails), "cover": ctx.cover, "start": ctx.trace[0][:90] if ctx.trace else ""}) + "\n")
            fo.flush()
    with open(prog, "w") as fp: fp.write("done")


if __name__ == "__main__":
    main()
