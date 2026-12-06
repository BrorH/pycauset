"""Tester E helpers: operand builders (pc object + NumPy reference array) and comparisons."""
import warnings
warnings.simplefilter("ignore")
import pycauset as pc
import numpy as np
import math, traceback

LinAlgError = np.linalg.LinAlgError
DTYPES = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
          "float16", "float32", "float64", "complex_float16", "complex_float32", "complex_float64"]
NPD = {"bool": np.bool_, "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
       "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32, "uint64": np.uint64,
       "float16": np.float16, "float32": np.float32, "float64": np.float64,
       "complex_float16": np.complex64, "complex_float32": np.complex64, "complex_float64": np.complex128}


def kind(d):
    d = str(d)
    if d == "bool": return "b"
    if d.startswith("int"): return "i"
    if d.startswith("uint"): return "u"
    if d.startswith("complex"): return "c"
    return "f"


def bits(d):
    d = str(d)
    if d == "bool": return 1
    return int("".join(c for c in d if c.isdigit()) or 0)


def lapack_dt(dt):
    dt = str(dt)
    if kind(dt) in "biu": return "float64"
    if dt in ("float16", "float32"): return "float32"
    if dt in ("complex_float16", "complex_float32"): return "complex_float32"
    return dt


def eps_of(dt):
    return 1.2e-7 if bits(lapack_dt(dt)) == 32 else 2.2e-16


def round_half_complex(a):
    a = np.asarray(a)
    return (a.real.astype(np.float16).astype(np.float32) + 1j * a.imag.astype(np.float16).astype(np.float32)).astype(np.complex64)


def vals(rng, dt, shape, flavor="normal"):
    """values of pc dtype dt as a NumPy array of NPD[dt]"""
    k = kind(dt); nd = NPD[dt]
    if k == "b":
        return rng.random(shape) < 0.4
    if k in "iu":
        info = np.iinfo(nd)
        if flavor == "limit":
            c = [info.min, info.max, info.max - 1, 0, 1] + ([-1, info.min + 1] if k == "i" else [2])
            return np.array(rng.choice(np.array(c, dtype=object), size=shape).tolist(), dtype=nd).reshape(shape)
        lo, hi = (0, 6) if k == "u" else (-5, 6)
        return rng.integers(lo, hi, size=shape).astype(nd)
    a = rng.standard_normal(shape)
    if k == "c":
        a = a + 1j * rng.standard_normal(shape)
    if dt == "float16": return a.astype(np.float16)
    if dt == "complex_float16": return round_half_complex(a)
    return a.astype(nd)


def build(rng, cls, n, dt, flavor="normal", m=None):
    """returns (pc_obj, np_ref (NPD dtype or float16), desc). cls in
    dense, tri, tris, lower, causal, CpCT, CmCT, ImC, halfC, sym, asym, herm, skew, diag, ident, unit"""
    m = n if m is None else m
    k = kind(dt)
    if flavor == "spd" and cls in ("dense", "sym", "herm") and k != "b":
        g = vals(rng, dt, (n, n), "normal").astype(np.complex128 if k == "c" else np.float64)
        full = g @ g.conj().T / max(n, 1) + np.eye(n)
        if k == "c" and n: full[np.arange(n), np.arange(n)] = full.diagonal().real
        if k in "iu": full = np.rint(g @ g.T + n * np.eye(n))
        full = full.astype(NPD[dt]) if dt != "float16" else full.astype(np.float16)
        if dt == "complex_float16": full = round_half_complex(full)
        if cls == "dense": p = pc.matrix(full, dtype=dt)
        else:
            p = (pc.SymmetricMatrix if cls == "sym" else pc.HermitianMatrix)(n, dtype=dt)
            if n: p[:, :] = full
        return p, np.asarray(p), cls + "/spd"
    if cls == "dense":
        a = vals(rng, dt, (n, m), flavor)
        p = pc.matrix(a, dtype=dt)
        return p, np.asarray(p), "dense"
    if cls in ("tri", "tris", "lower"):
        a = vals(rng, dt, (n, n), flavor)
        hd = cls != "tris"
        a = np.triu(a, 0 if hd else 1)
        if hd and flavor == "normal" and k in "fc" and n:
            a[np.arange(n), np.arange(n)] += (3.0 if k == "f" else 3.0 + 0j)  # keep it well conditioned-ish
        t = pc.TriangularMatrix(n, dtype=dt, has_diagonal=hd)
        if n: t[:, :] = a
        if cls == "lower": t = t.T
        return t, np.asarray(t), cls
    if cls in ("causal", "CpCT", "CmCT", "ImC", "halfC"):
        b = np.triu(rng.random((n, n)) < 0.3, 1)
        C = pc.causal_matrix(b)
        p = {"causal": lambda: C, "CpCT": lambda: C + C.T, "CmCT": lambda: C - C.T,
             "ImC": lambda: pc.identity(n) - C, "halfC": lambda: 0.5 * C}[cls]()
        return p, np.asarray(p), cls
    if cls in ("sym", "asym", "herm", "skew"):
        a = vals(rng, dt, (n, n), flavor)
        u = np.triu(a)
        if cls == "sym":
            full = u + np.triu(u, 1).T; C = pc.SymmetricMatrix
        elif cls == "asym":
            u = np.triu(a, 1)
            if k == "i":
                u = np.where(u == np.iinfo(u.dtype).min, np.iinfo(u.dtype).max, u).astype(u.dtype)
            full = u - u.T; C = pc.AntiSymmetricMatrix
        elif cls == "herm":
            u = u.copy()
            if n: u[np.arange(n), np.arange(n)] = np.diag(u).real
            full = u + np.triu(u, 1).conj().T; C = pc.HermitianMatrix
        else:
            u = u.copy()
            if n: u[np.arange(n), np.arange(n)] = 1j * np.diag(u).imag
            full = u - np.triu(u, 1).conj().T; C = pc.SkewHermitianMatrix
        p = C(n, dtype=dt)
        if n: p[:, :] = full
        return p, np.asarray(p), cls
    if cls == "diag":
        v = vals(rng, dt, (n,), flavor)
        if k in "fc" and flavor == "normal": v = (v + (2 if k == "f" else 2 + 0j)).astype(v.dtype)
        p = pc.diag(pc.vector(v, dtype=dt))
        return p, np.asarray(p), "diag"
    if cls == "ident":
        p = pc.identity(n, dtype=dt) if m == n else pc.identity((n, m), dtype=dt)
        return p, np.asarray(p), "ident"
    raise ValueError(cls)


def view(p, how):
    if how == "": return p
    if how == "T": return p.T
    if how == "H": return p.H
    if how == "conj": return p.conj()
    if how.startswith("s:"):
        s = eval(how[2:])
        return s * p
    if how == "win":
        n = p.shape[0]
        return p[1:n - 1, 1:n - 1]
    if how == "step":
        return p[::2, ::2]
    raise ValueError(how)


def ref_of(p):
    return np.asarray(p)


def np_lapack(a, dt):
    """the array NumPy's linalg should see for a pc operand of dtype dt (float16 -> float32)"""
    a = np.asarray(a)
    if a.dtype == np.float16: return a.astype(np.float32)
    return a


def relerr(X, Y, scale=None):
    X = np.asarray(X).astype(np.complex128); Y = np.asarray(Y).astype(np.complex128)
    if X.shape != Y.shape: return np.inf
    if Y.size == 0: return 0.0
    with np.errstate(all="ignore"):
        sc = scale if scale is not None else float(np.abs(Y).max())
        e = float(np.abs(X - Y).max())
    if e == 0: return 0.0
    return e / max(sc, 1e-300)


def exc(f):
    try:
        return f(), None
    except Exception as e:
        return None, e


def ename(e):
    return None if e is None else type(e).__name__ + ": " + str(e)[:150]
