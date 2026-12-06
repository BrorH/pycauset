"""makers for every class x dtype with special values, and views, for persistence tests"""
import warnings
warnings.simplefilter("ignore")
import numpy as np
import pycauset as pc

ALLDT = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
         "float16", "float32", "float64", "complex_float16", "complex_float32", "complex_float64"]
NPD = {"bool": np.bool_, "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
       "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32, "uint64": np.uint64,
       "float16": np.float16, "float32": np.float32, "float64": np.float64,
       "complex_float16": np.complex64, "complex_float32": np.complex64, "complex_float64": np.complex128}
NPNAME = {"complex_float16": "complex64", "complex_float32": "complex64", "complex_float64": "complex128"}
CLASSES = ["dense", "rect", "tri", "tridiag", "causal", "sym", "anti", "herm", "skewherm", "diag", "ident",
           "identrect", "vec", "unitvec", "lazyprod", "CC", "CmCT", "k_causal", "dense_bool"]


def isc(d): return d.startswith("complex")
def isf(d): return d.startswith("float")
def isi(d): return d.startswith("int") or d.startswith("uint")


def rvals(rng, shape, dt, special=True):
    if dt == "bool":
        return rng.random(shape) < 0.5
    if isi(dt):
        info = np.iinfo(NPD[dt])
        if rng.random() < 0.5:
            return rng.integers(info.min, info.max, size=shape, dtype=NPD[dt], endpoint=True)
        lo = 0 if info.min == 0 else -50
        return rng.integers(lo, 50, size=shape).astype(NPD[dt])
    base = rng.standard_normal(shape) * 3
    if isc(dt):
        base = base + 1j * rng.standard_normal(shape) * 3
    a = base.astype(NPD[dt])
    if dt == "complex_float16":
        a = a.astype(np.complex64)
        # values representable in half
        a = (a.real.astype(np.float16).astype(np.float32) + 1j * a.imag.astype(np.float16).astype(np.float32)).astype(np.complex64)
    if special and a.size:
        sp = [np.nan, -0.0, np.inf, -np.inf, 0.0, 1e-40 if dt not in ("float16", "complex_float16") else 1e-6]
        m = rng.random(shape) < 0.15
        vals = np.array(sp)[rng.integers(len(sp), size=shape)]
        if isc(dt):
            m2 = rng.random(shape) < 0.15
            vals2 = np.array(sp)[rng.integers(len(sp), size=shape)]
            re = np.where(m, vals, a.real); im = np.where(m2, vals2, a.imag)
            a = (re + 1j * im).astype(a.dtype) if True else a
            # keep -0.0 / nan imag exactly
            out = np.empty(shape, dtype=a.dtype); out.real = re; out.imag = im
            a = out
        else:
            a = np.where(m, vals, a).astype(a.dtype)
    return a


def supported(cls, dt):
    if cls in ("causal", "CC", "CmCT", "k_causal", "dense_bool"):
        return dt == "bool"
    if cls == "anti":
        return not (dt == "bool" or dt.startswith("uint"))
    if cls in ("herm", "skewherm"):
        return isc(dt)
    if cls == "lazyprod":
        return isf(dt) or isc(dt)
    return True


def make(cls, dt, n, rng, special=True):
    """(object, numpy expected) ; expected None means: take the export as truth"""
    D = NPD[dt]
    if cls == "dense":
        a = rvals(rng, (n, n), dt, special); return pc.matrix(a, dtype=dt), a
    if cls == "dense_bool":
        a = rng.random((n, n)) < 0.5; return pc.matrix(a), a
    if cls == "rect":
        a = rvals(rng, (n, n + 3), dt, special); return pc.matrix(a, dtype=dt), a
    if cls in ("tri", "tridiag"):
        hd = cls == "tridiag"
        a = np.triu(rvals(rng, (n, n), dt, special), 0 if hd else 1)
        T = pc.TriangularMatrix(n, dt, has_diagonal=hd)
        if n:
            T[:, :] = a
        return T, a
    if cls == "causal":
        a = np.triu(rng.random((n, n)) < 0.4, 1); return pc.causal_matrix(a), a
    if cls == "CC":
        a = np.triu(rng.random((n, n)) < 0.4, 1); C = pc.causal_matrix(a)
        return C @ C, None
    if cls == "CmCT":
        a = np.triu(rng.random((n, n)) < 0.4, 1); C = pc.causal_matrix(a)
        return C - C.T, None
    if cls == "k_causal":
        a = np.triu(rng.random((n, n)) < 0.4, 1); C = pc.causal_matrix(a)
        return 3 * C, None
    if cls == "lazyprod":
        a = rvals(rng, (n, n), dt, False); b = rvals(rng, (n, n), dt, False)
        return pc.matrix(a, dtype=dt) @ pc.matrix(b, dtype=dt), None
    if cls == "sym":
        a = rvals(rng, (n, n), dt, special)
        a = (np.triu(a) | np.triu(a, 1).T) if dt == "bool" else np.triu(a) + np.triu(a, 1).T
        if dt not in ("bool",) and not isi(dt):
            # exact mirror of specials
            u = np.triu(a); a = u.copy(); il = np.tril_indices(n, -1); a[il] = u.T[il]
        if dt in ("bool",) or isi(dt):
            return pc.symmetric(a), a
        S = pc.SymmetricMatrix(n, dt)
        for i in range(n):
            for j in range(i, n):
                S[i, j] = a[i, j].item()
        return S, a
    if cls == "anti":
        a = np.triu(rvals(rng, (n, n), dt, special), 1)
        if isi(dt):
            info = np.iinfo(D); a[a == info.min] = info.min + 1
        a = (a - a.T).astype(D)
        if not isi(dt):
            a = a.copy(); il = np.tril_indices(n, -1); a[il] = -(np.triu(a, 1).T[il])
            np.fill_diagonal(a, 0)
            A = pc.AntiSymmetricMatrix(n, dt)
            for i in range(n):
                for j in range(i + 1, n):
                    A[i, j] = a[i, j].item()
            return A, None
        return pc.antisymmetric(a), None
    if cls == "herm":
        a = rvals(rng, (n, n), dt, False); a = np.triu(a, 1); d = np.diag(rvals(rng, (n,), dt, False).real)
        a = (a + a.conj().T + d).astype(D)
        H = pc.HermitianMatrix(n, dt)
        if n:
            H[:, :] = a
        return H, None
    if cls == "skewherm":
        a = rvals(rng, (n, n), dt, False); a = np.triu(a, 1); d = np.diag(1j * rvals(rng, (n,), dt, False).imag)
        a = (a - a.conj().T + d).astype(D)
        H = pc.SkewHermitianMatrix(n, dt)
        if n:
            H[:, :] = a
        return H, None
    if cls == "diag":
        d = rvals(rng, (n,), dt, special)
        Dm = pc.DiagonalMatrix(n, dt)
        for i in range(n):
            Dm[i, i] = d[i].item()
        return Dm, None
    if cls == "ident":
        return pc.identity(n, dtype=dt), np.eye(n, dtype=D)
    if cls == "identrect":
        return pc.IdentityMatrix(n, n + 2, dtype=dt), np.eye(n, n + 2, dtype=D)
    if cls == "vec":
        a = rvals(rng, (n,), dt, special); return pc.vector(a, dtype=dt), a
    if cls == "unitvec":
        if n == 0:
            raise ValueError("skip")
        k = int(rng.integers(n)); a = np.zeros(n, D); a[k] = 1
        return pc.UnitVector(n, k, dt), a
    raise KeyError(cls)


VIEWS = ["plain", "T", "conj", "H", "x2.5", "x-1j", "xm1", "x3", "slice", "window", "step", "step3w", "rstep", "TxC", "Twin", "neg"]


def view(obj, v):
    sh = obj.shape
    if v == "plain": return obj
    if v == "T": return obj.T
    if v == "conj": return obj.conj()
    if v == "H": return obj.H if hasattr(obj, "H") else obj.conj().T
    if v == "x2.5": return obj * 2.5
    if v == "x-1j": return obj * -1j
    if v == "xm1": return obj * -1
    if v == "x3": return obj * 3
    if v == "neg": return -obj
    if v == "TxC": return (obj.T * 3).conj()
    n = sh[0]
    if len(sh) == 1:
        if v == "slice": return obj[1:n - 1]
        if v == "step": return obj[::2]
        if v == "rstep": return obj[::-3]
        raise ValueError("skip")
    m = sh[1]; k = min(n, m)
    if v == "slice": return obj[1:n - 1, 0:m - 2]
    if v == "window": return obj[1:k - 1, 1:k - 1]
    if v == "step": return obj[::2, ::2]
    if v == "step3w": return obj[1::3, 1::3]
    if v == "rstep": return obj[::-2, ::-2]
    if v == "Twin": return obj.T[1:k, 1:k]
    raise KeyError(v)


def exp(o):
    return np.asarray(pc.to_numpy(o, allow_huge=True))


def bits_equal(x, y):
    x = np.asarray(x); y = np.asarray(y)
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    xc = np.ascontiguousarray(x); yc = np.ascontiguousarray(y)
    if xc.dtype == object:
        return np.array_equal(xc, yc)
    return xc.tobytes() == yc.tobytes()


def nan_payload_only(x, y):
    """True when x and y differ only in nan bit patterns (same nan positions)"""
    x = np.asarray(x); y = np.asarray(y)
    if x.shape != y.shape or x.dtype != y.dtype or x.dtype.kind not in "fc":
        return False
    parts = [(x.real, y.real), (x.imag, y.imag)] if x.dtype.kind == "c" else [(x, y)]
    for a, b in parts:
        na = np.isnan(a); nb = np.isnan(b)
        if not np.array_equal(na, nb):
            return False
        aa = np.where(na, 0, a); bb = np.where(nb, 0, b)
        if np.ascontiguousarray(aa).tobytes() != np.ascontiguousarray(bb).tobytes():
            return False
    return True


def describe(o):
    d = dict(cls=type(o).__name__, dtype=str(o.dtype), shape=tuple(o.shape))
    for k in ("is_transposed", "is_conjugated"):
        try:
            d[k] = getattr(o, k)()
        except Exception:
            pass
    try:
        d["scalar"] = complex(o.scalar)
    except Exception:
        pass
    if hasattr(o, "has_diagonal"):
        try:
            d["has_diagonal"] = bool(o.has_diagonal() if callable(o.has_diagonal) else o.has_diagonal)
        except Exception:
            pass
    return d
